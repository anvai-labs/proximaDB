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

fn run(test: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(test);
}

async fn connect(server: &TestPgServer) -> Wire {
    Wire::connect(server, None).await
}

fn unique(prefix: &str) -> String {
    format!(
        "{prefix}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    )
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

/// ── 1. Implicit transactions are atomic ────────────────────────────────────

/// Simple protocol: `INSERT; INSERT; SELECT 1/0` in one Query message is ONE
/// transaction in PostgreSQL. Each statement is answered as it runs, and the
/// error discards everything the message wrote.
#[test]
fn simple_query_insert_insert_division_by_zero_keeps_nothing() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut wire = connect(&server).await;
        let t = unique("imp_a");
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
        let t = unique("imp_b");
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
        let t = unique("imp_c");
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
        let t = unique("imp_d");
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
        let t = unique("imp_e");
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
        let t = unique("imp_f");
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
        let t = unique("ryw_a");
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
        let t = unique("ryw_b");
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
        let t = unique("ryw_c");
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
        let t = unique("ryw_d");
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
        let t = unique("ryw_e");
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
        let t = unique("ret_a");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (5, 'e') RETURNING id, label"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            described_columns(&messages),
            [[("id".into(), INT8), ("label".into(), TEXT)]],
            "{messages:?}"
        );
        assert_eq!(
            data_rows(&messages),
            [[Some("5".into()), Some("e".into())]],
            "{messages:?}"
        );
        assert_eq!(command_tags(&messages), ["INSERT 0 1"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
    });
}

#[test]
fn insert_returning_extended_text_describes_the_portal_and_returns_the_row() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = unique("ret_b");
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
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            described_columns(&messages),
            [[("id".into(), INT8), ("label".into(), TEXT)]],
            "Describe(portal) must report the RETURNING columns: {messages:?}"
        );
        assert_eq!(
            data_rows(&messages),
            [[Some("7".into()), Some("g".into())]],
            "{messages:?}"
        );
        assert_eq!(command_tags(&messages), ["INSERT 0 1"], "{messages:?}");
    });
}

#[test]
fn insert_returning_extended_binary_returns_the_row_in_binary() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = unique("ret_c");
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
            [[("id".into(), INT8), ("label".into(), TEXT)]]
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
        let t = unique("ret_d");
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

/// Describe(statement) at Parse time already knows the RETURNING columns.
#[test]
fn describe_statement_of_insert_returning_lists_the_columns() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = unique("ret_e");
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
        let t = unique("ret_f");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (11, 'k') RETURNING *"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            described_columns(&messages),
            [[("id".into(), INT8), ("label".into(), TEXT)]]
        );
        assert_eq!(
            data_rows(&messages),
            [[Some("11".into()), Some("k".into())]]
        );

        let messages = a
            .simple(&format!(
                "UPDATE {t} SET label = 'k2' WHERE id = 11 RETURNING {t}.id AS n, {t}.label"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            described_columns(&messages),
            [[("n".into(), INT8), ("label".into(), TEXT)]]
        );
        assert_eq!(
            data_rows(&messages),
            [[Some("11".into()), Some("k2".into())]]
        );
        assert_eq!(command_tags(&messages), ["UPDATE 1"]);
    });
}

#[test]
fn returning_inside_a_transaction_returns_the_staged_image_and_rollback_discards_it() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = unique("ret_g");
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
        let t = unique("err_a");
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
        assert_eq!(command_tags(&messages), ["ROLLBACK"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(count(&mut a, &format!("SELECT count(*) FROM {t}")).await, 0);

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
        assert_eq!(command_tags(&messages), ["ROLLBACK"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(count(&mut a, &format!("SELECT count(*) FROM {t}")).await, 0);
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
        assert_eq!(
            notices(&messages),
            [("25P01".into(), "there is no transaction in progress".into())],
            "{messages:?}"
        );
        assert_eq!(
            command_tags(&messages),
            ["ROLLBACK", "SELECT 1"],
            "{messages:?}"
        );
        assert_eq!(data_rows(&messages), [[Some("1".into())]]);
        assert_eq!(ready_status(&messages), "I");

        let messages = a.simple("COMMIT; SELECT 2").await;
        assert_eq!(
            notices(&messages),
            [("25P01".into(), "there is no transaction in progress".into())]
        );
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
        let t = unique("ro_a");
        table(&mut a, &t).await;

        let messages = a.simple("SET TRANSACTION READ ONLY").await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            notices(&messages),
            [(
                "25P01".into(),
                "SET TRANSACTION can only be used in transaction blocks".into()
            )],
            "{messages:?}"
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
        let t = unique("two_a");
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
        for (tag, body) in one_statement(&format!("INSERT INTO {t} (id, label) VALUES (100, 'b')"))
        {
            b.send(tag, &body).await;
        }
        b.send(b'S', &[]).await;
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
        for (tag, body) in one_statement(&format!("INSERT INTO {t} (id, label) VALUES (101, 'b')"))
        {
            b.send(tag, &body).await;
        }
        b.send(b'S', &[]).await;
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
        let t = unique("dur_a");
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
        let t = unique("bound_a");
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

/// Oracle case A: inside an implicit unit `COMMIT` is a WARNING and a no-op —
/// the unit still ends with its message, so both INSERTs commit.
#[test]
fn commit_inside_an_implicit_unit_warns_and_changes_nothing() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = unique("bound_b");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (1, 'a'); COMMIT; \
                 INSERT INTO {t} (id, label) VALUES (2, 'b')"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            notices(&messages),
            [("25P01".into(), "there is no transaction in progress".into())],
            "{messages:?}"
        );
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "COMMIT", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|a", "2|b"]);
    });
}

/// Oracle case B: `ROLLBACK` inside an implicit unit discards what the unit
/// staged so far, and the unit continues — the later INSERT commits.
#[test]
fn rollback_inside_an_implicit_unit_discards_what_came_before_and_the_unit_continues() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = unique("bound_c");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (3, 'c'); ROLLBACK; \
                 INSERT INTO {t} (id, label) VALUES (4, 'd')"
            ))
            .await;
        assert_eq!(
            notices(&messages),
            [("25P01".into(), "there is no transaction in progress".into())]
        );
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
        let t = unique("bound_d");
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
        let t = unique("bound_e");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'a'); BEGIN; COMMIT"
            ))
            .await;
        assert_eq!(
            notices(&messages),
            [(
                "25001".into(),
                "there is already a transaction in progress".into()
            )],
            "{messages:?}"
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
        let t = unique("olap_a");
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

/// Oracle: `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY` is the
/// default of every later transaction (reported as `default_transaction_read_only`),
/// not a warned no-op; `READ WRITE` restores it. A `BEGIN READ WRITE` overrides it.
#[test]
fn set_session_characteristics_sets_the_default_of_every_later_transaction() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = unique("sess_a");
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
        let t = unique("expr_a");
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
