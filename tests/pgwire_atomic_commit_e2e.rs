// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! pgwire atomic COMMIT e2e (ADR-095 D3 / TD-PGOLTP-1).
//!
//! The P2.D path replayed buffered statements one by one at COMMIT, so a failure
//! in statement N left statements 1..N-1 durable. With `[oltp] atomic_commit`
//! a transaction is staged, then made durable as ONE WAL group frame: it is
//! all-or-nothing. Through the real driver over pgwire:
//!
//! 1. a failure in statement 3 of 4 at COMMIT leaves NOTHING committed;
//! 2. the same across two tables;
//! 3. INSERT then UPDATE of the same row in one transaction commits the update;
//! 4. a fault injected before the durable append leaves nothing committed;
//! 5. INSERT … SELECT inside an atomic transaction is refused (0A000), because
//!    the table-write executor would bypass staging.
//!
//! The replay is gone: these hold with `PROXIMADB_OLTP_ATOMIC_COMMIT=0` too.

#[path = "common/pg_server.rs"]
mod pg_server;
#[path = "common/pg_wire.rs"]
mod pg_wire;

use pg_server::TestPgServer;
use pg_wire::run_test as run;

const GATE: &str = "PROXIMADB_OLTP_ATOMIC_COMMIT";
/// The tenant every session of this file acts as: `TestPgServer` connects
/// with startup `dbname=proximadb`, and pgwire takes the startup database as
/// the session tenant. A table's backing collection is that tenant's, so a
/// flush addresses it by (tenant, name).
const SESSION_TENANT: &str = "proximadb";
const FAULT: &str = "PROXIMADB_TEST_TXN_COMMIT_FAULT";

struct Server(TestPgServer);

impl Server {
    async fn start() -> anyhow::Result<Self> {
        // The integration lane runs each fixture in its own nextest process.
        // Clear the fault so an individually selected test also works with
        // cargo test.
        unsafe { std::env::remove_var(FAULT) };
        if std::env::var(GATE).is_err() {
            unsafe { std::env::set_var(GATE, "1") };
        }
        TestPgServer::start().await.map(Self)
    }

    /// Every commit from now on meets `fault`, a lone statement's too, so the
    /// test writes its rows first.
    fn arm_fault(&self, fault: &str) {
        // SAFETY: the server's threads read the environment through `std::env`,
        // which serializes them with this write.
        unsafe { std::env::set_var(FAULT, fault) };
    }

    /// Force the WAL to storage flush for one table's collection.
    async fn flush(&self, table: &str) {
        self.0
            .db()
            .force_flush_tenant_collection(SESSION_TENANT, table)
            .await
            .expect("force flush");
    }

    async fn connect(&self) -> tokio_postgres::Client {
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            self.0.connect_as("anonymous"),
        )
        .await
        .expect("PgWire startup deadline")
        .expect("connect")
    }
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

async fn exec(client: &tokio_postgres::Client, sql: &str) {
    client
        .simple_query(sql)
        .await
        .unwrap_or_else(|e| panic!("`{sql}` failed: {e:?}"));
}

async fn column(client: &tokio_postgres::Client, sql: &str) -> Vec<String> {
    let mut values: Vec<String> = client
        .simple_query(sql)
        .await
        .unwrap_or_else(|e| panic!("`{sql}` failed: {e:?}"))
        .into_iter()
        .filter_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::Row(r) => {
                Some(r.get(0).unwrap_or_default().to_string())
            }
            _ => None,
        })
        .collect();
    values.sort();
    values
}

/// SQLSTATE of a failed batch, or `None` when it succeeded.
async fn batch_sqlstate(client: &tokio_postgres::Client, sql: &str) -> Option<String> {
    match client.simple_query(sql).await {
        Ok(_) => None,
        Err(e) => Some(
            e.as_db_error()
                .map(|db| db.code().code().to_string())
                .unwrap_or_else(|| format!("non-db error: {e}")),
        ),
    }
}

/// A fresh `(id BIGINT PRIMARY KEY, label VARCHAR)` table.
async fn labels_table(client: &tokio_postgres::Client, prefix: &str) -> String {
    let table = unique(prefix);
    let columns = "id BIGINT PRIMARY KEY, label VARCHAR";
    exec(client, &format!("CREATE TABLE {table} ({columns})")).await;
    table
}

#[test]
fn atomic_commit_is_all_or_nothing_on_a_mid_commit_failure() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = labels_table(&client, "acct").await;
        exec(
            &client,
            &format!("INSERT INTO {t} (id, label) VALUES (3, 'pre-existing')"),
        )
        .await;

        // Statement 3 collides with the committed row; buffering cannot see it,
        // so it fails AT COMMIT — after statements 1 and 2 were executed.
        let state = batch_sqlstate(
            &client,
            &format!(
                "BEGIN; \
                 INSERT INTO {t} (id, label) VALUES (1, 'a'); \
                 INSERT INTO {t} (id, label) VALUES (2, 'b'); \
                 INSERT INTO {t} (id, label) VALUES (3, 'dup'); \
                 INSERT INTO {t} (id, label) VALUES (4, 'd'); \
                 COMMIT; \
                 INSERT INTO {t} (id, label) VALUES (5, 'after failed commit')"
            ),
        )
        .await;
        assert!(state.is_some(), "COMMIT must report the failed statement");
        exec(&client, "ROLLBACK").await;

        assert_eq!(
            column(&client, &format!("SELECT id FROM {t}")).await,
            vec!["3"],
            "a failed COMMIT must discard the staged rows and stop the rest of the Query message"
        );
    });
}

#[test]
fn atomic_commit_spans_tables_and_sees_its_own_earlier_statements() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let a = unique("acct");
        let h = unique("hist");
        exec(
            &client,
            &format!("CREATE TABLE {a} (id BIGINT PRIMARY KEY, label VARCHAR)"),
        )
        .await;
        exec(
            &client,
            &format!("CREATE TABLE {h} (id BIGINT PRIMARY KEY, label VARCHAR)"),
        )
        .await;
        exec(
            &client,
            &format!("INSERT INTO {h} (id, label) VALUES (9, 'pre')"),
        )
        .await;

        // Two tables; the last statement fails at COMMIT → neither table changes.
        let state = batch_sqlstate(
            &client,
            &format!(
                "BEGIN; \
                 INSERT INTO {a} (id, label) VALUES (1, 'x'); \
                 INSERT INTO {h} (id, label) VALUES (9, 'dup'); \
                 COMMIT"
            ),
        )
        .await;
        assert!(state.is_some());
        exec(&client, "ROLLBACK").await;
        assert!(
            column(&client, &format!("SELECT id FROM {a}"))
                .await
                .is_empty()
        );
        assert_eq!(
            column(&client, &format!("SELECT label FROM {h}")).await,
            vec!["pre"]
        );

        // INSERT then UPDATE of the same row inside one transaction: the UPDATE
        // must find the row staged by the INSERT, and both tables commit.
        exec(
            &client,
            &format!(
                "BEGIN; \
                 INSERT INTO {a} (id, label) VALUES (10, 'first'); \
                 UPDATE {a} SET label = 'second' WHERE id = 10; \
                 INSERT INTO {h} (id, label) VALUES (10, 'moved'); \
                 COMMIT"
            ),
        )
        .await;
        assert_eq!(
            column(&client, &format!("SELECT label FROM {a} WHERE id = 10")).await,
            vec!["second"]
        );
        assert_eq!(
            column(&client, &format!("SELECT id FROM {h}")).await,
            vec!["10", "9"]
        );
    });
}

/// The fault seam is compiled only into debug builds; a release-profile run
/// has nothing to inject, so these tests have nothing to prove there.
fn fault_seam_available() -> bool {
    cfg!(debug_assertions)
}

async fn cascade_fixture(client: &tokio_postgres::Client) -> (String, String) {
    let parent = unique("par");
    let child = unique("chi");
    exec(
        client,
        &format!("CREATE TABLE {parent} (id VARCHAR PRIMARY KEY, label VARCHAR)"),
    )
    .await;
    exec(
        client,
        &format!(
            "CREATE TABLE {child} (id VARCHAR PRIMARY KEY, pid VARCHAR, \
             FOREIGN KEY (pid) REFERENCES {parent}(id) ON DELETE CASCADE)"
        ),
    )
    .await;
    exec(
        client,
        &format!("INSERT INTO {parent} (id, label) VALUES ('p1', 'x')"),
    )
    .await;
    exec(
        client,
        &format!("INSERT INTO {child} (id, pid) VALUES ('c1', 'p1')"),
    )
    .await;
    exec(
        client,
        &format!("INSERT INTO {child} (id, pid) VALUES ('c2', 'p1')"),
    )
    .await;
    (parent, child)
}

/// A fault injected before the durable append fails an explicit COMMIT and
/// leaves nothing; INSERT … SELECT inside an atomic transaction is refused.
#[test]
fn atomic_commit_fault_before_append_and_insert_select_refusal() {
    if !fault_seam_available() {
        return;
    }
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = labels_table(&client, "acct").await;
        let src = labels_table(&client, "src").await;
        exec(
            &client,
            &format!("INSERT INTO {src} (id, label) VALUES (5, 'e')"),
        )
        .await;
        server.arm_fault("fail_before_append");
        // A lone statement whose commit fails is answered by the error alone:
        // its tag would have promised the row.
        let mut wire = pg_wire::Wire::connect(&server.0, None).await;
        let messages = wire
            .simple(&format!("INSERT INTO {t} (id, label) VALUES (3, 'c')"))
            .await;
        assert!(pg_wire::error(&messages).is_some(), "{messages:?}");
        assert!(pg_wire::command_tags(&messages).is_empty(), "{messages:?}");
        assert_eq!(pg_wire::ready_status(&messages), "I");
        let state = batch_sqlstate(
            &client,
            &format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'a'); \
                 INSERT INTO {t} (id, label) VALUES (2, 'b'); COMMIT"
            ),
        )
        .await;
        assert!(
            state.is_some(),
            "an injected append failure must fail COMMIT"
        );
        exec(&client, "ROLLBACK").await;
        assert!(
            column(&client, &format!("SELECT id FROM {t}"))
                .await
                .is_empty()
        );

        let state = batch_sqlstate(
            &client,
            &format!("BEGIN; INSERT INTO {t} SELECT id, label FROM {src}; COMMIT"),
        )
        .await;
        if std::env::var(GATE).as_deref() == Ok("1") {
            assert_eq!(state.as_deref(), Some("0A000"));
        }
        exec(&client, "ROLLBACK").await;
        assert!(
            column(&client, &format!("SELECT id FROM {t}"))
                .await
                .is_empty()
        );
    });
}

/// TD-PGOLTP-1 S4a: an autocommit cascading DELETE writes child and parent rows
/// as ONE atomic unit, so a failed append leaves parent AND children intact.
/// Red before S4a: the direct path bypassed the atomic append entirely.
#[test]
fn autocommit_cascade_delete_failure_leaves_parent_and_children() {
    if !fault_seam_available() {
        return;
    }
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let (parent, child) = cascade_fixture(&client).await;
        server.arm_fault("fail_before_append");
        let state = batch_sqlstate(&client, &format!("DELETE FROM {parent} WHERE id = 'p1'")).await;
        assert!(
            state.is_some(),
            "an autocommit cascading DELETE must go through the atomic append (and fail with it)"
        );
        assert_ne!(
            state.as_deref(),
            Some("25P02"),
            "no transaction block exists to be aborted"
        );
        assert_eq!(
            column(&client, &format!("SELECT id FROM {parent}")).await,
            vec!["p1"]
        );
        assert_eq!(
            column(&client, &format!("SELECT id FROM {child}")).await,
            vec!["c1", "c2"],
            "a failed cascading DELETE must not have removed any child"
        );
    });
}

/// Without a fault the cascade commits whole.
#[test]
fn autocommit_cascade_delete_commits_whole() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let (parent, child) = cascade_fixture(&client).await;
        let deleted = client
            .execute(&format!("DELETE FROM {parent} WHERE id = 'p1'"), &[])
            .await
            .expect("cascade delete");
        assert_eq!(deleted, 1);
        assert!(
            column(&client, &format!("SELECT id FROM {parent}"))
                .await
                .is_empty()
        );
        assert!(
            column(&client, &format!("SELECT id FROM {child}"))
                .await
                .is_empty()
        );
    });
}

/// Review S4a F2: when the durable outcome of an autocommit unit is unknown
/// (fsync failed → appender poisoned), the server sends FATAL 08007 and CLOSES
/// the connection over the simple-query protocol — it must not follow the
/// FATAL with an ERROR + ReadyForQuery and keep serving.
#[test]
fn autocommit_outcome_unknown_is_fatal_and_closes_the_connection() {
    if !fault_seam_available() {
        return;
    }
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let (parent, _child) = cascade_fixture(&client).await;
        server.arm_fault("fail_sync");
        let err = client
            .simple_query(&format!("DELETE FROM {parent} WHERE id = 'p1'"))
            .await
            .err()
            .expect("an indeterminate commit must fail");
        let code = err.as_db_error().map(|db| db.code().code().to_string());
        assert_eq!(code.as_deref(), Some("08007"), "{err:?}");
        assert!(
            client.simple_query("SELECT 1").await.is_err() || client.is_closed(),
            "the connection must be closed after FATAL"
        );
    });
}

/// The same for an implicit unit of several statements, on both protocols: the
/// message group ends with FATAL 08007 and end of stream, with no
/// ReadyForQuery. A simple message's last tag follows the commit, so it is
/// never sent.
fn implicit_unit_outcome_unknown_closes_the_connection(extended: bool) {
    if !fault_seam_available() {
        return;
    }
    run(async move {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = labels_table(&client, "acct").await;
        server.arm_fault("fail_sync");
        let mut wire = pg_wire::Wire::connect(&server.0, None).await;
        let inserts = [1, 2].map(|id| format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')"));
        if extended {
            for sql in &inserts {
                for (tag, body) in [
                    pg_wire::parse(sql, &[]),
                    pg_wire::bind(&[], 0),
                    pg_wire::execute(),
                ] {
                    wire.send(tag, &body).await;
                }
            }
            let (tag, body) = pg_wire::sync();
            wire.send(tag, &body).await;
        } else {
            wire.send(b'Q', &pg_wire::cstr(&inserts.join("; "))).await;
        }
        let messages = wire.until(b'E').await;
        let last = messages.last().expect("the server answered");
        assert_eq!(last.severity(), "FATAL");
        assert_eq!(last.sqlstate(), "08007");
        assert!(!pg_wire::tags(&messages).contains(&b'Z'), "{messages:?}");
        assert!(wire.at_end().await, "nothing follows the FATAL error");
        if !extended {
            assert_eq!(pg_wire::command_tags(&messages), ["INSERT 0 1"]);
        }
    });
}

#[test]
fn implicit_unit_outcome_unknown_simple() {
    implicit_unit_outcome_unknown_closes_the_connection(false);
}

#[test]
fn implicit_unit_outcome_unknown_extended() {
    implicit_unit_outcome_unknown_closes_the_connection(true);
}

/// The writes that do not stage and are no plain DML statement report the same,
/// also with the gate off, its default.
fn direct_write_outcome_unknown_is_fatal(write: impl FnOnce(&str) -> String + Send + 'static) {
    if !fault_seam_available() {
        return;
    }
    // One process per test, and no thread of this one runs yet.
    unsafe { std::env::set_var(GATE, "0") };
    run(async move {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = labels_table(&client, "acct").await;
        client
            .batch_execute(&format!(
                "INSERT INTO {t} (id, label) VALUES (1, 'a'), (2, 'b')"
            ))
            .await
            .expect("rows");
        server.arm_fault("fail_sync");
        let mut wire = pg_wire::Wire::connect(&server.0, None).await;
        wire.send(b'Q', &pg_wire::cstr(&write(&t))).await;
        let messages = wire.until(b'E').await;
        let last = messages.last().expect("the server answered");
        assert_eq!(last.severity(), "FATAL");
        assert_eq!(last.sqlstate(), "08007");
        assert!(wire.at_end().await, "nothing follows the FATAL error");
    });
}

#[test]
fn truncate_outcome_unknown_is_fatal() {
    direct_write_outcome_unknown_is_fatal(|t| format!("TRUNCATE {t}"));
}

#[test]
fn explain_analyze_of_a_write_outcome_unknown_is_fatal() {
    direct_write_outcome_unknown_is_fatal(|t| {
        format!("EXPLAIN ANALYZE INSERT INTO {t} (id, label) VALUES (3, 'c'), (4, 'd')")
    });
}

/// Autocommit keeps the wire contract: command tags report affected rows and a
/// duplicate key reports 23505 (review S4a F10: assert the code, not just "some
/// error").
#[test]
fn autocommit_statements_keep_their_tags_and_sqlstates() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = labels_table(&client, "acct").await;
        let inserted = client
            .execute(&format!("INSERT INTO {t} (id, label) VALUES (1, 'a')"), &[])
            .await
            .expect("insert");
        assert_eq!(inserted, 1);
        let updated = client
            .execute(&format!("UPDATE {t} SET label = 'b' WHERE id = 1"), &[])
            .await
            .expect("update");
        assert_eq!(updated, 1);
        let dup = batch_sqlstate(
            &client,
            &format!("INSERT INTO {t} (id, label) VALUES (1, 'dup')"),
        )
        .await;
        assert_eq!(dup.as_deref(), Some("23505"), "duplicate primary key");
        assert_eq!(
            column(&client, &format!("SELECT label FROM {t}")).await,
            vec!["b"]
        );
        let deleted = client
            .execute(&format!("DELETE FROM {t} WHERE id = 1"), &[])
            .await
            .expect("delete");
        assert_eq!(deleted, 1);
    });
}

/// Review S4a F1: a vector-profile table routes to a store that cannot commit
/// atomically. Autocommit writes must keep working with the gate on (they take
/// the direct path); an explicit transaction fails closed with 0A000 and
/// writes nothing — never a partial commit.
#[test]
fn vector_tables_keep_working_with_the_gate_on() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = unique("vec");
        // VECTOR(1): a pgwire `VECTOR(n)` table currently gets a 1-dimension
        // backing collection whatever `n` is (TD-PGWIRE-COPY-1, pre-existing).
        // Dimension 1 still exercises the vector route this test is about.
        exec(
            &client,
            &format!("CREATE TABLE {t} (id VARCHAR PRIMARY KEY, embedding VECTOR(1))"),
        )
        .await;
        exec(
            &client,
            &format!("INSERT INTO {t} (id, embedding) VALUES ('v1', '[1]'::vector)"),
        )
        .await;
        assert_eq!(
            column(&client, &format!("SELECT id FROM {t}")).await,
            vec!["v1"]
        );
        let deleted = client
            .execute(&format!("DELETE FROM {t} WHERE id = 'v1'"), &[])
            .await
            .expect("delete");
        assert_eq!(
            deleted, 1,
            "the DELETE must find the row it is asked to delete"
        );
        assert!(
            column(&client, &format!("SELECT id FROM {t}"))
                .await
                .is_empty(),
            "the deleted row must not be returned (TD-PGWIRE-VECDEL-1)"
        );

        if std::env::var(GATE).as_deref() == Ok("1") {
            let state = batch_sqlstate(
                &client,
                &format!(
                    "BEGIN; INSERT INTO {t} (id, embedding) VALUES ('v2', '[4]'::vector); COMMIT"
                ),
            )
            .await;
            assert_eq!(state.as_deref(), Some("0A000"));
            exec(&client, "ROLLBACK").await;
            // Fail closed: the refused transaction wrote nothing.
            assert!(
                column(&client, &format!("SELECT id FROM {t}"))
                    .await
                    .is_empty(),
                "a refused atomic transaction must write nothing"
            );
        }
    });
}

/// TD-PGWIRE-VECDEL-1 regression: a vector-profile pgwire table is scanned
/// through `VectorOpsTableRecordStore`, whose scan read the RAW unflushed
/// delta (every physical version) and only dropped dead records. A DELETE's
/// tombstone was dropped as dead while the older live version survived, so
/// every scan-shaped read (`SELECT`, `COUNT(*)`, a non-key predicate) still
/// returned the row; only the by-key lookup honoured the delete.
#[test]
fn vector_table_delete_is_invisible_to_every_read_e2e() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = unique("vecdel");
        exec(
            &client,
            &format!(
                "CREATE TABLE {t} (id VARCHAR PRIMARY KEY, label VARCHAR, embedding VECTOR(1))"
            ),
        )
        .await;
        for (id, label, v) in [("v1", "a", 1), ("v2", "b", 2)] {
            exec(
                &client,
                &format!(
                    "INSERT INTO {t} (id, label, embedding) VALUES ('{id}', '{label}', '[{v}]'::vector)"
                ),
            )
            .await;
        }
        // Each statement is a separate network round-trip, so the DELETE's batch
        // lands in a later millisecond than the INSERT's. The memtable's MVCC
        // winner rule depends on that today (TD-MEMTABLE-MVCC-1).
        exec(&client, &format!("DELETE FROM {t} WHERE id = 'v1'")).await;

        // DML target selection reads the same scan: a non-key UPDATE must not
        // match the deleted row, and so must not resurrect it.
        let resurrected = client
            .execute(
                &format!("UPDATE {t} SET label = 'x' WHERE label = 'a'"),
                &[],
            )
            .await
            .expect("non-key update");
        assert_eq!(
            resurrected, 0,
            "a non-key UPDATE must not match a deleted row"
        );

        let fresh = server.connect().await;
        for c in [&client, &fresh] {
            assert_eq!(
                column(c, &format!("SELECT id FROM {t}")).await,
                vec!["v2".to_string()],
                "full scan must not return the deleted row (mandate #16)"
            );
            assert_eq!(
                column(c, &format!("SELECT id FROM {t} WHERE id <> 'zz'")).await,
                vec!["v2".to_string()],
                "a non-key predicate scan must not return the deleted row"
            );
            assert!(
                column(c, &format!("SELECT id FROM {t} WHERE id = 'v1'"))
                    .await
                    .is_empty(),
                "the by-key read must not return the deleted row"
            );
            assert_eq!(
                column(c, &format!("SELECT COUNT(*) FROM {t}")).await,
                vec!["1".to_string()],
                "COUNT(*) must not count the deleted row"
            );
        }
    });
}

/// pgwire INSERT carried `updated_at_ns = 0` (only DELETE tombstones were
/// stamped), so any "newer stamp wins" rule lost to the tombstone. After
/// INSERT → flush → DELETE → re-INSERT → flush, the memtable keeps only the
/// tombstone (flush retains tombstone-only batches) and storage holds both
/// zero-stamped versions: the by-key read hid the live re-insert, or served the
/// deleted original. Writes are now stamped at the WAL write boundary.
#[test]
fn vector_table_reinsert_after_delete_survives_flush_e2e() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = unique("vecreins");
        exec(
            &client,
            &format!(
                "CREATE TABLE {t} (id VARCHAR PRIMARY KEY, label VARCHAR, embedding VECTOR(1))"
            ),
        )
        .await;
        exec(
            &client,
            &format!("INSERT INTO {t} (id, label, embedding) VALUES ('v1', 'old', '[1]'::vector)"),
        )
        .await;
        server.flush(&t).await;
        exec(&client, &format!("DELETE FROM {t} WHERE id = 'v1'")).await;
        exec(
            &client,
            &format!("INSERT INTO {t} (id, label, embedding) VALUES ('v1', 'new', '[2]'::vector)"),
        )
        .await;
        server.flush(&t).await;

        assert_eq!(
            column(&client, &format!("SELECT label FROM {t} WHERE id = 'v1'")).await,
            vec!["new".to_string()],
            "the by-key read must return the re-inserted row, not hide it or serve the deleted one"
        );
    });
}

/// Same root cause as TD-PGWIRE-VECDEL-1: without per-row winner selection an
/// UPDATE on a vector-profile table left the superseded version visible next
/// to the new one, so a scan returned the row twice.
#[test]
fn vector_table_update_returns_only_the_current_version_e2e() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let t = unique("vecupd");
        exec(
            &client,
            &format!(
                "CREATE TABLE {t} (id VARCHAR PRIMARY KEY, label VARCHAR, embedding VECTOR(1))"
            ),
        )
        .await;
        exec(
            &client,
            &format!("INSERT INTO {t} (id, label, embedding) VALUES ('v1', 'old', '[1]'::vector)"),
        )
        .await;
        exec(
            &client,
            &format!("UPDATE {t} SET label = 'new' WHERE id = 'v1'"),
        )
        .await;
        assert_eq!(
            column(&client, &format!("SELECT label FROM {t}")).await,
            vec!["new".to_string()],
            "a scan must return exactly the current version of an updated row"
        );
        assert_eq!(
            column(&client, &format!("SELECT COUNT(*) FROM {t}")).await,
            vec!["1".to_string()]
        );
    });
}

/// TD-RELIDEQ-2: inside an atomic transaction, an UPDATE of a UNIQUE column
/// that children reference must hold those children (`TxnLockScope`) — else
/// the commit refuses to write unlocked — and must still apply ON UPDATE NO
/// ACTION: an unreferenced value commits, a referenced one fails the COMMIT.
#[test]
fn atomic_update_of_a_referenced_unique_value_e2e() {
    run(async {
        let server = Server::start().await.expect("server");
        let client = server.connect().await;
        let parent = unique("upar");
        let child = unique("uchi");
        exec(
            &client,
            &format!("CREATE TABLE {parent} (id INT, name VARCHAR, UNIQUE (id))"),
        )
        .await;
        exec(
            &client,
            &format!(
                "CREATE TABLE {child} (cid INT PRIMARY KEY, pid INT, \
                 FOREIGN KEY (pid) REFERENCES {parent}(id))"
            ),
        )
        .await;
        exec(
            &client,
            &format!("INSERT INTO {parent} VALUES (1, 'a'), (2, 'b')"),
        )
        .await;
        exec(&client, &format!("INSERT INTO {child} VALUES (10, 1)")).await;

        assert_eq!(
            batch_sqlstate(
                &client,
                &format!("BEGIN; UPDATE {parent} SET id = 6 WHERE id = 2; COMMIT"),
            )
            .await,
            None,
            "an unreferenced UNIQUE value updates inside a transaction"
        );
        assert_eq!(
            batch_sqlstate(
                &client,
                &format!("BEGIN; UPDATE {parent} SET id = 5 WHERE id = 1; COMMIT"),
            )
            .await
            .as_deref(),
            Some("23503"),
            "a referenced UNIQUE value must not change"
        );
        exec(&client, "ROLLBACK").await;
        assert_eq!(
            column(&client, &format!("SELECT id FROM {parent}")).await,
            vec!["1", "6"]
        );
    });
}
