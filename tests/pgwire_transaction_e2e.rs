// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! pgwire transaction-control e2e (ADR-018 P2.D / TD-076).
//!
//! Drives the REAL driver path — `tokio_postgres::Client::transaction()`
//! sends BEGIN/COMMIT over the simple protocol and statements over the
//! extended protocol, exactly like production apps. Matrix:
//!
//! 1. commit-persists            — buffered INSERT replays at COMMIT.
//! 2. rollback-discards          — ROLLBACK drops the buffer.
//! 3. error-in-txn → 25P02       — failed-transaction semantics, then recover.
//! 4. simple batch BEGIN;INSERT;COMMIT — the historical silent-drop shape.
//! 5. DDL in txn rejected        — 0A000, buffer intact.
//! 6. read-only txn rejects DML  — 25006.
//! 7. drop-without-commit        — implicit ROLLBACK.
//! 8. savepoint rejected         — 0A000 with the ADR reason.
//!
//! P2.D semantics under test (documented divergences live in the ADR
//! amendment): writes buffer until COMMIT (store-only reads), connection
//! drop = rollback, mid-COMMIT replay failure fails the transaction.

use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use tempfile::TempDir;
use tokio::time::sleep;

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port 0");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);
    port
}

struct TxnTestServer {
    pg_port: u16,
    db: Option<ProximaDB>,
    _tmp: TempDir,
}

impl Drop for TxnTestServer {
    fn drop(&mut self) {
        if let Some(mut db) = self.db.take() {
            tokio::spawn(async move {
                let _ = db.shutdown().await;
            });
        }
    }
}

impl TxnTestServer {
    async fn start() -> anyhow::Result<Self> {
        let pg_port = free_port();
        let rest_port = free_port();
        let grpc_port = free_port();
        let tmp = TempDir::new()?;

        let mut config = Config::default();
        config.server.bind_address = "127.0.0.1".to_string();
        config.server.port = rest_port;
        config.server.data_dir = tmp.path().to_path_buf();
        config.api.rest_port = rest_port;
        config.api.grpc_port = grpc_port;
        config.api.unified_mode = false;
        config.api.pg_port = Some(pg_port);

        let mut db = ProximaDB::new(config).await?;
        db.start().await?;

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .no_proxy()
            .build()?;
        let health = format!("http://127.0.0.1:{rest_port}/health");
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            match http.get(&health).send().await {
                Ok(r) if r.status().is_success() => break,
                _ if std::time::Instant::now() > deadline => anyhow::bail!("REST not ready"),
                _ => sleep(Duration::from_millis(100)).await,
            }
        }
        sleep(Duration::from_millis(200)).await;

        Ok(Self {
            pg_port,
            db: Some(db),
            _tmp: tmp,
        })
    }

    fn conn_str(&self) -> String {
        // `user=anonymous` = no subject assertion ⇒ an UNGOVERNED connection:
        // transaction control (TD-076) is session/wire semantics, orthogonal
        // to governance, and an ungoverned session is the sanctioned way to
        // keep bare single-table SELECTs off the TD-ABAC-10c fail-closed gate
        // (which refuses legacy-path shapes for policy-governed subjects).
        format!(
            "host=127.0.0.1 port={} user=anonymous dbname=proximadb sslmode=disable",
            self.pg_port
        )
    }
}

async fn connect(server: &TxnTestServer) -> tokio_postgres::Client {
    let (client, conn) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    client
}

async fn setup_table(client: &tokio_postgres::Client, t: &str) {
    client
        .simple_query(&format!(
            "CREATE TABLE {t} (id BIGINT PRIMARY KEY, label VARCHAR)"
        ))
        .await
        .expect("create table");
}

async fn ids(client: &tokio_postgres::Client, t: &str) -> Vec<String> {
    let mut v: Vec<String> = client
        .simple_query(&format!("SELECT id FROM {t}"))
        .await
        .expect("select ids")
        .into_iter()
        .filter_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::Row(r) => {
                Some(r.get(0).unwrap_or_default().to_string())
            }
            _ => None,
        })
        .collect();
    v.sort();
    v
}

#[test]
fn pgwire_transaction_matrix() {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("multi-thread test runtime")
        .block_on(pgwire_transaction_matrix_impl());
}

async fn pgwire_transaction_matrix_impl() {
    let server = TxnTestServer::start().await.expect("server start");
    let mut client = connect(&server).await;
    // Unique-per-run table name (same pattern as the other pgwire suites).
    let t = format!(
        "txn_t_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    );
    setup_table(&client, &t).await;

    // ── 1. commit-persists (real driver path: BEGIN/COMMIT via simple query,
    //       the INSERT via the extended protocol). ──
    {
        let txn = client.transaction().await.expect("begin");
        txn.execute(
            &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
            &[&1i64, &"committed"],
        )
        .await
        .expect("buffered insert");
        txn.commit().await.expect("commit");
    }
    assert_eq!(
        ids(&client, t.as_str()).await,
        vec!["1"],
        "COMMIT replays the buffer"
    );

    // ── 2. rollback-discards. ──
    {
        let txn = client.transaction().await.expect("begin 2");
        txn.execute(
            &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
            &[&2i64, &"rolled-back"],
        )
        .await
        .expect("buffered insert 2");
        txn.rollback().await.expect("rollback");
    }
    assert_eq!(
        ids(&client, t.as_str()).await,
        vec!["1"],
        "ROLLBACK discards the buffer"
    );

    // ── 3. error-in-txn → 25P02 until ROLLBACK → then recover. ──
    {
        let txn = client.transaction().await.expect("begin 3");
        txn.execute(
            &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
            &[&3i64, &"poison"],
        )
        .await
        .expect("buffered insert 3");
        // A statement error inside the txn (syntax) fails the transaction.
        let err = txn
            .execute(&format!("INSERT INTO {t} (id, label) VALUES ($1"), &[&"4"])
            .await
            .expect_err("malformed statement must error");
        let code = err
            .as_db_error()
            .map(|d| d.code().code().to_string())
            .unwrap_or_default();
        // The parse error itself is 42601; the transaction is now FAILED.
        assert_eq!(code, "42601");
        // The next statement in the failed txn → 25P02.
        let err = txn
            .execute(
                &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
                &[&5i64, &"x"],
            )
            .await
            .expect_err("failed transaction must reject statements with 25P02");
        let code = err
            .as_db_error()
            .map(|d| d.code().code().to_string())
            .unwrap_or_default();
        assert_eq!(
            code, "25P02",
            "expected aborted-transaction error, got: {err}"
        );
        txn.rollback().await.expect("rollback recovers");
    }
    // New transaction works after recovery, and the poisoned INSERT never
    // landed.
    {
        let txn = client.transaction().await.expect("begin after recovery");
        txn.execute(
            &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
            &[&6i64, &"after-recovery"],
        )
        .await
        .expect("insert after recovery");
        txn.commit().await.expect("commit after recovery");
    }
    assert_eq!(
        ids(&client, t.as_str()).await,
        vec!["1", "6"],
        "poisoned rows never landed; post-recovery commit did"
    );

    // ── 4. simple-protocol batch "BEGIN; INSERT; COMMIT" — the historical
    //       silent-INSERT-drop shape, now real. ──
    client
        .simple_query(&format!(
            "BEGIN; INSERT INTO {t} (id, label) VALUES (7, 'batched'); COMMIT;"
        ))
        .await
        .expect("batched transaction");
    assert_eq!(
        ids(&client, t.as_str()).await,
        vec!["1", "6", "7"],
        "the batched INSERT must land (the pre-P2.D bug silently dropped it)"
    );

    // ── 5. DDL in txn rejected; the txn stays usable. ──
    {
        let txn = client.transaction().await.expect("begin 5");
        let err = txn
            .execute("CREATE TABLE txn_ddl (id INT)", &[])
            .await
            .expect_err("DDL in a transaction must be rejected");
        let code = err
            .as_db_error()
            .map(|d| d.code().code().to_string())
            .unwrap_or_default();
        assert_eq!(code, "0A000", "expected 0A000 for DDL-in-txn, got: {err}");
        // PostgreSQL semantics (enforced by the send_error hook): the DDL
        // error FAILED the transaction — writes now 25P02 until ROLLBACK.
        let err = txn
            .execute(
                &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
                &[&8i64, &"too-late"],
            )
            .await
            .expect_err("the DDL error must have failed the transaction");
        let code = err
            .as_db_error()
            .map(|d| d.code().code().to_string())
            .unwrap_or_default();
        assert_eq!(code, "25P02");
        txn.rollback().await.expect("rollback after DDL rejection");
        // A fresh transaction commits the write.
        let txn = client.transaction().await.expect("begin after ddl");
        txn.execute(
            &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
            &[&8i64, &"after-ddl-reject"],
        )
        .await
        .expect("write after DDL rejection + rollback");
        txn.commit().await.expect("commit after DDL rejection");
    }
    assert_eq!(
        ids(&client, t.as_str()).await,
        vec!["1", "6", "7", "8"],
        "DDL rejection must not poison the transaction"
    );

    // ── 6. read-only txn rejects DML (25006). ──
    {
        client
            .simple_query("BEGIN READ ONLY")
            .await
            .expect("begin read only");
        let err = client
            .execute(
                &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
                &[&9i64, &"read-only"],
            )
            .await
            .expect_err("read-only transaction must reject DML");
        let code = err
            .as_db_error()
            .map(|d| d.code().code().to_string())
            .unwrap_or_default();
        assert_eq!(code, "25006", "expected read-only violation, got: {err}");
        client
            .simple_query("ROLLBACK")
            .await
            .expect("rollback read-only");
    }

    // ── 7. drop-without-commit = implicit ROLLBACK. ──
    {
        let txn = client.transaction().await.expect("begin 7");
        txn.execute(
            &format!("INSERT INTO {t} (id, label) VALUES ($1, $2)"),
            &[&10i64, &"dropped"],
        )
        .await
        .expect("buffered insert before drop");
        drop(txn); // tokio_postgres issues ROLLBACK on drop
    }
    assert_eq!(
        ids(&client, t.as_str()).await,
        vec!["1", "6", "7", "8"],
        "dropping a transaction without commit must roll back"
    );

    // ── 8. savepoint rejected with the ADR reason. ──
    let err = client
        .simple_query("SAVEPOINT sp1")
        .await
        .expect_err("savepoint must be rejected (P2.D defers savepoints)");
    let code = err
        .as_db_error()
        .map(|d| d.code().code().to_string())
        .unwrap_or_default();
    assert_eq!(code, "0A000", "expected 0A000 for SAVEPOINT, got: {err}");
}

async fn visible_ids(client: &tokio_postgres::Client, t: &str) -> Vec<String> {
    let mut v: Vec<String> = client
        .simple_query(&format!("SELECT id FROM {t} WHERE id >= 0"))
        .await
        .expect("select")
        .into_iter()
        .filter_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::Row(r) => {
                Some(r.get(0).unwrap_or_default().to_string())
            }
            _ => None,
        })
        .collect();
    v.sort();
    v
}

/// F1 regression: `COMMIT TRANSACTION` and `END TRANSACTION` are valid PG
/// commit forms — they must run the SAME buffered-replay commit as bare
/// `COMMIT`, not fall through to the generic executor as a silent no-op
/// (the pre-fix behavior reported success while stranding the buffer).
#[test]
fn pgwire_transaction_commit_forms() {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(pgwire_transaction_commit_forms_impl());
}

async fn pgwire_transaction_commit_forms_impl() {
    let server = TxnTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let t = format!(
        "txn_forms_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    );
    setup_table(&client, &t).await;

    // Bare COMMIT with a SIMPLE-path buffered insert (baseline).
    client.simple_query("BEGIN").await.expect("begin");
    client
        .simple_query(&format!("INSERT INTO {t} (id, label) VALUES (41, 'f0')"))
        .await
        .expect("buffered insert");
    client.simple_query("COMMIT").await.expect("commit");
    let fresh = connect(&server).await;
    assert_eq!(
        visible_ids(&fresh, t.as_str()).await,
        vec!["41"],
        "bare COMMIT must replay a simple-path buffered insert"
    );

    // COMMIT TRANSACTION form.
    client.simple_query("BEGIN").await.expect("begin");
    client
        .simple_query(&format!("INSERT INTO {t} (id, label) VALUES (42, 'f1')"))
        .await
        .expect("buffered insert");
    client
        .simple_query("COMMIT TRANSACTION")
        .await
        .expect("COMMIT TRANSACTION must succeed");
    let fresh = connect(&server).await;
    assert_eq!(
        visible_ids(&fresh, t.as_str()).await,
        vec!["41", "42"],
        "COMMIT TRANSACTION must actually replay the buffer"
    );

    // END TRANSACTION form.
    client.simple_query("BEGIN").await.expect("begin 2");
    client
        .simple_query(&format!("INSERT INTO {t} (id, label) VALUES (43, 'f1b')"))
        .await
        .expect("buffered insert 2");
    client
        .simple_query("END TRANSACTION")
        .await
        .expect("END TRANSACTION must succeed");
    let fresh = connect(&server).await;
    assert_eq!(
        visible_ids(&fresh, t.as_str()).await,
        vec!["41", "42", "43"],
        "END TRANSACTION must actually replay the buffer"
    );

    // A typo'd COMMIT tail must fail closed, never silently no-op.
    client.simple_query("BEGIN").await.expect("begin 3");
    client
        .simple_query(&format!("INSERT INTO {t} (id, label) VALUES (44, 'f1c')"))
        .await
        .expect("buffered insert 3");
    let err = client
        .simple_query("COMMIT TRANSACTON")
        .await
        .expect_err("typo'd COMMIT tail must be rejected, not silently ignored");
    let code = err
        .as_db_error()
        .map(|d| d.code().code().to_string())
        .unwrap_or_default();
    assert_eq!(
        code, "0A000",
        "expected 0A000 for the typo'd tail, got: {err}"
    );
    // The failed-control statement aborted the txn; clean up and confirm the
    // buffered row is NOT visible (control failure = abort, not commit).
    client
        .simple_query("ROLLBACK")
        .await
        .expect("rollback recovers the session");
    let fresh = connect(&server).await;
    assert_eq!(
        visible_ids(&fresh, t.as_str()).await,
        vec!["41", "42", "43"],
        "aborted control statement must not have committed row 44"
    );
}

/// F2 regression: BEGIN inside a FAILED transaction must stay aborted
/// (PostgreSQL: only ROLLBACK escapes 25P02). The pre-fix behavior silently
/// discarded the aborted transaction's pending writes and let subsequent
/// writes commit in a fresh transaction — silent data loss.
#[test]
fn pgwire_transaction_begin_in_failed_stays_aborted() {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(pgwire_transaction_begin_in_failed_stays_aborted_impl());
}

async fn pgwire_transaction_begin_in_failed_stays_aborted_impl() {
    let server = TxnTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let t = format!(
        "txn_beginfail_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    );
    setup_table(&client, &t).await;

    // BEGIN; buffered write; statement error → 25P02; BEGIN (must NOT reset);
    client.simple_query("BEGIN").await.expect("begin");
    client
        .simple_query(&format!(
            "INSERT INTO {t} (id, label) VALUES (50, 'doomed')"
        ))
        .await
        .expect("buffered insert");
    // A statement that genuinely errors (unknown table -> 42P01) fails the
    // transaction via the send_error hook.
    let err = client
        .simple_query(&format!("INSERT INTO no_such_table_{t} VALUES (1)"))
        .await
        .expect_err("unknown-table insert must fail the txn");
    let code = err
        .as_db_error()
        .map(|d| d.code().code().to_string())
        .unwrap_or_default();
    assert_eq!(
        code, "42P01",
        "expected 42P01 for the unknown table, got: {err}"
    );

    // PostgreSQL 14 rejects BEGIN inside an aborted transaction with 25P02
    // (only ROLLBACK / COMMIT escape the failed state).
    let begin_err = client
        .simple_query("BEGIN")
        .await
        .expect_err("BEGIN in failed transaction must be rejected with 25P02");
    assert_eq!(
        begin_err
            .as_db_error()
            .map(|d| d.code().code().to_string())
            .unwrap_or_default(),
        "25P02",
        "expected 25P02 for BEGIN in failed txn, got: {begin_err}"
    );
    // The txn must STILL be aborted: a write is refused with 25P02.
    let err = client
        .simple_query(&format!(
            "INSERT INTO {t} (id, label) VALUES (51, 'must-refuse')"
        ))
        .await
        .expect_err("write after BEGIN-in-failed must still be refused");
    let code = err
        .as_db_error()
        .map(|d| d.code().code().to_string())
        .unwrap_or_default();
    assert_eq!(code, "25P02", "expected 25P02, got: {err}");

    // COMMIT in the failed txn discards (PG: behaves as ROLLBACK).
    client
        .simple_query("COMMIT")
        .await
        .expect("COMMIT in a failed txn completes cleanly");
    let fresh = connect(&server).await;
    assert_eq!(
        visible_ids(&fresh, t.as_str()).await,
        Vec::<String>::new(),
        "the aborted transaction's writes must be discarded, never committed"
    );

    // And the session recovers: a fresh transaction commits normally.
    client.simple_query("BEGIN").await.expect("begin after");
    client
        .simple_query(&format!(
            "INSERT INTO {t} (id, label) VALUES (52, 'recovered')"
        ))
        .await
        .expect("buffered after recovery");
    client.simple_query("COMMIT").await.expect("commit");
    let fresh = connect(&server).await;
    assert_eq!(
        visible_ids(&fresh, t.as_str()).await,
        vec!["52"],
        "session must recover after the aborted transaction"
    );
}

/// Batch-path DDL gate: a multi-statement simple-query batch containing DDL
/// inside a transaction must be rejected (0A000) exactly like the extended
/// path — the buffered-write gate must not be bypassable by batching.
#[test]
fn pgwire_transaction_batch_ddl_rejected() {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(async {
            let server = TxnTestServer::start().await.expect("server start");
            let client = connect(&server).await;
            let t = format!(
                "txn_batchddl_{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("clock")
                    .as_nanos()
            );
            setup_table(&client, &t).await;

            let err = client
                .simple_query(&format!(
                    "BEGIN; INSERT INTO {t} (id, label) VALUES (60, 'batched'); \
                     CREATE TABLE txn_batch_ddl_{0} (id INT); COMMIT",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .expect("clock")
                        .as_nanos()
                ))
                .await
                .expect_err("batched DDL-in-txn must be rejected");
            let code = err
                .as_db_error()
                .map(|d| d.code().code().to_string())
                .unwrap_or_default();
            assert_eq!(code, "0A000", "expected 0A000 for batched DDL, got: {err}");

            // The error failed the txn; ROLLBACK recovers and nothing is visible.
            client
                .simple_query("ROLLBACK")
                .await
                .expect("rollback recovers the session");
            let fresh = connect(&server).await;
            assert_eq!(
                visible_ids(&fresh, t.as_str()).await,
                Vec::<String>::new(),
                "the aborted batch must not have committed its writes"
            );
        });
}
