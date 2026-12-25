//! TD-DML-1: UPSERT (`INSERT … ON CONFLICT … DO UPDATE`) must enforce the SAME
//! relational integrity constraints as INSERT — over pgwire, the mandated
//! conformance surface.
//!
//! Before the fix `DmlService::execute_upsert` wrote its rows straight through
//! `write_mutations`, skipping the secondary-UNIQUE probe and the FOREIGN KEY
//! existence check, so a declared UNIQUE / FK could be violated by any UPSERT.
//! Every violation must be rejected with the PostgreSQL SQLSTATE a driver keys
//! on (23505 unique_violation / 23514 check_violation / 23503
//! foreign_key_violation) and must leave the table unchanged; a valid UPSERT
//! must still update the existing row.

use tokio_postgres::{Client, SimpleQueryMessage};

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

/// All rows of `SELECT <cols> FROM <table> ORDER BY id`, each rendered as a
/// `|`-joined string (NULL as `∅`) — a whole-table fingerprint used to prove a
/// rejected statement left the table unchanged.
async fn snapshot(client: &Client, table: &str, cols: &[&str]) -> Vec<String> {
    let rows = client
        .simple_query(&format!(
            "SELECT {} FROM {table} ORDER BY id",
            cols.join(", ")
        ))
        .await
        .expect("snapshot SELECT");
    rows.iter()
        .filter_map(|msg| match msg {
            SimpleQueryMessage::Row(row) => Some(
                (0..cols.len())
                    .map(|i| row.get(i).unwrap_or("∅").to_string())
                    .collect::<Vec<_>>()
                    .join("|"),
            ),
            _ => None,
        })
        .collect()
}

/// Run `sql`, require it to fail, and return `(sqlstate, message)` from the
/// server `DbError` (the pgwire client's own Display is a generic "db error").
async fn expect_db_error(client: &Client, sql: &str) -> (String, String) {
    let err = client
        .simple_query(sql)
        .await
        .err()
        .unwrap_or_else(|| panic!("statement must be rejected: {sql}"));
    let db = err
        .as_db_error()
        .unwrap_or_else(|| panic!("expected a server DbError for `{sql}`, got: {err:?}"));
    (db.code().code().to_string(), db.message().to_string())
}

fn suffix() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// UNIQUE: an UPSERT that would give a NEW row an existing secondary-UNIQUE
/// value is rejected 23505 and writes nothing; an UPSERT that *replaces* a row
/// keeping its own unique value is not a self-conflict.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_upsert_enforces_unique_constraint() {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect().await.expect("connect");
    let t = format!("ups_uniq_{}", suffix());

    client
        .simple_query(&format!(
            "CREATE TABLE {t} (id BIGINT PRIMARY KEY, email VARCHAR, UNIQUE (email))"
        ))
        .await
        .expect("CREATE");
    client
        .simple_query(&format!(
            "INSERT INTO {t} (id, email) VALUES (1, 'a@x'), (2, 'b@x')"
        ))
        .await
        .expect("seed INSERT");
    let before = snapshot(&client, &t, &["id", "email"]).await;
    assert_eq!(before, vec!["1|a@x", "2|b@x"], "seed state");

    // New key, colliding secondary UNIQUE value → 23505, nothing written.
    let (code, msg) = expect_db_error(
        &client,
        &format!(
            "INSERT INTO {t} (id, email) VALUES (3, 'a@x') \
             ON CONFLICT (id) DO UPDATE SET email = excluded.email"
        ),
    )
    .await;
    assert_eq!(code, "23505", "UNIQUE violation SQLSTATE; message: {msg}");
    assert!(msg.contains("unique"), "specific message expected: {msg}");
    assert_eq!(
        snapshot(&client, &t, &["id", "email"]).await,
        before,
        "a rejected UPSERT must leave the table unchanged"
    );

    // Existing key moved onto ANOTHER row's unique value → 23505 too.
    let (code, msg) = expect_db_error(
        &client,
        &format!(
            "INSERT INTO {t} (id, email) VALUES (2, 'a@x') \
             ON CONFLICT (id) DO UPDATE SET email = excluded.email"
        ),
    )
    .await;
    assert_eq!(code, "23505", "UNIQUE violation SQLSTATE; message: {msg}");
    assert_eq!(snapshot(&client, &t, &["id", "email"]).await, before);

    // Replacing a row while keeping its own unique value is NOT a conflict.
    client
        .simple_query(&format!(
            "INSERT INTO {t} (id, email) VALUES (1, 'a@x') \
             ON CONFLICT (id) DO UPDATE SET email = excluded.email"
        ))
        .await
        .expect("self-replacing UPSERT must not self-conflict");
    assert_eq!(snapshot(&client, &t, &["id", "email"]).await, before);
}

/// CHECK: an UPSERT whose row fails a CHECK is rejected 23514 — on both the
/// insert arm (new key) and the update arm (existing key) — and writes nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_upsert_enforces_check_constraint() {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect().await.expect("connect");
    let t = format!("ups_chk_{}", suffix());

    client
        .simple_query(&format!(
            "CREATE TABLE {t} (id BIGINT PRIMARY KEY, qty BIGINT, CHECK (qty >= 0))"
        ))
        .await
        .expect("CREATE");
    client
        .simple_query(&format!("INSERT INTO {t} (id, qty) VALUES (1, 5)"))
        .await
        .expect("seed INSERT");
    let before = snapshot(&client, &t, &["id", "qty"]).await;
    assert_eq!(before, vec!["1|5"], "seed state");

    for (key, arm) in [(1, "update arm"), (2, "insert arm")] {
        let (code, msg) = expect_db_error(
            &client,
            &format!(
                "INSERT INTO {t} (id, qty) VALUES ({key}, -1) \
                 ON CONFLICT (id) DO UPDATE SET qty = excluded.qty"
            ),
        )
        .await;
        assert_eq!(
            code, "23514",
            "CHECK violation SQLSTATE ({arm}); message: {msg}"
        );
        assert!(msg.contains("CHECK"), "specific message expected: {msg}");
        assert_eq!(
            snapshot(&client, &t, &["id", "qty"]).await,
            before,
            "a rejected UPSERT ({arm}) must leave the table unchanged"
        );
    }
}

/// FOREIGN KEY: an UPSERT referencing a parent row that does not exist is
/// rejected 23503 — on both arms — and writes nothing; a valid UPSERT (existing
/// parent) still updates the child row.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_upsert_enforces_foreign_key_and_valid_upsert_updates() {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect().await.expect("connect");
    let s = suffix();
    let parent = format!("ups_par_{s}");
    let child = format!("ups_chl_{s}");

    client
        .simple_query(&format!(
            "CREATE TABLE {parent} (id VARCHAR PRIMARY KEY, name VARCHAR)"
        ))
        .await
        .expect("CREATE parent");
    client
        .simple_query(&format!(
            "CREATE TABLE {child} (id VARCHAR PRIMARY KEY, pid VARCHAR, note VARCHAR, \
             FOREIGN KEY (pid) REFERENCES {parent}(id))"
        ))
        .await
        .expect("CREATE child");
    client
        .simple_query(&format!(
            "INSERT INTO {parent} (id, name) VALUES ('p1', 'Alice'), ('p2', 'Bob')"
        ))
        .await
        .expect("seed parents");
    client
        .simple_query(&format!(
            "INSERT INTO {child} (id, pid, note) VALUES ('c1', 'p1', 'v1')"
        ))
        .await
        .expect("seed child");
    let cols = ["id", "pid", "note"];
    let before = snapshot(&client, &child, &cols).await;
    assert_eq!(before, vec!["c1|p1|v1"], "seed state");

    for (key, arm) in [("c1", "update arm"), ("c2", "insert arm")] {
        let (code, msg) = expect_db_error(
            &client,
            &format!(
                "INSERT INTO {child} (id, pid, note) VALUES ('{key}', 'p_missing', 'bad') \
                 ON CONFLICT (id) DO UPDATE SET pid = excluded.pid, note = excluded.note"
            ),
        )
        .await;
        assert_eq!(
            code, "23503",
            "FK violation SQLSTATE ({arm}); message: {msg}"
        );
        assert!(
            msg.contains("FOREIGN KEY"),
            "specific message expected: {msg}"
        );
        assert_eq!(
            snapshot(&client, &child, &cols).await,
            before,
            "a rejected UPSERT ({arm}) must leave the table unchanged"
        );
    }

    // A valid UPSERT still updates the existing row (re-pointed to p2) …
    client
        .simple_query(&format!(
            "INSERT INTO {child} (id, pid, note) VALUES ('c1', 'p2', 'v2') \
             ON CONFLICT (id) DO UPDATE SET pid = excluded.pid, note = excluded.note"
        ))
        .await
        .expect("valid UPSERT (update arm)");
    // … and inserts a new one.
    client
        .simple_query(&format!(
            "INSERT INTO {child} (id, pid, note) VALUES ('c2', 'p1', 'n2') \
             ON CONFLICT (id) DO UPDATE SET pid = excluded.pid, note = excluded.note"
        ))
        .await
        .expect("valid UPSERT (insert arm)");
    assert_eq!(
        snapshot(&client, &child, &cols).await,
        vec!["c1|p2|v2", "c2|p1|n2"],
        "a valid UPSERT must update the existing row and insert the new one"
    );
}

/// A constraint a column definition states is the table constraint over that
/// column: UNIQUE, CHECK and REFERENCES were accepted and dropped, so a row
/// that broke one was stored.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constraint_stated_on_a_column_is_enforced() {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect().await.expect("connect");
    let (p, c) = (format!("inl_p_{}", suffix()), format!("inl_c_{}", suffix()));
    for sql in [
        format!("CREATE TABLE {p} (id INT PRIMARY KEY, code INT UNIQUE)"),
        format!("INSERT INTO {p} VALUES (1, 10)"),
        // `REFERENCES p` names p's primary key.
        format!(
            "CREATE TABLE {c} (id INT PRIMARY KEY, a INT UNIQUE, \
             b INT CONSTRAINT positive CHECK (b > 0), r INT REFERENCES {p}, \
             q INT REFERENCES {p} (code), up INT REFERENCES {c})"
        ),
        format!("INSERT INTO {c} VALUES (1, 5, 1, 1, 10, NULL)"),
        format!("INSERT INTO {c} VALUES (2, NULL, NULL, NULL, NULL, 1)"),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    }
    let columns = ["id", "a", "b", "r", "q", "up"];
    let before = snapshot(&client, &c, &columns).await;
    assert_eq!(before, vec!["1|5|1|1|10|∅", "2|∅|∅|∅|∅|1"]);
    for (sql, code) in [
        (format!("INSERT INTO {c} (id, a) VALUES (3, 5)"), "23505"),
        (format!("INSERT INTO {c} (id, b) VALUES (3, -1)"), "23514"),
        (format!("INSERT INTO {c} (id, r) VALUES (3, 99)"), "23503"),
        (format!("INSERT INTO {c} (id, q) VALUES (3, 99)"), "23503"),
        (format!("INSERT INTO {c} (id, up) VALUES (3, 99)"), "23503"),
        (format!("UPDATE {c} SET a = 5 WHERE id = 2"), "23505"),
        (format!("UPDATE {c} SET b = 0 WHERE id = 1"), "23514"),
        (format!("UPDATE {c} SET r = 99 WHERE id = 1"), "23503"),
        (format!("DELETE FROM {p} WHERE id = 1"), "23503"),
    ] {
        let (got, message) = expect_db_error(&client, &sql).await;
        assert_eq!(got, code, "{sql}: {message}");
    }
    assert_eq!(snapshot(&client, &c, &columns).await, before);
    assert_eq!(
        snapshot(&client, &p, &["id", "code"]).await,
        vec!["1|10"],
        "the referenced row stays"
    );

    // An unknown table, and one without a primary key, cannot be named so.
    let keyless = format!("inl_k_{}", suffix());
    client
        .simple_query(&format!("CREATE TABLE {keyless} (a INT)"))
        .await
        .expect("a table without a key");
    for (parent, code) in [("inl_absent", "42P01"), (keyless.as_str(), "42704")] {
        let sql = format!("CREATE TABLE inl_bad (id INT PRIMARY KEY, r INT REFERENCES {parent})");
        let (got, message) = expect_db_error(&client, &sql).await;
        assert_eq!(got, code, "{sql}: {message}");
    }
}

/// `ALTER TABLE … ADD COLUMN` keeps the constraints its column states.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constraint_on_an_added_column_is_enforced() {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect().await.expect("connect");
    let (p, t) = (format!("add_p_{}", suffix()), format!("add_t_{}", suffix()));
    for sql in [
        format!("CREATE TABLE {p} (id INT PRIMARY KEY)"),
        format!("CREATE TABLE {t} (id INT PRIMARY KEY)"),
        format!("INSERT INTO {t} VALUES (1), (2)"),
        format!("ALTER TABLE {t} ADD COLUMN a INT UNIQUE"),
        format!("ALTER TABLE {t} ADD COLUMN b INT CHECK (b > 0)"),
        format!("ALTER TABLE {t} ADD COLUMN r INT REFERENCES {p}"),
        format!("UPDATE {t} SET a = 5, b = 1 WHERE id = 1"),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    }
    let before = snapshot(&client, &t, &["id", "a", "b", "r"]).await;
    assert_eq!(before, vec!["1|5|1|∅", "2|∅|∅|∅"]);
    for (set, code) in [("a = 5", "23505"), ("b = 0", "23514"), ("r = 9", "23503")] {
        let sql = format!("UPDATE {t} SET {set} WHERE id = 2");
        let (got, message) = expect_db_error(&client, &sql).await;
        assert_eq!(got, code, "{sql}: {message}");
    }
    assert_eq!(snapshot(&client, &t, &["id", "a", "b", "r"]).await, before);
}
