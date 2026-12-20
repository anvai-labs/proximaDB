//! pgwire relational SELECT — OR / mixed-AND-OR WHERE push-down, end-to-end.
//!
//! Proves the contract that the round-2 audit deferred (see
//! `pgwire_insert_props_e2e.rs:212` — "the sharper SQL-side assertion (SELECT
//! round-trip) is a follow-up"): a `SELECT … WHERE a OR b` sent over the
//! PostgreSQL wire returns the correct row UNION over data that was inserted
//! through the same pgwire path.
//!
//! This exercises the legacy relational SELECT path (`execute_relational_query`)
//! at the DEFAULT config: the new relational pipeline is enabled by default but
//! reads a separate, unpopulated in-memory engine, so for a pgwire-created table
//! it can't resolve the table and falls through to the legacy path. The legacy
//! path now converges its WHERE evaluation onto the same boolean predicate tree
//! UPDATE/DELETE use, so OR / mixed-AND-OR / grouped predicates push into the
//! record scan instead of degrading to a full scan with same-column-equality-only
//! `IN` folding.

use std::collections::BTreeSet;
use std::time::Duration;

use tokio::time::sleep;
use tokio_postgres::SimpleQueryMessage;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

/// The shared in-process server with this file's env gate set before it boots.
async fn start_server() -> anyhow::Result<TestPgServer> {
    // Pin the relational SELECT to the LEGACY path (`execute_relational_query`)
    // that this slice modified. At default config the new pipeline already
    // falls through for pgwire-created tables, but forcing it off keeps the
    // test deterministic and immune to a future PATH B that reads real data.
    unsafe {
        std::env::set_var("PROXIMADB_PGWIRE_RELATIONAL_PIPELINE", "0");
    }
    TestPgServer::start().await
}

/// Collect the `id` column from a `simple_query` result into a sorted set.
fn ids(messages: &[SimpleQueryMessage]) -> BTreeSet<String> {
    messages
        .iter()
        .filter_map(|msg| match msg {
            SimpleQueryMessage::Row(row) => row.get("id").map(|s| s.to_string()),
            _ => None,
        })
        .collect()
}

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// Collect the `id` column preserving server row order (for ORDER BY asserts).
fn ids_ordered(messages: &[SimpleQueryMessage]) -> Vec<String> {
    messages
        .iter()
        .filter_map(|msg| match msg {
            SimpleQueryMessage::Row(row) => row.get("id").map(|s| s.to_string()),
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_select_or_predicate_returns_union_over_real_data() {
    let server = start_server().await.expect("server start");

    let (client, connection) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("tokio-postgres connect");
    tokio::spawn(async move {
        if let Err(e) = connection.await {
            eprintln!("pgwire connection error: {e}");
        }
    });

    let table = format!(
        "pgw_or_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );

    client
        .simple_query(&format!(
            "CREATE TABLE {table} (id VARCHAR PRIMARY KEY, status VARCHAR, qty BIGINT)"
        ))
        .await
        .expect("pgwire CREATE TABLE");

    for (id, status, qty) in [
        ("i1", "active", 5),
        ("i2", "active", 15),
        ("i3", "idle", 25),
        ("i4", "idle", 35),
    ] {
        client
            .simple_query(&format!(
                "INSERT INTO {table} (id, status, qty) VALUES ('{id}', '{status}', {qty})"
            ))
            .await
            .expect("pgwire INSERT");
    }

    // Let the canonical write path flush through WAL + delta-merge.
    sleep(Duration::from_millis(500)).await;

    // (1) OR union: status='active' OR qty >= 30 → i1, i2 (active) + i4 (35).
    // Pre-change, this WHERE could not fold to a same-column-equality IN and so
    // ran a full scan; the result set is the discriminator either way, but it
    // now pushes the real boolean predicate into the scan.
    let rows = client
        .simple_query(&format!(
            "SELECT id FROM {table} WHERE status = 'active' OR qty >= 30"
        ))
        .await
        .expect("pgwire SELECT OR");
    assert_eq!(ids(&rows), set(&["i1", "i2", "i4"]), "OR union");

    // (2) PK leaf under OR must NOT shortcut to a point lookup that drops the
    // other branch: id='i2' OR status='idle' → i2, i3, i4.
    let rows = client
        .simple_query(&format!(
            "SELECT id FROM {table} WHERE id = 'i2' OR status = 'idle'"
        ))
        .await
        .expect("pgwire SELECT PK-under-OR");
    assert_eq!(
        ids(&rows),
        set(&["i2", "i3", "i4"]),
        "PK leaf under OR is not a point lookup"
    );

    // (3) Nested grouping must NOT flatten: status='idle' AND (qty < 30 OR
    // id='i1') → i3 only. Flattening to `idle AND qty<30 AND id='i1'` would
    // wrongly return zero rows.
    let rows = client
        .simple_query(&format!(
            "SELECT id FROM {table} WHERE status = 'idle' AND (qty < 30 OR id = 'i1')"
        ))
        .await
        .expect("pgwire SELECT nested");
    assert_eq!(ids(&rows), set(&["i3"]), "nested AND-of-OR not flattened");

    // (4) ORDER BY + LIMIT over an OR predicate must sort THEN truncate: the OR
    // matches {i1, i2, i4}; ordered by id ascending and capped at 2 → [i1, i2].
    // (If the limit were pushed before the sort, the first 2 scanned rows could
    // differ.)
    let rows = client
        .simple_query(&format!(
            "SELECT id FROM {table} WHERE status = 'active' OR qty >= 30 ORDER BY id LIMIT 2"
        ))
        .await
        .expect("pgwire SELECT OR + ORDER BY + LIMIT");
    assert_eq!(
        ids_ordered(&rows),
        vec!["i1".to_string(), "i2".to_string()],
        "ORDER BY id LIMIT 2 over OR → sort-then-truncate"
    );
}
