// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-USUB-2: SQL capability must not depend on physical storage format.
//!
//! Before this, `allow_engine_sql_fallback` (the `ctx.sql` escape hatch for every
//! shape the shared relational frontend declines) was reachable only on the
//! DataFusion route, which required `parquet_backed` — i.e. a manual
//! `ALTER TABLE … MATERIALIZE`. So CTEs, window functions, joins and subqueries
//! worked on materialized tables and failed on native ones, and the error text told
//! the user to go run DDL.
//!
//! This test pins the parity: the **same SQL** must behave the same on a native
//! (never-materialized) table as on a materialized one.
//!
//! The feature is default-OFF (mandate #8), so the test enables
//! `PROXIMADB_NATIVE_TABLE_PROVIDER` for the enabled half and asserts the
//! default-off half still declines — proving the gate actually gates — and that a
//! window function declines with SQLSTATE 0A000 rather than a silently wrong answer.

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
/// The shapes that were Parquet-only before TD-USUB-2. Each is declined by the
/// shared relational frontend and therefore reachable only through `ctx.sql`.
const CAPABILITY_SHAPES: &[(&str, &str)] = &[
    (
        "cte",
        "with hot as (select id, val from usub2_t where val > 10) select id, val from hot order by id",
    ),
    (
        "window_lag",
        "select id, val, val - lag(val) over (order by id) as delta from usub2_t order by id",
    ),
    (
        "window_rank",
        "select id, rank() over (order by val desc) as r from usub2_t order by r",
    ),
    (
        "scalar_subquery",
        "select id, val from usub2_t where val > (select avg(val) from usub2_t) order by id",
    ),
];

#[test]
fn native_table_capability_parity() {
    std::thread::Builder::new()
        .name("usub2-capability-parity".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("rt")
                .block_on(body())
        })
        .expect("spawn")
        .join()
        .expect("panic");
}

async fn body() {
    // --- Phase 1: gate OFF (the shipped default) --------------------------------
    // SAFETY: this integration test is its own process and single-threaded here; the
    // gate is read per-query via `std::env::var`, so toggling it between phases is
    // exactly how an operator would enable the feature.
    unsafe { std::env::remove_var("PROXIMADB_NATIVE_TABLE_PROVIDER") };

    let server = TestPgServer::start().await.expect("server");
    let (client, conn) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    client
        .simple_query("CREATE TABLE usub2_t (id BIGINT, val BIGINT)")
        .await
        .expect("create");
    client
        .simple_query("INSERT INTO usub2_t (id, val) VALUES (1, 5), (2, 20), (3, 12), (4, 40)")
        .await
        .expect("insert");

    // Baseline sanity: a shape the native path DOES serve must work with the gate off,
    // so a later failure is attributable to the gate and not to a broken fixture.
    let base = client
        .simple_query("SELECT id FROM usub2_t")
        .await
        .expect("plain select must work on a native table regardless of the gate");
    let base_rows = base
        .iter()
        .filter(|m| matches!(m, tokio_postgres::SimpleQueryMessage::Row(_)))
        .count();
    assert_eq!(base_rows, 4, "fixture should hold 4 rows");

    // With the gate OFF, at least one capability shape must still be Parquet-only —
    // otherwise this test proves nothing about the gate. We do NOT assert a specific
    // SQLSTATE: the proximate decline belongs to a shared guard this change does not own.
    let mut declined_with_gate_off = 0usize;
    for (_label, sql) in CAPABILITY_SHAPES {
        if client.simple_query(sql).await.is_err() {
            declined_with_gate_off += 1;
        }
    }
    assert!(
        declined_with_gate_off > 0,
        "at least one capability shape must be Parquet-only with the gate OFF — \
         otherwise this test proves nothing about the gate"
    );

    // Fail closed, never silently wrong (mandate #1).
    //
    // A bare window function over a NATIVE table with the gate off has no DataFusion
    // route, and the relational frontend declines `OVER (...)` (TD-187). It used to fall
    // through to the legacy single-table path, whose projection extractor has no
    // expression parser and re-read the bare `val` column — so `val - lag(val) OVER
    // (...)` came back as `val` for every row (the former KNOWN-BAD pin). The pipeline
    // now declines it with SQLSTATE 0A000 naming the function and the gate to enable.
    let err = client
        .simple_query(
            "select id, val - lag(val) over (order by id) as delta from usub2_t order by id",
        )
        .await
        .expect_err("a window function on a native table must decline with the gate OFF");
    let db = err
        .as_db_error()
        .unwrap_or_else(|| panic!("expected a server error, got {err}"));
    assert_eq!(
        db.code().code(),
        "0A000",
        "window decline must be feature_not_supported: {}",
        pg_server::db_err(&err)
    );
    assert!(
        db.message().contains("lag") && db.message().contains("PROXIMADB_NATIVE_TABLE_PROVIDER"),
        "decline must name the window function and the gate: {}",
        db.message()
    );

    // A window nested in another expression declines the same way (it used to
    // escape detection and reach the legacy path).
    let nested = client
        .simple_query("select id, coalesce(lag(val) over (order by id), 0) as p from usub2_t")
        .await
        .expect_err("a nested window function must decline with the gate OFF");
    let nested_db = nested
        .as_db_error()
        .unwrap_or_else(|| panic!("expected a server error, got {nested}"));
    assert_eq!(nested_db.code().code(), "0A000");
    assert!(
        nested_db.message().contains("lag") && nested_db.message().contains("TD-USUB-2"),
        "the nested window must be declined by the window decline: {}",
        nested_db.message()
    );

    // DISTINCT ON over a native table with the gate OFF also declines cleanly with
    // SQLSTATE 0A000 (never silently dropping the modifier or returning wrong rows).
    let distinct_on_err = client
        .simple_query("select distinct on (id) id, val from usub2_t order by id, val desc")
        .await
        .expect_err("DISTINCT ON on a native table must decline with the gate OFF");
    let distinct_on_db = distinct_on_err
        .as_db_error()
        .unwrap_or_else(|| panic!("expected a server error, got {distinct_on_err}"));
    assert_eq!(distinct_on_db.code().code(), "0A000");

    drop(client);
    server.shutdown().await;

    // --- Phase 2: gate ON -------------------------------------------------------
    // SAFETY: see phase 1.
    unsafe { std::env::set_var("PROXIMADB_NATIVE_TABLE_PROVIDER", "1") };

    let server = TestPgServer::start().await.expect("server 2");
    let (client, conn) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("connect 2");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    client
        .simple_query("CREATE TABLE usub2_t (id BIGINT, val BIGINT)")
        .await
        .expect("create 2");
    client
        .simple_query("INSERT INTO usub2_t (id, val) VALUES (1, 5), (2, 20), (3, 12), (4, 40)")
        .await
        .expect("insert 2");

    // NOTE: usub2_t is never materialized. That is the point.
    for (label, sql) in CAPABILITY_SHAPES {
        let rows = client.simple_query(sql).await.unwrap_or_else(|e| {
            panic!(
                "`{label}` must serve on a NATIVE table: {}",
                pg_server::db_err(&e)
            )
        });
        let n = rows
            .iter()
            .filter(|m| matches!(m, tokio_postgres::SimpleQueryMessage::Row(_)))
            .count();
        assert!(n > 0, "`{label}` returned no rows on the native table");
    }

    // Value-correctness, not just "it executed" (ADR-040): LAG must produce the real
    // previous-row delta and NULL for the first row — the same bug class TD-187 fixed
    // on the materialized path. Rows are ordered by id: 5, 20, 12, 40.
    let msgs = client
        .simple_query(
            "select id, val - lag(val) over (order by id) as delta from usub2_t order by id",
        )
        .await
        .expect("lag delta");
    let deltas: Vec<Option<String>> = msgs
        .iter()
        .filter_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::Row(r) => {
                Some(r.get(1).map(|s| s.trim().to_string()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(deltas.len(), 4, "expected 4 delta rows, got {deltas:?}");
    assert!(
        deltas[0].is_none() || deltas[0].as_deref() == Some(""),
        "first row has no predecessor → delta must be NULL, got {:?}",
        deltas[0]
    );
    let numeric: Vec<i64> = deltas[1..]
        .iter()
        .map(|d| {
            d.as_deref()
                .unwrap_or_default()
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("non-numeric delta {d:?}")) as i64
        })
        .collect();
    assert_eq!(
        numeric,
        vec![15, -8, 28],
        "LAG deltas must be the real previous-row differences (20-5, 12-20, 40-12)"
    );

    client
        .batch_execute(
            "CREATE TABLE native_stats (grp INT, quantity INT);
             INSERT INTO native_stats (grp, quantity) VALUES (1, 2), (1, 4), (1, NULL), (2, 7);",
        )
        .await
        .expect("seed statistical aggregate fixture");
    let messages = client
        .simple_query(
            "SELECT grp, count(quantity), stddev_samp(quantity) / avg(quantity) AS cv
             FROM native_stats GROUP BY grp ORDER BY grp",
        )
        .await
        .expect("DataFusion should serve the q17 aggregate shape on an unmaterialized table");
    let rows: Vec<_> = messages
        .iter()
        .filter_map(|message| match message {
            tokio_postgres::SimpleQueryMessage::Row(row) => Some(row),
            _ => None,
        })
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].get(0), Some("1"));
    assert_eq!(rows[0].get(1), Some("2"));
    let cv: f64 = rows[0].get(2).unwrap().parse().unwrap();
    assert!((cv - 2.0_f64.sqrt() / 3.0).abs() < 1e-12, "{cv}");
    assert_eq!(rows[1].get(0), Some("2"));
    assert_eq!(rows[1].get(1), Some("1"));
    assert_eq!(rows[1].get(2), None, "sample stddev of one value is NULL");

    // TD-USUB-2 Evidence Gate: full 6-shape value-parity matrix comparing
    // unmaterialized native tables against identically populated materialized
    // tables, plus an OLTP point-lookup non-regression check with the gate ON.
    verify_six_shape_native_vs_materialized_parity(&client).await;

    drop(client);
    server.shutdown().await;

    // SAFETY: restore the default after the Phase 2 server has shut down so the
    // single-test process leaves no gate set.
    unsafe { std::env::remove_var("PROXIMADB_NATIVE_TABLE_PROVIDER") };
}

/// TD-USUB-2 Evidence Gate: assert exact row-by-row value parity between a
/// never-materialized native table pair and an identically seeded materialized
/// (`ALTER TABLE … MATERIALIZE`) control pair across all 6 required SQL shapes
/// (CTE, window function, INNER + LEFT JOIN, correlated subquery, EXISTS,
/// DISTINCT ON), plus an OLTP point-lookup non-regression check.
async fn verify_six_shape_native_vs_materialized_parity(client: &tokio_postgres::Client) {
    for (items, dims) in [
        ("usub2_nat_items", "usub2_nat_dims"),
        ("usub2_mat_items", "usub2_mat_dims"),
    ] {
        client
            .batch_execute(&format!(
                "CREATE TABLE {items} (id BIGINT, grp BIGINT, val BIGINT);
                 CREATE TABLE {dims} (grp BIGINT, label TEXT, active BIGINT);
                 INSERT INTO {dims} (grp, label, active) VALUES
                   (1, 'alpha', 1),
                   (2, 'beta', 0),
                   (3, 'gamma', 1);
                 INSERT INTO {items} (id, grp, val) VALUES
                   (1, 1, 5),
                   (2, 1, 20),
                   (3, 1, 35),
                   (4, 2, 12),
                   (5, 2, 40),
                   (6, 3, 20),
                   (7, 99, 15);"
            ))
            .await
            .unwrap_or_else(|e| {
                panic!(
                    "seed parity fixture ({items}, {dims}): {}",
                    pg_server::db_err(&e)
                )
            });
    }

    // Materialize ONLY the control pair; usub2_nat_* remain purely native.
    client
        .batch_execute(
            "ALTER TABLE usub2_mat_items MATERIALIZE; ALTER TABLE usub2_mat_dims MATERIALIZE;",
        )
        .await
        .unwrap_or_else(|e| panic!("materialize control pair: {}", pg_server::db_err(&e)));

    let inner_join_expected = pg_server::owned_rows(&[
        &["1", "alpha", "5"],
        &["2", "alpha", "20"],
        &["3", "alpha", "35"],
        &["4", "beta", "12"],
        &["5", "beta", "40"],
        &["6", "gamma", "20"],
    ]);
    let mut left_join_expected = inner_join_expected.clone();
    left_join_expected.push(vec!["7".into(), String::new(), "15".into()]);

    type ParityCase = (&'static str, fn(&str, &str) -> String, Vec<Vec<String>>);
    let cases: [ParityCase; 7] = [
        (
            "cte",
            |items, _| {
                format!(
                    "WITH hot AS (SELECT id, grp, val FROM {items} WHERE val > 10) \
                     SELECT id, grp, val FROM hot ORDER BY id"
                )
            },
            pg_server::owned_rows(&[
                &["2", "1", "20"],
                &["3", "1", "35"],
                &["4", "2", "12"],
                &["5", "2", "40"],
                &["6", "3", "20"],
                &["7", "99", "15"],
            ]),
        ),
        (
            "window",
            |items, _| {
                format!(
                    "SELECT id, val, val - lag(val) OVER (ORDER BY id) AS delta, \
                     rank() OVER (ORDER BY val DESC, id ASC) AS rnk \
                     FROM {items} ORDER BY id"
                )
            },
            pg_server::owned_rows(&[
                &["1", "5", "", "7"],
                &["2", "20", "15", "3"],
                &["3", "35", "15", "2"],
                &["4", "12", "-23", "6"],
                &["5", "40", "28", "1"],
                &["6", "20", "-20", "4"],
                &["7", "15", "-5", "5"],
            ]),
        ),
        (
            "inner_join",
            |items, dims| {
                format!(
                    "SELECT i.id, d.label, i.val \
                     FROM {items} i INNER JOIN {dims} d ON i.grp = d.grp ORDER BY i.id"
                )
            },
            inner_join_expected,
        ),
        (
            "left_join",
            |items, dims| {
                format!(
                    "SELECT i.id, d.label, i.val \
                     FROM {items} i LEFT JOIN {dims} d ON i.grp = d.grp ORDER BY i.id"
                )
            },
            left_join_expected,
        ),
        (
            "correlated_subquery",
            |items, _| {
                format!(
                    "SELECT i.id, i.val FROM {items} i \
                     WHERE i.val > (SELECT avg(i2.val) FROM {items} i2 WHERE i2.grp = i.grp) \
                     ORDER BY i.id"
                )
            },
            pg_server::owned_rows(&[&["3", "35"], &["5", "40"]]),
        ),
        (
            "exists",
            |items, dims| {
                format!(
                    "SELECT i.id, i.val FROM {items} i \
                     WHERE EXISTS (SELECT 1 FROM {dims} d WHERE d.grp = i.grp AND d.active = 1) \
                     ORDER BY i.id"
                )
            },
            pg_server::owned_rows(&[&["1", "5"], &["2", "20"], &["3", "35"], &["6", "20"]]),
        ),
        (
            "distinct_on",
            |items, _| {
                format!(
                    "SELECT DISTINCT ON (grp) grp, id, val \
                     FROM {items} ORDER BY grp, val DESC, id ASC"
                )
            },
            pg_server::owned_rows(&[
                &["1", "3", "35"],
                &["2", "5", "40"],
                &["3", "6", "20"],
                &["99", "7", "15"],
            ]),
        ),
    ];

    for (label, build_sql, expected) in cases {
        let nat_sql = build_sql("usub2_nat_items", "usub2_nat_dims");
        let mat_sql = build_sql("usub2_mat_items", "usub2_mat_dims");
        let nat_rows = pg_server::rows(client, &nat_sql).await;
        let mat_rows = pg_server::rows(client, &mat_sql).await;
        assert!(
            !nat_rows.is_empty(),
            "`{label}` must return non-empty results on native tables"
        );
        assert_eq!(
            nat_rows, mat_rows,
            "`{label}` native vs materialized value parity mismatch"
        );
        assert_eq!(
            nat_rows, expected,
            "`{label}` returned unexpected values on both native and materialized tables"
        );
    }

    // OLTP point-lookup non-regression check with PROXIMADB_NATIVE_TABLE_PROVIDER=1.
    let point = pg_server::rows(client, "SELECT id, val FROM usub2_nat_items WHERE id = 2").await;
    assert_eq!(
        point,
        vec![vec!["2".to_string(), "20".to_string()]],
        "plain OLTP point-lookup on a native table must stay exact with the gate ON"
    );
}
