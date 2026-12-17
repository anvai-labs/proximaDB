// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Native-over-parquet PRIMARY routing — end-to-end correctness ratchet
//! (TD-OLAP-4 "favor native by operation").
//!
//! Exercises the production native-parquet route end-to-end: a real server, the
//! PostgreSQL wire protocol, and the router — never bypassing pgwire or the engine
//! selector. The native vectorized + route gates are ON
//! (`PROXIMADB_NATIVE_VECTORIZED=1`, `PROXIMADB_NATIVE_ROUTE=1`; both default-off in
//! production), so an UNFILTERED footer-elidable / scalar-aggregate SELECT over a
//! `MATERIALIZE`d (Parquet-backed) table routes to
//! `relational_pipeline::try_native_over_parquet` and is served by the native
//! vectorized engine as the PRIMARY backend — with DataFusion the correctness floor.
//!
//! The central correctness property: the native-served result MUST equal
//! DataFusion's for the routed shapes. We prove this WITHIN one process (so no
//! `OnceLock` gate flip is needed) by pairing each aggregate with a tautological
//! filter: the UNFILTERED form routes to native (no `Scan.predicate`, elidable /
//! narrow scan), while the SAME aggregate under `WHERE id >= <min>` (which every row
//! satisfies) carries a `Scan.predicate` — native has no predicate pushdown, so it
//! declines and DataFusion serves it. Equal results ⇒ native == DataFusion. Each is
//! additionally asserted against the hand-computed ANSI-correct value.
//!
//! Run with the real server-side cause behind any opaque pgwire `db error`:
//!   RUST_LOG=proximadb=debug cargo nextest run --test native_route_pgwire_e2e -- --nocapture

use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use proximadb::query::route_cost_model::GLOBAL_ROUTE_COST_MODEL;
use tempfile::TempDir;
use tokio::time::sleep;
use tokio_postgres::{Client, SimpleQueryMessage};

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind");
    let p = l.local_addr().expect("addr").port();
    drop(l);
    p
}

struct PgServer {
    pg_port: u16,
    db: Option<ProximaDB>,
    _tmp: TempDir,
}

impl PgServer {
    async fn start() -> anyhow::Result<Self> {
        // Turn on the native vectorized path AND the "favor native by operation"
        // route BEFORE the server (and its `OnceLock`-cached gate reads) come up.
        // nextest runs each test in its own process, so this env mutation cannot
        // leak into other tests.
        // SAFETY: single-threaded test setup, before any server thread starts.
        unsafe {
            std::env::set_var("PROXIMADB_NATIVE_VECTORIZED", "1");
            std::env::set_var("PROXIMADB_NATIVE_ROUTE", "1");
            // Decode row-groups in parallel too — additive, never a correctness dep.
            std::env::set_var("PROXIMADB_NATIVE_MORSEL", "1");
        }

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
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: format!("file://{}", tmp.path().display()),
            ..Default::default()
        }];
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/wal", tmp.path().display());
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
        format!(
            "host=127.0.0.1 port={} user=postgres dbname=proximadb sslmode=disable",
            self.pg_port
        )
    }
}

impl Drop for PgServer {
    fn drop(&mut self) {
        if let Some(mut db) = self.db.take() {
            tokio::spawn(async move {
                let _ = db.shutdown().await;
            });
        }
    }
}

/// Render a tokio_postgres error including the real server-side DbError cause.
fn explain_err(e: &tokio_postgres::Error) -> String {
    if let Some(db) = e.as_db_error() {
        format!("[{}] {}", db.code().code(), db.message())
    } else {
        e.to_string()
    }
}

/// Run a single-column scalar-aggregate SELECT and return the one cell as text.
async fn scalar(client: &Client, sql: &str) -> String {
    let messages = client
        .simple_query(sql)
        .await
        .unwrap_or_else(|e| panic!("query `{sql}`: {}", explain_err(&e)));
    for m in &messages {
        if let SimpleQueryMessage::Row(r) = m {
            return r
                .get(0)
                .map(|s| s.to_string())
                .unwrap_or_else(|| "NULL".to_string());
        }
    }
    panic!("query `{sql}` returned no row");
}

/// Parse a numeric scalar cell to f64 (aggregate results may render as `30` or
/// `30.0` depending on the engine's output type; comparing as f64 is
/// representation-insensitive).
fn num(s: &str) -> f64 {
    s.parse::<f64>()
        .unwrap_or_else(|_| panic!("expected numeric scalar, got `{s}`"))
}

/// The native-over-parquet PRIMARY route must return exactly DataFusion's answer for
/// COUNT(*)/MIN/MAX (footer-elidable) and SUM/AVG (scalar-aggregate). Proven by the
/// unfiltered (native) vs tautological-filtered (DataFusion) pairing described in the
/// module docs, plus hand-computed ANSI-correct expected values.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_route_aggregates_equal_datafusion_over_pgwire() {
    let server = PgServer::start().await.expect("server start");
    let (client, conn) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("tokio-postgres connect");
    tokio::spawn(async move {
        if let Err(e) = conn.await {
            eprintln!("pgwire connection error: {e}");
        }
    });

    // Unique table name so parallel/repeat runs never collide in the catalog.
    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let t = format!("nr_{suffix}");

    client
        .simple_query(&format!(
            "CREATE TABLE {t} (id INT PRIMARY KEY, v INT, w INT)"
        ))
        .await
        .unwrap_or_else(|e| panic!("CREATE: {}", explain_err(&e)));

    // Deterministic, NULL-free data with a known min id of 1 so `WHERE id >= 1` is a
    // tautology (matches every row) — the filtered aggregate DataFusion computes
    // equals the unfiltered aggregate native computes.
    //   COUNT(*)=5  MIN(v)=10  MAX(v)=50  SUM(v)=150  AVG(v)=30
    for (id, v, w) in [
        (1, 10, 100),
        (2, 20, 200),
        (3, 30, 300),
        (4, 40, 400),
        (5, 50, 500),
    ] {
        client
            .simple_query(&format!(
                "INSERT INTO {t} (id, v, w) VALUES ({id}, {v}, {w})"
            ))
            .await
            .unwrap_or_else(|e| panic!("INSERT: {}", explain_err(&e)));
    }

    // MATERIALIZE → Parquet-backed → OLAP route reaches DataFusion (and, for the
    // eligible unfiltered shapes, native-over-parquet as PRIMARY).
    client
        .simple_query(&format!("ALTER TABLE {t} MATERIALIZE"))
        .await
        .unwrap_or_else(|e| panic!("MATERIALIZE: {}", explain_err(&e)));
    sleep(Duration::from_millis(500)).await;

    // (aggregate, unfiltered→native, tautological-filtered→DataFusion, expected).
    // The filter `id >= 1` matches all rows, so the DataFusion answer equals the
    // unfiltered native answer AND the hand-computed value.
    let cases = [
        ("COUNT(*)", 5.0_f64),
        ("MIN(v)", 10.0),
        ("MAX(v)", 50.0),
        ("SUM(v)", 150.0),
        ("AVG(v)", 30.0),
    ];
    for (agg, expected) in cases {
        let native = scalar(&client, &format!("SELECT {agg} FROM {t}")).await;
        let datafusion = scalar(&client, &format!("SELECT {agg} FROM {t} WHERE id >= 1")).await;
        assert_eq!(
            num(&native),
            expected,
            "native-routed {agg} must equal the ANSI-correct value"
        );
        assert_eq!(
            num(&native),
            num(&datafusion),
            "native-routed {agg} ({native}) must equal DataFusion's ({datafusion})"
        );
    }

    // MIN/MAX over a second column via footer elision — same equality property.
    for (agg, expected) in [("MIN(w)", 100.0_f64), ("MAX(w)", 500.0)] {
        let native = scalar(&client, &format!("SELECT {agg} FROM {t}")).await;
        let datafusion = scalar(&client, &format!("SELECT {agg} FROM {t} WHERE id >= 1")).await;
        assert_eq!(num(&native), expected, "native-routed {agg}");
        assert_eq!(
            num(&native),
            num(&datafusion),
            "native-routed {agg} ({native}) must equal DataFusion's ({datafusion})"
        );
    }

    // Non-vacuity guard: prove the unfiltered aggregates were ACTUALLY served by the
    // native engine (not silently declined to DataFusion, which would make the
    // equality checks above pass trivially with DataFusion == DataFusion). The pgwire
    // query boundary wraps each query in an `io_trace::instrument` scope that feeds
    // the route observer (installed at startup) the stamped route; the native
    // over-parquet path stamps `("vectorized", "NativeVectorized")`. So a learned
    // cost-model cell with the `NativeVectorized` backend label exists iff native
    // served at least one query as PRIMARY.
    let served_native = GLOBAL_ROUTE_COST_MODEL
        .learned_cell_keys()
        .iter()
        .any(|(_class, backend)| backend == "NativeVectorized");
    assert!(
        served_native,
        "native-over-parquet route never engaged — the equality checks would be \
         vacuous (DataFusion == DataFusion). Learned cost-model cells: {:?}",
        GLOBAL_ROUTE_COST_MODEL.learned_cell_keys()
    );
}

/// TD-ROUTE-3 fold-attribution: a native PRIMARY that DECLINES must attribute its
/// query to the DataFusion FLOOR, never to the declined native engine.
///
/// With the decision now authoritative (`route_select_advised` folds the native
/// master switch + op eligibility into `decision.backend`), the dispatch is a thin
/// `match decision.backend`. For a native-eligible op the decision selects the
/// native primary; when `try_native_over_parquet` declines the shape (here: a
/// FILTERED scan — native has no predicate pushdown), the shared floor serves and
/// RE-STAMPS the io_trace route to DataFusion. This test proves the cost cells
/// learn the engine that ACTUALLY served:
///   * a `NativeVectorized` cell exists → native genuinely engaged as PRIMARY on
///     the unfiltered shape (so the filtered case is a real primary→floor
///     fall-through, not "native was never eligible"), AND
///   * a `DataFusionLocal` cell exists → the filtered decline attributed to the
///     floor. A broken re-stamp would leave the filtered query stamped as the
///     native backend, so NO `DataFusionLocal` cell would appear here (every query
///     run is a native-eligible aggregate) and this test would fail.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_decline_attributes_to_datafusion_floor_not_the_declined_primary() {
    let server = PgServer::start().await.expect("server start");
    let (client, conn) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("tokio-postgres connect");
    tokio::spawn(async move {
        if let Err(e) = conn.await {
            eprintln!("pgwire connection error: {e}");
        }
    });

    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let t = format!("nrfloor_{suffix}");

    client
        .simple_query(&format!("CREATE TABLE {t} (id INT PRIMARY KEY, v INT)"))
        .await
        .unwrap_or_else(|e| panic!("CREATE: {}", explain_err(&e)));
    for (id, v) in [(1, 10), (2, 20), (3, 30), (4, 40), (5, 50)] {
        client
            .simple_query(&format!("INSERT INTO {t} (id, v) VALUES ({id}, {v})"))
            .await
            .unwrap_or_else(|e| panic!("INSERT: {}", explain_err(&e)));
    }
    client
        .simple_query(&format!("ALTER TABLE {t} MATERIALIZE"))
        .await
        .unwrap_or_else(|e| panic!("MATERIALIZE: {}", explain_err(&e)));
    sleep(Duration::from_millis(500)).await;

    // Unfiltered scalar aggregate → native PRIMARY serves (stamps NativeVectorized).
    let _ = scalar(&client, &format!("SELECT SUM(v) FROM {t}")).await;
    // Filtered variant of the SAME native-eligible op → the native primary is
    // selected but DECLINES the predicate scan → DataFusion floor serves and the
    // route is re-stamped DataFusionLocal.
    let _ = scalar(&client, &format!("SELECT SUM(v) FROM {t} WHERE v > 25")).await;

    let cells = GLOBAL_ROUTE_COST_MODEL.learned_cell_keys();
    let served_native = cells.iter().any(|(_c, b)| b == "NativeVectorized");
    let served_floor = cells.iter().any(|(_c, b)| b == "DataFusionLocal");
    assert!(
        served_native,
        "native PRIMARY never engaged — the filtered case would not be a genuine \
         primary→floor fall-through. Learned cells: {cells:?}"
    );
    assert!(
        served_floor,
        "the FILTERED native-eligible aggregate declined the native primary but no \
         DataFusionLocal cost cell was learned — the TD-ROUTE-3 fold-attribution \
         re-stamp is broken (the floor fall-through was mis-attributed to the \
         declined native engine). Learned cells: {cells:?}"
    );
}

/// Every row of a SELECT, each cell as text (`NULL` for SQL NULL), or the
/// server's error.
async fn rows(client: &Client, sql: &str) -> Result<Vec<Vec<String>>, String> {
    let messages = client
        .simple_query(sql)
        .await
        .map_err(|e| explain_err(&e))?;
    Ok(messages
        .iter()
        .filter_map(|m| match m {
            SimpleQueryMessage::Row(r) => Some(
                (0..r.len())
                    .map(|i| r.get(i).map_or_else(|| "NULL".to_string(), str::to_string))
                    .collect(),
            ),
            _ => None,
        })
        .collect())
}

/// Compare a result to PostgreSQL's, numerically where both cells are numbers
/// (`1500` and `1500.0` are the same answer) and textually otherwise.
fn rows_match(got: &[Vec<String>], want: &[&[&str]]) -> bool {
    got.len() == want.len()
        && got.iter().zip(want).all(|(g, w)| {
            g.len() == w.len()
                && g.iter()
                    .zip(w.iter())
                    .all(|(g, w)| match (g.parse::<f64>(), w.parse::<f64>()) {
                        (Ok(a), Ok(b)) => (a - b).abs() < 1e-9,
                        _ => g == w,
                    })
        })
}

/// `agg(...) FILTER (WHERE p)` must aggregate only the rows where `p` is TRUE.
/// The relational frontend used to drop the clause, so `count(*) FILTER (WHERE
/// flag)` answered the unfiltered count on every engine that consumes its
/// lowering. The expected values are PostgreSQL 19.0's answers over the same
/// seven rows (row 7 has a NULL flag, which a FILTER excludes like FALSE). The
/// probe set runs on the native table, then again after MATERIALIZE, where the
/// Parquet-backed table is served by DataFusion. The test checks answers, not
/// which engine served them. A FILTER on a function that is not an aggregate
/// must be refused with PostgreSQL's 42809 on both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn aggregate_filter_clause_matches_postgresql_on_every_route() {
    let server = PgServer::start().await.expect("server start");
    let (client, conn) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("tokio-postgres connect");
    tokio::spawn(async move {
        if let Err(e) = conn.await {
            eprintln!("pgwire connection error: {e}");
        }
    });

    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let t = format!("aggfilter_{suffix}");
    client
        .simple_query(&format!(
            "CREATE TABLE {t} (id INT PRIMARY KEY, grp INT, big BIGINT, \
             fl DOUBLE PRECISION, flag BOOLEAN)"
        ))
        .await
        .unwrap_or_else(|e| panic!("CREATE: {}", explain_err(&e)));
    client
        .simple_query(&format!(
            "INSERT INTO {t} (id, grp, big, fl, flag) VALUES \
             (1, 10, 100, 1.5, true), (2, 10, 200, 2.5, false), \
             (3, 20, 300, 3.5, true), (4, 20, 400, 4.5, false), \
             (5, 30, 500, 5.5, true), (6, 30, 600, 6.5, true), \
             (7, 30, 700, 7.5, NULL)"
        ))
        .await
        .unwrap_or_else(|e| panic!("INSERT: {}", explain_err(&e)));

    // (query, PostgreSQL 19.0 answer).
    let probes: Vec<(String, Vec<&[&str]>)> = vec![
        (
            format!(
                "SELECT count(*) FILTER (WHERE flag) AS c1, count(*) FILTER (WHERE NOT flag) AS c2, \
                 sum(big) FILTER (WHERE flag) AS s1, sum(big) AS s2, count(*) AS c3 FROM {t}"
            ),
            vec![&["4", "2", "1500", "2800", "7"]],
        ),
        (
            format!(
                "SELECT grp, count(*) FILTER (WHERE flag) AS flagged, \
                 sum(big) FILTER (WHERE flag) AS flagged_sum, count(*) AS total \
                 FROM {t} GROUP BY grp ORDER BY grp"
            ),
            vec![
                &["10", "1", "100", "2"],
                &["20", "1", "300", "2"],
                &["30", "2", "1100", "3"],
            ],
        ),
        (
            format!(
                "SELECT grp, count(*) FILTER (WHERE flag) FROM {t} GROUP BY grp \
                 HAVING count(*) FILTER (WHERE flag) = 2 ORDER BY grp"
            ),
            vec![&["30", "2"]],
        ),
        (
            format!(
                "SELECT grp, sum(big) FILTER (WHERE NOT flag) FROM {t} GROUP BY grp \
                 HAVING sum(big) FILTER (WHERE NOT flag) > 300 ORDER BY grp"
            ),
            vec![&["20", "400"]],
        ),
        (
            format!(
                "SELECT count(DISTINCT grp) FILTER (WHERE flag), avg(fl) FILTER (WHERE flag), \
                 min(fl) FILTER (WHERE grp = 10), max(fl) FILTER (WHERE flag), \
                 count(big) FILTER (WHERE id > 2) AS c2 FROM {t}"
            ),
            vec![&["3", "4.25", "1.5", "6.5", "5"]],
        ),
        (
            format!(
                "SELECT count(*) FILTER (WHERE flag) + count(*) FILTER (WHERE NOT flag) FROM {t}"
            ),
            vec![&["6"]],
        ),
        (
            format!(
                "SELECT count(*) FILTER (WHERE flag = NULL), sum(big) FILTER (WHERE false) FROM {t}"
            ),
            vec![&["0", "NULL"]],
        ),
        (
            format!("SELECT sum(big) FILTER (WHERE id > 2) FROM {t} WHERE flag"),
            vec![&["1400"]],
        ),
        (
            format!("SELECT count(*) FILTER (WHERE flag IS NULL) FROM {t}"),
            vec![&["1"]],
        ),
    ];
    // Shapes some route does not serve: the FILTER must be applied or the query
    // refused with 0A000 — never answered as if the clause were absent.
    // `bool_or` is not lowered natively (unfiltered it answers `true`), and
    // `IS NOT TRUE` is not lowered by the relational frontend (unfiltered: 7).
    // PostgreSQL 19.0 refuses each with 42809 "FILTER specified, but abs is
    // not an aggregate function"; before the refusal they answered with the
    // clause dropped (every group, a count of 5, `abs(grp)` per group).
    let refused_42809 = [
        format!(
            "SELECT grp, count(*) FROM {t} GROUP BY grp \
             HAVING abs(grp) FILTER (WHERE false) > 0"
        ),
        format!("SELECT count(*) FROM {t} WHERE abs(grp) FILTER (WHERE false) > 15"),
        format!(
            "SELECT grp, abs(grp) FILTER (WHERE grp > 15), count(*) FROM {t} \
             GROUP BY grp ORDER BY grp"
        ),
        format!("SELECT id FROM {t} WHERE abs(grp) FILTER (WHERE false) > 15"),
        format!("SELECT ABS(grp) FILTER (WHERE true) FROM {t}"),
    ];
    let applied_or_refused: Vec<(String, Vec<&[&str]>)> = vec![
        (
            format!("SELECT bool_or(NOT flag) FILTER (WHERE grp = 30) FROM {t}"),
            vec![&["f"]],
        ),
        (
            format!("SELECT count(*) FILTER (WHERE flag IS NOT TRUE) FROM {t}"),
            vec![&["3"]],
        ),
    ];

    // Every mismatch on both routes is collected, then reported together.
    let mut mismatches: Vec<String> = Vec::new();
    for label in ["native table", "materialized table"] {
        if label == "materialized table" {
            client
                .simple_query(&format!("ALTER TABLE {t} MATERIALIZE"))
                .await
                .unwrap_or_else(|e| panic!("MATERIALIZE: {}", explain_err(&e)));
            sleep(Duration::from_millis(500)).await;
        }
        for (sql, want) in &probes {
            match rows(&client, sql).await {
                Ok(got) if rows_match(&got, want) => {}
                Ok(got) => mismatches.push(format!(
                    "{label}: `{sql}` returned {got:?}, PostgreSQL 19 returns {want:?}"
                )),
                Err(e) => mismatches.push(format!("{label}: `{sql}` failed: {e}")),
            }
        }
        for sql in &refused_42809 {
            match client.simple_query(sql).await {
                Err(e)
                    if e.as_db_error().is_some_and(|d| {
                        d.code().code() == "42809"
                            && d.message()
                                == "FILTER specified, but abs is not an aggregate function"
                    }) => {}
                Err(e) => mismatches.push(format!(
                    "{label}: `{sql}` failed with {}, PostgreSQL 19 refuses with 42809",
                    explain_err(&e)
                )),
                Ok(messages) => {
                    let n = messages
                        .iter()
                        .filter(|m| matches!(m, SimpleQueryMessage::Row(_)))
                        .count();
                    mismatches.push(format!(
                        "{label}: `{sql}` answered {n} rows, PostgreSQL 19 refuses with 42809"
                    ));
                }
            }
        }
        for (sql, want) in &applied_or_refused {
            match client.simple_query(sql).await {
                Err(e) if e.as_db_error().is_some_and(|d| d.code().code() == "0A000") => {}
                Err(e) => mismatches.push(format!(
                    "{label}: `{sql}` failed with {} (want PostgreSQL's answer or 0A000)",
                    explain_err(&e)
                )),
                Ok(messages) => {
                    let got: Vec<Vec<String>> = messages
                        .iter()
                        .filter_map(|m| match m {
                            SimpleQueryMessage::Row(r) => Some(
                                (0..r.len())
                                    .map(|i| {
                                        r.get(i).map_or_else(|| "NULL".to_string(), str::to_string)
                                    })
                                    .collect(),
                            ),
                            _ => None,
                        })
                        .collect();
                    let boolean_false = got == [vec!["false".to_string()]];
                    if !rows_match(&got, want) && !boolean_false {
                        mismatches.push(format!(
                            "{label}: `{sql}` returned {got:?}, PostgreSQL 19 returns {want:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "aggregate FILTER answers differ from PostgreSQL 19:\n{}",
        mismatches.join("\n")
    );
}
