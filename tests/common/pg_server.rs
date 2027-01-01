// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Shared in-process server harness for the e2e suites: pgwire, REST, gRPC and
//! Arrow Flight.
//!
//! Every server-backed e2e target used to hand-roll the same ~80 lines:
//! `free_port`, a `PgServer { pg_port, db, _tmp }` with `start()` wiring
//! `Config::default()` (bind address, rest/grpc/pg ports, temp data dir,
//! storage location, WAL buffer dir, the TD-CONV-1 `metadata_url` anchor),
//! a `/health` poll, `conn_str()`, and a `Drop` shutdown — plus a
//! `SimpleQuery` row-extraction helper. This module is the copy nearly every
//! server-backed target uses (dedup rounds 5–6 moved 36 private `*Server`
//! structs onto it); three keep their own because theirs is not scaffolding —
//! `auth_failclosed_e2e`, `documents_convergence_bake` and
//! `pgwire_sqlstate_e2e`. A target's own config or env gate goes into the
//! `start_with` hook or runs before `start()`; include it per test target with:
//!
//! ```ignore
//! #[path = "common/pg_server.rs"]
//! mod pg_server;
//! ```
//!
//! and use `pg_server::TestPgServer::start()`, `pg_server::rows(...)`.

#![allow(dead_code, unused_imports, unused_variables)]

use std::future::Future;
use std::net::TcpListener;
use std::pin::Pin;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use tempfile::TempDir;
use tokio::time::sleep;

/// A server start (or restart) in progress. Boxed on purpose — see
/// [`TestPgServer::start`]. `'a` is what the config hook may borrow. Not
/// `Send`, like the future it boxes: booting a server awaits a queue-crate
/// future that holds tracing fields across an await, so no caller could ever
/// spawn the start onto another task.
pub type ServerStart<'a, T> = Pin<Box<dyn Future<Output = anyhow::Result<T>> + 'a>>;

/// An unused kernel-assigned loopback port. There is an inherent race between
/// releasing the socket and the server binding it; the servers' bind retries
/// tolerate it (this note travelled here from the per-file copies this helper
/// replaced — dedup round 5).
pub fn free_port() -> u16 {
    reserve_port().expect("reserve loopback port").0
}

fn reserve_port() -> std::io::Result<(u16, TcpListener)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok((listener.local_addr()?.port(), listener))
}

/// One in-process ProximaDB server with the pgwire listener enabled.
/// Shutdown on drop is fire-and-forget (matches the harnesses this replaces).
pub struct TestPgServer {
    pub pg_port: u16,
    pub rest_port: u16,
    pub grpc_port: u16,
    pub flight_port: u16,
    db: Option<ProximaDB>,
    data_dir: std::path::PathBuf,
    // `Option` so `restart_with` can move the temp dir into the next generation
    // and `start_in_dir` can attach to a caller-owned directory across OS
    // process boundaries.
    _tmp: Option<TempDir>,
}

impl TestPgServer {
    /// The server-start future, boxed on purpose. In a debug build the state
    /// machine that boots a server is large, and every layer a test wraps it
    /// in (a per-file `start_server()`, a fixture builder) used to embed
    /// another copy of it in the test's own future — which lives on the test
    /// thread's stack. Two layers were enough to overflow the tests with the
    /// largest bodies; a box makes each layer a pointer.
    pub fn start() -> ServerStart<'static, Self> {
        Self::start_with(|_| {})
    }

    /// [`start`] with a config hook run after the defaults (ports, temp
    /// dirs, TD-CONV-1 metadata anchor) and before the server boots —
    /// the seam for per-test security/auth/feature toggles. The closure
    /// can rely on every randomized port already being assigned, and
    /// must NOT reassign the ports: the health poll and the returned
    /// struct fields keep the pre-hook values, so a reassigned port
    /// would health-check a dead port and leave `conn_str()` stale.
    pub fn start_with<'a>(customize: impl FnOnce(&mut Config) + 'a) -> ServerStart<'a, Self> {
        Box::pin(async move {
            let tmp = TempDir::new()?;
            let dir = tmp.path().to_path_buf();
            Self::start_in(dir, Some(tmp), customize).await
        })
    }

    /// Start on an existing caller-owned data directory (for cross-process
    /// restart tests where generation 2 boots in a fresh OS process).
    pub fn start_in_dir(dir: std::path::PathBuf) -> ServerStart<'static, Self> {
        Box::pin(async move { Self::start_in(dir, None, |_| {}).await })
    }

    /// [`start_in_dir`], with the collections' files at `data_url` (an object
    /// store, for instance); the WAL and the catalog stay in `dir`. `customize`
    /// is the hook of [`start_with`].
    pub fn start_in_dir_with_data_url<'a>(
        dir: std::path::PathBuf,
        data_url: &'a str,
        customize: impl FnOnce(&mut Config) + 'a,
    ) -> ServerStart<'a, Self> {
        Box::pin(async move {
            Self::start_in(dir, None, |config| {
                customize(config);
                config.storage.storage_locations[0].url = data_url.to_string();
                // A server refuses to map files that are not on a local disk.
                config.storage.optimization.enable_mmap &= data_url.starts_with("file://");
            })
            .await
        })
    }

    /// Stop the server (shutdown awaited), pause for `settle`, then start a
    /// new generation on the SAME data directory with fresh ports — for tests
    /// that must read persisted state back after a restart. Consumes the
    /// server; the hook configures the new generation exactly as
    /// [`start_with`] does. Ports change across the restart.
    pub fn restart_with<'a>(
        mut self,
        settle: Duration,
        customize: impl FnOnce(&mut Config) + 'a,
    ) -> ServerStart<'a, Self> {
        Box::pin(async move {
            if let Some(mut db) = self.db.take() {
                db.shutdown().await?;
            }
            let tmp = self._tmp.take();
            let dir = self.data_dir.clone();
            sleep(settle).await;
            Self::start_in(dir, tmp, customize).await
        })
    }

    async fn start_in(
        data_dir: std::path::PathBuf,
        tmp: Option<TempDir>,
        customize: impl FnOnce(&mut Config),
    ) -> anyhow::Result<Self> {
        // Hold the reservations together so the kernel assigns distinct ports
        // and keeps them assigned while the database is constructed.
        let (pg_port, pg_listener) = reserve_port()?;
        let (rest_port, rest_listener) = reserve_port()?;
        let (grpc_port, grpc_listener) = reserve_port()?;
        // The config default is a FIXED port (5680); randomize it so
        // concurrent nextest processes can each boot a server without
        // colliding on the Flight listener.
        let (flight_port, flight_listener) = reserve_port()?;
        let mut config = Config::default();
        config.server.bind_address = "127.0.0.1".to_string();
        config.server.port = rest_port;
        config.server.data_dir = data_dir.clone();
        config.api.rest_port = rest_port;
        config.api.grpc_port = grpc_port;
        config.api.unified_mode = false;
        config.api.pg_port = Some(pg_port);
        config.api.arrow_flight_port = flight_port;
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: format!("file://{}", data_dir.display()),
            ..Default::default()
        }];
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/wal", data_dir.display());
        // Anchor the system catalog to this test's temp dir: the CWD-relative
        // default shares one catalog across concurrently running nextest
        // processes, racing same-named DDL (TD-CONV-1).
        config.storage.metadata_url = format!("file://{}/metadata", data_dir.display());
        customize(&mut config);
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .no_proxy()
            .build()?;
        let mut db = ProximaDB::new(config).await?;
        drop((pg_listener, rest_listener, grpc_listener, flight_listener));
        db.start().await?;
        let health = format!("http://127.0.0.1:{rest_port}/health");
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            match http.get(&health).send().await {
                Ok(r) if r.status().is_success() => break,
                result if std::time::Instant::now() >= deadline => {
                    let detail = match result {
                        Ok(r) => format!("HTTP {}", r.status()),
                        Err(e) => format!("{:#}", anyhow::Error::from(e)),
                    };
                    anyhow::bail!("REST not ready at {health} ({detail})");
                }
                _ => sleep(Duration::from_millis(100)).await,
            }
        }
        // REST answers. The gRPC and Arrow Flight listeners are bound in tasks
        // that `db.start()` returns before, and a tonic `Endpoint::connect`
        // does not retry its first attempt, so a test that connects to one of
        // them first thing would race a fixed sleep. Wait, up to 300 ms, until
        // both ports accept a connection; they usually already do. In
        // unified-port mode they never do, and the wait simply runs out.
        let bound_by = std::time::Instant::now() + Duration::from_millis(300);
        loop {
            let listening = |port: u16| std::net::TcpStream::connect(("127.0.0.1", port)).is_ok();
            if (listening(grpc_port) && listening(flight_port))
                || std::time::Instant::now() >= bound_by
            {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        sleep(Duration::from_millis(200)).await;
        Ok(Self {
            pg_port,
            rest_port,
            grpc_port,
            flight_port,
            db: Some(db),
            data_dir,
            _tmp: tmp,
        })
    }

    pub fn conn_str(&self) -> String {
        format!(
            "host=127.0.0.1 port={} user=postgres dbname=proximadb sslmode=disable",
            self.pg_port
        )
    }

    /// Connect a pgwire client (`tokio_postgres`) to this server.
    ///
    /// `start()` waits for the REST listener only; the pgwire accept loop can
    /// lag it by more than the fixed settle sleep on a loaded CI runner, and
    /// a client connecting into that window gets ConnectionReset — seen once
    /// in eight on the pgwire-accuracy lane's first run of
    /// pgwire_on_conflict_e2e (tests never fail locally on an idle box).
    /// The port is assigned from a bound socket before `start()` returns, so
    /// acceptance is imminent: retry the connection briefly instead of
    /// failing the test.
    pub async fn connect(&self) -> anyhow::Result<tokio_postgres::Client, tokio_postgres::Error> {
        self.connect_as("postgres").await
    }

    pub async fn connect_as(
        &self,
        user: &str,
    ) -> anyhow::Result<tokio_postgres::Client, tokio_postgres::Error> {
        let mut config = self.conn_str().parse::<tokio_postgres::Config>()?;
        config.user(user);
        Self::connect_with(config).await
    }

    /// [`connect`] to the database `dbname`, which names the tenant.
    pub async fn connect_to(
        &self,
        dbname: &str,
    ) -> anyhow::Result<tokio_postgres::Client, tokio_postgres::Error> {
        let mut config = self.conn_str().parse::<tokio_postgres::Config>()?;
        config.dbname(dbname);
        Self::connect_with(config).await
    }

    async fn connect_with(
        config: tokio_postgres::Config,
    ) -> anyhow::Result<tokio_postgres::Client, tokio_postgres::Error> {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            match config.connect(tokio_postgres::NoTls).await {
                Ok((client, connection)) => {
                    tokio::spawn(async move {
                        let _ = connection.await;
                    });
                    return Ok(client);
                }
                // tokio-postgres 0.7 keeps its error Kind private; at CONNECT
                // time (no SQL sent yet) a non-Db error is transport-class
                // (reset/refused/timeout), and only those are worth retrying
                // — a server Db rejection (auth, startup error) fails fast.
                Err(e) if e.as_db_error().is_none() && std::time::Instant::now() < deadline => {
                    sleep(Duration::from_millis(200)).await;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// `http://127.0.0.1:{rest_port}` — the REST base URL. In unified mode the
    /// one listener serves every surface from `api.unified_port` instead.
    pub fn rest_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.rest_port)
    }

    /// `http://127.0.0.1:{flight_port}` — the Arrow Flight endpoint.
    pub fn flight_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.flight_port)
    }

    /// `http://127.0.0.1:{grpc_port}` — the gRPC endpoint.
    pub fn grpc_endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.grpc_port)
    }

    /// A no-proxy REST client pointed at this server's base URL, for the
    /// REST-surface e2e waves.
    pub fn rest_client(&self) -> anyhow::Result<(reqwest::Client, String)> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .no_proxy()
            .build()?;
        Ok((client, self.rest_url()))
    }

    /// Collision-free per-test object name: `{prefix}_{port}_{counter}`.
    /// Concurrent processes get distinct ports, so no cross-process
    /// coordination is needed.
    pub fn unique_name(&self, prefix: &str) -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        format!(
            "{}_{}_{}",
            prefix,
            self.pg_port,
            COUNTER.fetch_add(1, Ordering::Relaxed)
        )
    }

    /// The segment files relational tables have written past
    /// `PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT`.
    pub fn spill_segments(&self) -> usize {
        let mut n = 0;
        let mut stack = vec![self.data_dir.clone()];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if entry.file_name().to_string_lossy().starts_with("spill-") {
                    n += 1;
                }
            }
        }
        n
    }

    /// The server's temp data dir (also the single storage location's root).
    pub fn data_dir(&self) -> &std::path::Path {
        &self.data_dir
    }

    /// The running server handle, for tests that inspect shared services.
    pub fn db(&self) -> &ProximaDB {
        self.db.as_ref().expect("db alive until drop")
    }

    /// The key of `table`'s rows in the log, the change feed and the published paths.
    pub async fn table_row_key(&self, table: &str) -> String {
        let catalogs = self.db().catalog_manager().expect("a catalog");
        let resolved = catalogs
            .resolve_table_scoped(table, Some("proximadb"))
            .await;
        let (catalog, id) = resolved.expect("a name");
        let schema = catalog.get_table(&id).await.expect("the table");
        schema.row_key().expect("its object id")
    }

    /// Awaited shutdown, for harnesses that sequence server generations in one
    /// process (start → benchmark → shutdown → start) and need the shutdown to
    /// complete before proceeding. Consumes the server; the `Drop` impl then
    /// no-ops.
    pub async fn shutdown(self) {
        let _ = self.try_shutdown().await;
    }

    /// [`shutdown`], for a test that needs to know that the server stopped.
    pub async fn try_shutdown(mut self) -> anyhow::Result<()> {
        match self.db.take() {
            Some(mut db) => db.shutdown().await,
            None => Ok(()),
        }
    }
}

impl Drop for TestPgServer {
    fn drop(&mut self) {
        if let Some(mut db) = self.db.take() {
            tokio::spawn(async move {
                let _ = db.shutdown().await;
            });
        }
    }
}

/// Run the test `test` of this binary again in a new process, which finds `dir`
/// in the environment variable `dir_var`: a restart that keeps nothing in
/// memory. Panics with that process's output, after `what`, if it fails.
pub fn run_in_a_new_process(test: &str, dir_var: &str, dir: &std::path::Path, what: &str) {
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", test, "--nocapture", "--include-ignored"])
        .env(dir_var, dir)
        .output()
        .expect("start the next process");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("test result: ok. 1 passed"),
        "{what}: {text}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Render a `tokio_postgres` error with the server-side `DbError` code/message
/// when one is attached (the pgwire client otherwise surfaces a generic
/// "db error").
pub fn db_err(e: &tokio_postgres::Error) -> String {
    e.as_db_error()
        .map(|d| format!("[{}] {}", d.code().code(), d.message()))
        .unwrap_or_else(|| e.to_string())
}

/// Drop and create the schema's tables, then run its statements: the setup of a suite that
/// compares a whole set of rows (its `SCHEMA` and its `DATA`). A statement that fails ends the
/// test with the server's own error and the statement. `what` names the rows in the second line.
pub async fn load_schema<S: AsRef<str>>(
    client: &tokio_postgres::Client,
    schema: &[(&str, &str)],
    statements: &[S],
    what: &str,
) {
    for (name, ddl) in schema {
        let _ = client
            .simple_query(&format!("DROP TABLE IF EXISTS {name}"))
            .await;
        client
            .simple_query(ddl)
            .await
            .unwrap_or_else(|e| panic!("CREATE {name}: {}", db_err(&e)));
    }
    eprintln!("✓ schema: {} tables created", schema.len());

    for sql in statements {
        let sql = sql.as_ref();
        client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("INSERT failed: {}\n  sql: {sql}", db_err(&e)));
    }
    eprintln!("✓ data: {what} loaded");
}

/// Run a simple query and return one `Vec<String>` of column values per row.
/// Panics with the SQL and the server `DbError` detail on failure.
pub async fn rows(client: &tokio_postgres::Client, sql: &str) -> Vec<Vec<String>> {
    rows_null_as(client, sql, "").await
}

/// [`rows`], with NULL written as `null`.
pub async fn rows_null_as(
    client: &tokio_postgres::Client,
    sql: &str,
    null: &str,
) -> Vec<Vec<String>> {
    let msgs = client
        .simple_query(sql)
        .await
        .unwrap_or_else(|e| panic!("{sql}\n  {}", db_err(&e)));
    message_rows(&msgs, null)
}

/// The rows among the messages of a simple query, with NULL written as `null` says.
pub fn message_rows(msgs: &[tokio_postgres::SimpleQueryMessage], null: &str) -> Vec<Vec<String>> {
    msgs.iter()
        .filter_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::Row(r) => Some(
                (0..r.len())
                    .map(|i| r.get(i).unwrap_or(null).to_string())
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        })
        .collect()
}

/// Same as [`rows`] but each row is rendered as one pipe-joined
/// `"a|b|c"` string.
pub async fn pipe_rows(client: &tokio_postgres::Client, sql: &str) -> Vec<String> {
    let rows = rows(client, sql).await;
    rows.iter().map(|row| row.join("|")).collect()
}

/// Insert one REST vector batch and report the response body on failure.
pub async fn post_record_batch(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    batch: usize,
    records: Vec<serde_json::Value>,
) -> anyhow::Result<()> {
    let response = http
        .post(format!("{base}/api/v2/collections/{name}/records/batch"))
        .json(&serde_json::json!({ "records": records }))
        .send()
        .await?;
    let status = response.status();
    anyhow::ensure!(
        status.is_success(),
        "insert batch {batch}: {status} {}",
        response.text().await.unwrap_or_default()
    );
    Ok(())
}

/// Convert a slice of `&[&str]` expected rows into owned `Vec<Vec<String>>`.
pub fn owned_rows(rows: &[&[&str]]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|row| row.iter().map(|cell| (*cell).to_string()).collect())
        .collect()
}
