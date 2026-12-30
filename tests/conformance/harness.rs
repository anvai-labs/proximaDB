// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Runs one cell: a server on a store, the rows, the stages, and the verdict.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use arrow_flight::flight_service_client::FlightServiceClient;
use serde_json::{Value, json};

use super::known::{KNOWN, Kind, Known};
use crate::pg_server::{TestPgServer, run_in_a_new_process};

pub const TENANT: &str = "conformance";
pub const TABLE: &str = "docs";
/// Id, department, vector.
pub const ROWS: [(&str, &str, [f32; 2]); 4] = [
    ("eng1", "eng", [0.0, 1.0]),
    ("eng2", "eng", [0.0, 2.0]),
    ("hr1", "hr", [1.0, 0.0]),
    ("hr2", "hr", [1.0, 0.1]),
];

/// The write buffer is shared by a process, so a restart is a new process: the
/// same test again, with the directory of the first one here.
const DIR: &str = "CONFORMANCE_DIR";
const S3_URL: &str = "CONFORMANCE_S3_URL";
/// A file that gets one line per cell: `<engine>_<store> <question> <verdict>`.
const REPORT: &str = "CONFORMANCE_REPORT";
const SEEN: &str = "seen.json";

#[derive(Clone, Copy, PartialEq)]
pub enum Engine {
    Sst,
    Nova,
    Helix,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Store {
    Local,
    S3,
}

pub struct Cell {
    pub server: TestPgServer,
    pub engine: Engine,
    store: Store,
    /// The cell's collection has an in-memory index, and the server uses it.
    indexed: bool,
    data_url: String,
    /// What was wrong: `<stage>/<surface>` and the observation.
    seen: Vec<(String, String)>,
}

/// Run `ask` for one cell and judge what it saw.
/// `indexed`: with the in-memory index, which is off by default.
pub async fn run(
    test: &str,
    engine: Engine,
    store: Store,
    indexed: bool,
    ask: impl AsyncFn(&mut Cell),
) {
    if let Some(dir) = std::env::var_os(DIR) {
        let mut cell = Cell::start(Path::new(&dir), engine, store, indexed).await;
        ask(&mut cell).await;
        cell.stop(Path::new(&dir)).await;
        return;
    }
    let tmp = tempfile::tempdir().expect("temp dir");
    let mut cell = Cell::start(tmp.path(), engine, store, indexed).await;
    ask(&mut cell).await;
    cell.stop(tmp.path()).await;
    // `module_path!` starts with the crate, the test name does not.
    let test = test.split_once("::").expect("a test path").1;
    if tmp.path().join("restart").exists() {
        run_in_a_new_process(test, DIR, tmp.path(), "after the restart");
    }
    let seen = std::fs::read(tmp.path().join(SEEN)).expect("the observations");
    let seen: Vec<(String, String)> = serde_json::from_slice(&seen).expect("observations");
    let cell = test.strip_prefix("conformance::").expect("a cell name");
    judge(cell, &seen);
}

/// Write rows into [`TABLE`] with `write`, then ask at each stage.
pub async fn through_the_stages(
    cell: &mut Cell,
    write: impl AsyncFn(&mut Cell),
    check: impl AsyncFn(&mut Cell, &str),
) {
    if restarted() {
        check(cell, "restarted").await;
        return;
    }
    write(cell).await;
    check(cell, "unflushed").await;
    cell.flush().await;
    check(cell, "flushed").await;
    cell.restart_next();
}

/// Whether this process is the one after the restart.
pub fn restarted() -> bool {
    std::env::var_os(DIR).is_some()
}

fn judge(cell: &str, seen: &[(String, String)]) {
    let rows: Vec<&Known> = KNOWN.iter().filter(|k| k.cells.contains(&cell)).collect();
    let (wrong, verdict) = verdict(&rows, seen);
    let (question, column) = cell.rsplit_once("::").expect("a cell name");
    let line = format!("{column} {question} {verdict}");
    println!("CONFORMANCE {line}");
    if let Some(path) = std::env::var_os(REPORT) {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path);
        // One write: other cells append at the same time.
        let mut file = file.expect("report file");
        file.write_all(format!("{line}\n").as_bytes())
            .expect("write the report");
    }
    assert!(wrong.is_empty(), "{cell}\n{}", wrong.join("\n"));
}

fn verdict(rows: &[&Known], seen: &[(String, String)]) -> (Vec<String>, &'static str) {
    let is = |k: &Known, at: &str, what: &str| k.at.contains(&at) && what.contains(k.seen);
    let mut wrong = Vec::new();
    for (at, what) in seen {
        if !rows.iter().any(|k| is(k, at, what)) {
            wrong.push(format!("{at}: {what}"));
        }
    }
    for k in rows {
        for place in k.at {
            if !seen.iter().any(|(at, what)| at == place && is(k, at, what)) {
                wrong.push(format!(
                    "{place}: {} is not seen any more; correct its row in known.rs",
                    k.td
                ));
            }
        }
    }
    let verdict = match () {
        () if !wrong.is_empty() => "failed",
        () if rows.iter().any(|k| matches!(k.kind, Kind::Red)) => "known-red",
        () if !rows.is_empty() => "expected-unsupported",
        () => "green",
    };
    (wrong, verdict)
}

impl Cell {
    async fn start(dir: &Path, engine: Engine, store: Store, indexed: bool) -> Self {
        let data_url = match store {
            Store::Local => format!("file://{}", dir.display()),
            Store::S3 => {
                let root = std::env::var(S3_URL).unwrap_or_else(|_| panic!("set {S3_URL}"));
                let name = dir.file_name().expect("a directory name").to_string_lossy();
                format!("{}/{name}", root.trim_end_matches('/'))
            }
        };
        let server =
            TestPgServer::start_in_dir_with_data_url(dir.to_path_buf(), &data_url, |config| {
                config.storage.optimization.enable_axis_indexes |= indexed;
            })
            .await
            .expect("start server");
        Self {
            server,
            engine,
            store,
            indexed,
            data_url,
            seen: Vec::new(),
        }
    }

    /// Run the cell again in a new process, on what this one leaves behind.
    pub fn restart_next(&self) {
        std::fs::write(self.server.data_dir().join("restart"), "").expect("ask for a restart");
    }

    async fn stop(self, dir: &Path) {
        // A server that did not stop would share the directory with the next one.
        self.server.try_shutdown().await.expect("stop the server");
        let path = dir.join(SEEN);
        let mut all: Vec<(String, String)> = std::fs::read(&path)
            .map(|before| serde_json::from_slice(&before).expect("observations"))
            .unwrap_or_default();
        all.extend(self.seen);
        std::fs::write(path, serde_json::to_vec(&all).expect("JSON")).expect("observations");
    }

    /// Record `got` under `at` (`<stage>/<surface>`) when it is not `want`.
    pub fn expect<T: PartialEq + std::fmt::Debug>(&mut self, at: String, got: T, want: T) {
        if got != want {
            self.seen.push((at, format!("got {got:?}, want {want:?}")));
        }
    }

    /// [`Self::rest_v2`] on the tenant's collections.
    pub async fn rest(&self, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
        self.rest_v2(method, &format!("/collections{path}"), body)
            .await
    }

    /// The status and the JSON (or the text) of a REST request of the tenant;
    /// `path` follows `/api/v2`.
    pub async fn rest_v2(&self, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
        let (http, base) = self.server.rest_client().expect("REST client");
        let method = method.parse().expect("an HTTP method");
        let mut request = http
            .request(method, format!("{base}/api/v2{path}"))
            .header("X-Tenant-ID", TENANT);
        if let Some(body) = &body {
            request = request.json(body);
        }
        let answer = request.send().await.expect("send the request");
        let status = answer.status().as_u16();
        let text = answer.text().await.expect("read the answer");
        let value = serde_json::from_str(&text).unwrap_or(Value::String(text));
        (status, value)
    }

    /// A vector close to `[1, 0]` that no request used before: the query cache
    /// answers a repeated request without the engine.
    pub fn near_hr1() -> [f32; 2] {
        static CALL: AtomicU32 = AtomicU32::new(1);
        let after_restart = u32::from(std::env::var_os(DIR).is_some()) * 500;
        let n = CALL.fetch_add(1, Ordering::Relaxed) + after_restart;
        [1.0, n as f32 / 1e5]
    }

    /// The ids of a list of rows in an answer, in its order, or the answer.
    pub fn ids((status, body): (u16, Value), list: &str) -> Result<Vec<String>, String> {
        body[list]
            .as_array()
            .filter(|_| status == 200)
            .map(|rows| {
                rows.iter()
                    .map(|r| r["id"].as_str().unwrap_or("?").to_string())
                    .collect()
            })
            .ok_or_else(|| format!("{status}: {body}"))
    }

    pub async fn write_the_rows(&self) {
        self.create().await;
        self.write(&ROWS).await;
    }

    pub async fn create(&self) {
        let more = match self.indexed {
            true => json!({"index_configs": [{"algorithm": "hnsw", "is_primary": true}]}),
            false => json!({}),
        };
        self.create_table(TABLE, more).await;
    }

    /// Create `table` of the cell's engine; `more` is added to the request.
    pub async fn create_table(&self, table: &str, more: Value) {
        let engine = match self.engine {
            Engine::Sst => "sst",
            Engine::Nova => "nova",
            Engine::Helix => "helix",
        };
        let mut create = json!({"name": table, "dimension": 2, "engine": engine});
        for (name, value) in more.as_object().expect("an object") {
            create[name] = value.clone();
        }
        let (status, body) = self.rest("POST", "", Some(create)).await;
        assert!(status < 300, "create: {status} {body}");
    }

    pub async fn write(&self, rows: &[(&str, &str, [f32; 2])]) {
        self.write_to(TABLE, rows).await;
    }

    pub async fn write_to(&self, table: &str, rows: &[(&str, &str, [f32; 2])]) {
        let records: Vec<Value> = rows
            .iter()
            .map(|(id, dept, v)| json!({"id": id, "vector": v, "props": {"dept": dept}}))
            .collect();
        let path = format!("/{table}/records/batch");
        let (status, body) = self
            .rest("POST", &path, Some(json!({"records": records})))
            .await;
        assert!(status < 300, "write: {status} {body}");
    }

    pub async fn flush(&self) {
        self.flush_table(TENANT, TABLE).await;
    }

    /// Flush, and make sure that there is a new segment.
    pub async fn flush_table(&self, tenant: &str, table: &str) {
        let before = self.files().await;
        let db = self.server.db();
        db.force_flush_tenant_collection(tenant, table)
            .await
            .expect("flush");
        let after = self.files().await;
        assert!(
            after.iter().any(|file| !before.contains(file)),
            "the flush of {tenant}/{table} wrote no segment: {after:?}"
        );
    }

    /// A pgwire client of the tenant.
    pub async fn sql(&self) -> tokio_postgres::Client {
        self.sql_of(TENANT).await
    }

    /// The database name of a connection names its tenant.
    pub async fn sql_of(&self, tenant: &str) -> tokio_postgres::Client {
        let client = self.server.connect_to(tenant).await;
        client.expect("connect to pgwire")
    }

    /// An Arrow Flight client. Send its requests with [`as_tenant`].
    pub async fn flight(&self) -> FlightServiceClient<tonic::transport::Channel> {
        let channel = tonic::transport::Endpoint::from_shared(self.server.flight_url())
            .expect("a Flight address")
            .connect()
            .await
            .expect("connect to Flight");
        FlightServiceClient::new(channel)
    }

    /// The segments under the data URL. Other files of an engine do not count.
    pub async fn files(&self) -> Vec<String> {
        let segment = |name: &str| {
            [".pax", ".parquet", ".helix"]
                .iter()
                .any(|x| name.ends_with(x))
        };
        if self.store == Store::Local {
            return walkdir::WalkDir::new(self.server.data_dir())
                .into_iter()
                .filter_map(|entry| match entry {
                    Ok(entry) => Some(entry.path().display().to_string()),
                    // The server removes files while this walks.
                    Err(e) if e.io_error().is_some_and(is_gone) => None,
                    Err(e) => panic!("list the files: {e}"),
                })
                .filter(|f| segment(f))
                .collect();
        }
        use proximadb::storage::persistence::filesystem::FilesystemFactory;
        let factory = FilesystemFactory::create(Default::default())
            .await
            .expect("filesystem factory");
        let listed = factory.list(&self.data_url).await.expect("list the bucket");
        listed
            .into_iter()
            .map(|entry| entry.url)
            .filter(|url| segment(url))
            .collect()
    }
}

/// A gRPC or Flight request of the tenant.
pub fn as_tenant<T>(message: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    let tenant = TENANT.parse().expect("tenant metadata");
    request.metadata_mut().insert("x-tenant-id", tenant);
    request
}

fn is_gone(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::NotFound
}

#[test]
fn a_known_row_excuses_its_own_fault_only() {
    let row = Known {
        cells: &["c"],
        at: &["flushed/rest"],
        kind: Kind::Red,
        td: "TD-X",
        seen: "404",
    };
    let seen = |at: &str, what: &str| vec![(at.to_string(), what.to_string())];
    let of = |rows: &[&Known], seen: &[(String, String)]| {
        let (wrong, verdict) = verdict(rows, seen);
        (wrong.len(), verdict)
    };
    assert_eq!(of(&[], &[]), (0, "green"));
    assert_eq!(
        of(&[&row], &seen("flushed/rest", "got 404")),
        (0, "known-red")
    );
    assert_eq!(of(&[], &seen("flushed/rest", "got 404")), (1, "failed"));
    assert_eq!(of(&[&row], &[]), (1, "failed"));
    assert_eq!(of(&[&row], &seen("flushed/rest", "got 500")), (2, "failed"));
    assert_eq!(of(&[&row], &seen("flushed/sql", "got 404")), (2, "failed"));
    let row = Known {
        at: &["flushed/rest", "restarted/rest"],
        ..row
    };
    assert_eq!(of(&[&row], &seen("flushed/rest", "got 404")), (1, "failed"));
}
