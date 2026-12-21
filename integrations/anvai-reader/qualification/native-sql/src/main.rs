//! Loopback-only qualification host. A fresh catalog and empty data
//! directory are created for each run. This is never a deployment profile.
mod attempt_log;
mod garage_input;
mod local_input;
mod scan_proof;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, bail};
use attempt_log::Journal;
use local_input::load;
use proximadb::{
    core::{Config, config::StorageLocation},
    database::ProximaDB,
    datafusion::native_tiles::{BoundInput, Limits, NativeQuery, Receipt},
    query::execution::native_published::{
        BindingError, FlightRead, NativeAttemptLog, PublishedHost,
    },
};
use proximadb_anvai_reader::{
    AnvaiReaderScan,
    reader::published_reader::{DecodeBatchRows, ReadWindowGrowth},
};
use proximadb_catalog::CatalogTableSchema;
use proximadb_runtime::OwnedPortIdentity;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Write},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

struct Enrollment {
    root: String,
    metadata_uri: String,
    source: Arc<dyn BoundInput>,
    peer_source: Option<Arc<dyn BoundInput>>,
}

#[derive(Clone)]
struct Grant {
    live: Arc<AtomicBool>,
    peer: Option<Arc<AtomicBool>>,
}

impl Grant {
    fn allows(&self, subject: &str) -> bool {
        self.live.load(Ordering::Acquire)
            && match subject {
                "postgres" => true,
                "reader_peer" => self
                    .peer
                    .as_ref()
                    .is_some_and(|p| p.load(Ordering::Acquire)),
                _ => false,
            }
    }
}

struct Lab {
    flight_queries: BTreeMap<String, String>,
    journal: Option<Journal>,
    inputs: BTreeMap<String, Enrollment>,
    grant: Grant,
    report: Mutex<File>,
    report_failed: AtomicBool,
}

impl PublishedHost for Lab {
    fn flight_read(&self, who: &OwnedPortIdentity, name: &str) -> Option<FlightRead> {
        // Explicitly enabled local demo only. No PGWire identity is inferred.
        if who.tenant_id.as_deref() != Some("default")
            || who.subject.is_some()
            || self.journal.is_some()
            || !self.grant.live.load(Ordering::Acquire)
        {
            return None;
        }
        let sql = self.flight_queries.get(name)?.clone();
        let live = self.grant.live.clone();
        Some(FlightRead {
            sql,
            inputs: self
                .inputs
                .iter()
                .map(|(name, pin)| (name.clone(), pin.source.clone()))
                .collect(),
            limits: Limits {
                cancelled: Arc::new(move || !live.load(Ordering::Acquire)),
                ..Limits::default()
            },
        })
    }

    fn bind(
        &self,
        who: &OwnedPortIdentity,
        name: &str,
        table: &CatalogTableSchema,
    ) -> Result<Arc<dyn BoundInput>, BindingError> {
        let subject = who.subject.as_deref().ok_or(BindingError::Denied)?;
        if who.tenant_id.as_deref() != Some("default") || !self.grant.allows(subject) {
            return Err(BindingError::Denied);
        }
        let source = self.inputs.get(name).ok_or(BindingError::Unknown)?;
        let mut layouts = table
            .storage_layouts
            .iter()
            .filter(|l| l.properties.contains_key("iceberg_metadata_location"));
        let layout = layouts.next().ok_or(BindingError::Stale)?;
        if layouts.next().is_some()
            || layout.location.as_deref() != Some(source.root.as_str())
            || layout.properties.get("iceberg_metadata_location") != Some(&source.metadata_uri)
        {
            return Err(BindingError::Stale);
        }
        if subject == "reader_peer" {
            return source.peer_source.clone().ok_or(BindingError::Denied);
        }
        Ok(source.source.clone())
    }

    fn limits(&self, who: &OwnedPortIdentity) -> Limits {
        // Conversion and post-journal checks outlive the last reader pull.
        let grant = self.grant.clone();
        let subject = who.subject.clone().unwrap_or_default();
        Limits {
            max_bytes: 12usize << 30,
            max_rows: 2_000_000,
            cancelled: Arc::new(move || !grant.allows(&subject)),
        }
    }

    fn attempt_log(&self) -> Option<&dyn NativeAttemptLog> {
        self.journal.as_ref().map(|log| log as _)
    }

    fn completed_attempt(
        &self,
        _: &OwnedPortIdentity,
        id: uuid::Uuid,
        digest: [u8; 32],
        r: &Receipt,
    ) {
        self.save_receipt(digest, r, Some(id));
    }

    fn completed(&self, _: &OwnedPortIdentity, digest: [u8; 32], r: &Receipt) {
        self.save_receipt(digest, r, None);
    }
}

impl Lab {
    fn save_receipt(&self, digest: [u8; 32], r: &Receipt, id: Option<uuid::Uuid>) {
        use std::fmt::Write as _;
        let mut sql = String::with_capacity(64);
        for b in digest {
            let _ = write!(&mut sql, "{b:02x}");
        }
        let mut row = json!({"route":"native","backend":"ProximaDB","sql":sql,"receipt":r});
        if let Some(id) = id {
            row["attempt_id"] = json!(id);
            if let Some(capture) = self.journal.as_ref().and_then(Journal::coverage) {
                let Ok(scans) = capture.take(id, r.scans) else {
                    self.report_failed.store(true, Ordering::Release);
                    self.grant.live.store(false, Ordering::Release);
                    return;
                };
                row["scan_coverage"] = scans;
            }
        }
        let saved = self
            .report
            .lock()
            .is_ok_and(|mut f| writeln!(f, "{row}").and_then(|()| f.flush()).is_ok());
        if !saved {
            self.report_failed.store(true, Ordering::Release);
            self.grant.live.store(false, Ordering::Release);
        }
    }
}

#[derive(Deserialize)]
struct Statement {
    suite: String,
    id: usize,
    sql: String,
}

fn parse_batch_rows(value: Option<&str>) -> Result<DecodeBatchRows> {
    let Some(value) = value else {
        return Ok(DecodeBatchRows::default());
    };
    let rows = value
        .parse::<usize>()
        .context("invalid PROXIMADB_ANVAI_BATCH_ROWS")?;
    DecodeBatchRows::new(rows).context("PROXIMADB_ANVAI_BATCH_ROWS outside reader limits")
}

/// Snapshotted once per trusted enrollment. Never parse these from SQL.
#[derive(Clone, Copy, Debug)]
struct ReadSettings {
    rows: DecodeBatchRows,
    growth: Option<ReadWindowGrowth>,
}

impl ReadSettings {
    fn parse(rows: Option<&str>, growth: Option<&str>) -> Result<Self> {
        use serde::de::value::{Error, StrDeserializer};
        let growth = growth
            .map(|s| {
                ReadWindowGrowth::deserialize(StrDeserializer::<Error>::new(s))
                    .map_err(|_| anyhow::anyhow!("invalid PROXIMADB_ANVAI_WINDOW_GROWTH"))
            })
            .transpose()?;
        Ok(Self {
            rows: parse_batch_rows(rows)?,
            growth,
        })
    }

    fn load() -> Result<Self> {
        fn setting(key: &str) -> Result<Option<String>> {
            std::env::var_os(key)
                .map(|v| {
                    v.into_string()
                        .map_err(|_| anyhow::anyhow!("invalid {key}"))
                })
                .transpose()
        }
        Self::parse(
            setting("PROXIMADB_ANVAI_BATCH_ROWS")?.as_deref(),
            setting("PROXIMADB_ANVAI_WINDOW_GROWTH")?.as_deref(),
        )
    }

    fn apply(self, scan: AnvaiReaderScan) -> AnvaiReaderScan {
        let scan = scan.with_decode_batch_rows(self.rows);
        match self.growth {
            Some(growth) => scan.with_read_window_growth(growth),
            None => scan,
        }
    }
}

// The physical explanations support investigation, never execution proof.
// Only the native completion callback can write a receipt.
async fn explain(path: &Path) -> Result<()> {
    let sources = load(path, Arc::new(AtomicBool::new(true)), None)?;
    for line in io::stdin().lines() {
        let statement: Statement = serde_json::from_str(&line?)?;
        let input = sources
            .iter()
            .map(|(k, v)| (k.clone(), v.clone() as Arc<dyn BoundInput>));
        let digest = format!("{:x}", Sha256::digest(statement.sql.as_bytes()));
        let mut row = json!({"suite":statement.suite,"id":statement.id,"sha":digest});
        match NativeQuery::prepare(&statement.sql, input).await {
            Ok(q) => {
                row["schema"] = json!(
                    q.schema()
                        .fields()
                        .iter()
                        .map(|f| format!("{}:{}", f.name(), f.data_type()))
                        .collect::<Vec<_>>()
                );
                row["plan"] = json!(q.explain());
            }
            Err(error) => row["error"] = json!(error),
        }
        println!("{row}");
    }
    Ok(())
}

async fn serve(
    pins: &Path,
    output: &Path,
    ports: [u16; 4],
    garage: bool,
    paired: bool,
    journal: Option<Journal>,
    flight_queries: BTreeMap<String, String>,
) -> Result<()> {
    let temp = tempfile::tempdir_in(".")?;
    let tmp = temp.path().canonicalize()?;
    let live = Arc::new(AtomicBool::new(true));
    let grant = Grant {
        live: live.clone(),
        peer: paired.then(|| Arc::new(AtomicBool::new(true))),
    };
    let observer = journal
        .as_ref()
        .and_then(Journal::coverage)
        .filter(|c| c.wait_group)
        .cloned();
    let host = Arc::new(Lab {
        flight_queries,
        inputs: if garage {
            garage_input::load(
                pins,
                output,
                grant.clone(),
                journal.as_ref().and_then(Journal::coverage),
            )?
        } else {
            load(
                pins,
                live.clone(),
                journal.as_ref().and_then(Journal::coverage),
            )?
            .into_iter()
            .map(|(name, input)| {
                (
                    name,
                    Enrollment {
                        root: input.pin.published_root.clone(),
                        metadata_uri: input.pin.metadata_uri.clone(),
                        source: input,
                        peer_source: None,
                    },
                )
            })
            .collect()
        },
        grant: grant.clone(),
        journal,
        report: Mutex::new(File::create_new(output)?),
        report_failed: AtomicBool::new(false),
    });
    let mut config = Config::default();
    config.server.bind_address = "127.0.0.1".into();
    let [pg, rest, grpc, flight] = ports;
    config.server.port = rest;
    config.server.data_dir = tmp.clone();
    config.api.rest_port = rest;
    config.api.pg_port = Some(pg);
    config.api.grpc_port = grpc;
    config.api.unified_mode = false;
    config.api.arrow_flight_port = flight;
    config.storage.storage_locations = vec![StorageLocation {
        url: format!("file://{}", tmp.display()),
        ..Default::default()
    }];
    config.storage.wal_config.write_buffer_directory = format!("file://{}/wal", tmp.display());
    config.storage.metadata_url = format!("file://{}/metadata", tmp.display());
    let mut db = ProximaDB::new_with_published_host(config, host.clone()).await?;
    db.start().await?;
    println!("SERVER_STARTED");
    io::stdout().flush()?;
    tokio::task::spawn_blocking(move || {
        for line in io::stdin().lines() {
            match line.as_deref() {
                Ok("observe") => {
                    let Some(capture) = &observer else { break };
                    // One bounded request on the private test controller.
                    let start = std::time::Instant::now();
                    let group = loop {
                        let sample = capture.waiting_group();
                        if sample.is_some() || start.elapsed() >= std::time::Duration::from_secs(5)
                        {
                            break sample;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    };
                    println!("WAITERS {}", json!(group));
                    let _ = io::stdout().flush();
                    continue;
                }
                Ok("off") => live.store(false, Ordering::Release),
                Ok("on") => live.store(true, Ordering::Release),
                Ok("peer-off") => {
                    let Some(peer) = &grant.peer else { break };
                    peer.store(false, Ordering::Release);
                }
                _ => break,
            }
            println!("GRANT_CHANGED");
            let _ = io::stdout().flush();
        }
        live.store(false, Ordering::Release);
    })
    .await?;
    db.shutdown().await?;
    if host.report_failed.load(Ordering::Acquire) {
        bail!("failed to persist a completion receipt");
    }
    Ok(())
}

#[tokio::main(flavor = "multi_thread", worker_threads = 6)]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let waiters = args.first().is_some_and(|a| a == "--garage-waiters");
    let pressure = args.first().is_some_and(|a| a == "--garage-pressure");
    let paired = pressure || waiters || args.first().is_some_and(|a| a == "--garage-pair");
    let (garage, args) = match args.split_first() {
        Some((mode, rest)) if mode == "--garage" || paired => (true, rest),
        _ => (false, args.as_slice()),
    };
    let coverage = args.first().is_some_and(|a| a == "--scan-coverage");
    if paired && !coverage {
        bail!("paired Garage requires scan coverage");
    }
    let (attempts, args) = match args {
        [flag, db, rest @ ..] if flag == "--attempts" || coverage => (Some(Path::new(db)), rest),
        _ => (None, args),
    };
    let (flight_queries, args) = match args {
        [flag, path, rest @ ..] if flag == "--flight-queries" => {
            if garage || attempts.is_some() || rest.len() != 6 {
                bail!("Flight requires local inputs without an attempt journal");
            }
            let queries: BTreeMap<String, String> = serde_json::from_reader(File::open(path)?)?;
            (queries, rest)
        }
        _ => (BTreeMap::new(), args),
    };
    match args {
        [mode, pins] if mode == "--plan" && !garage && attempts.is_none() => {
            explain(Path::new(pins)).await
        }
        [pins, report, pg, rest, grpc, flight] => {
            let port = |value: &str| value.parse::<u16>().context("invalid port");
            let ports = [port(pg)?, port(rest)?, port(grpc)?, port(flight)?];
            let journal = attempts.map(Journal::open).transpose()?;
            let journal = if pressure {
                journal.map(Journal::with_pressure)
            } else if waiters {
                journal.map(Journal::with_waiters)
            } else if coverage {
                journal.map(Journal::with_coverage)
            } else {
                journal
            };
            serve(
                Path::new(pins),
                Path::new(report),
                ports,
                garage,
                paired,
                journal,
                flight_queries,
            )
            .await
        }
        _ => bail!(
            "expected --plan PINS or [--flight-queries FILE | [--garage] [--attempts DB | --scan-coverage DB]] PINS RECEIPTS PG REST GRPC FLIGHT (use --garage-pair, --garage-pressure or --garage-waiters with --scan-coverage for two subjects)"
        ),
    }
}
