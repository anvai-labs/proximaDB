//! Bounded private instrumentation for the local PGWire fixture.
use anyhow::{Result, ensure};
use proximadb::datafusion::native_tiles::ScanExecution;
use proximadb::query::execution::native_published::NativeAttemptEvent;
use proximadb_anvai_reader::{
    AnvaiReaderScan, ScanCompletion, reader::published_reader::ReaderAdmission,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::{
    fmt,
    sync::Mutex,
    time::{Duration, Instant},
};
use uuid::Uuid;

const ATTEMPTS: usize = 2;
const OPENINGS: usize = 2;
const STREAMS: usize = ATTEMPTS * OPENINGS;

#[derive(Default)]
struct Attempt {
    converted: bool,
    scans: BTreeMap<usize, (Option<u64>, ScanCompletion)>,
}

pub(super) struct Capture {
    active: Mutex<BTreeMap<Uuid, Attempt>>,
    admission: ReaderAdmission,
}

impl fmt::Debug for Capture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Capture").finish_non_exhaustive()
    }
}

impl Capture {
    pub(super) fn new() -> Self {
        Self {
            active: Mutex::new(BTreeMap::new()),
            admission: ReaderAdmission::new(STREAMS, STREAMS * 2, 64 << 20),
        }
    }

    // Only fresh inserts reach this point. Replaying a durable event
    // must never reset the collector. Keep it unchanged on commit failure.
    pub(super) fn commit(
        &self,
        id: Uuid,
        event: NativeAttemptEvent,
        tx: rusqlite::Transaction<'_>,
    ) -> Result<()> {
        let mut slot = self
            .active
            .lock()
            .map_err(|_| anyhow::anyhow!("scan capture poisoned"))?;
        match event {
            NativeAttemptEvent::Started { .. } => {
                ensure!(
                    slot.len() < ATTEMPTS && !slot.contains_key(&id),
                    "scan attempt limit"
                );
                tx.commit()?;
                slot.insert(id, Attempt::default());
            }
            terminal => {
                let current = slot
                    .get_mut(&id)
                    .filter(|a| !a.converted)
                    .ok_or_else(|| anyhow::anyhow!("missing scan attempt"))?;
                if let NativeAttemptEvent::Converted { scans, .. } = terminal {
                    ensure!(
                        current.scans.len() == scans && current.scans.keys().copied().eq(1..=scans),
                        "scan count drift"
                    );
                    tx.commit()?;
                    current.converted = true;
                } else {
                    tx.commit()?;
                    slot.remove(&id);
                }
            }
        }
        Ok(())
    }

    pub(super) fn discard(&self, id: Uuid) {
        if let Ok(mut active) = self.active.lock() {
            active.remove(&id);
        }
    }

    // Called only from the blocking source worker. The preceding LIMIT
    // may have closed demand before the old worker released its permit.
    // A snapshot cannot reserve a permit. The reader can still refuse
    // admission. Never retry an open or its independent grant check.
    pub(super) fn wait_for_release(&self) -> Result<()> {
        wait_idle(Duration::from_secs(5), || {
            self.admission.active_streams() >= STREAMS
        })
    }

    pub(super) fn attach(
        &self,
        source: AnvaiReaderScan,
        scope: ScanExecution,
        run: Option<u64>,
    ) -> Result<AnvaiReaderScan, String> {
        let mut slot = self.active.lock().map_err(|_| "scan capture poisoned")?;
        if run.is_some()
            && (run == Some(0)
                || slot
                    .values()
                    .any(|a| a.scans.values().any(|(prior, _)| *prior == run)))
        {
            return Err("invalid or duplicate scan meter".into());
        }
        let active = slot
            .get_mut(&scope.attempt_id)
            .filter(|a| !a.converted)
            .ok_or("scan outside active attempt")?;
        if !(1..=OPENINGS).contains(&scope.opening) || active.scans.contains_key(&scope.opening) {
            return Err("invalid or duplicate opening".into());
        }
        let source = source.with_reader_admission(&self.admission);
        active
            .scans
            .insert(scope.opening, (run, source.completion()));
        Ok(source)
    }

    pub(super) fn take(&self, id: Uuid, scans: usize) -> Result<Value> {
        let mut slot = self
            .active
            .lock()
            .map_err(|_| anyhow::anyhow!("scan capture poisoned"))?;
        ensure!(
            slot.get(&id)
                .is_some_and(|a| a.converted && a.scans.len() == scans),
            "unmatched conversion"
        );
        let active = slot.remove(&id).expect("checked under lock");
        drop(slot);
        Ok(Value::Array(
            active
                .scans
                .values()
                .map(|(run, handle)| {
                    let eof = observation(handle);
                    match run {
                        Some(run) => json!({"run": run, "eof": eof}),
                        None => eof,
                    }
                })
                .collect(),
        ))
    }
}

fn observation(handle: &ScanCompletion) -> Value {
    let Some(done) = handle.get() else {
        return Value::Null;
    };
    let filter = done.filter.map(|stats| {
        json!({
            "bound": stats.bound,
            "files_considered": stats.files_considered,
            "files_selected": stats.files_selected,
        })
    });
    let groups = done.scan.groups;
    json!({
        "filter": filter,
        "groups": {"examined": groups.considered, "pruned": groups.pruned},
    })
}

fn wait_idle(timeout: Duration, mut busy: impl FnMut() -> bool) -> Result<()> {
    let start = Instant::now();
    while busy() {
        ensure!(start.elapsed() < timeout, "previous reader still active");
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

#[test]
fn handoff_waits_for_delayed_release_and_bounds_a_stuck_worker() {
    let mut checks = 0;
    wait_idle(Duration::from_secs(5), || {
        checks += 1;
        checks < 3
    })
    .unwrap();
    assert_eq!(checks, 3);
    assert!(wait_idle(Duration::ZERO, || true).is_err());
}
