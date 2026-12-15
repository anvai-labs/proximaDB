//! Bounded, serial instrumentation for the local PGWire fixture. A new
//! journal start waits until the previous callback claims its handles.
//! The one synchronous client also serializes the subsequent report IO.
use anyhow::{Result, ensure};
use proximadb::query::execution::native_published::NativeAttemptEvent;
use proximadb_anvai_reader::{
    AnvaiReaderScan, ScanCompletion, reader::published_reader::ReaderAdmission,
};
use serde_json::{Value, json};
use std::{
    fmt,
    sync::Mutex,
    time::{Duration, Instant},
};
use uuid::Uuid;

struct Attempt {
    id: Uuid,
    converted: bool,
    scans: Vec<(Option<u64>, ScanCompletion)>,
}

pub(super) struct Capture {
    active: Mutex<Option<Attempt>>,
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
            active: Mutex::new(None),
            admission: ReaderAdmission::new(1, 2, 64 << 20),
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
                ensure!(slot.is_none(), "overlapping scan attempt");
                tx.commit()?;
                *slot = Some(Attempt {
                    id,
                    converted: false,
                    scans: vec![],
                });
            }
            terminal => {
                let current = slot
                    .as_mut()
                    .filter(|a| a.id == id && !a.converted)
                    .ok_or_else(|| anyhow::anyhow!("missing scan attempt"))?;
                if let NativeAttemptEvent::Converted { scans, .. } = terminal {
                    ensure!(current.scans.len() == scans, "scan count drift");
                    tx.commit()?;
                    current.converted = true;
                } else {
                    tx.commit()?;
                    *slot = None;
                }
            }
        }
        Ok(())
    }

    // Called only from the blocking source worker. The preceding LIMIT
    // may have closed demand before the old worker released its permit.
    // Never retry an actual reader open or its independent grant check.
    pub(super) fn wait_for_release(&self) -> Result<()> {
        wait_idle(Duration::from_secs(5), || {
            self.admission.active_streams() != 0
        })
    }

    pub(super) fn attempt(&self) -> Result<Uuid, String> {
        self.active
            .lock()
            .map_err(|_| "scan capture poisoned")?
            .as_ref()
            .filter(|a| !a.converted)
            .map(|a| a.id)
            .ok_or_else(|| "missing active scan attempt".into())
    }

    pub(super) fn observe(&self, source: AnvaiReaderScan) -> Result<AnvaiReaderScan, String> {
        self.attach(source, None)
    }

    pub(super) fn attach(
        &self,
        source: AnvaiReaderScan,
        meter: Option<(Uuid, u64)>,
    ) -> Result<AnvaiReaderScan, String> {
        let mut slot = self.active.lock().map_err(|_| "scan capture poisoned")?;
        let active = slot
            .as_mut()
            .filter(|a| !a.converted)
            .ok_or("scan outside active attempt")?;
        // The controls open at most two streams. Never truncate evidence.
        if active.scans.len() >= 2 {
            return Err("scan control limit exceeded".into());
        }
        let run = match meter {
            Some((id, run))
                if id == active.id
                    && run > 0
                    && !active.scans.iter().any(|(prior, _)| *prior == Some(run)) =>
            {
                Some(run)
            }
            Some(_) => return Err("foreign or duplicate scan meter".into()),
            None => None,
        };
        let source = source.with_reader_admission(&self.admission);
        active.scans.push((run, source.completion()));
        Ok(source)
    }

    pub(super) fn take(&self, id: Uuid, scans: usize) -> Result<Value> {
        let mut slot = self
            .active
            .lock()
            .map_err(|_| anyhow::anyhow!("scan capture poisoned"))?;
        let active = slot
            .take_if(|a| a.converted && a.id == id && a.scans.len() == scans)
            .ok_or_else(|| anyhow::anyhow!("unmatched conversion"))?;
        drop(slot);
        Ok(Value::Array(
            active
                .scans
                .iter()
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
