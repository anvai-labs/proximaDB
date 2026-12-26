//! Bounded private instrumentation for the local PGWire fixture.
use anyhow::{Result, ensure};
use proximadb::datafusion::native_tiles::ScanExecution;
use proximadb::query::execution::native_published::NativeAttemptEvent;
use proximadb_anvai_reader::{
    AnvaiReaderScan, ScanCompletion,
    reader::{RangeWaitMeter, RangeWaitStats, published_reader::ReaderAdmission},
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
// The larger diagnostic changes only the journal capacity.
const STREAMS: usize = ATTEMPTS * OPENINGS;
const GROUP: usize = 4;

#[derive(Default)]
struct Attempt {
    converted: bool,
    observer: Option<RangeWaitMeter>,
    scans: BTreeMap<usize, (Option<u64>, ScanCompletion)>,
}

pub(super) struct Capture {
    active: Mutex<BTreeMap<Uuid, Attempt>>,
    admission: ReaderAdmission,
    pub(super) wait_group: bool,
    single_stream: bool,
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
            wait_group: false,
            single_stream: false,
            admission: ReaderAdmission::new(STREAMS, STREAMS * 2, 64 << 20),
        }
    }

    pub(super) fn for_pressure() -> Self {
        Self {
            single_stream: true,
            admission: ReaderAdmission::new(1, STREAMS * 2, 64 << 20),
            ..Self::new()
        }
    }

    // Sample only at barriers where the other reader is held or absent.
    // These relaxed observations do not reserve capacity.
    pub(super) fn pressure_sample(&self, refused: bool) -> Option<Value> {
        self.single_stream.then(|| {
            json!({
                "active":self.admission.active_streams(),
                "batches":self.admission.retained_batches(),
                "bytes":self.admission.retained_bytes(),
                "refused":refused,
            })
        })
    }

    pub(super) fn for_waiters() -> Self {
        Self {
            wait_group: true,
            ..Self::new()
        }
    }

    pub(super) fn observe(&self, id: Uuid, meter: RangeWaitMeter) -> Result<(), String> {
        let mut active = self.active.lock().map_err(|_| "scan capture poisoned")?;
        let attempt = active
            .get_mut(&id)
            .filter(|a| {
                self.wait_group
                    && !a.converted
                    && a.observer.is_none()
                    && a.scans.len() == 1
                    && a.scans.contains_key(&1)
            })
            .ok_or("expected one active metered scan")?;
        attempt.observer = Some(meter);
        Ok(())
    }

    // Hold the attempt map fixed. No reader or storage locks span snapshots.
    // Each opening must still be in its first subscription on the second
    // pass. A dropped and replaced waiter would have joined at least twice.
    pub(super) fn waiting_group(&self) -> Option<Vec<(u64, Uuid)>> {
        let active = self.active.lock().ok()?;
        if !self.wait_group || active.len() != GROUP {
            return None;
        }
        let mut followers = Vec::new();
        for (id, attempt) in active.iter() {
            if attempt.converted || attempt.scans.len() != 1 {
                return None;
            }
            let run = attempt.scans.get(&1)?.0?;
            let meter = attempt.observer.as_ref()?;
            if run != 1 {
                followers.push((run, *id, meter));
            }
        }
        followers.sort_unstable_by_key(|x| x.0);
        if !followers.iter().map(|x| x.0).eq(2..=GROUP as u64) {
            return None;
        }
        if !simultaneous(|index| followers[index].2.stats()) {
            return None;
        }
        Some(
            followers
                .into_iter()
                .map(|(run, id, _)| (run, id))
                .collect(),
        )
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
                    slot.len() < (if self.wait_group { GROUP } else { ATTEMPTS })
                        && !slot.contains_key(&id),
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
        // The single-slot control deliberately asks the shared reader
        // to decide while the other stream is live.
        if self.single_stream {
            return Ok(());
        }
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

fn simultaneous(mut sample: impl FnMut(usize) -> RangeWaitStats) -> bool {
    (0..2).all(|_| {
        (0..GROUP - 1).all(|index| {
            let w = sample(index);
            w.joined == 1 && w.pending == 1 && w.expired == 0 && w.limited == 0
        })
    })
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

#[test]
fn single_pass_or_replacement_wait_is_insufficient() {
    let mut pending = RangeWaitStats::default();
    pending.joined = 1;
    pending.pending = 1;
    let mut seen = Vec::new();
    assert!(simultaneous(|i| {
        seen.push(i);
        pending
    }));
    assert_eq!(seen, [0, 1, 2, 0, 1, 2]);
    for changing in 0..3 {
        for replaced in [false, true] {
            let mut passes = 0;
            assert!(!simultaneous(|i| {
                let mut sample = pending;
                if i == changing {
                    passes += 1;
                    if passes == 2 {
                        sample.notified = 1;
                        sample.joined += u64::from(replaced);
                        sample.pending = u64::from(replaced);
                    }
                }
                sample
            }));
        }
    }
}

#[test]
fn single_stream_observations_are_private_to_the_pressure_control() {
    assert!(Capture::new().pressure_sample(false).is_none());
    assert!(Capture::for_waiters().pressure_sample(true).is_none());
    let probe = Capture::for_pressure();
    assert!(!probe.wait_group);
    assert_eq!(
        probe.pressure_sample(false),
        Some(json!({"active":0,"batches":0,"bytes":0,"refused":false}))
    );
}
