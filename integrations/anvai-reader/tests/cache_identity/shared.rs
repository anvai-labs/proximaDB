//! One cache and admission owner. Each operator has a separate live grant.
use super::*;
use pgdatalake_core::published_reader::{ReaderIoRuntime, workers::ReaderWorkers};
#[path = "../support/workers.rs"]
mod support;
use proximadb_anvai_reader::ScanCompletion;
use proximadb_execution_contracts::BatchStream;
use std::sync::{atomic::AtomicBool, mpsc};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(15);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Complete,
    Denied,
    Unavailable,
    Interrupted,
    Batches,
    Bytes,
}

impl Outcome {
    pub fn classify(result: &Result<(), VisibleReadError>) -> Self {
        use proximadb_anvai_reader::reader::published_reader::RetainedBatchError;
        match result {
            Ok(()) => Self::Complete,
            Err(VisibleReadError::PermissionDenied(_)) => Self::Denied,
            Err(VisibleReadError::Unavailable(_)) => Self::Unavailable,
            Err(VisibleReadError::Storage(
                pgdatalake_core::storage::StorageError::ReadInterrupted,
            )) => Self::Interrupted,
            Err(VisibleReadError::Resource(RetainedBatchError::LimitExceeded {
                max_batches,
                retained_batches,
                max_bytes,
                retained_bytes,
                requested_bytes,
            })) => {
                assert_eq!(*retained_batches, 1);
                if max_batches == retained_batches {
                    Self::Batches
                } else {
                    assert_eq!(max_bytes, retained_bytes);
                    assert!(*requested_bytes > 0);
                    Self::Bytes
                }
            }
            _ => panic!("unexpected reader outcome"),
        }
    }
}

pub(super) struct Control {
    pub live: Arc<AtomicBool>,
    pub on_open: Option<Box<dyn FnOnce() + Send>>,
    pub finished: mpsc::Sender<Outcome>,
}

struct Read {
    output: BatchStream,
    live: Arc<AtomicBool>,
    completion: ScanCompletion,
    finished: mpsc::Receiver<Outcome>,
    grants: Arc<AtomicUsize>,
    resolutions: Arc<AtomicUsize>,
    meter: S3RequestMeter,
}

impl Read {
    fn check_end(&self, outcome: Outcome) {
        assert_eq!(self.finished.recv_timeout(WAIT).unwrap(), outcome);
        assert_eq!(
            self.completion.get().is_some(),
            outcome == Outcome::Complete
        );
    }

    fn cancel(&mut self) {
        self.output = stream::empty().boxed();
    }

    async fn refuse(&mut self, outcome: Outcome) {
        assert!(self.output.try_next().await.is_err());
        assert!(self.output.next().await.is_none());
        self.check_end(outcome);
    }

    async fn drain(&mut self, expected: &[Option<i64>]) {
        let mut values = Vec::new();
        while let Some(batch) = self.output.try_next().await.unwrap() {
            let scores = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            values.extend(scores.iter());
        }
        self.check_end(Outcome::Complete);
        values.sort_unstable();
        assert_eq!(values, expected);
    }

    // Print only admissions in origin order. Python reconciles each
    // meter against actual requests, including unsuccessful attempts.
    fn account(&self, admission: Option<usize>) {
        assert_eq!(
            self.resolutions.load(Ordering::Relaxed),
            usize::from(admission.is_some())
        );
        assert!(self.grants.load(Ordering::Relaxed) > 0);
        let m = self.meter.snapshot();
        let whole = m.whole_get.attempts();
        let ranges = m.range_get.attempts();
        assert_eq!(whole, m.whole_get.http_2xx);
        assert_eq!(ranges, m.range_get.http_2xx);
        assert_eq!(
            m.head.attempts() + m.list.attempts() + m.other.attempts(),
            0
        );
        let total = whole + ranges;
        if let Some(i) = admission {
            assert!(total > 0);
            println!("meter,{i},{whole},{ranges},0,{total}");
        } else {
            assert_eq!(total, 0);
        }
    }
}

#[test]
#[ignore = "requires cache_identity.py --shared"]
fn competing_grants() {
    check_pair(None);
}

#[test]
#[ignore = "requires cache_identity.py --shared"]
fn hosted_competing_grants() {
    support::host(4, |workers| {
        let runtime =
            ReaderIoRuntime::build(&mut tokio::runtime::Builder::new_current_thread()).unwrap();
        check_pair(Some((workers, &runtime)));
        support::available(workers, 4);
    });
}

type Host<'a> = (&'a ReaderWorkers, &'a ReaderIoRuntime);

fn check_pair(host: Option<Host<'_>>) {
    let cases: Vec<Attempt> =
        serde_json::from_slice(&std::fs::read(cases_file()).unwrap()).unwrap();
    let [case] = cases.as_slice() else {
        panic!("expected one pinned assignment")
    };
    // Calibrate against the actual Arrow backing buffers. Give the second
    // pass a spare batch slot but only enough bytes for the first batch.
    let held = exercise(
        case,
        ReaderAdmission::new(2, 1, 1 << 20),
        Outcome::Batches,
        0,
        host,
    );
    assert_eq!(
        exercise(
            case,
            ReaderAdmission::new(2, 2, held),
            Outcome::Bytes,
            7,
            host
        ),
        held
    );
}

fn exercise(
    case: &Attempt,
    pool: ReaderAdmission,
    limit: Outcome,
    offset: usize,
    host: Option<Host<'_>>,
) -> usize {
    // With no other driver this task cannot run until a reader drives I/O
    // on this specific reactor. A default or ambient runtime cannot pass.
    let marker = host.map(|(_, runtime)| {
        let (send, recv) = mpsc::channel();
        let job = runtime.runtime().spawn(async move {
            send.send(std::thread::current().name().map(String::from))
                .unwrap();
        });
        assert!(recv.try_recv().is_err());
        (recv, job)
    });
    let expected = case.expected.as_deref().unwrap();
    let inventory = InventoryCache::new(1 << 20);
    let cache = ReaderCache::new(1 << 20, 0);
    let start = |on_open, allowed| {
        let live = Arc::new(AtomicBool::new(allowed));
        let (tx, finished) = mpsc::channel();
        let grants = Arc::new(AtomicUsize::new(0));
        let resolutions = Arc::new(AtomicUsize::new(0));
        let meter = S3RequestMeter::default();
        let op = source(
            case.clone(),
            Some(&cache),
            &inventory,
            meter.clone(),
            grants.clone(),
            resolutions.clone(),
            Some(Control {
                live: live.clone(),
                on_open,
                finished: tx,
            }),
        )
        .with_reader_admission(&pool);
        let op = if let Some((workers, runtime)) = host {
            let mut scan = op.with_io_runtime(runtime);
            AnvaiReaderScan::reserve_inputs(std::slice::from_mut(&mut scan), workers).unwrap();
            scan
        } else {
            op
        };
        let completion = op.completion();
        let pipeline = Pipeline::new(vec![Box::new(op)]);
        let output = block_on(pipeline.execute(stream::empty().boxed())).unwrap();
        Read {
            output,
            live,
            completion,
            finished,
            grants,
            resolutions,
            meter,
        }
    };

    // Pause the first worker after metadata admission and before its first
    // batch. No sleeps or assumptions about the relative speed of workers.
    let (opened, entered) = mpsc::channel();
    let (resume, wait) = mpsc::channel();
    let mut pending = start(
        Some(Box::new(move || {
            opened.send(()).unwrap();
            wait.recv_timeout(WAIT).unwrap();
        })),
        true,
    );
    block_on(async { assert!(futures::poll!(pending.output.next()).is_pending()) });
    entered.recv_timeout(WAIT).unwrap();
    if let Some((recv, job)) = marker {
        assert_eq!(
            recv.try_recv().unwrap().as_deref(),
            Some("scan-test-worker")
        );
        block_on(job).unwrap();
    }
    assert_eq!(pool.active_streams(), 1);

    let mut slow = start(None, true);
    let batch = block_on(slow.output.try_next()).unwrap().unwrap();
    let held = batch.column(0).slice(0, 1);
    drop(batch);
    assert_eq!((pool.active_streams(), pool.retained_batches()), (2, 1));
    let mut busy = start(None, true);
    block_on(busy.refuse(Outcome::Unavailable));
    busy.account(None);

    // Cancelling the producer returns its stream permit. A consumer's
    // Arrow slice continues to own the batch permit until the final drop.
    slow.cancel();
    slow.check_end(Outcome::Unavailable);
    assert_eq!(pool.active_streams(), 1);
    let bytes = pool.retained_bytes();
    assert!(bytes > 0);
    let mut pressure = start(None, true);
    block_on(pressure.refuse(limit));
    assert_eq!(pool.retained_batches(), 1);
    drop(held);
    assert_eq!((pool.retained_batches(), pool.retained_bytes()), (0, 0));

    // A healthy sibling drains while the first worker is still parked.
    let mut ready = start(None, true);
    block_on(ready.drain(expected));
    assert_eq!(pool.active_streams(), 1);

    // The loopback origin has sent the headers for its first conditional
    // data GET. Change the grant or drop demand before releasing its body.
    let mut stalled = start(None, true);
    block_on(async { assert!(futures::poll!(stalled.output.next()).is_pending()) });
    let arm = usize::from(limit == Outcome::Bytes);
    let waiting = cases_file().with_file_name(format!("waiting-{arm}"));
    let deadline = std::time::Instant::now() + WAIT;
    // The server can flush headers before the reader has polled them.
    // Require the client to record the status before dropping demand.
    while !waiting.exists() || stalled.meter.snapshot().range_get.in_flight != 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "missing validation response headers"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(pool.active_streams(), 2);
    if limit == Outcome::Batches {
        stalled.live.store(false, Ordering::Release);
    } else {
        stalled.cancel();
        // The pinned reader interrupts the pending network future.
        // Require shutdown before the origin sends the missing byte.
        stalled.check_end(Outcome::Interrupted);
    }
    std::fs::File::create_new(cases_file().with_file_name(format!("release-{arm}"))).unwrap();
    if limit == Outcome::Batches {
        block_on(stalled.refuse(Outcome::Denied));
    }
    assert_eq!(pool.active_streams(), 1);
    assert_eq!((pool.retained_batches(), pool.retained_bytes()), (0, 0));

    let mut revoked = start(None, true);
    assert!(block_on(revoked.output.try_next()).unwrap().is_some());
    let before = revoked.meter.snapshot();
    revoked.live.store(false, Ordering::Release);
    block_on(revoked.refuse(Outcome::Denied));
    assert_eq!(before, revoked.meter.snapshot(), "IO after revocation");
    let mut denied = start(None, false);
    block_on(denied.refuse(Outcome::Denied));
    denied.account(None);
    let mut last = start(None, true);
    block_on(last.drain(expected));
    // The first reader's permit survived the other readers' denials.
    assert_eq!(pool.active_streams(), 1);
    assert!(pending.live.load(Ordering::Acquire));
    pending.cancel();
    resume.send(()).unwrap();
    pending.check_end(Outcome::Unavailable);
    assert_eq!(pool.active_streams(), 0);
    let stats = inventory.stats();
    assert_eq!((stats.fills, stats.hits, stats.invalidations), (1, 6, 0));
    println!(); // Separate the first meter from libtest’s inline test label.
    for (index, read) in [pending, slow, pressure, ready, stalled, revoked, last]
        .iter()
        .enumerate()
    {
        read.account(Some(index + offset));
    }
    assert_eq!(pool.active_streams(), 0);
    assert_eq!((pool.retained_batches(), pool.retained_bytes()), (0, 0));
    bytes
}
