//! Real process loss, with the SQLite commit boundary chosen by a barrier.
use super::*;
use std::{
    io::{Read, Write},
    os::unix::process::ExitStatusExt,
    process::{Child, Command, Stdio},
    time::Instant,
};

const PHASE: &str = "PROXIMADB_TEST_JOURNAL_CRASH_PHASE";
const OTHER: [u8; 32] = [0x33; 32];
const SELECT: Uuid = Uuid::from_u128(1);
const ANALYZE: Uuid = Uuid::from_u128(2);
const SECOND: NativeAttemptEvent = NativeAttemptEvent::Started {
    mode: AttemptMode::Analyze,
};

struct Writer(Child);

impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Writer {
    fn wait_at(&mut self, marker: &Path) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !marker.exists() {
            assert!(
                self.0.try_wait().unwrap().is_none(),
                "writer exited before {marker:?}"
            );
            assert!(Instant::now() < deadline, "writer missed {marker:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn kill_writer(dir: &Path, phase: &str) {
    let mut child = Writer(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "attempt_log::tests::crash::process_loss_fences_the_terminal",
            ])
            .current_dir(dir)
            .env(PHASE, phase)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    child.wait_at(&dir.join("idle"));
    // Check between transactions so a transient lock cannot pass this test.
    let err = Journal::open(&dir.join("audit"))
        .err()
        .expect("second owner entered");
    assert_eq!(
        err.downcast_ref::<rusqlite::Error>()
            .unwrap()
            .sqlite_error_code(),
        Some(rusqlite::ErrorCode::DatabaseBusy)
    );
    child.0.stdin.as_mut().unwrap().write_all(b"1").unwrap();
    child.wait_at(&dir.join(phase));
    child.0.kill().unwrap();
    assert_eq!(child.0.wait().unwrap().signal(), Some(9));
}

type Event = (i64, Vec<u8>, Vec<u8>, i64, String, i64);

fn history(db: &Connection) -> Vec<Event> {
    db.prepare("SELECT seq,owner,attempt,step,body,recorded_at FROM events ORDER BY seq")
        .unwrap()
        .query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn process_loss_fences_the_terminal() {
    if let Some(phase) = std::env::var_os(PHASE) {
        run_writer(phase == "before");
        panic!("writer crossed kill barrier");
    }
    check_recovery("before");
    check_recovery("after");
}

fn check_recovery(phase: &str) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("audit");
    kill_writer(dir.path(), phase);

    // Allow SQLite to roll back a hot journal, without invoking Journal::open.
    let prior = history(&Connection::open(&path).unwrap());
    let committed = phase == "after";
    assert_eq!(prior.len(), if committed { 3 } else { 2 });
    for (pos, (owner, id, step, event)) in [
        (OWNER, SELECT, 0, START),
        (OTHER, ANALYZE, 0, SECOND),
        (OWNER, SELECT, 1, END),
    ]
    .into_iter()
    .take(prior.len())
    .enumerate()
    {
        let row = &prior[pos];
        assert_eq!(row.0, (pos + 1) as i64);
        assert_eq!(row.1, owner);
        assert_eq!(row.2, id.as_bytes());
        assert_eq!(row.3, step);
        assert_eq!(row.4, serde_json::to_string(&event).unwrap());
    }

    let db = Journal::open(&path).unwrap().with_coverage();
    let recovered = history(&db.0.lock().unwrap());
    assert_eq!(&recovered[..prior.len()], &prior);
    assert_eq!(recovered.len(), 4);
    for (owner, id, start) in [(OWNER, SELECT, START), (OTHER, ANALYZE, SECOND)] {
        if id == ANALYZE || !committed {
            assert!(recovered[prior.len()..].iter().any(|row| row.1 == owner
                && row.2 == id.as_bytes()
                && row.3 == 1
                && row.4 == r#"{"event":"incomplete"}"#));
        }
        // A repeated start acknowledges history without acquiring a fresh slot.
        assert!(!db.persist(owner, id, start).unwrap());
        assert!(
            db.coverage()
                .unwrap()
                .attach(source(), scope(id, 1), None)
                .is_err()
        );
        assert!(db.persist(owner, id, DENIAL).is_err());
        assert_eq!(
            db.persist(owner, id, END).is_ok(),
            id == SELECT && committed
        );
        assert!(db.coverage().unwrap().take(id, 1).is_err());
    }
    drop(db);
    let db = Journal::open(&path).unwrap().with_coverage();
    assert_eq!(history(&db.0.lock().unwrap()), recovered);
    let fresh = Uuid::from_u128(3);
    assert!(db.persist(OWNER, fresh, START).unwrap());
    let capture = db.coverage().unwrap();
    capture.attach(source(), scope(fresh, 1), None).unwrap();
    db.persist(OWNER, fresh, END).unwrap();
    capture.take(fresh, 1).unwrap();
    assert!(capture.take(fresh, 1).is_err());
    let final_rows = history(&db.0.lock().unwrap());
    assert_eq!(&final_rows[..4], &recovered);
    assert_eq!(final_rows.len(), 6);
    assert_eq!(
        bodies(&db, fresh),
        [START, END].map(|e| serde_json::to_string(&e).unwrap())
    );
}

fn barrier(name: &str) {
    std::fs::File::create_new(name).unwrap();
    // EOF also terminates a stranded child if the parent goes away.
    std::io::stdin().read_exact(&mut [0]).unwrap();
}

fn run_writer(before: bool) {
    std::fs::File::create_new("audit").unwrap();
    let db = Journal::open(Path::new("audit")).unwrap().with_coverage();
    db.persist(OWNER, SELECT, START).unwrap();
    db.persist(OTHER, ANALYZE, SECOND).unwrap();
    db.coverage()
        .unwrap()
        .attach(source(), scope(SELECT, 1), None)
        .unwrap();
    barrier("idle");
    if before {
        // Install only after both starts committed. SQLite calls the hook
        // synchronously before committing the next write transaction.
        db.0.lock()
            .unwrap()
            .commit_hook(Some(|| {
                barrier("before");
                true // Roll back if the parent unexpectedly releases us.
            }))
            .unwrap();
    }
    db.persist(OWNER, SELECT, END).unwrap();
    barrier("after");
}
