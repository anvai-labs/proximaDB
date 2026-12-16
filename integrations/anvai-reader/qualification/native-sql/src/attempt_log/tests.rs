use super::*;
use proximadb::query::execution::native_published::{AttemptFailure, AttemptMode, AttemptStage};
use tempfile::tempdir;

const OWNER: [u8; 32] = [0x55; 32];
const START: NativeAttemptEvent = NativeAttemptEvent::Started {
    mode: AttemptMode::Select,
};
const END: NativeAttemptEvent = NativeAttemptEvent::Converted {
    rows: 4,
    scans: 1,
    filter_bindings: proximadb::datafusion::native_tiles::FilterBindingCounts {
        bound: 1,
        declined: 0,
        unreported: 0,
    },
    rows_read: 12,
    peak_reserved: 1024,
    elapsed_us: 10,
};
const DENIAL: NativeAttemptEvent = NativeAttemptEvent::Failed {
    stage: AttemptStage::Binding,
    reason: AttemptFailure::Denied,
};

fn bodies(db: &Journal, id: Uuid) -> Vec<String> {
    db.0.lock()
        .unwrap()
        .prepare("SELECT body FROM events WHERE attempt = ? ORDER BY seq")
        .unwrap()
        .query_map([id.as_bytes().as_slice()], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn duplicate_late_conflicting_and_foreign_events_never_overwrite_history() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("journal.db");
    let id = Uuid::from_u128(42);
    let db = Journal::open(&path).unwrap();
    assert!(db.persist(OWNER, id, END).is_err());
    assert!(bodies(&db, id).is_empty());
    db.persist(OWNER, id, START).unwrap();
    db.persist(OWNER, id, START).unwrap();
    for event in [START, END] {
        assert!(db.persist([2; 32], id, event).is_err());
    }
    assert!(
        db.persist(
            OWNER,
            id,
            NativeAttemptEvent::Started {
                mode: AttemptMode::Analyze
            }
        )
        .is_err()
    );
    db.persist(OWNER, id, END).unwrap();
    drop(db);
    let db = Journal::open(&path).unwrap();
    db.persist(OWNER, id, END).unwrap();
    db.persist(OWNER, id, START).unwrap();
    assert!(db.persist(OWNER, id, DENIAL).is_err());
    assert_eq!(
        bodies(&db, id),
        [START, END].map(|e| serde_json::to_string(&e).unwrap())
    );
}

#[test]
fn only_a_fenced_restart_reconciles_an_abandoned_attempt() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("journal.db");
    let id = Uuid::from_u128(2);
    let db = Journal::open(&path).unwrap();
    db.persist(OWNER, id, START).unwrap();
    assert!(Journal::open(&path).is_err());
    assert_eq!(bodies(&db, id).len(), 1);
    drop(db);
    for _ in 0..2 {
        let db = Journal::open(&path).unwrap();
        assert!(db.persist(OWNER, id, END).is_err());
        let history = bodies(&db, id);
        assert_eq!(history.len(), 2);
        assert_eq!(history[1], r#"{"event":"incomplete"}"#);
    }
}

#[test]
fn future_or_unrelated_database_is_never_adopted() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("other.db");
    let db = Connection::open(&path).unwrap();
    db.execute_batch("CREATE TABLE unrelated(id);").unwrap();
    drop(db);
    assert!(Journal::open(&path).is_err());
    let path = dir.path().join("future.db");
    let db = Journal::open(&path).unwrap();
    db.0.lock()
        .unwrap()
        .execute_batch("PRAGMA user_version=9001;")
        .unwrap();
    drop(db);
    assert!(Journal::open(&path).is_err());
}

#[test]
fn aborted_terminal_write_cannot_be_recovered_as_success() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("journal.db");
    let db = Journal::open(&path).unwrap();
    let id = Uuid::from_u128(51);
    db.persist(OWNER, id, START).unwrap();
    db.0.lock()
        .unwrap()
        .execute_batch(
            "CREATE TEMP TRIGGER abort_terminal BEFORE INSERT ON events
         WHEN NEW.step = 1 BEGIN SELECT RAISE(ABORT,'no space'); END;",
        )
        .unwrap();
    assert!(db.persist(OWNER, id, END).is_err());
    assert_eq!(bodies(&db, id).len(), 1);
    drop(db);
    let db = Journal::open(&path).unwrap();
    assert_eq!(bodies(&db, id)[1], r#"{"event":"incomplete"}"#);
}

#[test]
fn concurrent_completions_have_one_winner() {
    let dir = tempdir().unwrap();
    let db = Journal::open(&dir.path().join("journal.db")).unwrap();
    let id = Uuid::from_u128(91);
    db.persist(OWNER, id, START).unwrap();
    let (left, right) = std::thread::scope(|s| {
        let a = s.spawn(|| db.persist(OWNER, id, END));
        let b = s.spawn(|| db.persist(OWNER, id, DENIAL));
        (a.join().unwrap(), b.join().unwrap())
    });
    assert_ne!(left.is_ok(), right.is_ok());
    assert_eq!(bodies(&db, id).len(), 2);
}

#[tokio::test]
async fn a_terminal_cannot_cross_the_original_identity_scope() {
    let dir = tempdir().unwrap();
    let db = Journal::open(&dir.path().join("journal.db")).unwrap();
    let id = Uuid::from_u128(23);
    let who = OwnedPortIdentity {
        tenant_id: Some("owner".into()),
        subject: Some("subject".into()),
        tenant_stable_id: Some(7),
        ..Default::default()
    };
    db.record(&who, id, START).await.unwrap();
    for other in [
        OwnedPortIdentity {
            tenant_id: Some("another".into()),
            ..who.clone()
        },
        OwnedPortIdentity {
            subject: None,
            ..who.clone()
        },
        OwnedPortIdentity {
            tenant_stable_id: Some(8),
            ..who.clone()
        },
    ] {
        assert!(db.record(&other, id, END).await.is_err());
    }
    db.record(&who, id, END).await.unwrap();
    assert_eq!(bodies(&db, id).len(), 2);
}

#[test]
fn journal_requires_a_literal_persistent_file() {
    for name in ["", ":memory:", "file::memory:", "file:attempts?mode=memory"] {
        assert!(Journal::open(Path::new(name)).is_err(), "{name}");
    }
}

use proximadb::datafusion::native_tiles::ScanExecution;
use proximadb_anvai_reader::AnvaiReaderScan;

fn source() -> AnvaiReaderScan {
    use arrow_schema::{DataType, Field, Schema};
    AnvaiReaderScan::new(
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)])),
        1,
        8,
        |_| unreachable!(),
    )
    .unwrap()
}

fn scope(attempt_id: Uuid, opening: usize) -> ScanExecution {
    ScanExecution {
        attempt_id,
        opening,
    }
}

#[test]
fn coverage_bounds_attempts_and_discards_only_the_failed_one() {
    let dir = tempdir().unwrap();
    let db = Journal::open(&dir.path().join("audit"))
        .unwrap()
        .with_coverage();
    let capture = db.coverage().unwrap();
    let first = Uuid::from_u128(1);
    let next = Uuid::from_u128(2);
    let third = Uuid::from_u128(3);
    assert!(capture.attach(source(), scope(first, 1), None).is_err());
    db.persist(OWNER, first, START).unwrap();
    db.persist(OWNER, next, START).unwrap();
    assert!(db.persist(OWNER, third, START).is_err());
    assert!(bodies(&db, third).is_empty());
    capture.attach(source(), scope(next, 1), None).unwrap();
    capture.attach(source(), scope(first, 2), None).unwrap();
    // Equal count with an opening missing is still a mismatch.
    assert!(db.persist(OWNER, first, END).is_err());
    capture.attach(source(), scope(first, 1), None).unwrap();
    for opening in [0, 1, 3] {
        assert!(
            capture
                .attach(source(), scope(first, opening), None)
                .is_err()
        );
    }
    assert!(db.persist(OWNER, first, END).is_err());
    assert_eq!(bodies(&db, first).len(), 1);
    assert!(capture.take(first, 2).is_err());
    db.persist(OWNER, first, DENIAL).unwrap();
    db.persist(OWNER, third, START).unwrap();
    for event in [START, END, START, END] {
        assert!(!db.persist(OWNER, next, event).unwrap());
    }
    assert!(capture.attach(source(), scope(next, 2), None).is_err());
    assert!(capture.take(first, 1).is_err());
    assert!(capture.take(next, 0).is_err());
    assert_eq!(capture.take(next, 1).unwrap(), serde_json::json!([null]));
    assert!(capture.take(next, 1).is_err());

    assert!(capture.attach(source(), scope(third, 1), Some(0)).is_err());
    capture.attach(source(), scope(third, 2), Some(7)).unwrap();
    assert!(capture.attach(source(), scope(third, 1), Some(7)).is_err());
    capture.attach(source(), scope(third, 1), Some(8)).unwrap();
    let NativeAttemptEvent::Converted {
        rows,
        filter_bindings,
        rows_read,
        peak_reserved,
        elapsed_us,
        ..
    } = END
    else {
        unreachable!()
    };
    db.persist(
        OWNER,
        third,
        NativeAttemptEvent::Converted {
            rows,
            scans: 2,
            filter_bindings,
            rows_read,
            peak_reserved,
            elapsed_us,
        },
    )
    .unwrap();
    assert_eq!(
        capture.take(third, 2).unwrap(),
        serde_json::json!([
        {"run":8, "eof":null}, {"run":7, "eof":null}])
    );
}

#[test]
fn overlapping_identical_statements_keep_separate_evidence() {
    let dir = tempdir().unwrap();
    let db = Journal::open(&dir.path().join("audit"))
        .unwrap()
        .with_coverage();
    let capture = db.coverage().unwrap();
    let a = Uuid::from_u128(1);
    let b = Uuid::from_u128(2);
    db.persist(OWNER, a, START).unwrap();
    db.persist(OWNER, b, START).unwrap();
    capture.attach(source(), scope(a, 1), Some(11)).unwrap();
    assert!(capture.attach(source(), scope(b, 1), Some(11)).is_err());
    capture.attach(source(), scope(b, 1), Some(12)).unwrap();
    db.persist(OWNER, b, END).unwrap();
    db.persist(OWNER, a, END).unwrap();
    for (id, run) in [(a, 11), (b, 12)] {
        assert_eq!(
            capture.take(id, 1).unwrap(),
            serde_json::json!([{"run":run, "eof":null}])
        );
        assert!(capture.take(id, 1).is_err());
    }
}

#[test]
fn abandoned_handoff_and_cancelled_callback_release_only_volatile_state() {
    let dir = tempdir().unwrap();
    let db = Journal::open(&dir.path().join("audit"))
        .unwrap()
        .with_coverage();
    let capture = db.coverage().unwrap();
    let [a, b, c, d] = [1, 2, 3, 4].map(Uuid::from_u128);
    assert!(db.persist([3; 32], b, START).unwrap());
    // Block the actual SQLite write, poll record until spawn_blocking
    // hands it off, then cancel before the worker can return its slot.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    {
        let _guard = runtime.enter();
        let _lock = db.0.lock().unwrap();
        let who = OwnedPortIdentity::default();
        let mut write = db.record(&who, a, START);
        assert!(
            write
                .as_mut()
                .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
                .is_pending()
        );
    }
    runtime.shutdown_timeout(Duration::from_secs(5));
    assert_eq!(bodies(&db, a).len(), 1);
    capture.attach(source(), scope(b, 1), None).unwrap();
    assert!(db.persist(OWNER, c, START).unwrap());
    assert!(capture.attach(source(), scope(a, 1), None).is_err());
    db.persist([3; 32], b, END).unwrap();
    assert!(db.persist(OWNER, d, START).is_err());
    db.release(b);
    assert!(capture.take(b, 1).is_err());
    assert!(db.persist(OWNER, d, START).unwrap());
    assert_eq!(bodies(&db, a).len(), 1);
    assert_eq!(bodies(&db, b).len(), 2);
    capture.attach(source(), scope(c, 1), None).unwrap();
    db.persist(OWNER, c, END).unwrap();
    capture.take(c, 1).unwrap();
}

#[cfg(unix)]
mod crash;

#[test]
fn waiter_capture_rejects_fifth_start_and_recycles_a_retired_attempt() {
    let dir = tempdir().unwrap();
    let db = Journal::open(&dir.path().join("audit"))
        .unwrap()
        .with_waiters();
    for n in 1..=4 {
        db.persist(OWNER, Uuid::from_u128(n), START).unwrap();
    }
    let fifth = Uuid::from_u128(5);
    assert!(db.persist(OWNER, fifth, START).is_err());
    assert!(bodies(&db, fifth).is_empty());
    db.persist(OWNER, Uuid::from_u128(3), DENIAL).unwrap();
    db.persist(OWNER, fifth, START).unwrap();
    assert!(db.coverage().unwrap().waiting_group().is_none());
}
