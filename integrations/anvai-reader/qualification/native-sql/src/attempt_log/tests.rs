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
