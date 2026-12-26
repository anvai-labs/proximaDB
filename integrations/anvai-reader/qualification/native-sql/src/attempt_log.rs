//! Isolated, single-writer evidence for the qualification host. The caller
//! supplies a private local database file. No client can choose a path.
#[cfg(test)]
mod tests;

use anyhow::{Result, ensure};
use proximadb::query::execution::native_published::{
    AttemptWriteError, NativeAttemptEvent, NativeAttemptLog,
};
use proximadb_runtime::OwnedPortIdentity;
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};
use uuid::Uuid;

// The ID and format apply only to this disposable qualification database.
const APPLICATION_ID: i64 = 0x50584131; // PXA1
const VERSION: i64 = 1;

#[derive(Clone)]
pub(super) struct Journal(
    Arc<Mutex<Connection>>,
    Option<Arc<super::scan_proof::Capture>>,
);

impl Journal {
    pub(super) fn open(path: &Path) -> Result<Self> {
        // SQLite can parse URIs even without SQLITE_OPEN_URI in bundled
        // builds. The caller must supply a literal path on local storage.
        ensure!(
            path.file_name().is_some()
                && path != Path::new(":memory:")
                && !path.as_os_str().as_encoded_bytes().starts_with(b"file:"),
            "expected a journal file"
        );
        let mut db = Connection::open_with_flags(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE | rusqlite::OpenFlags::SQLITE_OPEN_CREATE,
        )?;
        ensure!(
            db.path().is_some_and(|name| !name.is_empty()),
            "journal has no backing file"
        );
        db.busy_timeout(Duration::ZERO)?;
        // Retain the database lock across transactions. Acquire it before
        // declaring any previous writer's unfinished statements incomplete.
        db.execute_batch(
            "PRAGMA locking_mode=EXCLUSIVE; PRAGMA synchronous=FULL; PRAGMA trusted_schema=OFF;",
        )?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Exclusive)?;
        let app: i64 = tx.pragma_query_value(None, "application_id", |r| r.get(0))?;
        let version: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if app == 0 && version == 0 {
            let count: i64 =
                tx.query_row("SELECT count(*) FROM sqlite_schema", [], |r| r.get(0))?;
            ensure!(count == 0, "not an empty attempt journal");
            tx.execute_batch(
                "CREATE TABLE events(
                    seq INTEGER PRIMARY KEY,
                    owner BLOB NOT NULL CHECK(length(owner)=32),
                    attempt BLOB NOT NULL CHECK(length(attempt)=16),
                    step INTEGER NOT NULL CHECK(step IN (0,1)),
                    body TEXT NOT NULL,
                    recorded_at INTEGER NOT NULL DEFAULT(unixepoch()),
                    UNIQUE(attempt, step)
                ) STRICT;",
            )?;
            tx.pragma_update(None, "application_id", APPLICATION_ID)?;
            tx.pragma_update(None, "user_version", VERSION)?;
        } else {
            ensure!(
                app == APPLICATION_ID && version == VERSION,
                "unknown journal format"
            );
        }
        // No upsert or last-writer-wins. A previous owner can never
        // turn this terminal into a successful conversion after recovery.
        tx.execute(
            "INSERT INTO events(owner,attempt,step,body)
             SELECT e.owner,e.attempt,1,? FROM events e WHERE e.step=0
             AND NOT EXISTS(SELECT 1 FROM events t WHERE t.attempt=e.attempt AND t.step=1)",
            [r#"{"event":"incomplete"}"#],
        )?;
        tx.commit()?;
        Ok(Self(Arc::new(Mutex::new(db)), None))
    }

    pub(super) fn with_coverage(mut self) -> Self {
        self.1 = Some(Arc::new(super::scan_proof::Capture::new()));
        self
    }

    pub(super) fn with_pressure(mut self) -> Self {
        self.1 = Some(Arc::new(super::scan_proof::Capture::for_pressure()));
        self
    }

    pub(super) fn with_waiters(mut self) -> Self {
        self.1 = Some(Arc::new(super::scan_proof::Capture::for_waiters()));
        self
    }

    pub(super) fn coverage(&self) -> Option<&Arc<super::scan_proof::Capture>> {
        self.1.as_ref()
    }

    // True only for a newly committed capture slot. An idempotent replay
    // must never acquire cleanup rights over the original caller.
    fn persist(&self, owner: [u8; 32], id: Uuid, event: NativeAttemptEvent) -> Result<bool> {
        let step = i64::from(!matches!(event, NativeAttemptEvent::Started { .. }));
        let body = serde_json::to_string(&event)?;
        let key = id.as_bytes().as_slice();
        let mut db = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("attempt journal poisoned"))?;
        let tx = db.transaction()?;
        let old: Option<(Vec<u8>, String)> = tx
            .query_row(
                "SELECT owner,body FROM events WHERE attempt=? AND step=?",
                params![key, step],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        if let Some((scope, existing)) = old {
            ensure!(
                scope == owner && existing == body,
                "conflicting attempt replay"
            );
        } else {
            if step == 1 {
                let found: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM events WHERE attempt=? AND step=0 AND owner=?)",
                    params![key, owner.as_slice()],
                    |r| r.get(0),
                )?;
                ensure!(found, "no matching attempt");
            }
            ensure!(
                tx.execute(
                    "INSERT INTO events(owner,attempt,step,body) VALUES (?,?,?,?)",
                    params![owner.as_slice(), key, step, body],
                )? == 1,
                "attempt insert failed"
            );
            if let Some(capture) = self.coverage() {
                capture.commit(id, event, tx)?;
                return Ok(step == 0);
            }
        }
        tx.commit()?;
        Ok(false)
    }
}

// If cancellation races a blocking start, Tokio may drop the result
// without polling record again. Keep cleanup armed across that gap.
struct StartHandoff(Option<(Journal, Uuid)>);

impl Drop for StartHandoff {
    fn drop(&mut self) {
        if let Some((journal, id)) = self.0.take() {
            journal.release(id);
        }
    }
}

#[async_trait::async_trait]
impl NativeAttemptLog for Journal {
    fn release(&self, id: Uuid) {
        if let Some(capture) = self.coverage() {
            capture.discard(id);
        }
    }

    async fn record(
        &self,
        who: &OwnedPortIdentity,
        id: Uuid,
        event: NativeAttemptEvent,
    ) -> Result<(), AttemptWriteError> {
        // Bind the private evidence to the complete identity, including
        // absent fields. The digest is pseudonymous, never a grant.
        let scope = serde_json::to_vec(&(
            "native-attempt-v1",
            &who.tenant_id,
            &who.subject,
            who.tenant_stable_id,
            who.auth_class,
        ))
        .map_err(|_| AttemptWriteError)?;
        let owner = Sha256::digest(scope).into();
        let journal = self.clone();
        let mut handoff = tokio::task::spawn_blocking(move || {
            let fresh = journal
                .persist(owner, id, event)
                .map_err(|_| AttemptWriteError)?;
            Ok::<_, AttemptWriteError>(StartHandoff(fresh.then_some((journal, id))))
        })
        .await
        .map_err(|_| AttemptWriteError)??;
        // The dispatcher's Pending now owns any temporary slot.
        handoff.0 = None;
        Ok(())
    }
}
