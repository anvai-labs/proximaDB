//! Optional host journal for native execution. These events deliberately
//! exclude SQL, expressions, names, paths, policy details and error text.
//! They describe conversion at the server, never delivery or billable IO.

use super::Actual;
use crate::datafusion::native_tiles::FilterBindingCounts;
use proximadb_runtime::OwnedPortIdentity;
use serde::Serialize;
use uuid::Uuid;

/// A plan-only request is not an execution attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptMode {
    /// Direct SELECT.
    Select,
    /// SELECT inside EXPLAIN ANALYZE.
    Analyze,
}

/// Boundary at which execution stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptStage {
    /// Enrollment, live grant or schema check.
    Binding,
    /// Native lowering, preparation or inspection.
    Planning,
    /// Physical execution including reader streams.
    Execution,
    /// Conversion into the server's relational result.
    Conversion,
}

/// Small allowlist. Do not store a diagnostic or guess from its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptFailure {
    /// No live grant.
    Denied,
    /// Snapshot generation mismatch.
    Stale,
    /// Cancelled, including a host signal.
    Cancelled,
    /// Statement memory or output limit.
    Budget,
    /// All remaining failures, including unavailable input or SQL errors.
    Other,
}

impl AttemptFailure {
    // These are the dispatcher's own typed errors rendered at the native
    // boundary. Never inspect the SQL or an arbitrary substring.
    fn classify(error: &str) -> Self {
        if error == super::super::engine::ExecutionError::Cancelled.to_string() {
            return Self::Cancelled;
        }
        match error.split_once(": ").map(|(state, _)| state) {
            Some("42501") => Self::Denied,
            Some("55000") => Self::Stale,
            Some("57014") => Self::Cancelled,
            Some("53200") => Self::Budget,
            _ => Self::Other,
        }
    }
}

/// An attempt has a start and at most one terminal record. A missing
/// terminal remains unknown even if the server restarts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum NativeAttemptEvent {
    /// Acknowledged before the first published input is bound.
    Started {
        /// Statement kind.
        mode: AttemptMode,
    },
    /// Successful server-side conversion. No client acknowledgment is implied.
    Converted {
        /// Rows in the result.
        rows: usize,
        /// Reader streams opened.
        scans: usize,
        /// Binding outcomes for the subset of opened streams offered a hint.
        filter_bindings: FilterBindingCounts,
        /// Rows delivered to the engine before SQL residuals.
        rows_read: usize,
        /// Peak native reservations, excluding reader-owned buffers.
        peak_reserved: usize,
        /// Engine execution plus conversion. Excludes journal IO.
        elapsed_us: u128,
    },
    /// Terminal refusal or execution failure without diagnostics.
    Failed {
        /// Last entered boundary.
        stage: AttemptStage,
        /// Classified failure.
        reason: AttemptFailure,
    },
}

/// A required event was not acknowledged. Never include backend diagnostics.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("58030: native attempt journal unavailable")]
pub struct AttemptWriteError;

/// A trusted host opts into durable execution evidence per server.
/// Scope each random ID to the authenticated principal and tenant. Persist
/// before returning success. Reject a conflicting replay and acknowledge
/// identical retries without duplicating events. A dropped future can leave
/// an unmatched start. Reconcile it as incomplete after fencing the writer.
/// Never infer successful delivery, grant access, or issue a provider charge.
#[async_trait::async_trait]
pub trait NativeAttemptLog: Send + Sync {
    /// Release temporary host state after the callback, error or cancellation.
    /// This synchronous hook must leave durable events unchanged.
    fn release(&self, _id: Uuid) {}

    /// The identity is for private scoping only, never public serialization.
    async fn record(
        &self,
        identity: &OwnedPortIdentity,
        id: Uuid,
        event: NativeAttemptEvent,
    ) -> Result<(), AttemptWriteError>;
}

pub(super) struct Pending<'a> {
    sink: &'a dyn NativeAttemptLog,
    identity: &'a OwnedPortIdentity,
    id: Uuid,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.sink.release(self.id);
    }
}

impl<'a> Pending<'a> {
    pub(super) fn id(&self) -> Uuid {
        self.id
    }

    pub(super) async fn begin(
        sink: &'a dyn NativeAttemptLog,
        identity: &'a OwnedPortIdentity,
        mode: AttemptMode,
    ) -> Result<Self, String> {
        let id = Uuid::new_v4();
        sink.record(identity, id, NativeAttemptEvent::Started { mode })
            .await
            .map_err(|e| e.to_string())?;
        Ok(Self { sink, identity, id })
    }

    pub(super) async fn finish(
        &self,
        stage: AttemptStage,
        outcome: Result<&Actual, &str>,
    ) -> Result<Uuid, String> {
        let event = match outcome {
            Ok(actual) => NativeAttemptEvent::Converted {
                rows: actual.rows,
                scans: actual.receipt.scans,
                filter_bindings: actual.receipt.filter_bindings,
                rows_read: actual.receipt.rows_read,
                peak_reserved: actual.receipt.peak_reserved,
                elapsed_us: actual.elapsed_us,
            },
            Err(error) => NativeAttemptEvent::Failed {
                stage,
                reason: AttemptFailure::classify(error),
            },
        };
        self.sink
            .record(self.identity, self.id, event)
            .await
            .map_err(|e| e.to_string())?;
        Ok(self.id)
    }
}
