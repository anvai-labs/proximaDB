// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Execute DML statements as ONE atomic unit (ADR-095 D3, TD-PGOLTP-1).
//!
//! The single implementation behind every pgwire transaction: an explicit one,
//! and the implicit unit of a simple Query message or a Sync group — a lone
//! statement is a unit of one, so a cascading DELETE's child and parent rows
//! land in the same WAL group frame:
//!
//! 1. each statement first takes the op-locks of every table it touches (+
//!    cascade closure) under a bounded wait ([`LockWait`]), then reads;
//! 2. run the statements through the unchanged [`DmlService`], forked onto a
//!    [`StagingTableRecordStore`] — writes are captured, reads see them;
//! 3. make the captured writes durable with one [`TableRecordStore::commit_atomic`]
//!    in its own task (cancellation cannot split the append from the apply);
//! 4. apply the statistics the statements queued, only if step 3 succeeded.
//!
//! Any failure before step 3 leaves nothing durable. A write that cannot stage
//! takes the same locks under the same wait and then runs on the real store
//! ([`LockedDirectWrite`]). Errors are typed so each
//! wire surface maps them to its own status codes.

use std::collections::HashSet;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use futures::future::BoxFuture;

use crate::observability::io_trace;
use crate::query::cache::invalidation_coordinator::CacheInvalidationCoordinator;
use crate::query::cache::olap::{enabled_olap_cache_coordinator, invalidate_olap_dependency};
use crate::services::canonical_wal::{WalAppendIndeterminate, WalAppenderPoisoned};
use crate::services::dml::{
    DmlResult, DmlService, DmlStatement, LockedTableDefinition, ReturningItem, TxnLockScope,
};
use crate::services::txn_staging::{
    AtomicCommitUnsupported, CommitOutcomeUnknown, StagingTableRecordStore,
    TxnSerializationConflict,
};
use crate::storage::tenant::context::TenantContext;

/// One statement of an atomic unit.
#[derive(Debug, Clone)]
pub struct AtomicStatement {
    pub statement: DmlStatement,
    pub tenant: Option<TenantContext>,
    /// The table the statement writes (resolved in `tenant`'s scope).
    pub table: String,
    /// The statement's `RETURNING` list (empty when it has none). When set,
    /// the statement's [`DmlResult`] carries the rows the clause describes
    /// ([`DmlResult::returned_records`]).
    pub returning: Vec<ReturningItem>,
}

impl AtomicStatement {
    pub fn new(
        statement: DmlStatement,
        tenant: Option<TenantContext>,
        table: impl Into<String>,
    ) -> Self {
        Self {
            statement,
            tenant,
            table: table.into(),
            returning: Vec::new(),
        }
    }

    /// The same statement with a `RETURNING` list.
    pub fn with_returning(mut self, returning: Vec<ReturningItem>) -> Self {
        self.returning = returning;
        self
    }
}

/// Why an atomic unit did not commit. Only [`AtomicTxnError::OutcomeUnknown`]
/// can have made anything durable.
#[derive(Debug)]
pub enum AtomicTxnError {
    /// The `oltp-integrity` key store keeps claims in a second log, so the unit
    /// cannot be atomic yet (TD-PGOLTP-3). Nothing was committed.
    Unsupported(String),
    /// The unit's staged writes would exceed the in-memory bound. Nothing was
    /// committed. SQLSTATE 54000.
    LimitExceeded(String),
    /// Resolving tables or taking locks failed. Nothing was committed.
    Setup(anyhow::Error),
    /// A statement of a connection-driven unit names a table whose lock the
    /// unit did not hold, and it did not become available within the bounded
    /// wait (two units growing into each other would otherwise wait forever).
    /// Nothing was committed. SQLSTATE 55P03, as a `lock_timeout` in PostgreSQL.
    LockNotAvailable { tables: Vec<String> },
    /// The client closed its connection while the statement waited for a table
    /// lock. Nothing was committed.
    ClientGone,
    /// A cancel request came while the statement waited for a table lock.
    /// Nothing was committed. SQLSTATE 57014.
    Cancelled,
    /// Statement `index` (0-based) failed while staging. Nothing was committed.
    /// The error is the statement's own (constraint violations keep their type).
    Statement { index: usize, error: anyhow::Error },
    /// Statement `index` exceeded the statement timeout. Nothing was committed.
    Timeout { index: usize },
    /// Current state changed under the unit (40001). Nothing was committed.
    SerializationConflict(anyhow::Error),
    /// The commit may or may not be durable; the store/appender is poisoned.
    /// `written_tables` are the tables the unit would have written (callers
    /// invalidate their caches, since the write may have landed).
    OutcomeUnknown {
        reason: String,
        written_tables: Vec<String>,
    },
    /// Any other commit failure before the durable append. Nothing was committed.
    Commit(anyhow::Error),
}

impl AtomicTxnError {
    /// Whether the unit may have been made durable (callers must not report
    /// "nothing was committed" and should invalidate caches).
    pub fn maybe_durable(&self) -> bool {
        matches!(self, Self::OutcomeUnknown { .. })
    }

    /// Tables whose caches must be invalidated after a maybe-durable failure.
    pub fn maybe_written_tables(&self) -> &[String] {
        match self {
            Self::OutcomeUnknown { written_tables, .. } => written_tables,
            _ => &[],
        }
    }

    /// The PostgreSQL SQLSTATE for this failure. `fallback` is used for a
    /// statement error without a typed constraint violation and for setup /
    /// commit failures — the caller knows whether a transaction block exists
    /// (COMMIT passes 25P02; an autocommit statement must not claim one).
    pub fn sqlstate(&self, fallback: &'static str) -> &'static str {
        let statement_fallback = fallback;
        match self {
            Self::Unsupported(_) => "0A000",
            Self::LimitExceeded(_) => "54000",
            // Refused before anything was durable, and retryable.
            Self::Commit(error)
                if caused_by::<crate::services::record_spill::SpillBacklogFull>(error) =>
            {
                "53000"
            }
            Self::LockNotAvailable { .. } => "55P03",
            Self::ClientGone => "08006",
            Self::Setup(_) | Self::Commit(_) => fallback,
            Self::Statement { error, .. } => {
                proximadb_catalog::relational::find_relational_constraint_violation(error)
                    .map(|violation| violation.sqlstate())
                    .unwrap_or(statement_fallback)
            }
            Self::Timeout { .. } | Self::Cancelled => "57014",
            Self::SerializationConflict(_) => "40001",
            Self::OutcomeUnknown { .. } => "08007",
        }
    }

    /// Client-facing message. It speaks of the statement or its transaction only: a
    /// message of several statements may have committed an earlier one.
    pub fn message(&self) -> String {
        match self {
            Self::Unsupported(reason) | Self::LimitExceeded(reason) => {
                format!("{reason}; the transaction was not committed")
            }
            Self::Setup(error) => format!("{error:#}; the transaction was not committed"),
            Self::LockNotAvailable { tables } => format!(
                "lock not available on {}: a transaction that has written it is still open \
                 (canceling statement due to lock timeout); the statement was not applied",
                tables.join(", ")
            ),
            Self::ClientGone => {
                "the client closed the connection while the statement waited for a lock; \
                 the statement was not applied"
                    .to_string()
            }
            Self::Cancelled => {
                "canceling statement due to user request; the statement was not applied".to_string()
            }
            Self::Statement { index, error } => {
                format!(
                    "statement {} failed: {error:#}; the transaction was not committed",
                    index + 1
                )
            }
            Self::Timeout { index } => format!(
                "canceling statement {} due to statement timeout; the statement was not applied",
                index + 1
            ),
            Self::SerializationConflict(error) => {
                format!("{error:#}; the transaction was not committed")
            }
            Self::OutcomeUnknown { reason, .. } => reason.clone(),
            Self::Commit(error) => {
                format!("transaction commit failed: {error:#}; the transaction was not committed")
            }
        }
    }
}

fn caused_by<E: std::error::Error + Send + Sync + 'static>(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.downcast_ref::<E>().is_some())
}

pub(crate) fn is_commit_outcome_unknown(error: &anyhow::Error) -> bool {
    caused_by::<CommitOutcomeUnknown>(error) || caused_by::<WalAppendIndeterminate>(error)
}

fn classify_commit_error(error: anyhow::Error, written_tables: &[String]) -> AtomicTxnError {
    // A poisoned appender refused BEFORE writing: nothing from this unit landed.
    if caused_by::<WalAppenderPoisoned>(&error) {
        AtomicTxnError::Commit(error)
    } else if is_commit_outcome_unknown(&error) {
        AtomicTxnError::OutcomeUnknown {
            reason: format!("{error:#}"),
            written_tables: written_tables.to_vec(),
        }
    } else if caused_by::<TxnSerializationConflict>(&error) {
        AtomicTxnError::SerializationConflict(error)
    } else if caused_by::<AtomicCommitUnsupported>(&error) {
        AtomicTxnError::Unsupported(format!("{error:#}"))
    } else {
        AtomicTxnError::Commit(error)
    }
}

/// The op-lock set `statements` need: each target, plus the ON DELETE cascade
/// closure for DELETEs and the referencing children for an UPDATE / UPSERT
/// that writes a UNIQUE column (TD-RELIDEQ-2).
pub async fn lock_set_for(
    dml: &DmlService,
    statements: &[AtomicStatement],
) -> anyhow::Result<std::collections::HashSet<crate::catalog::TableIdentifier>> {
    let tables: Vec<(String, Option<TenantContext>, TxnLockScope)> = statements
        .iter()
        .map(|s| {
            (
                s.table.clone(),
                s.tenant.clone(),
                TxnLockScope::for_statement(&s.statement),
            )
        })
        .collect();
    dml.transaction_op_lock_set(&tables).await
}

/// Run `statements` as one atomic unit.
#[cfg(test)]
pub(crate) async fn execute_atomically(
    dml: &Arc<DmlService>,
    statements: &[AtomicStatement],
) -> Result<(), AtomicTxnError> {
    let mut txn = StagedDmlTransaction::begin_lazy(dml)?;
    for statement in statements {
        txn = txn.execute(statement, LockWait::default()).await?.0;
    }
    txn.commit().await.map(drop)
}

/// How long a statement waits for its table locks unless the session sets a
/// `lock_timeout` (ms) above zero: two units that grow into each other's tables
/// can wait on each other forever (a cycle PostgreSQL's detector breaks with
/// 40P01), so the wait is bounded and its expiry is 55P03, as a `lock_timeout`.
pub const CONNECTION_LOCK_WAIT: Duration = Duration::from_secs(10);

/// One statement's wait for its table locks, and what ends it: the lock
/// timeout (55P03), a shorter statement timeout (57014), a cancel request
/// (57014), or the client closing its connection — a statement nobody can be
/// answered about must not be applied once the lock comes.
pub struct LockWait<'a> {
    pub lock_timeout: Duration,
    /// Covers the wait and then the staged statement's run.
    pub statement_timeout: Option<Duration>,
    /// Completes when the client has closed its connection.
    pub client_gone: BoxFuture<'a, ()>,
    /// Completes when the client has asked to cancel the statement.
    pub cancelled: BoxFuture<'a, ()>,
}

impl Default for LockWait<'_> {
    fn default() -> Self {
        Self {
            lock_timeout: CONNECTION_LOCK_WAIT,
            statement_timeout: None,
            client_gone: futures::future::pending().boxed(),
            cancelled: futures::future::pending().boxed(),
        }
    }
}

impl LockWait<'_> {
    /// Acquire the locks of `tables`, in the registry's sorted order. A lock
    /// that is free is taken whatever the timeouts say. `index` is the
    /// statement's place in its unit.
    pub async fn acquire(
        self,
        dml: &DmlService,
        tables: &HashSet<crate::catalog::TableIdentifier>,
        index: usize,
    ) -> Result<Vec<tokio::sync::OwnedSemaphorePermit>, AtomicTxnError> {
        let statement_ends_it = self
            .statement_timeout
            .filter(|timeout| *timeout <= self.lock_timeout);
        tokio::select! {
            biased;
            permits = dml.acquire_transaction_op_locks(tables) => {
                permits.map_err(AtomicTxnError::Setup)
            }
            () = self.client_gone => Err(AtomicTxnError::ClientGone),
            () = self.cancelled => Err(AtomicTxnError::Cancelled),
            () = tokio::time::sleep(statement_ends_it.unwrap_or(self.lock_timeout)) => {
                if statement_ends_it.is_some() {
                    return Err(AtomicTxnError::Timeout { index });
                }
                let mut names: Vec<String> =
                    tables.iter().map(|table| table.name.clone()).collect();
                names.sort();
                Err(AtomicTxnError::LockNotAvailable { tables: names })
            }
        }
    }
}

/// A write that cannot stage (TRUNCATE, `EXPLAIN ANALYZE` of a write, INSERT …
/// SELECT, a table whose record store has no atomic commit): it holds its table
/// locks before it reads anything, under the same bounded wait as a staged
/// statement, and then runs on the real store. Once it runs it is not cancelled:
/// part of it may be durable.
pub struct LockedDirectWrite {
    service: Arc<DmlService>,
    _permits: Vec<tokio::sync::OwnedSemaphorePermit>,
}

impl LockedDirectWrite {
    pub async fn begin(
        dml: &Arc<DmlService>,
        tables: HashSet<crate::catalog::TableIdentifier>,
        wait: LockWait<'_>,
    ) -> Result<Self, AtomicTxnError> {
        let permits = wait.acquire(dml, &tables, 0).await?;
        Ok(Self {
            service: Arc::new(dml.holding_op_locks(tables)),
            _permits: permits,
        })
    }

    /// Run the write on the service that holds the locks. This is the only way to
    /// it, so that every direct write reports its outcome alike: one whose log
    /// record may or may not be durable is `OutcomeUnknown` for `tables`, never the
    /// statement's own error, which a client may retry.
    pub async fn run<T, F>(
        &self,
        tables: &[String],
        write: impl FnOnce(Arc<DmlService>) -> F,
    ) -> Result<T, AtomicTxnError>
    where
        F: std::future::Future<Output = anyhow::Result<T>>,
    {
        write(self.service.clone()).await.map_err(|error| {
            if caused_by::<WalAppenderPoisoned>(&error) || is_commit_outcome_unknown(&error) {
                classify_commit_error(error, tables)
            } else {
                AtomicTxnError::Statement { index: 0, error }
            }
        })
    }
}

/// Owns the DML transaction's private record overlay, deferred effects and
/// table locks. Only committing this value can make its writes durable.
///
/// A connection drives its statements one at a time: each [`Self::execute`]
/// acquires the locks its statement needs and the unit does not hold yet
/// ([`LockWait`] bounds that wait). Reads inside the unit go through
/// [`Self::read_service`].
pub struct StagedDmlTransaction {
    dml: Arc<DmlService>,
    fork: Arc<DmlService>,
    staging: Arc<StagingTableRecordStore>,
    permits: Vec<tokio::sync::OwnedSemaphorePermit>,
    /// The tables `permits` cover.
    held: std::collections::HashSet<crate::catalog::TableIdentifier>,
    /// The definition each lazily locked table had when its lock was taken:
    /// [`Self::commit`] refuses when one was dropped, recreated or altered.
    definitions: Vec<LockedTableDefinition>,
    cache: Option<Arc<CacheInvalidationCoordinator>>,
    cache_targets: HashSet<(String, String)>,
    executed: usize,
}

impl StagedDmlTransaction {
    /// Open a unit holding no table lock yet: it learns its tables one
    /// statement at a time.
    pub fn begin_lazy(dml: &Arc<DmlService>) -> Result<Self, AtomicTxnError> {
        if dml.has_conditional_key_store() {
            return Err(AtomicTxnError::Unsupported(
                "atomic commit is not supported with the oltp-integrity key store yet (TD-PGOLTP-3)"
                    .to_string(),
            ));
        }
        let staging = Arc::new(StagingTableRecordStore::new(dml.record_store()));
        let fork = Arc::new(dml.fork_for_transaction(staging.clone(), Default::default()));
        Ok(Self {
            dml: dml.clone(),
            fork,
            staging,
            permits: Vec::new(),
            held: Default::default(),
            definitions: Vec::new(),
            cache: enabled_olap_cache_coordinator(),
            cache_targets: HashSet::new(),
            executed: 0,
        })
    }

    /// The service a read inside this unit goes through: the base service's
    /// catalog and policies over the staged view, so the unit's own writes
    /// are visible to it and to nothing else.
    pub fn read_service(&self) -> Arc<DmlService> {
        self.fork.clone()
    }

    /// The memory the unit's staged writes hold
    /// ([`StagingTableRecordStore::staged_bytes`]).
    pub fn staged_bytes(&self) -> usize {
        self.staging.staged_bytes()
    }

    /// Discard the unit: nothing was durable, and dropping it releases the
    /// table locks and the DML lease guards its statements retained.
    pub fn abort(self) {
        drop(self);
    }

    /// Acquire the locks `statement` needs that the unit does not hold yet,
    /// and re-fork over the grown set. The new subset is taken in the
    /// registry's sorted order; a unit already holding other tables' locks
    /// can still cycle with another, hence the bound.
    async fn acquire_missing_locks(
        &mut self,
        statement: &AtomicStatement,
        wait: LockWait<'_>,
    ) -> Result<(), AtomicTxnError> {
        let needed = lock_set_for(&self.dml, std::slice::from_ref(statement))
            .await
            .map_err(AtomicTxnError::Setup)?;
        let missing: std::collections::HashSet<crate::catalog::TableIdentifier> = needed
            .iter()
            .filter(|table| !self.held.contains(*table))
            .cloned()
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let permits = wait.acquire(&self.dml, &missing, self.executed).await?;
        self.definitions.extend(
            self.dml
                .locked_table_definitions(&statement.table, statement.tenant.as_ref(), &missing)
                .await
                .map_err(|error| AtomicTxnError::Statement {
                    index: self.executed,
                    error,
                })?,
        );
        self.permits.extend(permits);
        self.held.extend(missing);
        let fork = Arc::new(self.fork.refork_with_held_op_locks(self.held.clone()));
        self.fork = fork;
        Ok(())
    }

    /// Stage one statement. A failed or cancelled statement consumes the
    /// transaction, so none of its previously staged changes can reach the
    /// durable commit.
    pub async fn execute(
        mut self,
        statement: &AtomicStatement,
        wait: LockWait<'_>,
    ) -> Result<(Self, DmlResult), AtomicTxnError> {
        match &statement.statement {
            DmlStatement::Insert { .. }
            | DmlStatement::Update { .. }
            | DmlStatement::Delete { .. }
            | DmlStatement::Upsert { .. } => {}
            DmlStatement::InsertSelect { .. } | DmlStatement::InsertOverwrite { .. } => {
                return Err(AtomicTxnError::Unsupported(
                    "INSERT … SELECT and INSERT OVERWRITE require a transactional table-write executor"
                        .to_string(),
                ));
            }
        }
        let started = tokio::time::Instant::now();
        let statement_timeout = wait.statement_timeout;
        self.acquire_missing_locks(statement, wait).await?;
        let statement_timeout =
            statement_timeout.map(|timeout| timeout.saturating_sub(started.elapsed()));
        let index = self.executed;
        let tenant = statement.tenant.clone();
        let run = if statement.returning.is_empty() {
            self.fork
                .execute_scoped(statement.statement.clone(), tenant.as_ref())
                .boxed()
        } else {
            self.fork
                .execute_scoped_returning(statement.statement.clone(), tenant.as_ref())
                .boxed()
        };
        let result = match statement_timeout {
            Some(limit) => tokio::time::timeout(limit, run)
                .await
                .map_err(|_| AtomicTxnError::Timeout { index })?,
            None => run.await,
        };
        let result = result.map_err(|error| AtomicTxnError::Statement { index, error })?;
        if self.cache.is_some() {
            self.cache_targets
                .insert(cache_target(statement.tenant.as_ref(), &statement.table));
        }
        self.executed += 1;
        Ok((self, result))
    }

    /// Make the staged writes durable as one unit and release the locks.
    pub async fn commit(self) -> Result<Vec<String>, AtomicTxnError> {
        let Self {
            dml,
            fork,
            staging,
            permits,
            definitions,
            cache,
            mut cache_targets,
            ..
        } = self;
        for definition in &definitions {
            definition
                .ensure_unchanged()
                .await
                .map_err(AtomicTxnError::SerializationConflict)?;
        }
        let deferred_stats = fork.take_deferred_stats();
        let deferred_live_deletes = fork.take_deferred_live_deletes();
        let retained_guards = fork.take_retained_dml_guards();
        drop(fork);
        let staging = Arc::try_unwrap(staging).map_err(|_| {
            AtomicTxnError::Setup(anyhow::anyhow!(
                "transaction staging store still shared at commit"
            ))
        })?;
        let base = staging.base();
        let batches = staging.into_batches();
        // The commit runs in its own task, which the statement's billing scope
        // does not reach: it opens one for the tenant whose rows it writes. A
        // connection acts for one tenant; a unit of several is the operator's.
        let mut tenants = batches
            .iter()
            .map(|batch| batch.tenant_context.as_ref().map(|t| t.tenant_id.clone()));
        let owner = tenants
            .next()
            .flatten()
            .filter(|first| tenants.all(|tenant| tenant.as_ref() == Some(first)));
        let mut written_tables = Vec::new();
        for batch in &batches {
            if cache.is_some() {
                cache_targets.insert(cache_target(
                    batch.tenant_context.as_ref(),
                    &batch.table_schema.name,
                ));
            }
            if !written_tables.contains(&batch.table_schema.name) {
                written_tables.push(batch.table_schema.name.clone());
            }
        }

        // The commit task retains the op-locks through append, apply and the
        // deferred effects, even if the caller drops its future.
        let cache_targets = Arc::new(cache_targets);
        let commit_cache = cache.clone();
        let commit_cache_targets = cache_targets.clone();
        let commit_written_tables = written_tables.clone();
        let committed = tokio::spawn(async move {
            let operation = async {
                let outcome = if batches.is_empty() {
                    Ok(Vec::new())
                } else {
                    base.commit_atomic_with_dml_guards(batches, &retained_guards)
                        .await
                };
                if let Ok(written) = &outcome {
                    let max_lsn = written.iter().filter_map(|batch| batch.max_lsn).max();
                    dml.publish_deferred_live_deletes(deferred_live_deletes, max_lsn)
                        .await;
                    dml.apply_deferred_stats(deferred_stats).await;
                }
                outcome.map_err(|error| classify_commit_error(error, &commit_written_tables))
            };
            // The commit is the tenant's own work, not background work: its scope
            // feeds the read meters as well as the provider-request ledger.
            let operation = match owner {
                Some(tenant) => io_trace::instrument(Some(tenant), "dml.commit", operation).boxed(),
                None => io_trace::with_collection_scope(None, "dml.commit", operation),
            };
            // If append, apply, or statistics unwinds, durable state may have
            // changed. This task must still run invalidation for its targets.
            let outcome = match AssertUnwindSafe(operation).catch_unwind().await {
                Ok(outcome) => outcome,
                Err(_) => Err(AtomicTxnError::OutcomeUnknown {
                    reason: "atomic commit worker panicked during append, apply or statistics"
                        .to_string(),
                    written_tables: commit_written_tables,
                }),
            };
            if outcome.is_ok() || outcome.as_ref().is_err_and(AtomicTxnError::maybe_durable) {
                invalidate_cache_targets(commit_cache.as_deref(), &commit_cache_targets).await;
            }
            for guard in retained_guards {
                guard.release().await;
            }
            drop(permits);
            outcome
        })
        .await;
        match committed {
            Ok(outcome) => outcome?,
            Err(join) => {
                invalidate_cache_targets(cache.as_deref(), &cache_targets).await;
                return Err(AtomicTxnError::OutcomeUnknown {
                    reason: format!("commit task did not complete: {join}"),
                    written_tables,
                });
            }
        };
        Ok(written_tables)
    }
}

fn cache_target(tenant: Option<&TenantContext>, table: &str) -> (String, String) {
    (
        tenant
            .map(|context| context.tenant_id.clone())
            .unwrap_or_default(),
        table.to_owned(),
    )
}

async fn invalidate_cache_targets(
    cache: Option<&CacheInvalidationCoordinator>,
    targets: &HashSet<(String, String)>,
) {
    if let Some(cache) = cache {
        for (tenant, table) in targets {
            invalidate_olap_dependency(cache, tenant, table).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The object-store requests of a commit belong to the tenant whose rows it
    /// writes, also when the caller is in no billing scope (the end of a Sync
    /// group) and although the commit runs in its own task.
    #[tokio::test]
    async fn a_commit_is_billed_to_the_tenant_whose_rows_it_writes() -> anyhow::Result<()> {
        use crate::services::MemtableRecordStorage;
        use crate::services::canonical_wal::MemoryTableWalAppender;
        use crate::services::record_store::{
            DirectWalTableRecordStore, TableRecordMutation, TableRecordMutationKind,
            TableRecordStore, TableWalAppender,
        };
        use proximadb_storage_common::{CanonicalOperation, CanonicalWalEntry};

        struct OwnerOfTheAppend {
            inner: MemoryTableWalAppender,
            owner: parking_lot::Mutex<Option<String>>,
        }

        #[async_trait::async_trait]
        impl TableWalAppender for OwnerOfTheAppend {
            async fn append_operations(
                &self,
                operations: Vec<CanonicalOperation>,
                tenant_id: Option<String>,
            ) -> anyhow::Result<Vec<CanonicalWalEntry>> {
                self.inner.append_operations(operations, tenant_id).await
            }

            async fn append_operations_atomic(
                &self,
                operations: Vec<(CanonicalOperation, Option<String>)>,
            ) -> anyhow::Result<Vec<CanonicalWalEntry>> {
                io_trace::record_range_gets(1);
                *self.owner.lock() =
                    io_trace::current_handle().map(|trace| format!("{:?}", trace.provider_owner()));
                self.inner.append_operations_atomic(operations).await
            }
        }

        crate::metrics::consumption_metrics::install_billing_observer();
        let gets = |tenant: &str| {
            crate::metrics::consumption_metrics::OBJECT_STORE_GETS_TOTAL
                .with_label_values(&[tenant])
                .get()
        };
        for (tenants, expected, metered) in [
            (&["commit-owner"][..], "commit-owner", 1.0),
            (
                &["commit-owner-a", "commit-owner-b"][..],
                "ownerless_collection",
                0.0,
            ),
        ] {
            let wal = Arc::new(OwnerOfTheAppend {
                inner: MemoryTableWalAppender::new(),
                owner: Default::default(),
            });
            let store = Arc::new(DirectWalTableRecordStore::new(
                Arc::new(MemtableRecordStorage::new()),
                wal.clone(),
            ));
            let dml = Arc::new(DmlService::with_record_store(
                Arc::new(crate::catalog::CatalogManager::new()),
                store,
            ));
            let txn = StagedDmlTransaction::begin_lazy(&dml).expect("begin transaction");
            for tenant in tenants {
                txn.staging
                    .write_mutations(
                        &proximadb_catalog::CatalogTableSchema::new("orders"),
                        vec![TableRecordMutation::new(
                            TableRecordMutationKind::Insert,
                            proximadb_records::ProximaRecord {
                                oid: "1".to_string(),
                                ..Default::default()
                            },
                        )],
                        Some(&TenantContext::for_tenant_id(*tenant)),
                    )
                    .await?;
            }
            txn.commit().await.expect("commit");
            let owner = wal.owner.lock().clone().unwrap_or_default();
            assert!(owner.contains(expected), "{tenants:?} billed to {owner:?}");
            assert_eq!(gets(tenants[0]), metered, "reads metered for {tenants:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn detached_commit_invalidates_only_affected_tenants() -> anyhow::Result<()> {
        use crate::core::search::VectorFreshnessMode;
        use crate::query::cache::{CacheableResult, QueryKey, QueryResultCache, StructuralKey};
        use crate::services::MemtableRecordStorage;
        use crate::services::canonical_wal::MemoryTableWalAppender;
        use crate::services::record_store::{
            DirectWalTableRecordStore, TableRecordMutation, TableRecordMutationKind,
            TableRecordStore, TableWalAppender,
        };
        use async_trait::async_trait;
        use proximadb_catalog::CatalogTableSchema;
        use proximadb_records::ProximaRecord;
        use proximadb_storage_common::{CanonicalOperation, CanonicalWalEntry};
        use tokio::sync::Notify;

        #[derive(Clone, Copy)]
        enum AppendOutcome {
            Durable,
            Indeterminate,
            PanicAfterAppend,
            Refused,
        }

        struct PausedWal {
            inner: MemoryTableWalAppender,
            entered: Notify,
            resume: Notify,
            outcome: AppendOutcome,
        }

        #[async_trait]
        impl TableWalAppender for PausedWal {
            async fn append_operations(
                &self,
                operations: Vec<CanonicalOperation>,
                tenant_id: Option<String>,
            ) -> anyhow::Result<Vec<CanonicalWalEntry>> {
                self.inner.append_operations(operations, tenant_id).await
            }

            async fn append_operations_atomic(
                &self,
                operations: Vec<(CanonicalOperation, Option<String>)>,
            ) -> anyhow::Result<Vec<CanonicalWalEntry>> {
                self.entered.notify_one();
                self.resume.notified().await;
                if matches!(self.outcome, AppendOutcome::Refused) {
                    return Err(WalAppenderPoisoned.into());
                }
                let entries = self.inner.append_operations_atomic(operations).await?;
                match self.outcome {
                    AppendOutcome::Indeterminate => {
                        return Err(
                            WalAppendIndeterminate("test acknowledgement lost".into()).into()
                        );
                    }
                    AppendOutcome::PanicAfterAppend => panic!("test appender panic after append"),
                    AppendOutcome::Durable | AppendOutcome::Refused => {}
                }
                Ok(entries)
            }
        }

        #[derive(Clone)]
        struct CachedRows;
        impl CacheableResult for CachedRows {
            fn estimated_size_bytes(&self) -> usize {
                1
            }
        }

        for outcome in [
            AppendOutcome::Durable,
            AppendOutcome::Indeterminate,
            AppendOutcome::PanicAfterAppend,
            AppendOutcome::Refused,
        ] {
            let cache = Arc::new(QueryResultCache::with_defaults());
            let writer = StructuralKey::new(
                "writer",
                "public",
                QueryKey::from_sql("SELECT * FROM orders"),
            );
            let other_writer = StructuralKey::new("other-writer", "public", writer.query.clone());
            let bystander = StructuralKey::new("bystander", "public", writer.query.clone());
            for key in [&writer, &other_writer, &bystander] {
                cache.insert_fresh(key.clone(), CachedRows, vec!["orders".to_string()], Some(1))?;
            }

            let wal = Arc::new(PausedWal {
                outcome,
                inner: MemoryTableWalAppender::new(),
                entered: Notify::new(),
                resume: Notify::new(),
            });
            let store = Arc::new(DirectWalTableRecordStore::new(
                Arc::new(MemtableRecordStorage::new()),
                wal.clone(),
            ));
            let dml = Arc::new(DmlService::with_record_store(
                Arc::new(crate::catalog::CatalogManager::new()),
                store,
            ));
            let mut txn = StagedDmlTransaction::begin_lazy(&dml).expect("begin transaction");
            txn.cache = Some(Arc::new(
                CacheInvalidationCoordinator::empty().with_result_cache(cache.clone()),
            ));
            for key in [&writer, &other_writer] {
                let tenant = TenantContext::for_tenant_id(&key.tenant);
                txn.staging
                    .write_mutations(
                        &CatalogTableSchema::new("orders"),
                        vec![TableRecordMutation::new(
                            TableRecordMutationKind::Insert,
                            ProximaRecord {
                                oid: "one".to_string(),
                                ..Default::default()
                            },
                        )],
                        Some(&tenant),
                    )
                    .await?;
            }

            let caller = tokio::spawn(txn.commit());
            tokio::time::timeout(Duration::from_secs(5), wal.entered.notified()).await?;
            assert!(
                cache
                    .get_fresh(&writer, &VectorFreshnessMode::StaleOk, 0)
                    .is_some()
            );
            if matches!(outcome, AppendOutcome::Refused) {
                wal.resume.notify_one();
                let error = tokio::time::timeout(Duration::from_secs(5), caller)
                    .await??
                    .expect_err("refusal must reach the caller");
                assert!(!error.maybe_durable());
                assert!(wal.inner.entries().await.is_empty());
                for key in [&writer, &other_writer, &bystander] {
                    assert!(
                        cache
                            .get_fresh(key, &VectorFreshnessMode::StaleOk, 0)
                            .is_some()
                    );
                }
                continue;
            }
            caller.abort();
            assert!(
                caller
                    .await
                    .expect_err("caller was cancelled")
                    .is_cancelled()
            );
            wal.resume.notify_one();

            tokio::time::timeout(Duration::from_secs(5), async {
                while cache
                    .get_fresh(&writer, &VectorFreshnessMode::StaleOk, 0)
                    .is_some()
                    || cache
                        .get_fresh(&other_writer, &VectorFreshnessMode::StaleOk, 0)
                        .is_some()
                {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await?;
            assert!(
                cache
                    .get_fresh(&bystander, &VectorFreshnessMode::StaleOk, 0)
                    .is_some()
            );
            assert_eq!(wal.inner.entries().await.len(), 2);
        }
        Ok(())
    }

    #[test]
    fn commit_errors_are_classified_by_type_not_text() {
        let unknown = classify_commit_error(CommitOutcomeUnknown("x".into()).into(), &[]);
        assert!(unknown.maybe_durable());
        assert_eq!(unknown.sqlstate("XX000"), "08007");
        let wrapped = anyhow::Error::from(WalAppendIndeterminate("io".into())).context("layer");
        assert!(classify_commit_error(wrapped, &[]).maybe_durable());
        assert_eq!(
            classify_commit_error(TxnSerializationConflict("k".into()).into(), &[])
                .sqlstate("XX000"),
            "40001"
        );
        assert_eq!(
            classify_commit_error(AtomicCommitUnsupported("r".into()).into(), &[])
                .sqlstate("XX000"),
            "0A000"
        );
        // Text that merely LOOKS like a typed error is a plain commit failure.
        let lookalike =
            classify_commit_error(anyhow::anyhow!("not supported; spans storage routes"), &[]);
        assert!(!lookalike.maybe_durable());
        assert_eq!(lookalike.sqlstate("25P02"), "25P02");
        let timeout = AtomicTxnError::Timeout { index: 0 };
        assert_eq!(timeout.sqlstate("XX000"), "57014");
        // Review S4a F9: a poisoned appender refused before writing → nothing
        // committed, NOT outcome-unknown.
        let poisoned = classify_commit_error(anyhow::Error::from(WalAppenderPoisoned), &[]);
        assert!(!poisoned.maybe_durable());
        // Review S4a F8: setup/commit failures use the caller's fallback (an
        // autocommit statement has no transaction block to report 25P02 for).
        assert_eq!(poisoned.sqlstate("XX000"), "XX000");
        assert_eq!(poisoned.sqlstate("25P02"), "25P02");
        // A spill backlog refusal comes before the append: nothing committed,
        // and retryable — 53000 whatever the caller's fallback.
        let refused = classify_commit_error(
            crate::services::record_spill::SpillBacklogFull("cap".into()).into(),
            &[],
        );
        assert!(!refused.maybe_durable());
        assert_eq!(refused.sqlstate("25P02"), "53000");
        let unknown = classify_commit_error(
            CommitOutcomeUnknown("y".into()).into(),
            &["parent".to_string(), "child".to_string()],
        );
        assert_eq!(unknown.maybe_written_tables(), ["parent", "child"]);
    }
}
