//! Complete legacy replay once the statement can have durable effects.

use std::collections::BTreeSet;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow};
use futures::FutureExt;
use parking_lot::Mutex;
use proximadb_api::rest::errors::{REQUEST_ID, current_request_id};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::{DmlResult, DmlService, DmlStatement};
use crate::observability::io_trace;
use crate::query::cache::invalidation_coordinator::CacheInvalidationCoordinator;
use crate::query::cache::olap::{enabled_olap_cache_coordinator, invalidate_olap_dependency};
use crate::services::txn_staging::CommitOutcomeUnknown;
use crate::storage::tenant::context::TenantContext;

#[derive(Default)]
enum ReplayState {
    #[default]
    Pending,
    Cancelled,
    Writing {
        tables: BTreeSet<String>,
        applied: bool,
    },
}

#[derive(Default)]
struct ReplayWrites {
    state: Mutex<ReplayState>,
    deadline: Option<Instant>,
}

tokio::task_local! {
    // Scoped only to one owned replay task. The record and table-executor
    // mutation boundaries participate without changing their non-replay API.
    static REPLAY_WRITES: Arc<ReplayWrites>;
}

pub(crate) fn begin_write(table: &str) -> Result<()> {
    REPLAY_WRITES
        .try_with(|writes| writes.begin(table))
        .unwrap_or(Ok(()))
}

pub(crate) fn record_applied_write() {
    let _ = REPLAY_WRITES.try_with(|writes| writes.record_applied_write());
}

impl ReplayWrites {
    /// Serialize publishing the first attempt with expiring its deadline.
    pub(super) fn begin(&self, table: &str) -> Result<()> {
        let mut state = self.state.lock();
        match &mut *state {
            ReplayState::Pending => {
                if self
                    .deadline
                    .is_some_and(|deadline| Instant::now() >= deadline)
                {
                    *state = ReplayState::Cancelled;
                    return Err(statement_timeout());
                }
                *state = ReplayState::Writing {
                    tables: BTreeSet::from([table.to_owned()]),
                    applied: false,
                };
            }
            ReplayState::Writing { tables, .. } => {
                tables.insert(table.to_owned());
            }
            ReplayState::Cancelled => return Err(statement_timeout()),
        }
        Ok(())
    }

    fn cancel_before_writing(&self) -> bool {
        let mut state = self.state.lock();
        if !matches!(*state, ReplayState::Writing { .. }) {
            *state = ReplayState::Cancelled;
            true
        } else {
            false
        }
    }

    fn record_applied_write(&self) {
        if let ReplayState::Writing { applied, .. } = &mut *self.state.lock() {
            *applied = true;
        }
    }

    fn report_result<T>(&self, result: Result<T>) -> Result<T> {
        let applied_write = matches!(
            *self.state.lock(),
            ReplayState::Writing { applied: true, .. }
        );
        result.map_err(|error| {
            if applied_write && !crate::services::atomic_txn::is_commit_outcome_unknown(&error) {
                CommitOutcomeUnknown(format!(
                    "legacy replay failed after an earlier write in the statement applied: {error:#}"
                )).into()
            } else {
                error
            }
        })
    }

    async fn invalidate(&self, coordinator: &CacheInvalidationCoordinator, tenant: &str) {
        for table in self.attempted_tables() {
            invalidate_olap_dependency(coordinator, tenant, &table).await;
        }
    }

    fn attempted_tables(&self) -> BTreeSet<String> {
        match &mut *self.state.lock() {
            ReplayState::Writing { tables, .. } => std::mem::take(tables),
            ReplayState::Pending | ReplayState::Cancelled => BTreeSet::new(),
        }
    }
}

fn statement_timeout() -> anyhow::Error {
    anyhow!("canceling statement due to statement timeout (transaction replay)")
}

async fn await_replay<T>(
    mut task: JoinHandle<Result<T>>,
    writes: &ReplayWrites,
    deadline: Option<Instant>,
) -> Result<T> {
    let outcome = match deadline {
        Some(deadline) => match tokio::time::timeout_at(deadline, &mut task).await {
            Ok(outcome) => outcome,
            Err(_) if writes.cancel_before_writing() => {
                // Let preflight finish lease handoff and unwind under its
                // guards. Its write gate is closed even if the client leaves.
                return Err(statement_timeout());
            }
            Err(_) => task.await,
        },
        None => task.await,
    };
    outcome.map_err(|error| CommitOutcomeUnknown(error.to_string()))?
}

impl DmlService {
    /// Own legacy replay across timeout or disconnect. Before the first
    /// possible durable effect a timeout can cancel preflight. Once writing
    /// starts, return the real append/apply result, including uncertain writes.
    pub(crate) async fn replay_legacy_statement(
        self: &Arc<Self>,
        statement: DmlStatement,
        tenant: Option<TenantContext>,
        cache_tenant: String,
        timeout: Option<Duration>,
    ) -> Result<DmlResult> {
        let deadline = timeout.and_then(|limit| Instant::now().checked_add(limit));
        let writes = Arc::new(ReplayWrites {
            deadline,
            ..ReplayWrites::default()
        });
        let service = self.clone();
        let task_writes = writes.clone();
        let request_id = current_request_id();
        let trace = io_trace::current_handle();
        let task = tokio::spawn(async move {
            let execution = REPLAY_WRITES.scope(task_writes.clone(), async {
                let result = AssertUnwindSafe(service.execute_scoped(statement, tenant.as_ref()))
                    .catch_unwind()
                    .await;

                // Include cascade children even when a later mutation is
                // refused or an earlier mutation may have landed.
                if let Some(cache) = enabled_olap_cache_coordinator() {
                    task_writes.invalidate(&cache, &cache_tenant).await;
                }
                let result = result.map_err(|_| {
                    CommitOutcomeUnknown("the legacy transaction replay task panicked".to_owned())
                })?;
                task_writes.report_result(result)
            });
            let execution = async {
                match trace {
                    Some(trace) => io_trace::scope_with_handle(trace, execution).await,
                    None => execution.await,
                }
            };
            match request_id {
                Some(id) => REQUEST_ID.scope(id, execution).await,
                None => execution.await,
            }
        });
        await_replay(task, &writes, deadline).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Notify;

    #[tokio::test]
    async fn replay_timeout_cancels_preflight_before_any_write() {
        let writes = Arc::new(ReplayWrites::default());
        let release = Arc::new(Notify::new());
        let task_release = release.clone();
        let task_writes = writes.clone();
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();
        let pending = tokio::spawn(async move {
            task_release.notified().await;
            let result = task_writes.begin("parent");
            let _ = result_tx.send(result);
            Ok(())
        });
        let error = await_replay(pending, &writes, Some(Instant::now()))
            .await
            .expect_err("preflight should time out");
        assert!(error.to_string().contains("statement timeout"));
        release.notify_one();
        assert!(result_rx.await.expect("owned preflight completed").is_err());
        assert!(writes.attempted_tables().is_empty());
    }

    #[test]
    fn replay_gate_checks_its_deadline_without_a_live_waiter() {
        let writes = ReplayWrites {
            deadline: Some(Instant::now()),
            ..ReplayWrites::default()
        };
        assert!(writes.begin("parent").is_err());
        assert!(writes.attempted_tables().is_empty());
    }

    #[test]
    fn only_an_applied_write_turns_a_definite_refusal_into_partial_durability() -> Result<()> {
        let writes = ReplayWrites::default();
        writes.begin("child")?;
        let refused = || Err::<(), _>(anyhow!("writer fenced before append"));
        assert!(
            !writes
                .report_result(refused())
                .unwrap_err()
                .is::<CommitOutcomeUnknown>()
        );
        writes.record_applied_write();
        writes.begin("parent")?;
        assert!(
            writes
                .report_result(refused())
                .unwrap_err()
                .is::<CommitOutcomeUnknown>()
        );
        Ok(())
    }

    #[tokio::test]
    async fn replay_eviction_covers_child_writes_in_the_same_tenant() -> Result<()> {
        use crate::core::search::VectorFreshnessMode;
        use crate::query::cache::query_result_cache::{
            CacheableResult, QueryKey, QueryResultCache, StructuralKey,
        };

        #[derive(Clone)]
        struct CachedChildResult;

        impl CacheableResult for CachedChildResult {
            fn estimated_size_bytes(&self) -> usize {
                1
            }
        }

        let cache = Arc::new(QueryResultCache::<CachedChildResult>::with_defaults());
        let coordinator = CacheInvalidationCoordinator::empty().with_result_cache(cache.clone());
        let key = |tenant| {
            StructuralKey::new(tenant, "public", QueryKey::from_sql("SELECT * FROM child"))
        };
        for tenant in ["writer", "other"] {
            cache.insert_fresh(
                key(tenant),
                CachedChildResult,
                vec!["child".to_owned()],
                Some(1),
            )?;
        }

        let writes = ReplayWrites::default();
        writes.begin("child")?;
        writes.invalidate(&coordinator, "writer").await;
        assert!(
            cache
                .get_fresh(&key("writer"), &VectorFreshnessMode::StaleOk, 0)
                .is_none()
        );
        assert!(
            cache
                .get_fresh(&key("other"), &VectorFreshnessMode::StaleOk, 0)
                .is_some()
        );
        Ok(())
    }

    #[tokio::test]
    async fn replay_timeout_joins_a_started_write_and_keeps_child_effects() {
        let writes = Arc::new(ReplayWrites::default());
        let finish_write = Arc::new(Notify::new());
        let task_writes = writes.clone();
        let task_finish = finish_write.clone();
        let task = tokio::spawn(async move {
            task_finish.notified().await;
            task_writes.begin("child")?;
            task_writes.begin("parent")?;
            Err::<(), _>(CommitOutcomeUnknown("lost authority after apply".to_owned()).into())
        });

        writes.begin("child").expect("child became durable");
        let replay = await_replay(task, &writes, Some(Instant::now()));
        tokio::pin!(replay);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut replay)
                .await
                .is_err()
        );
        finish_write.notify_one();
        let error = replay.await.expect_err("durability was uncertain");
        assert!(error.is::<CommitOutcomeUnknown>());
        assert_eq!(
            writes.attempted_tables(),
            BTreeSet::from(["child".to_owned(), "parent".to_owned()])
        );
    }
}
