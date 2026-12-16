//! Complete legacy replay once the statement can have durable effects.

use std::collections::BTreeSet;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow};
use futures::FutureExt;
use parking_lot::Mutex;
use tokio::task::JoinHandle;

use super::{DmlResult, DmlService, DmlStatement};
use crate::query::cache::invalidation_coordinator::CacheInvalidationCoordinator;
use crate::query::cache::olap::{enabled_olap_cache_coordinator, invalidate_olap_dependency};
use crate::services::txn_staging::CommitOutcomeUnknown;
use crate::storage::tenant::context::TenantContext;

#[derive(Default)]
enum ReplayState {
    #[default]
    Pending,
    Cancelled,
    Writing(BTreeSet<String>),
}

#[derive(Default)]
pub(super) struct ReplayWrites(Mutex<ReplayState>);

impl ReplayWrites {
    /// Serialize publishing the first attempt with expiring its deadline.
    pub(super) fn begin(&self, table: &str) -> Result<()> {
        let mut state = self.0.lock();
        match &mut *state {
            ReplayState::Pending => {
                *state = ReplayState::Writing(BTreeSet::from([table.to_owned()]));
            }
            ReplayState::Writing(tables) => {
                tables.insert(table.to_owned());
            }
            ReplayState::Cancelled => return Err(statement_timeout()),
        }
        Ok(())
    }

    fn cancel_before_writing(&self) -> bool {
        let mut state = self.0.lock();
        if matches!(*state, ReplayState::Pending) {
            *state = ReplayState::Cancelled;
            true
        } else {
            false
        }
    }

    async fn invalidate(&self, coordinator: &CacheInvalidationCoordinator, tenant: &str) {
        for table in self.attempted_tables() {
            invalidate_olap_dependency(coordinator, tenant, &table).await;
        }
    }

    fn attempted_tables(&self) -> BTreeSet<String> {
        match &mut *self.0.lock() {
            ReplayState::Writing(tables) => std::mem::take(tables),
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
    timeout: Option<Duration>,
) -> Result<T> {
    let outcome = match timeout {
        Some(limit) => match tokio::time::timeout(limit, &mut task).await {
            Ok(outcome) => outcome,
            Err(_) if writes.cancel_before_writing() => {
                task.abort();
                let _ = task.await;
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
        &self,
        statement: DmlStatement,
        tenant: Option<TenantContext>,
        cache_tenant: String,
        timeout: Option<Duration>,
    ) -> Result<DmlResult> {
        let writes = Arc::new(ReplayWrites::default());
        let mut replay = self.clone();
        replay.legacy_replay_writes = Some(writes.clone());
        let task_writes = writes.clone();
        let task = tokio::spawn(async move {
            let result = AssertUnwindSafe(replay.execute_scoped(statement, tenant.as_ref()))
                .catch_unwind()
                .await;

            // Actual attempted writes include cascade children, even when a
            // later mutation is refused or an earlier result is indeterminate.
            if let Some(cache) = enabled_olap_cache_coordinator() {
                task_writes.invalidate(&cache, &cache_tenant).await;
            }
            result.map_err(|_| {
                CommitOutcomeUnknown("the legacy transaction replay task panicked".to_owned())
            })?
        });
        await_replay(task, &writes, timeout).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Notify;

    #[tokio::test]
    async fn replay_timeout_cancels_preflight_before_any_write() {
        let writes = Arc::new(ReplayWrites::default());
        let pending = tokio::spawn(async { std::future::pending::<Result<()>>().await });
        let error = await_replay(pending, &writes, Some(Duration::ZERO))
            .await
            .expect_err("preflight should time out");
        assert!(error.to_string().contains("statement timeout"));
        assert!(writes.begin("parent").is_err());
        assert!(writes.attempted_tables().is_empty());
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
        let replay = await_replay(task, &writes, Some(Duration::ZERO));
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
