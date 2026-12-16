//! Complete legacy replay once the statement can have durable effects.

use std::collections::BTreeSet;
use std::future::Future;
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

pub(crate) fn record_possible_durable_write() {
    let _ = REPLAY_WRITES.try_with(|writes| writes.record_possible_durable_write());
}

pub(super) fn active() -> bool {
    REPLAY_WRITES.try_with(|_| ()).is_ok()
}

// Both the replay and a lease acquisition it might abandon must finish under
// the caller's request attribution after handing ownership to another task.
pub(super) fn spawn_in_request_scope<F>(future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    let request_id = current_request_id();
    let trace = io_trace::current_handle();
    tokio::spawn(async move {
        let execution = async {
            match trace {
                Some(trace) => io_trace::scope_with_handle(trace, future).await,
                None => future.await,
            }
        };
        match request_id {
            Some(id) => REQUEST_ID.scope(id, execution).await,
            None => execution.await,
        }
    })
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

    fn record_possible_durable_write(&self) {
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
                    "legacy replay failed after a write in this statement may have applied: {error:#}"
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

async fn run_with_deadline<T>(
    future: impl Future<Output = Result<T>>,
    writes: &ReplayWrites,
) -> Result<T> {
    if let Some(deadline) = writes.deadline {
        tokio::pin!(future);
        match tokio::time::timeout_at(deadline, &mut future).await {
            Ok(result) => result,
            Err(_) if writes.cancel_before_writing() => Err(statement_timeout()),
            Err(_) => future.await,
        }
    } else {
        future.await
    }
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
        let task = spawn_in_request_scope(async move {
            REPLAY_WRITES
                .scope(writes.clone(), async {
                    let run = run_with_deadline(
                        service.execute_scoped(statement, tenant.as_ref()),
                        &writes,
                    );
                    let result = AssertUnwindSafe(run).catch_unwind().await;

                    // Include cascade children even when a later mutation is
                    // refused or an earlier mutation may have landed.
                    if let Some(cache) = enabled_olap_cache_coordinator() {
                        writes.invalidate(&cache, &cache_tenant).await;
                    }
                    let result = result.map_err(|_| {
                        CommitOutcomeUnknown(
                            "the legacy transaction replay task panicked".to_owned(),
                        )
                    })?;
                    writes.report_result(result)
                })
                .await
        });
        task.await
            .map_err(|error| CommitOutcomeUnknown(error.to_string()))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Notify;

    #[tokio::test]
    async fn replay_timeout_cancels_preflight_before_any_write() {
        let writes = ReplayWrites {
            deadline: Some(Instant::now()),
            ..ReplayWrites::default()
        };
        let error = run_with_deadline(std::future::pending::<Result<()>>(), &writes)
            .await
            .expect_err("preflight should time out");
        assert!(error.to_string().contains("statement timeout"));
        assert!(writes.begin("parent").is_err());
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
        writes.record_possible_durable_write();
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
    async fn replay_reports_a_durable_child_when_the_parent_append_is_refused() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use proximadb_storage_common::{CanonicalOperation, CanonicalWalEntry};

        use crate::query::sql_frontend::SqlFrontendParser;
        use crate::query::table_write_executor::PlannedOnlyTableWriteExecutor;
        use crate::services::{
            DdlService, DdlStatement, DirectWalTableRecordStore, FramedTableWalAppender,
            MemtableRecordStorage, TableWalAppender,
        };

        struct FencedParentWal {
            inner: FramedTableWalAppender,
            attempts: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl TableWalAppender for FencedParentWal {
            async fn append_operations(
                &self,
                operations: Vec<CanonicalOperation>,
                tenant: Option<String>,
            ) -> Result<Vec<CanonicalWalEntry>> {
                if self.attempts.fetch_add(1, Ordering::SeqCst) == 3 {
                    anyhow::bail!("writer fenced before parent append");
                }
                self.inner.append_operations(operations, tenant).await
            }
        }

        let dir = tempfile::tempdir()?;
        let manager = Arc::new(crate::catalog::CatalogManager::new());
        manager
            .create_native_catalog("native", dir.path().to_string_lossy().as_ref())
            .await?;
        let ddl = DdlService::new(manager.clone());
        ddl.execute(DdlStatement::CreateNamespace {
            namespace: vec!["default".to_owned()],
            if_not_exists: true,
            properties: Default::default(),
        })
        .await?;
        let parser = SqlFrontendParser::new();
        for sql in [
            "CREATE TABLE parent (id TEXT PRIMARY KEY)",
            "CREATE TABLE child (id TEXT PRIMARY KEY, pid TEXT, FOREIGN KEY (pid) REFERENCES parent(id) ON DELETE CASCADE)",
        ] {
            let statement = parser
                .parse_ddl(sql)?
                .ok_or_else(|| anyhow!("expected CREATE TABLE"))?;
            ddl.execute(statement).await?;
        }
        let wal = Arc::new(FencedParentWal {
            inner: FramedTableWalAppender::open(dir.path().join("legacy-replay.wal")).await?,
            attempts: AtomicUsize::new(0),
        });
        let dml = Arc::new(DmlService::with_record_store_and_table_write_executor(
            manager,
            Arc::new(DirectWalTableRecordStore::new(
                Arc::new(MemtableRecordStorage::new()),
                wal.clone(),
            )),
            Arc::new(PlannedOnlyTableWriteExecutor::new()),
        ));
        let parse = |sql| {
            parser
                .parse_dml(sql)?
                .ok_or_else(|| anyhow!("expected DML statement"))
        };
        dml.execute(parse("INSERT INTO parent (id) VALUES ('p1')")?)
            .await?;
        dml.execute(parse("INSERT INTO child (id, pid) VALUES ('c1', 'p1')")?)
            .await?;
        let error = dml
            .replay_legacy_statement(
                parse("DELETE FROM parent WHERE id = 'p1'")?,
                None,
                String::new(),
                None,
            )
            .await
            .expect_err("parent append must be refused");
        assert!(error.is::<CommitOutcomeUnknown>(), "{error:#}");
        assert!(
            error
                .to_string()
                .contains("writer fenced before parent append")
        );
        assert_eq!(wal.inner.read_entries().await?.len(), 3);
        let parent = dml
            .select_table_records_with_projection_where("parent", &[], None, None, None)
            .await?;
        let child = dml
            .select_table_records_with_projection_where("child", &[], None, None, None)
            .await?;
        assert_eq!(parent.rows.len(), 1);
        assert!(child.rows.is_empty());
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
        let mut writes = ReplayWrites::default();
        let finish_write = Notify::new();
        writes.begin("child").expect("child became durable");
        writes.deadline = Some(Instant::now());
        let work = async {
            finish_write.notified().await;
            writes.begin("parent")?;
            Err::<(), _>(CommitOutcomeUnknown("lost authority after apply".to_owned()).into())
        };
        let replay = run_with_deadline(work, &writes);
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
