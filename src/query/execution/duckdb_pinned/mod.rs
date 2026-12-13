//! Trusted benchmark mode for pgwire SELECTs over pinned Iceberg inventories.
//! See docs/10-quality/DUCKDB_PINNED_QUALIFICATION.adoc. Off by default.
mod scan;
#[cfg(test)]
mod tests;

use super::datafusion_engine::{arrow_schema_to_relational, record_batch_to_rows};
use super::pinned_source::PinnedBatchSource;
use super::{ExecutionControls, ExecutionError, ExecutionPipelineResult, RowLimitMode};
use crate::observability::io_trace;
use arrow_schema::DataType;
use duckdb::{Config, Connection};
use proximadb_runtime::OwnedPortIdentity;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

proximadb_config::env_gate! {
    /// Enable only on isolated qualification servers with trusted SQL.
    pub fn enabled() { gate: "PROXIMADB_DUCKDB_PINNED_BENCH", default: false }
}

type Sources = Vec<(String, Arc<dyn PinnedBatchSource>)>;
#[derive(Clone, Default)]
pub(crate) struct PinnedSession(Arc<Mutex<Option<Instance>>>);

tokio::task_local! {
    static SESSION: PinnedSession;
}

struct Instance {
    owner: OwnedPortIdentity,
    namespace: String,
    db: Connection,
    slot: scan::Slot,
}

struct Request {
    sources: Sources,
    controls: ExecutionControls,
    trace: Option<Arc<io_trace::IoTrace>>,
    runtime: tokio::runtime::Handle,
    stop: Arc<Stop>,
}

#[derive(Default)]
struct Stop {
    stopped: AtomicBool,
    #[cfg(test)]
    interrupts: std::sync::atomic::AtomicUsize,
    handle: Mutex<Option<Arc<duckdb::InterruptHandle>>>,
}

struct CancelOnDrop(Arc<Stop>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.interrupt();
    }
}

impl Stop {
    fn interrupt(&self) {
        self.stopped.store(true, Ordering::Release);
        #[cfg(test)]
        self.interrupts.fetch_add(1, Ordering::AcqRel);
        if let Ok(handle) = self.handle.lock()
            && let Some(handle) = handle.as_ref()
        {
            handle.interrupt();
        }
    }
}

// DuckDB may clear an earlier interrupt when it submits a prepared
// statement. Keep the stop latched and signal on every tick until the worker
// releases its request, including if the caller drops the waiting future.
async fn wait_for_worker<T>(
    mut task: tokio::sync::oneshot::Receiver<anyhow::Result<T>>,
    stop: Arc<Stop>,
    controls: ExecutionControls,
) -> anyhow::Result<T> {
    let mut pulse = tokio::time::interval(Duration::from_millis(20));
    loop {
        tokio::select! {
            outcome=&mut task=>{
                if stop.stopped.load(Ordering::Acquire){return Err(ExecutionError::Cancelled.into());}
                controls.check_cancelled()?;
                return outcome?;
            }
            _=pulse.tick()=>{
                if stop.stopped.load(Ordering::Acquire)||controls.check_cancelled().is_err(){
                    stop.interrupt();
                }
            }
        }
    }
}

impl Request {
    fn check(&self) -> Result<(), ExecutionError> {
        if self.stop.stopped.load(Ordering::Acquire) {
            return Err(ExecutionError::Cancelled);
        }
        self.controls.check_cancelled()
    }
}

// Keep the same acquisition future across ticks so a busy session does
// not lose its queue position while checking the pgwire cancellation flag.
async fn worker_permit<'a>(
    pool: &'a tokio::sync::Semaphore,
    controls: &ExecutionControls,
) -> anyhow::Result<tokio::sync::SemaphorePermit<'a>> {
    let queued = pool.acquire();
    tokio::pin!(queued);
    loop {
        controls.check_cancelled()?;
        tokio::select! {
            permit=&mut queued=>return Ok(permit?),
            _=tokio::time::sleep(Duration::from_millis(20))=>{}
        }
    }
}

impl PinnedSession {
    pub(crate) async fn scope<F: std::future::Future>(&self, future: F) -> F::Output {
        if enabled() {
            SESSION.scope(self.clone(), future).await
        } else {
            future.await
        }
    }
    pub(crate) fn current() -> Option<Self> {
        SESSION.try_with(Clone::clone).ok()
    }

    pub(crate) async fn execute(
        &self,
        sql: &str,
        namespace: &str,
        owner: OwnedPortIdentity,
        sources: Sources,
        controls: ExecutionControls,
    ) -> anyhow::Result<ExecutionPipelineResult> {
        controls.check_cancelled()?;
        let stop = Arc::new(Stop::default());
        let _guard = CancelOnDrop(stop.clone());
        let request = Arc::new(Request {
            sources,
            controls: controls.clone(),
            trace: io_trace::current_handle(),
            runtime: tokio::runtime::Handle::current(),
            stop: stop.clone(),
        });
        let sql = sql.to_owned();
        let namespace = namespace.to_owned();
        let session = self.clone();
        // A scan may need Tokio's blocking pool for confined filesystem I/O.
        // Keep the synchronous consumer off that pool even at capacity one.
        static WORKERS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);
        let permit = worker_permit(&WORKERS, &controls).await?;
        let (tx, task) = tokio::sync::oneshot::channel();
        let work = move || -> anyhow::Result<ExecutionPipelineResult> {
            request.check()?;
            validate(&request.sources)?;
            let mut state = session
                .0
                .lock()
                .map_err(|_| anyhow::anyhow!("DuckDB session unavailable"))?;
            let started = Instant::now();
            let reuse = state
                .as_ref()
                .is_some_and(|i| i.owner == owner && i.namespace == namespace);
            if !reuse {
                *state = None;
                let config = Config::default()
                    .threads(8)?
                    .max_memory("8GB")?
                    .enable_external_access(false)?
                    .enable_autoload_extension(false)?
                    .with("autoinstall_known_extensions", "false")?
                    .with("allow_persistent_secrets", "false")?
                    .with("preserve_identifier_case", "lowercase")?
                    .with("max_temp_directory_size", "0B")?;
                let db = Connection::open_in_memory_with_flags(config)?;
                let slot = scan::Slot::default();
                db.register_table_function_with_extra_info::<scan::Scan, _>(
                    "px_bound_scan",
                    &slot,
                )?;
                db.execute_batch("SET lock_configuration=true")?;
                *state = Some(Instance {
                    owner,
                    namespace,
                    db,
                    slot,
                });
            }
            let instance = state
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing instance"))?;
            let result = instance.query(&request, &sql, started, reuse);
            // Discard the database as well as the request connection on errors.
            if result.is_err() {
                *state = None;
            }
            result
        };
        std::thread::Builder::new()
            .name("px-duckdb-pinned".into())
            .spawn(move || {
                let _permit = permit;
                let _ = tx.send(work());
            })?;
        tokio::spawn(wait_for_worker(task, stop, controls)).await?
    }
}

// DuckDB case-folds even quoted identifiers. Conservatively leave all
// quoted text on the case-sensitive engine, including CTE and column aliases.
pub(crate) fn eligible_sql(sql: &str) -> bool {
    !sql.contains('"')
}

// DuckDB has special dates and a broader calendar. Check projected
// dates before SQL can turn them into an otherwise valid scalar result.
fn validate_dates(batch: &arrow_array::RecordBatch) -> anyhow::Result<()> {
    for column in batch.columns() {
        if let Some(days) = column.as_any().downcast_ref::<arrow_array::Date32Array>() {
            anyhow::ensure!(
                days.iter()
                    .flatten()
                    .all(|v| (-719_162..=2_932_896).contains(&v)),
                "unsupported pinned DuckDB date"
            );
        }
    }
    Ok(())
}

fn validate_result(batch: &arrow_array::RecordBatch) -> anyhow::Result<()> {
    validate_dates(batch)?;
    for column in batch.columns() {
        let values = column.as_any();
        let nul = if let Some(text) = values.downcast_ref::<arrow_array::StringArray>() {
            text.iter().flatten().any(|s| s.contains('\0'))
        } else if let Some(text) = values.downcast_ref::<arrow_array::LargeStringArray>() {
            text.iter().flatten().any(|s| s.contains('\0'))
        } else {
            false
        };
        anyhow::ensure!(!nul, "embedded NUL in pinned DuckDB text result");
    }
    Ok(())
}

fn validate(sources: &Sources) -> anyhow::Result<()> {
    for (name, source) in sources {
        for id in std::iter::once(name).chain(source.schema().fields().iter().map(|f| f.name())) {
            anyhow::ensure!(
                !id.is_empty()
                    && id
                        .bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_'),
                "unsupported pinned DuckDB identifier"
            );
        }
        for f in source.schema().fields() {
            anyhow::ensure!(
                f.extension_type_name().is_none()
                    && match f.data_type() {
                        DataType::Boolean
                        | DataType::Int8
                        | DataType::Int16
                        | DataType::Int32
                        | DataType::Int64
                        | DataType::Float32
                        | DataType::Float64
                        | DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Utf8View
                        | DataType::Date32 => true,
                        DataType::Decimal128(p, s) =>
                            *p > 0 && *p <= 38 && *s >= 0 && (*s as u8) <= *p,
                        _ => false,
                    },
                "unsupported pinned DuckDB field type"
            );
        }
    }
    Ok(())
}

impl Instance {
    fn query(
        &self,
        req: &Arc<Request>,
        sql: &str,
        started: Instant,
        reused: bool,
    ) -> anyhow::Result<ExecutionPipelineResult> {
        let conn = self.db.try_clone()?;
        *req.stop
            .handle
            .lock()
            .map_err(|_| anyhow::anyhow!("invalid interrupt handle"))? =
            Some(conn.interrupt_handle());
        *self
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("invalid slot"))? = Arc::downgrade(req);
        let opened = Instant::now();
        if let Some(trace) = &req.trace {
            trace.record_session_ms((opened - started).as_millis() as u64);
        }
        for (i, (name, _)) in req.sources.iter().enumerate() {
            req.check()?;
            conn.execute_batch(&format!(
                "CREATE TEMP VIEW \"{name}\" AS SELECT * FROM px_bound_scan({i})"
            ))?;
        }
        req.check()?;
        let registered = Instant::now();
        if let Some(trace) = &req.trace {
            trace.record_open_ms((registered - opened).as_millis() as u64);
        }
        let mut stmt = conn.prepare(sql)?;
        let prepared = Instant::now();
        if let Some(trace) = &req.trace {
            trace.record_plan_ms((prepared - registered).as_millis() as u64);
        }
        req.check()?;
        // Arrow alone loses type information. In particular UHUGEINT may
        // arrive as signed Decimal128, and UUID may arrive as plain text.
        use duckdb::core::LogicalTypeId as T;
        for index in 0..stmt.column_count() {
            let ty = stmt.column_logical_type(index);
            anyhow::ensure!(
                ty.get_alias().is_none()
                    && matches!(
                        ty.id(),
                        T::Boolean
                            | T::Tinyint
                            | T::Smallint
                            | T::Integer
                            | T::Bigint
                            | T::Float
                            | T::Double
                            | T::Varchar
                            | T::Date
                            | T::Decimal
                    ),
                "unsupported pinned DuckDB logical type"
            );
        }
        req.check()?;
        let stream = stmt.stream_arrow(duckdb::params![])?;
        req.check()?;
        let output = stream.get_schema();
        // The common conversion also supports display-only fallbacks. This
        // experiment requires a lossless pgwire type, including empty results.
        for field in output.fields() {
            anyhow::ensure!(
                matches!(
                    field.data_type(),
                    DataType::Boolean
                        | DataType::Int8
                        | DataType::Int16
                        | DataType::Int32
                        | DataType::Int64
                        | DataType::Float32
                        | DataType::Float64
                        | DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Date32
                        | DataType::Decimal128(_, 0..=38)
                ),
                "unsupported pinned DuckDB result type"
            );
        }
        let schema = arrow_schema_to_relational(&output);
        let mut rows = Vec::new();
        let mut conversion = Duration::ZERO;
        for batch in stream {
            req.check()?;
            let batch = batch?;
            let mut take = batch.num_rows();
            if let Some(limit) = req.controls.max_rows {
                take = take.min(limit.saturating_sub(rows.len()));
                if take < batch.num_rows() && req.controls.row_limit_mode == RowLimitMode::Error {
                    return Err(ExecutionError::RowLimitExceeded {
                        limit,
                        actual: limit.saturating_add(1),
                    }
                    .into());
                }
            }
            // Simple pgwire has no portal cap. The DuckDB memory budget
            // does not include this Rust result buffer.
            if rows.len().saturating_add(take) > 100_000 {
                return Err(ExecutionError::RowLimitExceeded {
                    limit: 100_000,
                    actual: 100_001,
                }
                .into());
            }
            let at = Instant::now();
            let result = batch.slice(0, take);
            validate_result(&result)?;
            rows.extend(record_batch_to_rows(&result));
            conversion += at.elapsed();
            if req.controls.row_limit_mode == RowLimitMode::Truncate
                && req.controls.max_rows == Some(rows.len())
            {
                break;
            }
        }
        req.check()?;
        let elapsed = prepared.elapsed().saturating_sub(conversion);
        tracing::info!(target:"proximadb::duckdb_pinned",reused,instance_us=(opened-started).as_micros() as u64,
            views_us=(registered-opened).as_micros() as u64,prepare_us=(prepared-registered).as_micros() as u64,
            execute_us=elapsed.as_micros() as u64,convert_us=conversion.as_micros() as u64,rows=rows.len(),"pinned DuckDbCompat completed");
        Ok(ExecutionPipelineResult { schema, rows })
    }
}
