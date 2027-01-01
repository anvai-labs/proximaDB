// Observability storage layer
//
// Provides:
// - Time-partitioned storage for logs
// - Time-series storage for metrics with downsampling
// - Trace storage with span assembly
// - Hot/warm/cold tiering
// - WAL-backed durability for all writes
// - SST-based rollup persistence for metric aggregates

/// Time-series metric storage with downsampling and aggregation.
pub mod metrics;
/// Time-partitioned log storage with hot/warm/cold tiering.
pub mod partitioned;
/// Persistent storage for downsampled metric rollup aggregates.
pub mod rollup_persistence;
/// Distributed trace storage with span assembly and querying.
pub mod traces;

// Re-export tier types
pub use partitioned::{PartitionTier, TierFlushResult};

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::sync::RwLock;
use tracing::{info, warn};

use self::traces::{TraceSpan, TraceSummary};
use crate::proto::proximadb_v1::{LogEntry, MetricSample, ObservabilityNamespaceConfig};
use crate::storage::persistence::write_ahead_log::wal_operations::{
    ObservabilityOperation, SharedWalWriter, UnifiedWALOperation, UnifiedWALReader, WriterTurn,
};

/// Directory, below the observability store's base, that holds the observability
/// WAL. Every trace goes into this one directory of segments
/// (`wal_{index:08}.log`), so no key in it says whose bytes it holds
/// (TD-METERDIR-1 step 12).
pub const OBSERVABILITY_WAL_DIR: &str = "observability_wal";

/// `{base_path}/observability_wal`: where the observability WAL segments live.
/// The one composer of that directory.
pub fn observability_wal_dir(base_path: &str) -> String {
    format!("{base_path}/{OBSERVABILITY_WAL_DIR}")
}

/// The inverse of [`observability_wal_dir`] for a key taken relative to a
/// base: `true` when the key is `observability_wal` or lies under
/// `observability_wal/` on a segment boundary. A shared directory: it names
/// no tenant.
pub fn is_observability_wal_key(key: &str) -> bool {
    key.strip_prefix(OBSERVABILITY_WAL_DIR)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// Observability storage service
///
/// Manages storage for logs, metrics, and traces across multiple namespaces.
/// Features:
/// - WAL-backed durability for all writes
/// - Time-partitioned log storage
/// - Time-series metric storage with downsampling
/// - Trace storage with span assembly
/// - Namespace isolation
#[derive(Clone)]
pub struct ObservabilityStorage {
    /// Namespace configurations
    namespaces: Arc<RwLock<HashMap<String, NamespaceStorage>>>,
    /// Base path for storage
    base_path: String,
    /// The log of the store. Every writer holds it: writers that arrive while a flush runs
    /// share the next one.
    wal_writer: Option<SharedWalWriter>,
    /// WAL path
    wal_path: String,
    /// The tasks the writes run in.
    writes: proximadb_io_trace::write_tasks::WriteTasks,
}

/// Storage for a single namespace
///
/// Isolated storage for a single observability namespace.
/// Contains separate storage engines for logs, metrics, and traces.
struct NamespaceStorage {
    /// Configuration
    config: ObservabilityNamespaceConfig,
    /// Partitioned log storage
    logs: partitioned::PartitionedStorage,
    /// Metric storage
    metrics: metrics::MetricStorage,
    /// Trace storage
    traces: traces::TraceStorage,
    /// False if the namespace and its data are in memory only.
    logged: bool,
}

impl NamespaceStorage {
    fn new(base_path: &str, name: &str, config: ObservabilityNamespaceConfig) -> Result<Self> {
        let path = format!("{base_path}/observability/{name}");
        Ok(Self {
            config,
            logs: partitioned::PartitionedStorage::new_for_namespace(
                &format!("{path}/logs"),
                name,
            )?,
            metrics: metrics::MetricStorage::new_for_namespace(&format!("{path}/metrics"), name)?,
            traces: traces::TraceStorage::new_for_namespace(&format!("{path}/traces"), name)?,
            logged: true,
        })
    }
}

impl ObservabilityStorage {
    /// Create a new observability storage (without WAL)
    pub fn new(base_path: &str) -> Self {
        Self {
            namespaces: Arc::new(RwLock::new(HashMap::new())),
            writes: Default::default(),
            base_path: base_path.to_string(),
            wal_writer: None,
            wal_path: String::new(),
        }
    }

    /// Create a new observability storage with WAL support
    pub async fn new_with_wal(base_path: &str) -> Result<Self> {
        let wal_path = observability_wal_dir(base_path);
        let wal_writer = SharedWalWriter::new(wal_path.clone())
            .await
            .context("Failed to create observability WAL writer")?;

        let mut storage = Self {
            namespaces: Arc::new(RwLock::new(HashMap::new())),
            writes: Default::default(),
            base_path: base_path.to_string(),
            wal_writer: Some(wal_writer),
            wal_path,
        };

        // Recover from WAL on startup
        storage.recover_from_wal().await?;

        Ok(storage)
    }

    /// The namespace a write of the log names, at this point of the replay. `None` for one the
    /// log deleted before: that write sits behind its own namespace's delete, was never
    /// answered, and is left out. It is counted in `dropped`.
    fn kept<'a>(
        namespaces: &'a HashMap<String, NamespaceStorage>,
        deleted: &std::collections::HashSet<String>,
        name: &str,
        dropped: &mut std::collections::BTreeMap<String, u64>,
    ) -> Result<Option<&'a NamespaceStorage>> {
        match namespaces.get(name) {
            Some(namespace) => Ok(Some(namespace)),
            None if deleted.contains(name) => {
                *dropped.entry(name.to_string()).or_default() += 1;
                Ok(None)
            }
            None => Err(missing(name)),
        }
    }

    /// Recover state from WAL on startup
    async fn recover_from_wal(&mut self) -> Result<()> {
        info!(
            "Recovering observability storage from WAL at: {}",
            self.wal_path
        );
        let reader = UnifiedWALReader::new(self.wal_path.clone()).await?;
        let entries = reader.read_all().await?;

        let mut recovered_logs = 0u64;
        let mut recovered_metrics = 0u64;
        let mut recovered_namespaces = 0u64;
        // A namespace the log deleted before this point of its replay, and the writes of the
        // log that sit behind their own namespace's delete.
        let mut deleted = std::collections::HashSet::new();
        let mut dropped = std::collections::BTreeMap::<String, u64>::new();

        for entry in entries {
            if entry.is_observability_operation()
                && let UnifiedWALOperation::ObservabilityOp(op) = entry.operation
            {
                // Of a write: the storage it goes to, or `None` when the log deleted its
                // namespace before it. That write was never answered: it is left out.
                let named = op.written_namespace();
                let held = if named.is_some() {
                    Some(self.namespaces.read().await)
                } else {
                    None
                };
                let written_to = match (&held, named) {
                    (Some(namespaces), Some(namespace)) => {
                        Self::kept(namespaces, &deleted, namespace, &mut dropped)?
                    }
                    _ => None,
                };
                match op {
                    ObservabilityOperation::CreateNamespace {
                        namespace,
                        config_json,
                    } => {
                        // An entry that cannot be applied stops the open: nothing of the
                        // log is served without it.
                        {
                            let config =
                                serde_json::from_str::<ObservabilityNamespaceConfig>(&config_json)
                                    .with_context(|| {
                                        format!(
                                            "the namespace {namespace} of the log cannot be read"
                                        )
                                    })?;
                            // Of two with one name the first has the data.
                            let mut namespaces = self.namespaces.write().await;
                            if let Entry::Vacant(free) = namespaces.entry(namespace) {
                                let storage =
                                    NamespaceStorage::new(&self.base_path, free.key(), config)?;
                                free.insert(storage);
                            }
                            recovered_namespaces += 1;
                        }
                    }
                    ObservabilityOperation::WriteLog { log, .. } => {
                        if let Some(ns) = written_to {
                            ns.logs.write(&log).await?;
                            recovered_logs += 1;
                        }
                    }
                    ObservabilityOperation::WriteLogs { logs, .. } => {
                        if let Some(ns) = written_to {
                            for log in logs {
                                ns.logs.write(&log).await?;
                                recovered_logs += 1;
                            }
                        }
                    }
                    ObservabilityOperation::WriteMetric { metric, .. } => {
                        if let Some(ns) = written_to {
                            ns.metrics.write(&metric).await?;
                            recovered_metrics += 1;
                        }
                    }
                    ObservabilityOperation::WriteMetrics { metrics, .. } => {
                        if let Some(ns) = written_to {
                            for metric in metrics {
                                ns.metrics.write(&metric).await?;
                                recovered_metrics += 1;
                            }
                        }
                    }
                    ObservabilityOperation::WriteSpan { span_json, .. } => {
                        let span = serde_json::from_str::<TraceSpan>(&span_json)
                            .context("a span of the log cannot be read")?;
                        if let Some(ns) = written_to {
                            ns.traces.write(&span).await?;
                        }
                    }
                    ObservabilityOperation::DeleteNamespace { namespace } => {
                        let mut namespaces = self.namespaces.write().await;
                        namespaces.remove(&namespace);
                        deleted.insert(namespace);
                    }
                }
            }
        }

        for (namespace, writes) in &dropped {
            warn!(
                "the log holds {writes} write(s) of the namespace '{namespace}' behind its delete: \
                 they were never answered and are left out"
            );
        }

        info!(
            "WAL recovery complete: {} namespaces, {} logs, {} metrics recovered",
            recovered_namespaces, recovered_logs, recovered_metrics
        );
        Ok(())
    }

    async fn create_namespace_to_end(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()> {
        info!("Creating observability namespace: {}", name);
        let taken = || anyhow::anyhow!("Namespace '{name}' already exists");
        let storage = NamespaceStorage::new(&self.base_path, name, config.clone())?;

        let config_json =
            serde_json::to_string(config).context("Failed to serialize namespace config")?;
        let operation = ObservabilityOperation::CreateNamespace {
            namespace: name.to_string(),
            config_json,
        };
        let mut namespaces = self.namespaces.write().await;
        if namespaces.contains_key(name) {
            return Err(taken());
        }
        let _turn = self.write_to_wal(vec![operation]).await?;

        // No other request can have created it meanwhile: the namespaces are held for writing.
        match namespaces.entry(name.to_string()) {
            Entry::Vacant(free) => {
                free.insert(storage);
                Ok(())
            }
            Entry::Occupied(_) => Err(taken()),
        }
    }

    async fn delete_namespace_to_end(&self, name: &str) -> Result<()> {
        info!("Deleting observability namespace: {}", name);
        let mut namespaces = self.namespaces.write().await;
        namespaces.get(name).ok_or_else(|| missing(name))?;
        // Also of an unlogged one: it may be in the log from an earlier run.
        let operation = ObservabilityOperation::DeleteNamespace {
            namespace: name.to_string(),
        };
        let _turn = self.write_to_wal(vec![operation]).await?;
        namespaces.remove(name);

        info!("Deleted observability namespace: {}", name);
        Ok(())
    }

    async fn write_logs_to_end(&self, namespace: &str, logs: Vec<LogEntry>) -> Result<()> {
        // One entry for each: an entry of the log has a largest size.
        let held = self.namespaces.read().await;
        let (ns, logged) = Self::logged(&held, namespace)?;
        // The turn of the write is held until the entries are in memory.
        let turn = if logged {
            let operations = logs
                .iter()
                .map(|log| ObservabilityOperation::WriteLog {
                    namespace: namespace.to_string(),
                    log: log.clone(),
                })
                .collect();
            Some(self.write_to_wal(operations).await?)
        } else {
            None
        };
        ns.logs.write_batch(&logs).await?;
        drop(turn);
        Ok(())
    }

    async fn write_metrics_to_end(
        &self,
        namespace: &str,
        metrics: Vec<MetricSample>,
    ) -> Result<()> {
        let held = self.namespaces.read().await;
        let (ns, logged) = Self::logged(&held, namespace)?;
        // The turn of the write is held until the samples are in memory.
        let turn = if logged {
            let operations = metrics
                .iter()
                .map(|metric| ObservabilityOperation::WriteMetric {
                    namespace: namespace.to_string(),
                    metric: metric.clone(),
                })
                .collect();
            Some(self.write_to_wal(operations).await?)
        } else {
            None
        };
        for metric in &metrics {
            ns.metrics.write(metric).await?;
        }
        drop(turn);
        Ok(())
    }

    async fn write_spans_to_end(&self, namespace: &str, spans: Vec<TraceSpan>) -> Result<()> {
        let held = self.namespaces.read().await;
        let (ns, logged) = Self::logged(&held, namespace)?;
        // The turn of the write is held until the spans are in memory.
        let turn = if logged {
            let mut operations = Vec::with_capacity(spans.len());
            for span in &spans {
                operations.push(ObservabilityOperation::WriteSpan {
                    namespace: namespace.to_string(),
                    span_json: serde_json::to_string(span)
                        .context("Failed to serialize trace span")?,
                });
            }
            Some(self.write_to_wal(operations).await?)
        } else {
            None
        };
        for span in &spans {
            ns.traces.write(span).await?;
        }
        drop(turn);
        Ok(())
    }

    /// Write the operations of one request to the log with one flush. They are durable when
    /// this returns; without a log they are not written. A flush that is running when the
    /// request arrives does not carry it: the request is written by the next one, with the
    /// requests that arrive until then.
    ///
    /// The turn of the request comes with it. Hold it until the change of the request is made:
    /// a writer whose write reached the log returns from it only when every writer before it
    /// has given its turn back (or failed, or went away), so the store changes its memory in
    /// the order of the log. The order in which callers see their answers is not promised.
    async fn write_to_wal(&self, operations: Vec<ObservabilityOperation>) -> Result<WriterTurn> {
        let Some(writer) = &self.wal_writer else {
            return Ok(WriterTurn::none());
        };
        let operations = operations.into_iter();
        let operations = operations.map(UnifiedWALOperation::ObservabilityOp);
        let (_, turn) = writer.append_all_durable(operations.collect()).await?;
        Ok(turn)
    }

    /// The namespace `name`, and whether what is written to it goes to the log. The caller
    /// holds the namespaces as long as it writes: see [`Self::write_logs`].
    fn logged<'a>(
        namespaces: &'a HashMap<String, NamespaceStorage>,
        name: &str,
    ) -> Result<(&'a NamespaceStorage, bool)> {
        let namespace = namespaces.get(name).ok_or_else(|| missing(name))?;
        Ok((namespace, namespace.logged))
    }

    /// Create a new namespace. An error if there is one of this name.
    ///
    /// The namespaces are held for writing from before the log write, as a delete holds them.
    /// So a create and a delete wait for each other before either is in the log, and neither
    /// waits for the other's turn with the namespaces in hand.
    pub async fn create_namespace(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()> {
        let store = self.clone();
        let (name, config) = (name.to_string(), config.clone());
        self.writes
            .run_to_end(async move { store.create_namespace_to_end(&name, &config).await })
            .await?
    }

    /// Make the namespace one whose data is in memory only; create it if there is none.
    pub async fn create_unlogged_namespace(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()> {
        let storage = NamespaceStorage::new(&self.base_path, name, config.clone())?;
        let mut namespaces = self.namespaces.write().await;
        let namespace = namespaces.entry(name.to_string()).or_insert(storage);
        namespace.logged = false;
        Ok(())
    }

    /// Every namespace, also those of earlier runs, with its configuration.
    pub async fn namespaces(&self) -> Vec<(String, ObservabilityNamespaceConfig)> {
        let namespaces = self.namespaces.read().await;
        namespaces
            .iter()
            .map(|(name, namespace)| (name.clone(), namespace.config.clone()))
            .collect()
    }

    /// Delete a namespace. The namespaces are held for writing from before the log write:
    /// no write to the namespace is logged after its delete, so none is answered after it.
    pub async fn delete_namespace(&self, name: &str) -> Result<()> {
        let store = self.clone();
        let name = name.to_string();
        self.writes
            .run_to_end(async move { store.delete_namespace_to_end(&name).await })
            .await?
    }

    /// Write log entries. They are all durable when this returns; after an error none of
    /// them is read. The namespaces stay read from the look-up to the end: a delete holds them
    /// for writing from before its own log write, so no write is logged behind it.
    pub async fn write_logs(&self, namespace: &str, logs: Vec<LogEntry>) -> Result<()> {
        let store = self.clone();
        let namespace = namespace.to_string();
        self.writes
            .run_to_end(async move { store.write_logs_to_end(&namespace, logs).await })
            .await?
    }

    /// Write metric samples, as [`Self::write_logs`] does.
    pub async fn write_metrics(&self, namespace: &str, metrics: Vec<MetricSample>) -> Result<()> {
        let store = self.clone();
        let namespace = namespace.to_string();
        self.writes
            .run_to_end(async move { store.write_metrics_to_end(&namespace, metrics).await })
            .await?
    }

    /// Write trace spans, as [`Self::write_logs`] does.
    pub async fn write_spans(&self, namespace: &str, spans: Vec<TraceSpan>) -> Result<()> {
        let store = self.clone();
        let namespace = namespace.to_string();
        self.writes
            .run_to_end(async move { store.write_spans_to_end(&namespace, spans).await })
            .await?
    }

    /// Query logs
    pub async fn query_logs(
        &self,
        namespace: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<LogEntry>> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| missing(namespace))?;

        ns.logs.query(start_ns, end_ns, limit).await
    }

    /// Query metrics
    pub async fn query_metrics(
        &self,
        namespace: &str,
        metric_name: &str,
        start_ns: i64,
        end_ns: i64,
    ) -> Result<Vec<MetricSample>> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| missing(namespace))?;

        ns.metrics.query(metric_name, start_ns, end_ns).await
    }

    /// Query trace by ID
    pub async fn query_trace(&self, namespace: &str, trace_id: &str) -> Result<Vec<TraceSpan>> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| missing(namespace))?;

        ns.traces.query_by_trace_id(trace_id).await
    }

    /// Query traces by time range
    pub async fn query_traces_by_time(
        &self,
        namespace: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<traces::TraceSummary>> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| missing(namespace))?;

        ns.traces.query_by_time(start_ns, end_ns, limit).await
    }

    /// Query traces by service
    pub async fn query_traces_by_service(
        &self,
        namespace: &str,
        service: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<traces::TraceSummary>> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| missing(namespace))?;

        ns.traces
            .query_by_service(service, start_ns, end_ns, limit)
            .await
    }

    /// Get storage statistics for a namespace
    pub async fn stats(&self, namespace: &str) -> Result<ObservabilityStorageStats> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| missing(namespace))?;

        // Calculate total bytes from logs, metrics, and traces
        let log_bytes = ns.logs.total_bytes().await;
        let metric_bytes = ns.metrics.total_bytes().await;
        let trace_bytes = ns.traces.total_bytes().await;

        Ok(ObservabilityStorageStats {
            log_count: ns.logs.count().await,
            metric_series_count: ns.metrics.series_count().await,
            trace_count: ns.traces.count().await,
            total_bytes: log_bytes + metric_bytes + trace_bytes,
        })
    }
}

fn missing(namespace: &str) -> anyhow::Error {
    anyhow::anyhow!("Namespace '{namespace}' not found")
}

/// Storage statistics — the `ObservabilityStorageStats` value type is defined
/// in `proximadb_observability_engine::model` (so the storage port can name it
/// without an upward edge); re-imported here.
pub use crate::observability::ObservabilityStorageStats;

/// Backwards-compat alias for [`ObservabilityStorageStats`].
pub type StorageStats = ObservabilityStorageStats;

/// Dependency-inversion: the observability facade (in the engine crate) holds
/// `Arc<dyn ObservabilityStoragePort>`; this concrete WAL-backed storage impls
/// it by delegating to the existing inherent methods. The composition root
/// injects the concrete storage (coerced to the port) into the facade.
#[async_trait::async_trait]
impl crate::observability::ObservabilityStoragePort for ObservabilityStorage {
    async fn create_namespace(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()> {
        self.create_namespace(name, config).await
    }

    async fn delete_namespace(&self, name: &str) -> Result<()> {
        self.delete_namespace(name).await
    }

    async fn create_unlogged_namespace(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()> {
        self.create_unlogged_namespace(name, config).await
    }

    async fn namespaces(&self) -> Vec<(String, ObservabilityNamespaceConfig)> {
        self.namespaces().await
    }

    async fn write_logs(&self, namespace: &str, logs: Vec<LogEntry>) -> Result<()> {
        self.write_logs(namespace, logs).await
    }

    async fn write_metrics(&self, namespace: &str, metrics: Vec<MetricSample>) -> Result<()> {
        self.write_metrics(namespace, metrics).await
    }

    async fn write_spans(&self, namespace: &str, spans: Vec<TraceSpan>) -> Result<()> {
        self.write_spans(namespace, spans).await
    }

    async fn query_trace(&self, namespace: &str, trace_id: &str) -> Result<Vec<TraceSpan>> {
        self.query_trace(namespace, trace_id).await
    }

    async fn query_traces_by_time(
        &self,
        namespace: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<TraceSummary>> {
        self.query_traces_by_time(namespace, start_ns, end_ns, limit)
            .await
    }

    async fn stats(&self, namespace: &str) -> Result<ObservabilityStorageStats> {
        self.stats(namespace).await
    }

    async fn query_traces_by_service(
        &self,
        namespace: &str,
        service: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<TraceSummary>> {
        self.query_traces_by_service(namespace, service, start_ns, end_ns, limit)
            .await
    }

    async fn query_logs(
        &self,
        namespace: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<LogEntry>> {
        self.query_logs(namespace, start_ns, end_ns, limit).await
    }

    async fn query_metrics(
        &self,
        namespace: &str,
        metric_name: &str,
        start_ns: i64,
        end_ns: i64,
    ) -> Result<Vec<MetricSample>> {
        self.query_metrics(namespace, metric_name, start_ns, end_ns)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::persistence::write_ahead_log::manifest_contract_tests::FlushDoor;
    use crate::storage::persistence::write_ahead_log::unified_wal_listing_tests::a_later_writer_that_must_wait;

    #[test]
    fn test_storage_stats() {
        let stats = ObservabilityStorageStats {
            log_count: 1000,
            metric_series_count: 50,
            trace_count: 100,
            total_bytes: 1024 * 1024,
        };
        assert_eq!(stats.log_count, 1000);
    }

    /// A log entry with fields could be written and not read back: no later start succeeded.
    #[tokio::test]
    async fn logs_with_fields_are_there_after_a_restart() -> Result<()> {
        use crate::proto::proximadb_v1::{SqlArray, SqlValue, sql_value::Value};
        let folder = tempfile::tempdir()?;
        let base = folder.path().to_string_lossy().into_owned();
        let sql = |value| SqlValue { value: Some(value) };
        let list = SqlArray {
            values: vec![sql(Value::NullValue(0)), sql(Value::BytesValue(vec![0xff]))],
        };
        let log = LogEntry {
            timestamp_ns: 1_000,
            message: "paid".to_string(),
            fields: HashMap::from([
                ("order".to_string(), sql(Value::Int64Value(i64::MAX))),
                ("list".to_string(), sql(Value::ArrayValue(list))),
            ]),
            ..Default::default()
        };

        let storage = ObservabilityStorage::new_with_wal(&base).await?;
        storage
            .create_namespace("shop", &Default::default())
            .await?;
        storage.write_logs("shop", vec![log.clone()]).await?;
        // Without one after it, an entry that cannot be read is taken for a cut-off one.
        storage.write_logs("shop", vec![log.clone()]).await?;
        drop(storage);

        let storage = ObservabilityStorage::new_with_wal(&base).await?;
        let logs = storage.query_logs("shop", 0, i64::MAX, 10).await?;
        assert_eq!(logs, [log.clone(), log]);
        Ok(())
    }

    /// A store with the namespace `ns`, its log behind a door.
    async fn a_store_behind_a_door(
        folder: &std::path::Path,
    ) -> Result<(Arc<ObservabilityStorage>, SharedWalWriter, Arc<FlushDoor>)> {
        let wal = format!("file://{}/observability_wal", folder.display());
        let (filesystem, door) = FlushDoor::over_disk(&wal).await?;
        let writer = SharedWalWriter::new_with_filesystem(wal.clone(), filesystem).await?;
        let mut store = ObservabilityStorage::new(&folder.to_string_lossy());
        store.wal_writer = Some(writer.clone());
        store.wal_path = wal;
        store.create_namespace("ns", &Default::default()).await?;
        Ok((Arc::new(store), writer, door))
    }

    fn a_line() -> Vec<LogEntry> {
        vec![LogEntry {
            timestamp_ns: 1,
            message: "a line".to_string(),
            ..Default::default()
        }]
    }

    async fn lines(store: &ObservabilityStorage) -> usize {
        let namespaces = store.namespaces.read().await;
        let found = namespaces["ns"].logs.query(0, i64::MAX, 10).await;
        found.map_or(0, |found| found.len())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_later_writer_waits_until_the_lines_before_it_are_in_memory() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let (store, writer, door) = a_store_behind_a_door(folder.path()).await?;
        let namespaces = store.namespaces.read().await;
        let change_held_open = namespaces["ns"].logs.hold_writes().await;
        let write = tokio::spawn({
            let store = Arc::clone(&store);
            async move { store.write_logs("ns", a_line()).await }
        });
        while door.flushes() < 2 {
            tokio::task::yield_now().await;
        }
        let later = a_later_writer_that_must_wait(&writer, &door, 3).await;
        drop(change_held_open);
        drop(namespaces);
        later.await??;
        write.await??;
        assert_eq!(lines(&store).await, 1);
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn lines_whose_caller_goes_away_during_the_flush_are_still_there() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let (store, _writer, door) = a_store_behind_a_door(folder.path()).await?;
        door.shut();
        let caller = tokio::spawn({
            let store = Arc::clone(&store);
            async move { store.write_logs("ns", a_line()).await }
        });
        door.held().await;
        caller.abort();
        assert!(caller.await.is_err(), "the caller was not stopped");
        door.open();
        tokio::time::timeout(std::time::Duration::from_secs(20), async {
            while lines(&store).await < 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the lines are in the log and the store never held them");
        Ok(())
    }
}
