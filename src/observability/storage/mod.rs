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
use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::sync::{Mutex, RwLock};
use tracing::info;

use self::traces::{TraceSpan, TraceSummary};
use crate::proto::proximadb_v1::{LogEntry, MetricSample, ObservabilityNamespaceConfig};
use crate::storage::persistence::write_ahead_log::wal_operations::{
    ObservabilityOperation, UnifiedWALOperation, UnifiedWALReader, UnifiedWALWriter,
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
pub struct ObservabilityStorage {
    /// Namespace configurations
    namespaces: RwLock<HashMap<String, NamespaceStorage>>,
    /// Base path for storage
    base_path: String,
    /// WAL writer for durability
    wal_writer: Arc<Mutex<Option<UnifiedWALWriter>>>,
    /// WAL path
    wal_path: String,
}

/// Storage for a single namespace
///
/// Isolated storage for a single observability namespace.
/// Contains separate storage engines for logs, metrics, and traces.
struct NamespaceStorage {
    /// Configuration
    #[allow(dead_code)]
    config: ObservabilityNamespaceConfig,
    /// Partitioned log storage
    logs: partitioned::PartitionedStorage,
    /// Metric storage
    metrics: metrics::MetricStorage,
    /// Trace storage
    traces: traces::TraceStorage,
}

impl ObservabilityStorage {
    /// Create a new observability storage (without WAL)
    pub fn new(base_path: &str) -> Self {
        Self {
            namespaces: RwLock::new(HashMap::new()),
            base_path: base_path.to_string(),
            wal_writer: Arc::new(Mutex::new(None)),
            wal_path: String::new(),
        }
    }

    /// Create a new observability storage with WAL support
    pub async fn new_with_wal(base_path: &str) -> Result<Self> {
        let wal_path = observability_wal_dir(base_path);
        let wal_writer = UnifiedWALWriter::new(wal_path.clone())
            .await
            .context("Failed to create observability WAL writer")?;

        let mut storage = Self {
            namespaces: RwLock::new(HashMap::new()),
            base_path: base_path.to_string(),
            wal_writer: Arc::new(Mutex::new(Some(wal_writer))),
            wal_path,
        };

        // Recover from WAL on startup
        storage.recover_from_wal().await?;

        Ok(storage)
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

        for entry in entries {
            if entry.is_observability_operation()
                && let UnifiedWALOperation::ObservabilityOp(op) = entry.operation
            {
                match op {
                    ObservabilityOperation::CreateNamespace {
                        namespace,
                        config_json,
                    } => {
                        if let Ok(config) =
                            serde_json::from_str::<ObservabilityNamespaceConfig>(&config_json)
                        {
                            // Replay namespace creation (without WAL write)
                            let namespace_path =
                                format!("{}/observability/{}", self.base_path, namespace);
                            let namespace_storage = NamespaceStorage {
                                config: config.clone(),
                                logs: partitioned::PartitionedStorage::new_for_namespace(
                                    &format!("{}/logs", namespace_path),
                                    &namespace,
                                )?,
                                metrics: metrics::MetricStorage::new_for_namespace(
                                    &format!("{}/metrics", namespace_path),
                                    &namespace,
                                )?,
                                traces: traces::TraceStorage::new_for_namespace(
                                    &format!("{}/traces", namespace_path),
                                    &namespace,
                                )?,
                            };
                            let mut namespaces = self.namespaces.write().await;
                            namespaces.insert(namespace, namespace_storage);
                            recovered_namespaces += 1;
                        }
                    }
                    ObservabilityOperation::WriteLog { namespace, log } => {
                        let namespaces = self.namespaces.read().await;
                        if let Some(ns) = namespaces.get(&namespace) {
                            let _ = ns.logs.write(&log).await;
                            recovered_logs += 1;
                        }
                    }
                    ObservabilityOperation::WriteLogs { namespace, logs } => {
                        let namespaces = self.namespaces.read().await;
                        if let Some(ns) = namespaces.get(&namespace) {
                            for log in logs {
                                let _ = ns.logs.write(&log).await;
                                recovered_logs += 1;
                            }
                        }
                    }
                    ObservabilityOperation::WriteMetric { namespace, metric } => {
                        let namespaces = self.namespaces.read().await;
                        if let Some(ns) = namespaces.get(&namespace) {
                            let _ = ns.metrics.write(&metric).await;
                            recovered_metrics += 1;
                        }
                    }
                    ObservabilityOperation::WriteMetrics { namespace, metrics } => {
                        let namespaces = self.namespaces.read().await;
                        if let Some(ns) = namespaces.get(&namespace) {
                            for metric in metrics {
                                let _ = ns.metrics.write(&metric).await;
                                recovered_metrics += 1;
                            }
                        }
                    }
                    ObservabilityOperation::WriteSpan {
                        namespace,
                        span_json,
                    } => {
                        let namespaces = self.namespaces.read().await;
                        if let Some(ns) = namespaces.get(&namespace)
                            && let Ok(span) = serde_json::from_str::<TraceSpan>(&span_json)
                        {
                            let _ = ns.traces.write(&span).await;
                        }
                    }
                    ObservabilityOperation::DeleteNamespace { namespace } => {
                        let mut namespaces = self.namespaces.write().await;
                        namespaces.remove(&namespace);
                    }
                }
            }
        }

        info!(
            "WAL recovery complete: {} namespaces, {} logs, {} metrics recovered",
            recovered_namespaces, recovered_logs, recovered_metrics
        );
        Ok(())
    }

    /// Write operation to WAL (if enabled)
    async fn write_to_wal(&self, operation: ObservabilityOperation) -> Result<()> {
        let mut wal_guard = self.wal_writer.lock().await;
        if let Some(ref mut writer) = *wal_guard {
            let wal_op = UnifiedWALOperation::ObservabilityOp(operation);
            writer.append(wal_op).await?;
        }
        Ok(())
    }

    /// Flush WAL to disk
    pub async fn flush_wal(&self) -> Result<()> {
        let mut wal_guard = self.wal_writer.lock().await;
        if let Some(ref mut writer) = *wal_guard {
            writer.flush().await?;
        }
        Ok(())
    }

    /// Create a new namespace
    pub async fn create_namespace(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()> {
        info!("Creating observability namespace: {}", name);

        // Write to WAL first
        let config_json =
            serde_json::to_string(config).context("Failed to serialize namespace config")?;
        self.write_to_wal(ObservabilityOperation::CreateNamespace {
            namespace: name.to_string(),
            config_json,
        })
        .await?;

        let namespace_path = format!("{}/observability/{}", self.base_path, name);

        let namespace_storage = NamespaceStorage {
            config: config.clone(),
            logs: partitioned::PartitionedStorage::new_for_namespace(
                &format!("{}/logs", namespace_path),
                name,
            )?,
            metrics: metrics::MetricStorage::new_for_namespace(
                &format!("{}/metrics", namespace_path),
                name,
            )?,
            traces: traces::TraceStorage::new_for_namespace(
                &format!("{}/traces", namespace_path),
                name,
            )?,
        };

        let mut namespaces = self.namespaces.write().await;
        namespaces.insert(name.to_string(), namespace_storage);

        Ok(())
    }

    /// Delete a namespace
    pub async fn delete_namespace(&self, name: &str) -> Result<()> {
        info!("Deleting observability namespace: {}", name);

        // Write to WAL first
        self.write_to_wal(ObservabilityOperation::DeleteNamespace {
            namespace: name.to_string(),
        })
        .await?;

        // Remove from in-memory map
        let mut namespaces = self.namespaces.write().await;
        namespaces
            .remove(name)
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", name))?;

        info!("Deleted observability namespace: {}", name);
        Ok(())
    }

    /// Write a log entry
    pub async fn write_log(&self, namespace: &str, log: &LogEntry) -> Result<()> {
        // Write to WAL first
        self.write_to_wal(ObservabilityOperation::WriteLog {
            namespace: namespace.to_string(),
            log: log.clone(),
        })
        .await?;

        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

        ns.logs.write(log).await
    }

    /// Write a metric sample
    pub async fn write_metric(&self, namespace: &str, metric: &MetricSample) -> Result<()> {
        // Write to WAL first
        self.write_to_wal(ObservabilityOperation::WriteMetric {
            namespace: namespace.to_string(),
            metric: metric.clone(),
        })
        .await?;

        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

        ns.metrics.write(metric).await
    }

    /// Write a trace span
    pub async fn write_span(&self, namespace: &str, span: &TraceSpan) -> Result<()> {
        // Write to WAL first (serialize span to JSON)
        let span_json = serde_json::to_string(span).context("Failed to serialize trace span")?;
        self.write_to_wal(ObservabilityOperation::WriteSpan {
            namespace: namespace.to_string(),
            span_json,
        })
        .await?;

        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

        ns.traces.write(span).await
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
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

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
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

        ns.metrics.query(metric_name, start_ns, end_ns).await
    }

    /// Query trace by ID
    pub async fn query_trace(&self, namespace: &str, trace_id: &str) -> Result<Vec<TraceSpan>> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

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
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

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
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

        ns.traces
            .query_by_service(service, start_ns, end_ns, limit)
            .await
    }

    /// Get storage statistics for a namespace
    pub async fn stats(&self, namespace: &str) -> Result<ObservabilityStorageStats> {
        let namespaces = self.namespaces.read().await;
        let ns = namespaces
            .get(namespace)
            .ok_or_else(|| anyhow::anyhow!("Namespace '{}' not found", namespace))?;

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

    async fn write_log(&self, namespace: &str, log: &LogEntry) -> Result<()> {
        self.write_log(namespace, log).await
    }

    async fn write_metric(&self, namespace: &str, metric: &MetricSample) -> Result<()> {
        self.write_metric(namespace, metric).await
    }

    async fn write_span(&self, namespace: &str, span: &TraceSpan) -> Result<()> {
        self.write_span(namespace, span).await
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
        storage.write_log("shop", &log).await?;
        // Without one after it, an entry that cannot be read is taken for a cut-off one.
        storage.write_log("shop", &log).await?;
        storage.flush_wal().await?;
        drop(storage);

        let storage = ObservabilityStorage::new_with_wal(&base).await?;
        let logs = storage.query_logs("shop", 0, i64::MAX, 10).await?;
        assert_eq!(logs, [log.clone(), log]);
        Ok(())
    }
}
