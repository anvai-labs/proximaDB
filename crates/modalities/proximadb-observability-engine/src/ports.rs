//! Dependency-inversion port for the observability storage layer.
//!
//! The observability facade (`ObservabilityService` / `Ingester` / `QueryEngine`)
//! lives in this crate; the concrete WAL-backed `ObservabilityStorage` lives in
//! the root `src/observability/storage/` (it carries root-storage up-edges:
//! `UnifiedWALReader/Writer`, `FlushParameters`). This port dissolves the
//! facade→storage up-edge: the facade holds `Arc<dyn ObservabilityStoragePort>`
//! and the root `ObservabilityStorage` impls it; the composition root injects
//! the concrete storage (coerced to the port) into the facade.
//!
//! The surface is exactly the methods the facade (and the root query-facade
//! strategy via `QueryEngine::storage()`) calls on storage — measured via
//! compile-time grep (the `graph_edge` CALLS view over-approximates via
//! trait-impl devirtualization).

use anyhow::Result;

use crate::model::{ObservabilityStorageStats, TraceSpan, TraceSummary};
use crate::proto::proximadb_v1::{LogEntry, MetricSample, ObservabilityNamespaceConfig};

/// Namespace-scoped observability storage the facade depends on.
#[async_trait::async_trait]
pub trait ObservabilityStoragePort: Send + Sync {
    /// Create + initialize storage for a namespace. An error if there is one of this name.
    async fn create_namespace(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()>;

    /// A namespace for data that nobody was promised, such as query telemetry: it and what is
    /// written to it are in memory only, and gone after a restart. If there is a namespace of
    /// this name, that one takes this role.
    async fn create_unlogged_namespace(
        &self,
        name: &str,
        config: &ObservabilityNamespaceConfig,
    ) -> Result<()>;

    /// Every namespace, also those of earlier runs, with its configuration.
    async fn namespaces(&self) -> Vec<(String, ObservabilityNamespaceConfig)>;

    /// Delete a namespace and its data.
    async fn delete_namespace(&self, name: &str) -> Result<()>;

    /// Write log entries. They are all durable when this returns; after an error none of them
    /// is read.
    async fn write_logs(&self, namespace: &str, logs: Vec<LogEntry>) -> Result<()>;

    /// Write metric samples, as [`Self::write_logs`] does.
    async fn write_metrics(&self, namespace: &str, metrics: Vec<MetricSample>) -> Result<()>;

    /// Write trace spans, as [`Self::write_logs`] does.
    async fn write_spans(&self, namespace: &str, spans: Vec<TraceSpan>) -> Result<()>;

    /// Look up all spans for a single trace id.
    async fn query_trace(&self, namespace: &str, trace_id: &str) -> Result<Vec<TraceSpan>>;

    /// Summarize traces overlapping a time window (capped at `limit`).
    async fn query_traces_by_time(
        &self,
        namespace: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<TraceSummary>>;

    /// Summarize traces for a single service in a time window (capped at `limit`).
    async fn query_traces_by_service(
        &self,
        namespace: &str,
        service: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<TraceSummary>>;

    /// Query raw log entries overlapping a time window (capped at `limit`).
    async fn query_logs(
        &self,
        namespace: &str,
        start_ns: i64,
        end_ns: i64,
        limit: usize,
    ) -> Result<Vec<LogEntry>>;

    /// Query raw metric samples for one metric over a time window.
    async fn query_metrics(
        &self,
        namespace: &str,
        metric_name: &str,
        start_ns: i64,
        end_ns: i64,
    ) -> Result<Vec<MetricSample>>;

    /// Per-namespace storage statistics.
    async fn stats(&self, namespace: &str) -> Result<ObservabilityStorageStats>;
}
