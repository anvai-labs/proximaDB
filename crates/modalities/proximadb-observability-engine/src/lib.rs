//! # ProximaDB Observability Engine
//!
//! Runtime implementation of ProximaDB's observability surface — predicate
//! diagnostics, embedding/rank precision metrics, workload-mix/tenant-label
//! helpers, alerting, audit, and the logs/metrics/traces ingestion/query
//! facades. The query-scoped I/O trace substrate, metering, trace pipeline, and
//! route-explain modules live in `proximadb-io-trace` (TD-OBSXTRACT-1) and are
//! re-exported here so existing paths resolve unchanged.
//!
//! ## Extraction status (root-crate decomposition)
//!
//! Slices 1–2 extracted the foundation-pure leaves (alerting/audit/trace,
//! promql/tantivy/metrics, buffer/parser). **Slice 3** landed the *facade*
//! behind [`ObservabilityStoragePort`] (dependency inversion): `service`
//! (`ObservabilityService` + param/result structs) and the `query`/`ingestion`
//! facades (`ObservabilityQueryEngine`/`ObservabilityIngester`) live here and
//! hold `Arc<dyn ObservabilityStoragePort>`. The root composition root injects
//! the concrete WAL-backed `ObservabilityStorage` (which impls the port). The
//! format *adapters* (OTLP/Syslog/CEF/… ingress servers) and `storage/` (WAL
//! up-edges) remain in the root `src/observability/`, as does the
//! `impl ObservabilityStorageOperations` (root-local trait).
//!
//! **Slice 2a** extracted `rank_metrics` (rank-pipeline Prometheus metrics —
//! `RankPipelineMetrics`/`PrometheusRankSink`/`ModelCacheMetricsObserver`, deps
//! only `prometheus` + fully-qualified `proximadb_rank_*` trait impls); the root
//! re-exports it so `/metrics/prometheus` and its callers resolve unchanged.
//!
//! The root `crate::observability` module re-exports this crate (and
//! `proximadb-io-trace` directly for the 13 extracted I/O-trace/metering/explain
//! modules), so inbound callers (`crate::*`) are unchanged.
//!
//! ## Foundation
//!
//! The modules here depend only on foundation types (`proximadb-data-model`,
//! `proximadb-kernel`, `proximadb-records`, `proximadb-tenant`), the storage
//! I/O-trace crate (`proximadb-io-trace`), and horizontal crates (serde, tokio,
//! prometheus). No upward edge into the root.

/// Proto re-export so moved modules' `crate::proto::proximadb_v1::*` paths
/// resolve (mirrors the root `src/proto/mod.rs`). Add more re-exports as the
/// extracted surface grows.
pub mod proto {
    pub use proximadb_proto::proximadb_v1;
}

/// Plain-data types shared across the observability storage seam
/// (`TraceSpan`, `TraceSummary`, `ObservabilityStorageStats`).
pub mod model;
/// Dependency-inversion port for the observability storage layer
/// (`ObservabilityStoragePort`) — dissolves the facade→storage up-edge.
pub mod ports;
/// Top-level observability service facade (`ObservabilityService`) + the
/// ingestion/query param/result structs. Holds `Arc<dyn ObservabilityStoragePort>`;
/// the root injects the concrete WAL-backed `ObservabilityStorage`.
pub mod service;

pub use model::{ObservabilityStorageStats, TraceSpan, TraceSummary};
pub use ports::ObservabilityStoragePort;

/// Alerting engine — rule-based evaluation, escalation, persistence, notifications.
pub mod alerting;
/// Audit logging for compliance and security event tracking.
pub mod audit;
/// High-throughput ingestion pipeline — foundation-pure leaves (`buffer`,
/// `parser`). The facade + format adapters remain in the root.
pub mod ingestion;
/// Embedding-precision metrics — Prometheus gauges/counters.
pub mod precision_metrics;
/// TD-064 predicate diagnostics bus — recall-shortfall events from deep search.
pub mod predicate_diagnostics;
/// Query engine for logs, metrics, and traces — foundation-pure leaves
/// (`promql`, `tantivy_log_index`, `metrics`). The facade + logs + traces
/// remain in the root.
pub mod query;
/// Rank-pipeline metrics — Prometheus histograms/counters per RANKING_FRAMEWORK_SPEC
/// NFR-8 (R-7c.4d follow-up). Extracted from the root (Slice 2a); deps only
/// `prometheus` + the `proximadb_rank_*` trait impls.
pub mod rank_metrics;
pub mod search_rank_metrics;
/// Tenant Prometheus label resolver — bounded cardinality-safe label resolution.
pub mod tenant_label;
/// Workload mix detector — fingerprint counts → typed summary for tier hints.
pub mod workload_mix;

// Re-exports of the 13 query-scoped I/O trace, metering, and route-explain
// modules moved to `proximadb-io-trace` (TD-OBSXTRACT-1) so existing paths
// (`proximadb_observability_engine::<mod>` and internal `crate::search_plan_trace`)
// resolve unchanged.
pub use proximadb_io_trace::{
    io_trace, metering_event, metering_otlp, object_store_trace, route_explain, search_plan_trace,
    search_plan_trace_builder, trace_batcher, trace_digest, trace_envelope, trace_fingerprint,
    trace_retention, trace_sampling,
};
