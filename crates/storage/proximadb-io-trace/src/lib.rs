//! # ProximaDB Query-Scoped I/O Trace, Metering, and Route-Explain
//!
//! Extracted from `proximadb-observability-engine` under TD-OBSXTRACT-1 so the
//! co-design query-scoped I/O trace substrate (C0), metering-event builders,
//! external OTLP metering push, trace envelope/batcher/sampling/retention
//! pipeline, and route-explain builders live in an unfrozen storage-layer crate
//! rather than inside the frozen observability modality crate (ADR-105 D3 / §3.2).

/// Per-query I/O trace bus (co-design C0 — physical-dimension trace substrate).
pub mod io_trace;
/// Metering event builder — SearchPlanTrace → operator metering-event JSON.
pub mod metering_event;
/// TD-161 external OTLP metering push (ADR-027 dual-sink push half). Feature
/// `otlp-metering` + runtime-gated by `PROXIMADB_OTLP_ENDPOINT`; no-ops otherwise.
pub mod metering_otlp;
/// `ObjectStore` decorator feeding the per-query io_trace (ADR-030/TD-158).
pub mod object_store_trace;
/// Route explain builder — human-readable explanation from a SearchPlanTrace.
pub mod route_explain;
/// SearchPlanTrace — per-query telemetry envelope (KRU billing + learned planner).
pub mod search_plan_trace;
/// Post-execution SearchPlanTrace builder.
pub mod search_plan_trace_builder;
/// Trace batcher — bundles N traces into one POST for the async billing sink.
pub mod trace_batcher;
/// Trace digest — stable FNV-1a hash for billing dedup / idempotency keys.
pub mod trace_digest;
/// TD-TRACE-2 S3 — the durable io_trace record envelope (ADR-066 D1): a
/// homogeneous header + modality-tagged payload, built from an `IoTraceSnapshot`.
pub mod trace_envelope;
/// Trace fingerprint — shape-only hash for incident-triage grouping.
pub mod trace_fingerprint;
/// Trace retention policy — companion to trace_sampling; per-tier age windows.
pub mod trace_retention;
/// Trace sampling policy — LLD-anchored down-sampling by tier + load.
pub mod trace_sampling;

/// A store's write runs to its end whether or not its caller still waits.
pub mod write_tasks;
