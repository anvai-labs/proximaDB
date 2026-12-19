//! Flush-to-index integration stubs.
//!
//! Deprecated (TD-AXIS-3): flush-to-AXIS goes through the shared
//! `axis_flush_hook`. The only per-engine EventLog module left is the SST one
//! (`sst/flush_eventlog_integration.rs`), which consults the EventLog for
//! compaction readiness. These types are preserved for compatibility with
//! existing root-crate import paths.

/// Placeholder for compatibility
pub struct FlushIntegration;

/// Placeholder for compatibility
#[derive(Debug, Clone)]
pub struct FlushConfig {
    /// Whether flush-to-index integration is enabled.
    pub enabled: bool,
}

/// Placeholder for compatibility
#[derive(Debug, Clone)]
pub struct FlushStats {
    /// Total number of flush events processed.
    pub total_flushes: u64,
}
