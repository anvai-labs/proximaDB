//! Prometheus instruments for the embedding service.
//!
//! Exposed under the existing `/metrics` endpoint in `proximadb-server`.
//! Metric names follow the `proximadb_embed_*` namespace so existing
//! dashboards and alerts can be extended without churn.

use once_cell::sync::Lazy;
use prometheus::{HistogramOpts, HistogramVec, IntCounterVec, IntGaugeVec, Opts};

fn register_optional<T: prometheus::core::Collector + Clone + 'static>(
    name: &'static str,
    built: prometheus::Result<T>,
) -> Option<T> {
    let metric = match built {
        Ok(m) => m,
        Err(err) => {
            tracing::error!(
                metric = name,
                error = %err,
                "failed to construct embedding metric descriptor"
            );
            return None;
        }
    };
    if let Err(err) = prometheus::register(Box::new(metric.clone())) {
        tracing::warn!(
            metric = name,
            error = %err,
            "failed to register embedding metric (using unregistered fallback)"
        );
    }
    Some(metric)
}

pub static EMBED_LATENCY_MS: Lazy<Option<HistogramVec>> = Lazy::new(|| {
    register_optional(
        "proximadb_embed_latency_ms",
        HistogramVec::new(
            HistogramOpts::new(
                "proximadb_embed_latency_ms",
                "Latency of a single embedding batch in milliseconds.",
            )
            // 1ms .. 10s
            .buckets(vec![
                1.0, 5.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0,
            ]),
            &["route", "priority"],
        ),
    )
});

pub static EMBED_BATCH_SIZE: Lazy<Option<HistogramVec>> = Lazy::new(|| {
    register_optional(
        "proximadb_embed_batch_size",
        HistogramVec::new(
            HistogramOpts::new(
                "proximadb_embed_batch_size",
                "Records per embedding batch dispatched to the scheduler.",
            )
            .buckets(vec![1.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]),
            &["route", "priority"],
        ),
    )
});

pub static EMBED_QUEUE_DEPTH: Lazy<Option<IntGaugeVec>> = Lazy::new(|| {
    register_optional(
        "proximadb_embed_queue_depth",
        IntGaugeVec::new(
            Opts::new(
                "proximadb_embed_queue_depth",
                "Pending embedding tasks in each scheduler queue.",
            ),
            &["queue"],
        ),
    )
});

pub static EMBED_FAILURES: Lazy<Option<IntCounterVec>> = Lazy::new(|| {
    register_optional(
        "proximadb_embed_failures_total",
        IntCounterVec::new(
            Opts::new(
                "proximadb_embed_failures_total",
                "Embedding task failures by route + cause.",
            ),
            &["route", "cause"],
        ),
    )
});

pub static EMBED_WORK_STEALS: Lazy<Option<IntCounterVec>> = Lazy::new(|| {
    register_optional(
        "proximadb_embed_work_steals_total",
        IntCounterVec::new(
            Opts::new(
                "proximadb_embed_work_steals_total",
                "Count of async batches stolen by idle sync workers.",
            ),
            &[],
        ),
    )
});

/// Record a successful embedding batch.
pub fn record_embed_success(route: &str, priority: &str, latency_ms: f64, batch_size: usize) {
    if let Some(hist) = EMBED_LATENCY_MS.as_ref() {
        hist.with_label_values(&[route, priority])
            .observe(latency_ms);
    }
    if let Some(hist) = EMBED_BATCH_SIZE.as_ref() {
        hist.with_label_values(&[route, priority])
            .observe(batch_size as f64);
    }
}

/// Record a failed embedding batch.
pub fn record_embed_failure(route: &str, cause: &str) {
    if let Some(counter) = EMBED_FAILURES.as_ref() {
        counter.with_label_values(&[route, cause]).inc();
    }
}

/// Set the current queue depth for the named queue.
pub fn set_queue_depth(queue: &str, depth: i64) {
    if let Some(gauge) = EMBED_QUEUE_DEPTH.as_ref() {
        gauge.with_label_values(&[queue]).set(depth);
    }
}
