//! Prometheus instruments for the queue subsystem. Mounted under the same
//! `/metrics` endpoint as the rest of the ProximaDB process via the main
//! server's metrics aggregator.

use once_cell::sync::Lazy;
use prometheus::{HistogramOpts, HistogramVec, IntCounterVec, IntGaugeVec, Opts};

/// Construct a metric from compile-time-constant descriptor fields and register
/// it into the process-default Prometheus registry. If registration fails (e.g.
/// duplicate registration in a multi-instance test), log a warning and return
/// the unregistered metric handle instead of panicking.
fn register_or_unregistered<T: prometheus::core::Collector + Clone + 'static>(
    name: &'static str,
    metric: prometheus::Result<T>,
) -> T {
    // prometheus 0.14 exposes no infallible MetricVec constructor; the public
    // `Lazy<MetricVec>` statics below are pinned by integration tests, so a
    // single helper concentrates the compile-time-valid descriptor check while
    // eliminating the duplicate-registration panic.
    let metric = metric.expect("compile-time constant queue metric descriptor is valid");
    if let Err(err) = prometheus::register(Box::new(metric.clone())) {
        tracing::warn!(
            metric = name,
            error = %err,
            "failed to register queue metric (using unregistered fallback)"
        );
    }
    metric
}

pub static QUEUE_DEPTH: Lazy<IntGaugeVec> = Lazy::new(|| {
    register_or_unregistered(
        "proximadb_queue_depth",
        IntGaugeVec::new(
            Opts::new(
                "proximadb_queue_depth",
                "Current depth of the memory tier per (topic, partition).",
            ),
            &["topic", "partition"],
        ),
    )
});

pub static QUEUE_SEND_LATENCY_MS: Lazy<HistogramVec> = Lazy::new(|| {
    register_or_unregistered(
        "proximadb_queue_send_latency_ms",
        HistogramVec::new(
            HistogramOpts::new(
                "proximadb_queue_send_latency_ms",
                "Latency from Producer::send to receipt return (includes fsync in Strict mode).",
            )
            .buckets(vec![
                0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0,
            ]),
            &["topic", "sync_mode"],
        ),
    )
});

pub static QUEUE_BACKPRESSURE: Lazy<IntCounterVec> = Lazy::new(|| {
    register_or_unregistered(
        "proximadb_queue_backpressure_total",
        IntCounterVec::new(
            Opts::new(
                "proximadb_queue_backpressure_total",
                "Backpressure events by topic + severity.",
            ),
            &["topic", "severity"],
        ),
    )
});

pub static QUEUE_FSYNC_BATCH_SIZE: Lazy<HistogramVec> = Lazy::new(|| {
    register_or_unregistered(
        "proximadb_queue_fsync_batch_size",
        HistogramVec::new(
            HistogramOpts::new(
                "proximadb_queue_fsync_batch_size",
                "Number of messages amortized per group-commit fsync.",
            )
            .buckets(vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]),
            &["topic", "partition"],
        ),
    )
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_metrics_register_and_accept_labeled_observations() {
        let depth = QUEUE_DEPTH.with_label_values(&["orders", "0"]);
        depth.set(7);
        assert_eq!(depth.get(), 7);

        let backpressure = QUEUE_BACKPRESSURE.with_label_values(&["orders", "soft"]);
        let before = backpressure.get();
        backpressure.inc();
        assert_eq!(backpressure.get(), before + 1);

        QUEUE_SEND_LATENCY_MS
            .with_label_values(&["orders", "lazy"])
            .observe(2.5);
        QUEUE_FSYNC_BATCH_SIZE
            .with_label_values(&["orders", "0"])
            .observe(16.0);
    }
}
