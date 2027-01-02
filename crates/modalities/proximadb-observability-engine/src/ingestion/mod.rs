// Ingestion pipeline for observability data
//
// - Multiple input adapters (OTLP, Syslog, Fluent, CEF/LEEF, OCSF)

/// Log parser for converting raw input into structured log entries.
pub mod parser;

use std::sync::Arc;

use anyhow::Result;

use crate::proto::proximadb_v1::{IngestionFormat, LogEntry, MetricSample};

use self::parser::LogParser;
use crate::ports::ObservabilityStoragePort;
use crate::service::IngestResult;

/// Parses logs (OTLP, Syslog, Fluent, CEF/LEEF, OCSF) and writes logs and metrics to the storage.
///
/// A write is in the storage when the call returns; nothing is queued here.
pub struct ObservabilityIngester {
    /// Log parser for different formats
    parser: Arc<LogParser>,
    /// Storage layer
    storage: Arc<dyn ObservabilityStoragePort>,
}

impl ObservabilityIngester {
    /// Create a new ingester
    pub async fn new(storage: Arc<dyn ObservabilityStoragePort>) -> Result<Self> {
        Ok(Self {
            parser: Arc::new(LogParser::new()),
            storage,
        })
    }

    /// Ingest a batch of logs
    pub async fn ingest_logs(
        &self,
        namespace: &str,
        logs: Vec<LogEntry>,
        format: Option<IngestionFormat>,
    ) -> Result<IngestResult> {
        let start = std::time::Instant::now();

        // Parse logs if raw format provided
        let parsed_logs = match format {
            Some(fmt) => self.parser.parse_batch(&logs, fmt)?,
            None => logs,
        };

        let ingested = parsed_logs.len() as u64;
        self.storage.write_logs(namespace, parsed_logs).await?;
        Ok(ingested_since(start, ingested))
    }

    /// Ingest a batch of metrics
    pub async fn ingest_metrics(
        &self,
        namespace: &str,
        metrics: Vec<MetricSample>,
    ) -> Result<IngestResult> {
        let start = std::time::Instant::now();

        let ingested = metrics.len() as u64;
        self.storage.write_metrics(namespace, metrics).await?;
        Ok(ingested_since(start, ingested))
    }
}

fn ingested_since(start: std::time::Instant, ingested: u64) -> IngestResult {
    IngestResult {
        ingested,
        processing_time_ms: start.elapsed().as_millis() as u64,
        ..Default::default()
    }
}
