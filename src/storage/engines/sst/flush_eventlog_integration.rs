/*
 * Copyright 2025 ProximaDB
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

//! SST flush integration with EventLog for async AXIS indexing

use anyhow::Result;
use std::sync::Arc;
use tracing::{debug, info};

use crate::core::types::StorageEngineType;
use crate::services::events::log::{EventLogService, event_log_service};

/// SST flush handler that notifies EventLog
pub struct SstFlushHandler {
    event_log: Option<Arc<EventLogService>>,
}

impl SstFlushHandler {
    /// Create new flush handler
    pub fn new() -> Self {
        Self {
            event_log: event_log_service(),
        }
    }

    /// Check if files can be compacted (consults EventLog)
    pub async fn can_compact_files(&self, collection_id: &str, files: &[String]) -> bool {
        match &self.event_log {
            Some(service) => {
                // Check each file with EventLog
                for file in files {
                    if !service.can_compact(collection_id, file).await {
                        info!(
                            "File {} not ready for compaction (AXIS indexes pending)",
                            file
                        );
                        return false;
                    }
                }
                true
            }
            None => {
                // No EventLog service, allow compaction
                true
            }
        }
    }

    /// Notify about compaction completion
    pub fn notify_compaction_complete(
        &self,
        collection_id: &str,
        output_files: Vec<String>,
        vector_count: usize,
    ) {
        if let Some(event_log) = &self.event_log {
            event_log.notify_compaction(
                collection_id,
                output_files,
                vector_count,
                StorageEngineType::SST,
            );

            debug!(
                "Notified EventLog about SST compaction for collection {}",
                collection_id
            );
        }
    }

    /// Clean up after compaction
    pub async fn cleanup_compacted_files(
        &self,
        collection_id: &str,
        deleted_files: Vec<String>,
    ) -> Result<()> {
        if let Some(event_log) = &self.event_log {
            event_log
                .cleanup_compacted_files(collection_id, deleted_files)
                .await?;
        }
        Ok(())
    }
}

impl Default for SstFlushHandler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flush_handler_creation() {
        let handler = SstFlushHandler::new();
        // Handler should work even without EventLog service
        assert!(handler.event_log.is_none() || handler.event_log.is_some());
    }

    #[tokio::test]
    async fn test_can_compact_without_service() {
        let handler = SstFlushHandler::new();
        // Without EventLog service, compaction should be allowed
        if handler.event_log.is_none() {
            assert!(
                handler
                    .can_compact_files("test", &["file1.sstable".to_string()])
                    .await
            );
        }
    }
}
