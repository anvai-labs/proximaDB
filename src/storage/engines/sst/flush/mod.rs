/*
 * Copyright 2025 Vijaykumar Singh
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! SST Engine Flush Module
//!
//! Contains flush operations and coordination logic for the SST engine.
//! This module is responsible for:
//! - Main flush operation implementation
//! - Multi-batch sorting and optimization
//! - Atomic flush operations with staging
//! - Vector sorting for SSTable encoding
//! - Flush result coordination

pub mod coordinator;
pub mod operations;
pub mod optimizer;

use anyhow::{Context, Result};
use chrono::Utc;
use std::collections::HashMap;
use tracing::{debug, info, warn};

use crate::storage::common::compaction_orchestrator::FilenameCodec;
use crate::storage::engines::core::formats::arrow_block::{ArrowBlockConfig, ArrowBlockWriter};
use crate::storage::engines::sst::block_format::BlockFormat;
use crate::storage::engines::sst::utils::SortingStats;
use crate::storage::engines::sst::{SstEngine, SstError};
use crate::storage::traits::{FlushParameters, FlushResult};
use crate::storage::transaction_coordinator::{StagingConfig, TransactionStageType};
use proximadb_records::ProximaRecord;

pub use coordinator::FlushCoordinator;
pub use operations::FlushOperations;
pub use optimizer::FlushOptimizer;

impl SstEngine {
    /// Register just-flushed vectors into the per-collection AXIS ANN index (TD-112).
    ///
    /// Without this, flushed/compacted vectors are never indexed, so post-flush
    /// vector search falls back to a brute-force segment scan
    /// (`sst/search` `fallback_to_direct_search`) and recall degrades as data
    /// ages out of the WAL memtable. Best-effort: the segments are already
    /// durable, so an indexing error is logged, not propagated. The per-collection
    /// `IndexUpdateMode` governs whether this blocks flush completion
    /// (Synchronous) or runs in the background. There is no double-index risk —
    /// the live write path does not populate AXIS, so flush is the first
    /// indexing point.
    /// ADR-078: the guard + call now live in one place shared by every engine
    /// (`storage::common::axis_flush_hook`); SST passes the handle it already
    /// holds, and the shared hook falls back to the boot-registered global.
    async fn index_flushed_into_axis(&self, params: &FlushParameters, files_created: Vec<String>) {
        crate::storage::common::axis_flush_hook::index_flushed_into_axis(
            self.axis_manager(),
            params,
            files_created,
        )
        .await
    }

    /// Main flush operation for SST engine
    ///
    /// This method implements the core flush logic for the SST engine:
    /// 1. Extract storage configuration from parameters
    /// 2. Sort vectors for optimal SSTable encoding
    /// 3. Write vectors to SSTable using atomic operations
    /// 4. Update metadata and trigger compaction if needed
    pub async fn flush_implementation(&self, params: &FlushParameters) -> Result<FlushResult> {
        // Check if quantization is enabled in collection config
        let quantization_enabled = params
            .collection_config
            .as_ref()
            .and_then(|c| c.config.as_ref())
            .and_then(|cfg| cfg.quantization.as_ref())
            .map(|q| q.enabled);

        if quantization_enabled.flatten().unwrap_or(false) {
            debug!("🔄 SST FLUSH: Quantization enabled, processing with quantization support");
            // Quantization will be handled internally during the flush process
            // The flush_with_quantization method has been removed - quantization is now internalized
        }

        let start_time = std::time::Instant::now();

        info!(
            "🔄 SST FLUSH: Starting standard flush operation for {} batches, {} vectors",
            params.batch_ids.len(),
            params.vector_records.len()
        );

        // Validate input parameters
        if params.vector_records.is_empty() {
            debug!("🔄 SST FLUSH: No vectors to flush, returning early");
            return Ok(FlushResult::default());
        }

        // Extract storage URL from parameters
        let collection_storage_url = Self::get_collection_storage_url_from_params(params)?;
        let collection_id = params
            .collection_id
            .as_ref()
            .ok_or_else(|| SstError::InvalidArgument("Collection ID is required".to_string()))?;

        debug!(
            "🔍 SST FLUSH: Using storage URL: {} for collection: {}",
            collection_storage_url, collection_id
        );

        // ADR-081 D3: admission is the first vector-path boundary. Direct
        // `do_flush` callers reach this check here; the WAL materializer also
        // invokes the same preflight before it claims/clones source records.
        self.preflight_flush_implementation(params).await?;

        // Sort canonical records for optimal SSTable encoding.
        #[cfg(test)]
        self.flush_sort_invocations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (sorted_vectors, sort_stats) = self
            .sort_vectors_for_sstable_encoding(params.vector_records.clone())
            .await?;

        // Convert the result to expected format
        let sorted_tuples: Vec<(String, ProximaRecord)> = sorted_vectors
            .into_iter()
            .map(|record| (record.oid.clone(), record))
            .collect();

        info!(
            "✅ SST FLUSH: Sorted {} vectors (estimated compression improvement: {:.1}%)",
            sort_stats.records_sorted,
            sort_stats.compression_estimate * 100.0
        );

        // Generate SSTable filename with appropriate extension based on block format
        let codec = FilenameCodec::new();
        // M1-3 (ADR-049): PAX is the ONLY vector write format — the legacy v1
        // streaming path (`write_sorted_proxima_records` → ProximaBlocks `.sst`) is
        // retired from flush. A non-Arrow collection ALWAYS writes a `.pax`
        // segment; the global kill-switch `PROXIMADB_PAX_QUANT_DISABLE`
        // and the per-collection `pax_vector_format:off` tag no longer force
        // legacy `.sst` — they select the recall-exact RawF32 quant instead (see
        // `resolve_pax_vector_quant`), so such a segment is exact-scan searchable
        // (`search_pax_file_exact`) rather than RaBitQ-dequantized. ArrowBlock
        // stays a distinct configured format (`config.block_format = "ArrowBlock"`,
        // exercised by `arrowblock_full_lifecycle_test`) — orthogonal to the
        // PAX/streaming retirement. Legacy `.sst` segments still READ back
        // (mixed-format-safe via magic-byte `is_pax_segment` + the extension /
        // `read_segment_records` read path).
        let (block_format, file_extension) =
            match BlockFormat::parse_block_format(&self.config().block_format) {
                BlockFormat::ArrowBlock => (BlockFormat::ArrowBlock, "arrow"),
                // ProximaBlocks config (the default) now writes PAX — streaming is
                // retired, so the legacy format selection is gone.
                BlockFormat::ProximaBlocks | BlockFormat::PaxBlock => {
                    (BlockFormat::PaxBlock, "pax")
                }
            };
        let sst_filename = params
            .hints
            .get("recovery_materialization_id")
            .and_then(|value| value.as_str())
            .map(|id| {
                let safe_id: String = id
                    .chars()
                    .filter(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
                    .collect();
                format!("L0_recovery_{safe_id}.{file_extension}")
            })
            .unwrap_or_else(|| codec.generate(0, file_extension)); // Level 0 for flush
        debug!(
            "🔧 SST: Creating {} file: {} for collection: {}",
            if block_format == BlockFormat::ArrowBlock {
                "Arrow"
            } else {
                "SSTable"
            },
            sst_filename,
            collection_id
        );

        // Perform atomic flush operation
        let flush_result = self
            .perform_atomic_flush(
                sorted_tuples,
                &collection_storage_url,
                &sst_filename,
                params,
                block_format,
            )
            .await?;

        // Train/update PCA model for Z-Order spatial encoding.
        // TD-IVF-1: skip during recovery flushes (collection_config absent) — the segments
        // already have the persisted PCA/IVF model in the A0 region, and re-training loads
        // the entire dataset into RAM (5.7 GB for 1M vectors, 100% CPU for minutes).
        // The cascade reader loads centroids lazily from A0 at search time.
        let needs_flush_pca = crate::storage::common::axis_flush_hook::axis_needed(params);
        if params.vector_records.len() >= 100 && needs_flush_pca {
            // Only train with enough samples
            match self
                .train_and_cache_pca_model(
                    collection_id,
                    &collection_storage_url,
                    &params.vector_records,
                )
                .await
            {
                Ok(()) => {
                    // Also update the global cache for search access
                    if let Some(model) = self
                        .get_pca_model(collection_id, &collection_storage_url)
                        .await
                    {
                        super::core::set_collection_pca_model(collection_id, model);
                    }
                }
                Err(e) => {
                    // Log but don't fail flush - PCA is an optimization
                    tracing::warn!(
                        "[SST] Failed to train PCA model during flush: {}. Z-Order pruning may be less effective.",
                        e
                    );
                }
            }
        }

        let duration = start_time.elapsed();
        info!(
            "🏁 SST FLUSH: Completed in {:.2}ms - {} vectors, {} bytes",
            duration.as_millis(),
            flush_result.entries_flushed.unwrap_or(0),
            flush_result.bytes_written.unwrap_or(0)
        );

        Ok(flush_result)
    }

    /// Get collection storage URL from flush parameters
    fn get_collection_storage_url_from_params(params: &FlushParameters) -> Result<String> {
        debug!("🔍 SST FLUSH: Determining storage URL");
        info!(
            "   - Has collection_config: {}",
            params.collection_config.is_some()
        );

        // Extract storage location from collection config in parameters
        if let Some(ref collection) = params.collection_config {
            info!(
                "   - Has storage_assignment: {}",
                collection.storage_assignment.is_some()
            );
            if let Some(ref assignment) = collection.storage_assignment {
                info!("   - Base location: {}", assignment.base_location);
                info!("   - Collection ID: {:?}", params.collection_id);
                let collection_id = params.collection_id.as_deref().ok_or_else(|| {
                    SstError::InvalidArgument("Collection ID is required".to_string())
                })?;
                let storage_url = crate::storage::trait_components::path_resolver::collection_data_path_for_assignment(
                    assignment,
                    collection_id,
                );
                debug!(
                    "🔍 SST FLUSH: Using storage URL from params: {}",
                    storage_url
                );
                return Ok(storage_url);
            }
        }

        Err(SstError::InvalidArgument(
            "No storage assignment found in collection config".to_string(),
        )
        .into())
    }

    // Removed duplicate sort_vectors_for_sstable_encoding method - using the one from utils.rs

    /// ADR-081 D3: bounded metadata-only admission for an SST flush.
    ///
    /// This method must remain independent of `vector_records`: the WAL
    /// materializer calls it before claiming or cloning record payloads.
    pub(crate) async fn preflight_flush_implementation(
        &self,
        params: &FlushParameters,
    ) -> Result<()> {
        let recovery_materialization = params
            .hints
            .get("recovery_materialization_id")
            .and_then(|value| value.as_str());

        // Recovery must complete even while the normal live L0 backlog is at
        // STOP, otherwise boot can deadlock before compaction workers run.
        if self.compaction_manager().is_none() || recovery_materialization.is_some() {
            return Ok(());
        }

        let cfg = self.config();
        let stop_trigger = std::env::var("PROXIMADB_L0_STOP_TRIGGER")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or(cfg.l0_stop_trigger);
        let slowdown_trigger = std::env::var("PROXIMADB_L0_SLOWDOWN_TRIGGER")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or(cfg.l0_slowdown_trigger);
        if stop_trigger == 0 && slowdown_trigger == 0 {
            return Ok(());
        }

        let storage_url = Self::get_collection_storage_url_from_params(params)?;
        let files = self
            .discover_sstable_files(&storage_url)
            .await
            .map_err(|error| {
                SstError::Flush(format!(
                    "ADR-081: cannot evaluate L0 admission for '{}': {}",
                    storage_url, error
                ))
            })?;
        // ADR-081 corrects TD-COMPACT-7's all-level count. The admission
        // backlog is L0 only; stable L1/L2 objects must not stall new flushes.
        let l0_count = files
            .iter()
            .filter(|path| {
                path.url
                    .rsplit('/')
                    .next()
                    .is_some_and(|name| name.starts_with("L0_"))
            })
            .count() as u32;

        if stop_trigger > 0 && l0_count >= stop_trigger {
            tracing::warn!(
                collection = %storage_url,
                l0_count,
                stop_trigger,
                "ADR-081: L0 admission STOP before record materialization"
            );
            return Err(SstError::Flush(format!(
                "ADR-081: L0 admission stop — {l0_count} L0 files >= stop_trigger \
                 {stop_trigger}; flush rejected before record materialization"
            ))
            .into());
        }

        if slowdown_trigger > 0 && l0_count >= slowdown_trigger {
            tracing::debug!(
                collection = %storage_url,
                l0_count,
                slowdown_trigger,
                "ADR-081: L0 admission SLOWDOWN before record materialization"
            );
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        Ok(())
    }

    /// Perform atomic flush operation with staging
    async fn perform_atomic_flush(
        &self,
        sorted_vectors: Vec<(String, ProximaRecord)>,
        storage_url: &str,
        filename: &str,
        params: &FlushParameters,
        block_format: BlockFormat,
    ) -> Result<FlushResult> {
        let recovery_materialization = params
            .hints
            .get("recovery_materialization_id")
            .and_then(|value| value.as_str());

        // Begin atomic operation
        let staging_config = StagingConfig {
            base_url: storage_url.to_string(),
            collection_id: None, // Already included in base_url
            operation_type: TransactionStageType::Flush,
            custom_staging_dir: None,
            auto_cleanup: true,
            max_orphaned_age_hours: 24,
            // Finalization promotes every file in this prefix. A new attempt
            // must never promote objects left behind by an earlier attempt.
            skip_uuid_subdir: false,
        };

        tracing::debug!(storage_url = %storage_url, filename = %filename, "Starting flush operation");

        let atomic_op = if recovery_materialization.is_some() {
            // Recovery publishes directly to the deterministic final object via
            // write_if_absent. Track it as zero-copy managed so abort only removes
            // coordinator metadata and never tries to delete an object-store
            // staging prefix that was intentionally never created.
            self.atomic_coordinator()
                .begin_zero_copy_managed_operation(&staging_config)
                .await
                .context("Failed to begin recovery publication")?
        } else {
            // TD-TIER-1 SC5 (review S1): L0 flush output keeps the account
            // default — it is compacted away within minutes to hours, and a
            // Cool/Cold object deleted that soon still pays the tier's
            // minimum duration (30-90 days). The collection's tier lands on
            // the long-lived COMPACTION output (passed at the enqueue below).
            self.atomic_coordinator()
                .begin_atomic_operation(&staging_config)
                .await
                .context("Failed to begin atomic flush operation")?
        };

        tracing::debug!(staging_url = %atomic_op.staging_url, final_url = %atomic_op.final_url, "Atomic operation initialized");

        // PAX/Arrow writers materialize through a local path. During recovery the
        // resulting bytes are published directly to the deterministic object name
        // with write_if_absent, so using the object-store transaction staging URL
        // here would create a local `adls:/...` path and then try to read an object
        // that was never uploaded. Keep a scoped local directory alive until the
        // conditional publication completes. Normal flushes retain their existing
        // transaction-coordinator staging path.
        let recovery_staging = if recovery_materialization.is_some() {
            Some(tempfile::tempdir().context("creating local recovery staging directory")?)
        } else {
            None
        };
        let staging_url = if let Some(directory) = recovery_staging.as_ref() {
            format!("file://{}", directory.path().join(filename).display())
        } else {
            format!("{}/{}", atomic_op.staging_url, filename)
        };
        tracing::debug!(staging_path = %staging_url, "Full staging path constructed");
        let _pax_staging_attempt = (recovery_materialization.is_none()
            && block_format == BlockFormat::PaxBlock)
            .then(|| {
                self.atomic_coordinator()
                    .track_pax_staging(&atomic_op.operation_id, &staging_url)
            });

        // TD-OBJSTORE-4 defect 6 (normal-flush arm): the segment writers below are
        // LOCAL-file writers. Stage through `StagedSegmentWrite` so a CLOUD staging
        // URL gets a real local scratch file + an upload on finalize — instead of a
        // literal local `az:...` directory, a promote that stages nothing, and a
        // false-success that lets WAL deletion destroy the only durable copy. The
        // recovery path's `file://{tempdir}` and plain local bases take the direct
        // zero-copy arm (finalize is a no-op).
        let staged =
            crate::storage::engines::sst::staged_write::StagedSegmentWrite::begin(&staging_url)
                .await
                .context("Failed to prepare staged segment write")?;

        // Count entries for writing
        let entries_written = sorted_vectors.len() as u64;

        let cache_on_write = std::env::var("PROXIMADB_CACHE_ON_WRITE")
            .ok()
            .and_then(|value| crate::core::config::CacheOnWritePolicy::parse(&value))
            .unwrap_or(self.config().cache_on_write);
        let mut pax_cache_seed: Option<proximadb_storage_common::pax_block::PaxCacheSeed> = None;

        match block_format {
            BlockFormat::ArrowBlock => {
                // Use ArrowBlockWriter for Arrow IPC format
                // Get dimension from collection config or infer from first vector
                let dimension = params
                    .collection_config
                    .as_ref()
                    .and_then(|c| c.config.as_ref())
                    .map(|cfg| cfg.dimension)
                    .or_else(|| {
                        // Fallback: infer from first vector
                        sorted_vectors
                            .first()
                            .and_then(|(_, rec)| rec.embeddings.first())
                            .map(|embedding| embedding.values.len() as u32)
                    })
                    .unwrap_or(128); // Default dimension if not available

                tracing::debug!(entries_written, dimension, "Writing vectors to Arrow block");

                // Local write path from the staged write (uploaded on finalize
                // when the staging URL is remote).
                let staging_path = staged.local_path();

                // Ensure parent directory exists
                if let Some(parent) = std::path::Path::new(staging_path).parent() {
                    std::fs::create_dir_all(parent)
                        .context("Failed to create staging directory for Arrow block")?;
                }

                let config = ArrowBlockConfig::new(dimension);
                let mut writer = ArrowBlockWriter::new(staging_path, config)
                    .context("Failed to create ArrowBlockWriter")?;

                let records: Vec<ProximaRecord> =
                    sorted_vectors.iter().map(|(_, rec)| rec.clone()).collect();

                writer
                    .write_block(&records)
                    .context("Failed to write block to Arrow file")?;
                writer
                    .finalize()
                    .context("Failed to finalize Arrow block")?;

                tracing::debug!("Arrow block write operation completed");
            }
            // M1-3 (ADR-049): the legacy ProximaBlocks streaming write is retired.
            // The flush gating above normalizes every non-Arrow collection to
            // PaxBlock, so ProximaBlocks is unreachable here — it is folded into
            // the PAX arm so the match stays exhaustive and any future ProximaBlocks
            // request re-encodes as PAX (mixed-read-safe) rather than streaming.
            BlockFormat::PaxBlock | BlockFormat::ProximaBlocks => {
                // P3 Phase B: write a columnar PAX vector segment (flag-gated, default
                // OFF). Mirrors the Arrow arm's local-staging approach — write to the
                // local staging path; the atomic op promotes it to the final (possibly
                // object-store) URL. Reads are mixed-format-safe via
                // `segment_format::read_segment_records` (magic-byte detection), so no
                // manifest/reader change is required for this segment to be read back.
                use crate::storage::engines::sst::segment_format::{
                    write_pax_segment_full_with_cache_seed_and_layout_and_fingerprint,
                    write_pax_segment_full_with_layout_and_fingerprint,
                };
                // Local write path from the staged write (uploaded on finalize
                // when the staging URL is remote).
                let staging_path = staged.local_path();
                if let Some(parent) = std::path::Path::new(staging_path).parent() {
                    tokio::fs::create_dir_all(parent)
                        .await
                        .context("Failed to create PAX staging directory")?;
                }
                // The first row can be a delete, which has none.
                let embedding_count = sorted_vectors
                    .iter()
                    .map(|(_, rec)| rec.embeddings.len())
                    .max()
                    .unwrap_or(1)
                    .max(1);
                let records: Vec<_> = sorted_vectors.into_iter().map(|(_, rec)| rec).collect();
                let collection_id = params.collection_id.as_deref().unwrap_or("default");
                let schema_fingerprint = params.schema_fingerprint();
                // P3 Phase D / TD-155 + Phase F + M1-3: vector-quantization
                // strategy. Precedence (see `resolve_pax_vector_quant`): kill-switch
                // / `pax_vector_format:off` → recall-exact RawF32 (M1-3: the legacy
                // `.sst` escape is gone — RawF32-PAX is exact-scan searchable via
                // `search_pax_file_exact`); else per-collection `pax_vector_quant` >
                // env `PROXIMADB_PAX_VECTOR_QUANT` > default RaBitQ (Phase F: the
                // cascade's stage-1 ranks RaBitQ-coded segments).
                let quant = resolve_pax_vector_quant(params.collection_config.as_ref());
                // TD-156 / ADR-026: configurable PAX block geometry. `None` keeps
                // the writer default; a larger value (e.g. 8-16 MiB for object
                // storage) coalesces rows into fewer blocks, cutting the per-block
                // ranged-GET fragmentation measured by the footer-cache economics
                // harness. Per-collection config is the productionization follow-up.
                let target_block = std::env::var("PROXIMADB_PAX_BLOCK_SIZE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok());
                // P3 Phase D f32 tier: per-collection `pax_f32_tier` tag > a declared
                // `fp32` canonical precision (TD-READFID-1: the written f32 IS the
                // record, so a lossy base column must carry the exact tier) > env
                // `PROXIMADB_PAX_F32_TIER` > default on (RaBitQ base). Emits an exact-f32 stripe
                // (read lazily) that point reads / exact scans materialize.
                let f32_tier = resolve_pax_f32_tier(params.collection_config.as_ref(), quant);
                // Extract the tag list here (flush config is the legacy v1 proto
                // type, already referenced by the calls above) so resolve_pax_rerank_quant
                // stays v1-free — TD-123: don't add new v1-proto references.
                let rerank_tags: &[String] = params
                    .collection_config
                    .as_ref()
                    .and_then(|c| c.config.as_ref())
                    .map(|cfg| cfg.tags.as_slice())
                    .unwrap_or(&[]);
                let rerank_quant = resolve_pax_rerank_quant(rerank_tags);
                // TD-PAXRG-1: row-group Region D — per-collection
                // `pax_rg_layout` tag > env `PROXIMADB_PAX_WRITE_RG_LAYOUT` >
                // default ON (flipped 2026-08-28, Phase-G evidence).
                // No-ops for non-RaBitQ-coalesced writes.
                let rg_layout = resolve_pax_rg_layout(rerank_tags);
                // TD-FPRUNE-1 M1: shred declared filterable tags into typed
                // user-columns at flush so footer-resident filter pruning fires
                // (empty spec ⇒ byte-identical to the non-shredded write).
                let shred_spec = resolve_flush_shred_spec(params.collection_config.as_ref());
                let meta = if cache_on_write.includes_invariants() {
                    let write = write_pax_segment_full_with_cache_seed_and_layout_and_fingerprint(
                        std::path::Path::new(staging_path),
                        &records,
                        collection_id,
                        schema_fingerprint,
                        embedding_count,
                        quant,
                        rerank_quant,
                        f32_tier,
                        target_block,
                        rg_layout,
                        cache_on_write.includes_survivors(),
                        &shred_spec,
                        Some(storage_url),
                    )
                    .context("Failed to write PAX vector segment")?;
                    pax_cache_seed = write.cache_seed;
                    write.meta
                } else {
                    write_pax_segment_full_with_layout_and_fingerprint(
                        std::path::Path::new(staging_path),
                        &records,
                        collection_id,
                        schema_fingerprint,
                        embedding_count,
                        quant,
                        rerank_quant,
                        f32_tier,
                        target_block,
                        rg_layout,
                        &shred_spec,
                        Some(storage_url),
                    )
                    .context("Failed to write PAX vector segment")?
                };
                tracing::debug!(blocks = meta.block_count, "PAX segment write completed");
            }
        }

        // Promote the locally staged bytes to the (possibly remote) staging URL
        // so the atomic commit has a real file to move.
        let remote_pax = recovery_materialization.is_none()
            && block_format == BlockFormat::PaxBlock
            && crate::storage::engines::sst::staged_write::StagedSegmentWrite::is_remote_target(
                &staging_url,
            );
        //
        // The segment's byte count is the one the publication itself reports:
        // the local file's size (stat of the staged file before its rename) or
        // the bytes the bounded upload sent. No HEAD of the staging key: it
        // cost one object-store request per flush, and when it failed the flush
        // reported `entries * 1024` instead — an estimate that reached the
        // write-bytes meter and the at-rest counter (`flush_materializer`).
        let (retained, bytes_written) = if remote_pax {
            let bytes = staged
                .upload_bounded_retaining_local(&self.filesystem_port())
                .await
                .context("Failed to upload PAX to its staging key")?;
            (Some(staged), bytes)
        } else {
            let bytes = staged
                .finalize(&self.filesystem_port())
                .await
                .context("Failed to publish staged segment")?;
            (None, bytes)
        };

        let publication_invalidation =
            crate::storage::engines::sst::search::SegmentListingPublicationGuard::new(
                self.filesystem(),
                &atomic_op.final_url,
            );
        let mut already_materialized = false;
        if recovery_materialization.is_some() {
            // The deterministic segment object is the recovery commit record.
            // Create-only publication closes the crash window between flush and
            // WAL retirement without a second marker object.
            let staged_bytes = self
                .filesystem()
                .get_filesystem(&staging_url)?
                .read(&staging_url)
                .await
                .context("reading staged recovery segment")?;
            let final_url = format!("{}/{}", atomic_op.final_url, filename);
            let final_fs = self.filesystem().get_filesystem(&final_url)?;
            match final_fs
                .write_if_absent(
                    &final_url,
                    &staged_bytes,
                    Some(crate::storage::persistence::filesystem::FileOptions {
                        create_dirs: true,
                        overwrite: false,
                        ..Default::default()
                    }),
                )
                .await
            {
                Ok(()) => {}
                Err(crate::storage::persistence::filesystem::FilesystemError::AlreadyExists(_)) => {
                    let existing = final_fs
                        .read(&final_url)
                        .await
                        .context("verifying existing recovery segment")?;
                    if existing != staged_bytes {
                        anyhow::bail!(
                            "recovery segment collision at {final_url}: deterministic name exists with different bytes"
                        );
                    }
                    already_materialized = true;
                }
                Err(error) => return Err(error).context("publishing recovery segment"),
            }
            // The recovery object is visible before tracking finalization.
            crate::storage::engines::sst::search::invalidate_segment_listing_cache(
                self.filesystem(),
                &atomic_op.final_url,
            );
            if let Err(error) = self
                .atomic_coordinator()
                .finalize_atomic_operation(&atomic_op.operation_id)
                .await
            {
                // TD-FLUSH-6: print the full source chain (`{:#}`) so the inner
                // object-store cause is visible, not just the outer wrapper.
                tracing::warn!(
                    "failed to finalize recovery publication tracking: {:#}",
                    error
                );
            }
        } else if block_format == BlockFormat::PaxBlock {
            self.atomic_coordinator()
                .finalize_staged_pax(
                    &atomic_op.operation_id,
                    filename,
                    retained
                        .as_ref()
                        .map(|staged| std::path::Path::new(staged.local_path())),
                )
                .await
                .context("Failed to commit staged PAX segment")?;
        } else {
            self.atomic_coordinator()
                .finalize_atomic_operation(&atomic_op.operation_id)
                .await
                .context("Failed to commit atomic flush operation")?;
        }
        drop(retained);
        drop(publication_invalidation);
        tracing::debug!(
            final_url = %atomic_op.final_url,
            filename = %filename,
            bytes = bytes_written,
            "SST flush atomic commit done"
        );

        let final_file_path = format!("{}/{}", atomic_op.final_url, filename);

        // TD-COMPACT-2b: capture the region extents before the seed's move.
        let (index_bytes, sq8_bytes) = match &pax_cache_seed {
            Some(seed) => (Some(seed.rabitq_bytes.clone()), seed.sq8_bytes.clone()),
            None => (None, None),
        };

        if let Some(seed) = pax_cache_seed {
            crate::storage::engines::sst::segment_format::install_pax_cache_seed(
                &final_file_path,
                seed,
                self.segment_invariants_cache.as_deref(),
                self.survivor_cache.as_deref(),
            )
            .await;
        }

        // TD-TIER-1 SC4-4: a PERFORMANCE grant covering this collection makes
        // the just-published segment resident in full (one GET; the staged
        // local file is gone once the commit finalizes). Inert without a
        // grant; detached, so it never adds to flush latency; a failure only
        // leaves coverage partial.
        if let Ok(final_fs) = self.filesystem().get_filesystem(&final_file_path) {
            crate::storage::engines::sst::segment_io::spawn_warm_object(
                final_fs.clone(),
                final_file_path.clone(),
            );
            // TD-COMPACT-2b: warm the pinned region groups from the
            // captured extents (the seed was consumed by install above).
            if let Some(bytes) = index_bytes {
                let path = final_file_path.clone();
                tokio::spawn(async move {
                    let _ = crate::storage::engines::sst::cache_policy::seed_region_group(
                        "index", &path, bytes,
                    )
                    .await;
                });
            }
            if let Some(bytes) = sq8_bytes {
                let path = final_file_path.clone();
                tokio::spawn(async move {
                    let _ = crate::storage::engines::sst::cache_policy::seed_region_group(
                        "rerank", &path, bytes,
                    )
                    .await;
                });
            }
        }

        if already_materialized {
            return Ok(FlushResult {
                success: true,
                collections_affected: vec![params.collection_id.clone().unwrap_or_default()],
                entries_flushed: Some(entries_written),
                bytes_written: Some(bytes_written),
                files_created: Some(0),
                file_paths: vec![final_file_path],
                duration_ms: Some(0),
                completed_at: Utc::now(),
                engine_metrics: HashMap::from([
                    (
                        "engine".to_string(),
                        serde_json::Value::String("SST".to_string()),
                    ),
                    (
                        "already_materialized".to_string(),
                        serde_json::Value::Bool(true),
                    ),
                ]),
                compaction_triggered: false,
                compaction_error: None,
                flushed_batch_ids: params.batch_ids.clone(),
            });
        }

        // TD-PAXMETA-1 (ADR-098 D2): keep the collection segment directory
        // current with the segment this flush just published (default ON;
        // kill switch PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH=0). The publish never fails
        // the flush — the directory is a projection, and without one readers
        // use the per-segment footer path.
        // Its LIST is the one the compaction check below reads.
        let listed = if block_format == BlockFormat::PaxBlock {
            self.refresh_directory_after_flush(&final_file_path).await
        } else {
            None
        };

        // Check if compaction should be triggered (per-collection tag cascade,
        // TD-WLP-2 — the global env stays the master kill-switch).
        let collection_tags: &[String] = params
            .collection_config
            .as_ref()
            .and_then(|c| c.config.as_ref())
            .map(|cfg| cfg.tags.as_slice())
            .unwrap_or(&[]);
        let suppress_recovery_compaction = params
            .hints
            .get("suppress_compaction_until_wal_retired")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        let compaction_due_threshold = if suppress_recovery_compaction {
            None
        } else {
            self.should_trigger_compaction(
                storage_url,
                collection_tags,
                params.collection_properties.as_ref(),
                listed,
            )
            .await?
        };

        // TD-WLP-7 (ADR-061 D3): schedule compaction when armed. Before
        // this, the flush only set `compaction_triggered` and nothing scheduled
        // the compactor (the post-flush hook was a historical stub), so the
        // TD-WLP-4 armed-by-default re-cluster never ran and the read-side prune
        // it unlocks stayed dark. The compaction itself goes through the
        // atomic-swap path (ADR-046 LSN-coherent read across the segment swap).
        //
        // It is ENQUEUED, not run inline: the call below is
        // `enqueue_due_compaction`, which returns once the task is on the queue
        // and a worker notified, and the Ok(true) arm logs "enqueued (async)".
        // So the work happens on a background worker, and a caller that needs the
        // compacted product on disk must await `await_compaction_quiescence` --
        // which is the premise the SIFT IVF2 ratchet's barrier rests on, and
        // reading this comment is how a reviewer would check that premise. (Two
        // earlier revisions said "actually EXECUTE" and "Run it inline (awaited)
        // ... synchronous so it is deterministic and spawns no background worker
        // thread"; both were false and both are removed.) The
        // segment this flush wrote is already committed at its final URL above,
        // so the merge reads a consistent L0 set. Best-effort: a compaction
        // failure is recorded on the result but never fails the flush.
        let mut compaction_error: Option<String> = None;
        let mut compaction_ran = false;
        if let Some(due_threshold) = compaction_due_threshold
            && let Some(cid) = params.collection_id.as_deref()
            && let Some(compaction) = self.compaction_manager()
        {
            let collection_dir = std::path::Path::new(storage_url);
            // The gate's effective threshold: the per-collection count value,
            // or 1 when the TD-COMPACT-5 training arm fired (so the executor
            // compacts the few large untrained L0s instead of declining).
            let l0_threshold = due_threshold;
            // TD-COMPACT-8 / TD-COMPACT-6 D1: mark training in-flight BEFORE
            // enqueuing. Only for the training arm (threshold <= 1). On the
            // async path the flag is NOT cleared here — the background worker
            // clears it (via release_task_state) once the compaction completes,
            // covering the entire queue→run window. This is what lets
            // `should_trigger_compaction` skip re-arming across rapid flushes
            // (eliminating the redundant re-training loop). self.training_in_flight
            // is the same Arc the Compaction's workers hold.
            let is_training = due_threshold <= 1;
            if is_training && let Ok(mut guard) = self.training_in_flight.lock() {
                guard.insert(storage_url.to_string());
            }
            // TD-COMPACT-6 D1 (ADR-076): ENQUEUE to the background worker pool
            // instead of executing inline. Flush returns immediately (~1s after
            // the L0 write, not ~35s blocked on the re-cluster training). The
            // producer/consumer rate-control loop is closed by the L0 admission
            // watermarks (TD-COMPACT-7) checked above; the dedup + the
            // training_in_flight guard above prevent redundant work. The worker
            // clears training_in_flight on completion (Ok or Err).
            let precision_hint = params
                .collection_config
                .as_ref()
                .and_then(|collection| collection.config.as_ref())
                .and_then(|config| config.canonical_embedding_precision)
                .and_then(|precision| {
                    use crate::proto::proximadb_v1::EmbeddingPrecision;
                    match EmbeddingPrecision::try_from(precision) {
                        Ok(EmbeddingPrecision::Fp16) => {
                            Some(proximadb_records::EmbeddingScalarType::Fp16)
                        }
                        Ok(EmbeddingPrecision::Bf16) => {
                            Some(proximadb_records::EmbeddingScalarType::Bf16)
                        }
                        Ok(EmbeddingPrecision::Int8) => {
                            Some(proximadb_records::EmbeddingScalarType::Int8Scalar)
                        }
                        Ok(EmbeddingPrecision::Uint8) => {
                            Some(proximadb_records::EmbeddingScalarType::UInt8Scalar)
                        }
                        Ok(EmbeddingPrecision::Unspecified | EmbeddingPrecision::Fp32) | Err(_) => {
                            None
                        }
                    }
                });
            let enqueue_result = match params.get_collection_object_id() {
                Ok(collection_object_id) => {
                    compaction
                        .enqueue_due_compaction(
                            collection_object_id,
                            params.get_collection_identity(),
                            collection_dir,
                            l0_threshold,
                            precision_hint,
                            // TD-PAXRG-1: per-collection `pax_rg_layout` tag >
                            // env > default (resolved at the enqueue seam where
                            // the collection config is in scope).
                            params
                                .collection_config
                                .as_ref()
                                .and_then(|c| c.config.as_ref())
                                .map(|cfg| cfg.tags.as_slice())
                                .and_then(pax_rg_layout_tag)
                                .or_else(|| Some(resolve_pax_rg_layout(&[]))),
                            // TD-READFID-2 review: compaction re-encodes with
                            // the SAME base quant this flush resolved, so an
                            // sq8 / `pax_vector_format:off` collection is not
                            // silently rewritten as RaBitQ.
                            Some(resolve_pax_vector_quant(params.collection_config.as_ref())),
                            collection_distance_metric(params.collection_config.as_ref()),
                            // TD-TIER-1 SC5: the output object carries the collection's tier
                            // (a `tier_by_level:` tag re-resolves it by output level).
                            params
                                .collection_config
                                .as_ref()
                                .and_then(|collection| collection.config.as_ref())
                                .and_then(crate::services::collection::storage_class::collection_access_tier),
                            collection_tags,
                        )
                        .await
                }
                Err(error) => Err(crate::core::StorageError::SstEngine(format!(
                    "compaction admission requires a catalog-resolved collection object id for {cid:?}: {error}"
                ))),
            };
            match enqueue_result {
                Ok(true) => {
                    compaction_ran = true;
                    info!(
                        "✅ SST Flush: re-cluster compaction enqueued (async) for collection {cid}"
                    );
                }
                Ok(false) => {
                    debug!("SST Flush: compaction armed but nothing due for collection {cid}");
                    // Nothing was due, so no worker will run to clear the guard
                    // — clear it here so the training arm can re-arm next flush.
                    if is_training && let Ok(mut guard) = self.training_in_flight.lock() {
                        guard.remove(storage_url);
                    }
                }
                Err(e) => {
                    warn!(
                        "SST Flush: re-cluster compaction enqueue failed for {cid} (best-effort, \
                         flush succeeded): {e}"
                    );
                    compaction_error = Some(e.to_string());
                    // Enqueue failed — no worker will clear the guard; do it here.
                    if is_training && let Ok(mut guard) = self.training_in_flight.lock() {
                        guard.remove(storage_url);
                    }
                }
            }
        }

        // TD-112: index the just-flushed vectors into AXIS so post-flush search is
        // served by the ANN index rather than a brute-force segment scan.
        self.index_flushed_into_axis(params, vec![final_file_path.clone()])
            .await;

        // ADR-037 / TD-174: maintain the resident statistics summary at the flush
        // write boundary (the sibling of the KSU resident-bytes meter) and stamp
        // the freshness watermark. Best-effort and O(records) — observes the
        // records already in hand, never a separate corpus scan (Decision 1).
        if let Some(cid) = params.collection_id.as_deref() {
            // Text columns (if any) drive the document/BM25 corpus block; all
            // other scalar props drive per-field distribution sketches.
            let text_columns: std::collections::HashSet<&str> = params
                .collection_config
                .as_ref()
                .and_then(|c| c.config.as_ref())
                .map(|cfg| cfg.text_columns.iter().map(|s| s.as_str()).collect())
                .unwrap_or_default();
            observe_flush_into_statistics(cid, &params.vector_records, &text_columns);
        }

        // Create flush result with file path for AXIS index building
        Ok(FlushResult {
            success: true,
            collections_affected: vec![params.collection_id.clone().unwrap_or_default()],
            entries_flushed: Some(entries_written),
            bytes_written: Some(bytes_written),
            files_created: Some(1),
            file_paths: vec![final_file_path],
            duration_ms: Some(0), // Will be set by caller
            completed_at: Utc::now(),
            engine_metrics: {
                let mut metrics = HashMap::new();
                metrics.insert(
                    "engine".to_string(),
                    serde_json::Value::String("SST".to_string()),
                );
                metrics.insert(
                    "filename".to_string(),
                    serde_json::Value::String(filename.to_string()),
                );
                // TD-WLP-7: whether the armed re-cluster compaction was
                // ENQUEUED by this flush (distinct from `compaction_triggered`,
                // which only means "armed + over threshold"). It is set from
                // `enqueue_due_compaction`'s Ok(true), so it does NOT mean the
                // compaction finished -- an earlier revision of this comment said
                // "actually executed", which callers relied on. Await
                // `await_compaction_quiescence` if you need the product. The
                // integration gate asserts on this.
                metrics.insert(
                    "compaction_ran".to_string(),
                    serde_json::Value::Bool(compaction_ran),
                );
                metrics
            },
            compaction_triggered: compaction_due_threshold.is_some(),
            compaction_error,
            flushed_batch_ids: params.batch_ids.clone(),
        })
    }

    /// TD-PAXMETA-1 (ADR-098 D2): bring the collection segment directory up to
    /// date after this flush published `final_file_path`, behind the
    /// default-ON `PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH` kill switch (the
    /// compaction publish path stays on
    /// `PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY`). A publish failure is logged
    /// and never fails the flush — the same discipline as the compaction
    /// publish: the directory is a projection, so without one queries use the
    /// per-segment footer path. The publish and the hand-over of its listing are
    /// awaited inline but together bounded by
    /// `PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH_TIMEOUT_MS` (default 5 s).
    ///
    /// Returns the live segments of the listing the publish fetched, or `None`
    /// when it fetched none that is still current.
    async fn refresh_directory_after_flush(
        &self,
        final_file_path: &str,
    ) -> Option<Vec<crate::storage::engines::sst::search::DiscoveredSstFile>> {
        use crate::storage::engines::sst::centroid_directory_publisher::{
            centroid_directory_write_enabled, directory_at_flush_timeout,
            directory_at_flush_write_enabled, publication_has_owner,
            publish_centroid_directory_bounded,
        };
        // The flush hook obeys the same master write kill-switch as the
        // compaction publish (`refresh_centroid_directory`).
        if !(centroid_directory_write_enabled() && directory_at_flush_write_enabled()) {
            return None;
        }
        let (dir_url, _) = final_file_path.rsplit_once('/')?;
        if !publication_has_owner(dir_url) {
            return None;
        }
        let Ok(fs) = self.filesystem().get_filesystem(dir_url) else {
            tracing::warn!(
                dir = dir_url,
                "PAX segment directory not published after flush"
            );
            return None;
        };
        // Inline (so a reader right after the flush sees the directory) but
        // BOUNDED: a slow or hung object-store call must not stall the flush
        // (TD-PAXMETA-1 review M1). On timeout the publish is dropped; the
        // next flush or compaction publish reconciles.
        let bound = directory_at_flush_timeout();
        let deadline = tokio::time::Instant::now() + bound;
        let listing_generation = crate::storage::engines::sst::search::segment_listing_generation();
        let Some(outcome) = publish_centroid_directory_bounded(fs.as_ref(), dir_url, bound).await
        else {
            tracing::warn!(
                dir = dir_url,
                bound_ms = bound.as_millis() as u64,
                "PAX segment directory publish after flush timed out; flush continues"
            );
            return None;
        };
        let publication = match outcome {
            Ok(publication) => publication,
            Err(error) => {
                tracing::warn!(dir = dir_url, %error, "PAX segment directory not published after flush");
                return None;
            }
        };
        if let Some(generation) = publication.generation {
            tracing::debug!(
                dir = dir_url,
                generation,
                "published PAX segment directory after flush"
            );
            // TD-TIER-1 SC4-5: queries read the newest directory on every
            // cold query; a granted collection makes it resident at once
            // (detached; inert without a grant).
            crate::storage::engines::sst::segment_io::spawn_warm_object(
                fs.clone(),
                format!(
                    "{dir_url}/{}",
                    proximadb_storage_common::centroid_directory::object_name(generation)
                ),
            );
        }
        // Under the same deadline: it can read the retirement ledger.
        let adopted = tokio::time::timeout_at(
            deadline,
            self.adopt_segment_listing(
                fs.as_ref(),
                dir_url,
                publication.listing?,
                listing_generation,
            ),
        )
        .await;
        if adopted.is_err() {
            tracing::warn!(
                dir = dir_url,
                bound_ms = bound.as_millis() as u64,
                "segment listing not taken over after flush: the bound ran out"
            );
        }
        adopted.ok()
    }

    /// Whether L0→base compaction should be triggered after this flush (TD-114,
    /// per-collection override TD-WLP-2 / ADR-061 D5).
    ///
    /// Default-ON since TD-WLP-4: the default gate with the AppendBulk
    /// `#[default]` profile leaves an UNTAGGED collection compacting; a
    /// per-collection `compaction:off` tag opts out. A tagged collection may arm (at
    /// its own `l0_threshold:N`) while the global gate is unset; an explicitly
    /// falsy global env is the master kill-switch nothing can override. When
    /// armed, it reuses the existing segment discovery to count L0 segments and
    /// arms once the effective threshold is reached. Discovery errors are
    /// treated as "not yet" (best-effort, never fails flush).
    /// Returns the effective L0 threshold to compact with, or `None` when
    /// nothing is due. Two arms:
    /// - COUNT (original): `l0_count >= per-collection threshold` → compact at
    ///   that threshold.
    /// - TRAINING (TD-COMPACT-5): any L0 segment is UNTRAINED (header
    ///   `layout_version != 3 || a0_len == 0` — no A0 coarse directory) and at
    ///   least `PROXIMADB_TRAINING_COMPACTION_MIN_MB` (default 32) on disk →
    ///   compact at threshold 1, so the flush-floor's few-large-segments
    ///   layout still receives its IVF training pass (`
    ///   write_pax_segment_compacted` emits the trained v3/A0 layout; the
    ///   condition self-clears because the output is trained). Measured
    ///   stake: untrained cold queries pay ~180 GETs/104 MB vs 20–51
    ///   GETs/24–30 MB trained (TD-FLUSH-4 adjudication evals).
    async fn should_trigger_compaction(
        &self,
        storage_url: &str,
        tags: &[String],
        loaded_properties: Option<&std::collections::HashMap<String, String>>,
        listed: Option<Vec<crate::storage::engines::sst::search::DiscoveredSstFile>>,
    ) -> Result<Option<usize>> {
        if !proximadb_storage_common::resolve_compaction_armed(tags) {
            return Ok(None);
        }
        // TD-COMPACT-16 (#2418 review round 10, by decision): BACKGROUND
        // consolidate is refused. Its trigger arm returned threshold 1, which
        // schedules an ordinary L0 threshold-1 morsel — NOT the smallest-first
        // consolidate merge — so on L1+ segments it re-fired on every flush
        // without converging. Boot and the property door now refuse it; a
        // consolidate strategy that still reaches here (a legacy tag, or a
        // property stored before this change) runs the hybrid policy below
        // with a warning. Operators collapse with `COMPACT TABLE ... FULL`,
        // which converges.
        // `None` ≠ "no properties": it means THIS flush path never consulted
        // the catalog (bulk-ingest, the WAL flush coordinator, recovery,
        // the columnar engines). Collapsing the two would make a stored
        // `compaction.strategy = 'consolidate'` invisible on those paths —
        // the refusal NOTICE would never fire for exactly the collections
        // whose operator needs telling (#2418 review round 22; the gap is
        // TD-COMPACT-16's round-20 note). Can't resolve it here — the
        // properties genuinely are not in hand — so make the blind spot
        // OBSERVABLE instead of silent, once per collection.
        let empty = std::collections::HashMap::new();
        if loaded_properties.is_none() {
            static UNCHECKED: std::sync::LazyLock<
                std::sync::Mutex<std::collections::HashSet<String>>,
            > = std::sync::LazyLock::new(Default::default);
            let first = UNCHECKED
                .lock()
                .map(|mut seen| {
                    if seen.len() >= 1024 {
                        seen.clear();
                    }
                    seen.insert(storage_url.to_string())
                })
                .unwrap_or(true);
            if first {
                debug!(
                    collection = %storage_url,
                    "flush path did not load catalog properties; a stored \
                     compaction.strategy property cannot be seen here (tags only). \
                     TD-COMPACT-16 item 2 carries the fix."
                );
            }
        }
        if proximadb_storage_common::resolve_effective_strategy(
            loaded_properties.unwrap_or(&empty),
            tags,
        ) == proximadb_storage_common::CompactionStrategy::Consolidate
        {
            // Once per collection, not per flush: an ingest-heavy collection
            // carrying the tag would otherwise emit this on every flush
            // (#2418 review round 11). Poison-safe; a poisoned set just
            // re-warns.
            static WARNED: std::sync::LazyLock<
                std::sync::Mutex<std::collections::HashSet<String>>,
            > = std::sync::LazyLock::new(Default::default);
            let first = WARNED
                .lock()
                .map(|mut warned| {
                    // Bounded: a multi-tenant server churning collections
                    // would otherwise grow the set forever (#2418 review
                    // round 17). Resetting the window may re-warn old URLs —
                    // harmless for a once-per-collection notice.
                    if warned.len() >= 1024 {
                        warned.clear();
                    }
                    warned.insert(storage_url.to_string())
                })
                .unwrap_or(true);
            if first {
                tracing::warn!(
                    storage_url = %storage_url,
                    "TD-COMPACT-16: background consolidate is not supported (it does not converge); running the hybrid policy. Use COMPACT TABLE ... FULL to collapse (logged once per collection)"
                );
            }
        }
        let threshold =
            proximadb_storage_common::resolve_l0_threshold(tags, L0_COMPACTION_THRESHOLD);
        let files = match listed {
            Some(files) => files,
            None => self
                .discover_sstable_files(storage_url)
                .await
                .unwrap_or_default(),
        };
        // R6 (TD-FPRUNE-1 liveness): `files` counts EVERY level, while the
        // executor applies `threshold` to L0 files only. Once the levelled
        // ladder holds `threshold - 1` files, every flush armed the count arm,
        // the executor found too few L0s and declined (`Ok(false)`), and the
        // early return here meant the training arm was never consulted: untrained
        // L0s stranded for good (measured on the 3M P5 bed — 4 untrained 57–61
        // MB L0s beside L1..L4). So the count arm is only the fallback; the
        // training arm, when it fires, wins. Higher levels are deferred, not
        // starved: the worker's follow-up re-evaluates at threshold 1
        // (`training_follow_up_threshold`) and falls through to L1+ merges once
        // L0 drains, and flushes landing during the chain see the retained
        // in-flight guard, take the count arm below and enqueue L1+ merges whose
        // inputs do not overlap the running L0 task. Bound: L1+ waits only while
        // the L0 backlog stays >= threshold for the whole chain (ingest
        // outrunning L0 compaction), the same bound the count arm had.
        let count_due = (files.len() >= threshold).then_some(threshold);
        // TD-COMPACT-5 training arm — only meaningful when the A0-emitting
        // trainer is enabled (`PROXIMADB_PAX_WRITE_A0_TRAIN`, default ON).
        // Without it compaction outputs stay layout v1, the untrained condition
        // never self-clears, and the arm would fire on every flush.
        if !crate::storage::engines::sst::block_cluster::ivf_probe_enabled() {
            return Ok(count_due);
        }
        // TD-COMPACT-8: skip re-arming while a training compaction is in-flight
        // for this collection (prevents the redundant re-training loop — up to
        // N-1 wasted cycles per ingest batch, each costing N GETs + PCA + PUT +
        // DELETEs). TD-COMPACT-6 D1 (async path): the flag is set by the flush
        // caller before `enqueue_due_compaction` and cleared by the background
        // worker once the compaction completes (covers the full queue→run
        // window); the flush caller also clears it on the no-worker paths
        // (nothing-due Ok(false), or enqueue Err).
        if self
            .training_in_flight
            .lock()
            .is_ok_and(|guard| guard.contains(storage_url))
        {
            tracing::debug!(
                "TD-COMPACT-8: training compaction already in-flight for \
                 {storage_url} — skipping arm"
            );
            return Ok(count_due);
        }
        // Best-effort header sniffing (72 bytes/file); any error means "not
        // yet", never fails the flush.
        let min_bytes = training_compaction_min_bytes();
        // Only L0 files: a threshold-1 task builds an L0 morsel, so an
        // untrained L1+ file (block clustering off, a trainer fallback, a
        // pre-trainer legacy file) could never self-clear and would re-arm a
        // pointless training compaction on every flush. Skipping L1+ also
        // keeps the per-flush header sniff to the few L0s.
        for path in &files {
            if !path.url.ends_with(".pax") || !is_l0_segment_url(&path.url) {
                continue;
            }
            // The listing already carries the size: a segment below the floor
            // costs no request, and one above it skips the stat (one HEAD per
            // L0 segment per flush before).
            if let Ok(true) = self
                .segment_is_untrained(&path.url, path.size_bytes, min_bytes)
                .await
            {
                tracing::info!(
                    segment = %path.url,
                    "TD-COMPACT-5: untrained L0 segment above size floor — arming training compaction"
                );
                return Ok(Some(1));
            }
        }
        Ok(count_due)
    }

    /// TD-COMPACT-5: is this segment untrained (no A0 coarse directory) and
    /// big enough to be worth a training pass? One 72-byte read, plus a stat
    /// when `listed_size` is unknown.
    async fn segment_is_untrained(
        &self,
        path: &str,
        listed_size: Option<u64>,
        min_bytes: u64,
    ) -> Result<bool> {
        segment_is_untrained_on(self.filesystem(), path, listed_size, min_bytes).await
    }
}

/// TD-COMPACT-5: the minimum on-disk size for a segment to be WORTH a
/// training rewrite (`PROXIMADB_TRAINING_COMPACTION_MIN_MB`, default 32).
/// One accessor so the flush trigger and the compaction worker's floor bound
/// agree on which segments a promotion should touch (#2418 review round 15).
pub(crate) fn training_compaction_min_bytes() -> u64 {
    std::env::var("PROXIMADB_TRAINING_COMPACTION_MIN_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(32)
        .saturating_mul(1024 * 1024)
}

/// The size of `path` when it is an untrained segment worth promoting (no A0
/// coarse directory and at least `min_bytes`), else `None`. Callers that pick
/// a promotion candidate need the size too, for the task's `input_bytes`.
/// `listed_size` is the size a directory listing reported for this immutable
/// object; when given, no stat (HEAD) is issued.
pub(crate) async fn untrained_segment_size_on(
    filesystem: &crate::storage::persistence::filesystem::FilesystemFactory,
    path: &str,
    listed_size: Option<u64>,
    min_bytes: u64,
) -> Result<Option<u64>> {
    use proximadb_storage_common::segment_layout::{SEG_HEADER_PREFIX_LEN, SegmentHeaderPrefix};
    let fs = filesystem.get_filesystem(path)?;
    let size = match listed_size {
        Some(size) => size,
        None => fs.metadata(path).await?.size,
    };
    if size < min_bytes {
        return Ok(None);
    }
    let header_bytes = fs
        .read_range(path, 0, (SEG_HEADER_PREFIX_LEN as u64).min(size))
        .await?;
    Ok(match SegmentHeaderPrefix::parse(&header_bytes) {
        Ok(h) if h.a0_len == 0 => Some(size),
        _ => None,
    })
}

/// TD-COMPACT-5: is this segment untrained (no A0 coarse directory) and at
/// least `min_bytes`? One 72-byte read, plus a stat when `listed_size` is
/// unknown. Defined ONCE, as the
/// boolean view of [`untrained_segment_size_on`], so the flush trigger and
/// the compaction worker's floor bound cannot disagree on what "untrained"
/// means (#2418 review round 16).
pub(crate) async fn segment_is_untrained_on(
    filesystem: &crate::storage::persistence::filesystem::FilesystemFactory,
    path: &str,
    listed_size: Option<u64>,
    min_bytes: u64,
) -> Result<bool> {
    Ok(
        untrained_segment_size_on(filesystem, path, listed_size, min_bytes)
            .await?
            .is_some(),
    )
}

/// Whether a segment URL names an L0 file the compaction executor can act
/// on, by the executor's OWN codec: its discovery admits only tiered names
/// (`FilenameCodec::is_tiered_filename`) and reads their level with
/// `parse_level`. A non-tiered `.pax` (e.g. `L0_recovery_*`) is invisible to
/// the executor, so it must never arm the training arm either — no compaction
/// could ever clear it.
fn is_l0_segment_url(url: &str) -> bool {
    use crate::storage::common::compaction_orchestrator::FilenameCodec;
    static CODEC: std::sync::LazyLock<FilenameCodec> = std::sync::LazyLock::new(FilenameCodec::new);
    let name = url.rsplit('/').next().unwrap_or(url);
    CODEC.is_tiered_filename(name, "pax") && CODEC.parse_level(name) == 0
}

/// L0 segment count at which compaction arms. Mirrors
/// `OrchestratorCompactionConfig::level0_threshold` (default 5).
const L0_COMPACTION_THRESHOLD: usize = 5;

/// Statistics from vector sorting operation
// Using SortingStats from utils.rs instead of local SortStats
pub type SortStats = SortingStats;

/// ADR-037 / TD-174: fold the just-flushed *live* records into the resident
/// statistics summary and stamp the flush freshness watermark. Best-effort —
/// it never fails or blocks the flush, and observes records already in hand at
/// the write boundary (no separate scan; Decision 1). The generic
/// `observe_*` API lives in `core::statistics`; the record→value mapping is
/// engine-local (this layer owns `ProximaRecord`).
fn observe_flush_into_statistics(
    collection_id: &str,
    records: &[ProximaRecord],
    text_columns: &std::collections::HashSet<&str>,
) {
    if records.is_empty() {
        return;
    }
    // Real wall-clock "now" for liveness; a None fallback (impossible for current
    // dates) degrades to 0, which filters only tombstones — never panics.
    let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
    let registry = crate::core::statistics::statistics_registry();
    registry.update(collection_id, |summary| {
        for rec in records {
            // Invariant #16a: dead records (tombstoned / TTL-expired) must not
            // skew live statistics.
            if rec.is_dead(now_ns) {
                continue;
            }
            // Vector centroid/spread from the embedding payload(s).
            for cell in &rec.embeddings {
                let v = cell.values.to_fp32_owned();
                if !v.is_empty() {
                    summary.observe_vector(&v);
                }
            }
            // Walk the property tree once: text columns feed the document/BM25
            // corpus block (TD-175); every other scalar feeds per-field sketches.
            let mut doc_tokens: Vec<String> = Vec::new();
            for (name, node) in &rec.props {
                let proximadb_records::ProximaTreeNode::Value(pv) = node else {
                    continue;
                };
                if text_columns.contains(name.as_str()) {
                    if let Some(text) = scalar_text(pv) {
                        tokenize_into(text, &mut doc_tokens);
                    }
                } else if let Some((json, ty)) = scalar_proxima_to_json(pv) {
                    summary.observe_field(
                        name,
                        &serde_json::Value::String(ty.to_string()),
                        Some(&json),
                    );
                }
            }
            // One document per record (across all its text columns): term
            // frequency → top_terms + unique-terms HLL; doc length + distinct
            // terms → doc_count / avg_doc_length / document-frequency (idf).
            if !doc_tokens.is_empty() {
                for t in &doc_tokens {
                    summary.observe_term(t);
                }
                let mut distinct = doc_tokens.clone();
                distinct.sort();
                distinct.dedup();
                summary.observe_document(doc_tokens.len() as u64, &distinct);
            }
        }
        // Attest the freshness FACT: this snapshot is as-of the flush, now. A
        // watermark, never an SLA (the SLA is AnvaiOps policy, ADR-0021).
        summary.set_freshness(chrono::Utc::now().to_rfc3339(), "flush", None);
    });
}

/// Map a scalar `ProximaValue` to its (JSON value, canonical `ProximaType`
/// label) for field-level statistics. Non-scalar variants
/// (Array/Map/Struct/Json/Binary/vectors) and non-finite floats return `None` —
/// they carry no orderable field distribution.
fn scalar_proxima_to_json(
    pv: &proximadb_records::ProximaValue,
) -> Option<(serde_json::Value, &'static str)> {
    use proximadb_records::ProximaValue as V;
    use serde_json::Value as J;
    let out = match pv {
        V::Boolean(b) => (J::Bool(*b), "Boolean"),
        V::Int8(n) => (J::from(*n), "Int8"),
        V::Int16(n) => (J::from(*n), "Int16"),
        V::Int32(n) => (J::from(*n), "Int32"),
        V::Int64(n) => (J::from(*n), "Int64"),
        V::UInt8(n) => (J::from(*n), "UInt8"),
        V::UInt16(n) => (J::from(*n), "UInt16"),
        V::UInt32(n) => (J::from(*n), "UInt32"),
        V::UInt64(n) => (J::from(*n), "UInt64"),
        V::Float16(f) | V::Float32(f) => (
            J::Number(serde_json::Number::from_f64(*f as f64)?),
            "Float32",
        ),
        V::Float64(f) => (J::Number(serde_json::Number::from_f64(*f)?), "Float64"),
        V::Decimal(s) => (J::String(s.clone()), "Decimal"),
        V::String(s) | V::Symbol(s) => (J::String(s.clone()), "String"),
        V::Date(d) => (J::from(*d), "Date"),
        // Temporal epochs travel as Int64 so they get numeric min/max + quantiles.
        V::Time(t, _) | V::Timestamp(t, _) | V::TimestampTz(t, _) => (J::from(*t), "Int64"),
        _ => return None,
    };
    Some(out)
}

/// Borrow the textual payload of a scalar value (String/Symbol) for tokenization.
fn scalar_text(pv: &proximadb_records::ProximaValue) -> Option<&str> {
    use proximadb_records::ProximaValue as V;
    match pv {
        V::String(s) | V::Symbol(s) => Some(s.as_str()),
        _ => None,
    }
}

/// Word-level tokenizer for document/BM25 corpus statistics (ADR-037 TD-175):
/// lowercase, split on non-alphanumeric, drop empties and absurdly long tokens.
/// This is the BM25 **word** granularity (idf/df over terms), deliberately
/// distinct from the BERT subword `tokenizers::Tokenizer` used for
/// embeddings/reranking — different purpose, not a duplication.
fn tokenize_into(text: &str, out: &mut Vec<String>) {
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        if raw.is_empty() || raw.len() > 64 {
            continue;
        }
        out.push(raw.to_lowercase());
    }
}

// ---------------------------------------------------------------------------
// PAX vector-segment quant resolution (M1-3 / ADR-049): flush ALWAYS writes PAX;
// the kill-switch / opt-out below select the recall-exact RawF32 quant, not the
// retired legacy `.sst` streaming format.
// ---------------------------------------------------------------------------

/// Global kill-switch. Any truthy value selects the recall-exact `RawF32` quant
/// for EVERY collection (M1-3: it used to force legacy `.sst`; with the streaming
/// write path retired it now means RawF32-PAX, exact-scan searchable via
/// `search_pax_file_exact`). Follows the `PROXIMADB_DISABLE_*` convention
/// (`PROXIMADB_DISABLE_SYSTEM_CATALOG`, `PROXIMADB_DISABLE_WAL`).
const PAX_VECTOR_SEGMENTS_DISABLE_ENV: &str = "PROXIMADB_PAX_QUANT_DISABLE";

/// Tag key prefix encoding the per-collection PAX-format override on
/// `CollectionConfig.tags` — mirrors the `recall_target:` convention
/// (`services::collection::recall_target`). Stored as a tag rather than a typed
/// field because the proto-regen pipeline is manual (collection_types.proto).
const PAX_VECTOR_FORMAT_TAG_PREFIX: &str = "pax_vector_format:";

/// True when `key` is set to a truthy value (`1`/`true`/`on`/`yes`,
/// case-insensitive). Unset / any other value → false.
fn env_truthy(key: &str) -> bool {
    std::env::var(key)
        .map(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false)
}

/// Read the per-collection `pax_vector_format:on|off` tag from
/// `CollectionConfig.tags`. M1-3: `Some(true)` is redundant (PAX is always on);
/// `Some(false)` opts the collection to the recall-exact `RawF32` quant (it used
/// to force legacy `.sst`, but the streaming write path is retired — see
/// `resolve_pax_vector_quant`). Unrecognized values and absence → `None` (defer
/// to the default quant). The last matching tag wins, matching
/// `parse_recall_target`'s last-wins semantics.
fn pax_vector_format_tag(config: &crate::proto::proximadb_v1::CollectionConfig) -> Option<bool> {
    let mut latest: Option<bool> = None;
    for tag in &config.tags {
        if let Some(rest) = tag.strip_prefix(PAX_VECTOR_FORMAT_TAG_PREFIX) {
            latest = match rest.trim().to_ascii_lowercase().as_str() {
                "on" | "true" | "1" | "yes" => Some(true),
                "off" | "false" | "0" | "no" => Some(false),
                _ => latest, // unrecognized value: keep prior resolution
            };
        }
    }
    latest
}

/// Traverse `Collection.config` to read the per-collection PAX-format tag.
fn collection_pax_format_tag(
    collection: Option<&crate::proto::proximadb_v1::Collection>,
) -> Option<bool> {
    collection
        .as_ref()
        .and_then(|c| c.config.as_ref())
        .and_then(pax_vector_format_tag)
}

/// Parse and normalize a user-supplied `pax_vector_quant` string into its
/// canonical lowercase spelling and [`proximadb_block_format::VectorQuant`].
///
/// Single source of truth shared by REST v2 admission (`TD-RESTQUANT-1`) and
/// SST flush resolution (`resolve_pax_vector_quant`). Accepted values
/// (case-insensitive, trimmed):
/// - `"rabitq"` → `("rabitq", VectorQuant::RaBitQ)`
/// - `"sq8"` → `("sq8", VectorQuant::Sq8)`
/// - `"rawf32"` | `"raw_f32"` | `"raw"` | `"f32"` → `("rawf32", VectorQuant::RawF32)`
/// - `"auto"` → `("auto", VectorQuant::Auto)`
///
/// Unrecognized values (including empty or whitespace-only strings) return
/// `None` so API boundaries fail closed instead of silently mapping to a
/// default.
pub(crate) fn parse_pax_vector_quant(
    raw: &str,
) -> Option<(&'static str, proximadb_block_format::VectorQuant)> {
    use proximadb_block_format::VectorQuant;
    match raw.trim().to_ascii_lowercase().as_str() {
        "rabitq" => Some(("rabitq", VectorQuant::RaBitQ)),
        "sq8" => Some(("sq8", VectorQuant::Sq8)),
        "rawf32" | "raw_f32" | "raw" | "f32" => Some(("rawf32", VectorQuant::RawF32)),
        "auto" => Some(("auto", VectorQuant::Auto)),
        _ => None,
    }
}

/// Canonical lowercase wire label for a resolved
/// [`proximadb_block_format::VectorQuant`].
pub(crate) fn pax_vector_quant_label(quant: proximadb_block_format::VectorQuant) -> &'static str {
    use proximadb_block_format::VectorQuant;
    match quant {
        VectorQuant::RaBitQ => "rabitq",
        VectorQuant::Sq8 => "sq8",
        VectorQuant::RawF32 => "rawf32",
        VectorQuant::Auto => "auto",
        VectorQuant::Fp16 => "fp16",
    }
}

/// Resolve the PAX vector-quantization strategy. M1-3 (ADR-049): the global
/// kill-switch `PROXIMADB_PAX_QUANT_DISABLE` and the per-collection
/// `pax_vector_format:off` tag are no longer FORMAT escapes (flush always writes
/// PAX) — they select the recall-exact `RawF32` quant instead, so such a segment
/// is exact-scan searchable (`search_pax_file_exact`) rather than
/// RaBitQ-dequantized. Otherwise precedence: per-collection `pax_vector_quant`
/// (catalog config) > env `PROXIMADB_PAX_VECTOR_QUANT` > default `RaBitQ` (Phase
/// F: the cascade's stage-1 ranks RaBitQ-coded segments, so the default quant is
/// RaBitQ, not `Auto`). An unrecognized per-collection value falls back to `Auto`
/// (defensive against a legacy/hand-built proto config; REST v2 rejects
/// unrecognized values fail-closed via [`parse_pax_vector_quant`]); only the
/// deployment default (no config, no env) is RaBitQ. The kill-switch / opt-out
/// are mirrored here (not just at the flush call site) so the precedence is
/// unit-testable.
pub(crate) fn resolve_pax_vector_quant(
    collection_config: Option<&crate::proto::proximadb_v1::Collection>,
) -> proximadb_block_format::VectorQuant {
    use proximadb_block_format::VectorQuant;
    // M1-3: the legacy `.sst` escapes now mean RawF32-PAX (recall-exact).
    if env_truthy(PAX_VECTOR_SEGMENTS_DISABLE_ENV) {
        return VectorQuant::RawF32;
    }
    if collection_pax_format_tag(collection_config) == Some(false) {
        return VectorQuant::RawF32;
    }
    const ENV: &str = "PROXIMADB_PAX_VECTOR_QUANT";
    match collection_config
        .as_ref()
        .and_then(|c| c.config.as_ref())
        .and_then(|cfg| cfg.pax_vector_quant.as_deref())
    {
        Some(s) => parse_pax_vector_quant(s)
            .map(|(_, quant)| quant)
            .unwrap_or(VectorQuant::Auto),
        None => match std::env::var(ENV)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "rabitq" => VectorQuant::RaBitQ,
            "sq8" => VectorQuant::Sq8,
            "rawf32" | "raw_f32" | "raw" | "f32" => VectorQuant::RawF32,
            _ => VectorQuant::RaBitQ,
        },
    }
}

/// The distance metric a collection names, or `None` when it names none.
pub(crate) fn collection_distance_metric(
    collection_config: Option<&crate::proto::proximadb_v1::Collection>,
) -> Option<proximadb_distance_kernel::engine::DistanceMetric> {
    let named = collection_config?.config.as_ref()?.distance_metric?;
    proximadb_distance_kernel::engine::DistanceMetric::try_from(named)
        .ok()
        .filter(|metric| *metric != proximadb_distance_kernel::engine::DistanceMetric::Unspecified)
}

/// Tag prefix encoding the per-collection f32-tier opt-in on
/// `CollectionConfig.tags` — mirrors `pax_vector_format:`. `on`/`off`.
const PAX_F32_TIER_TAG_PREFIX: &str = "pax_f32_tier:";

/// Read the per-collection `pax_f32_tier:on|off` tag (last wins; an unrecognized
/// value keeps the prior resolution). Mirrors `pax_vector_format_tag`.
fn pax_f32_tier_tag(config: &crate::proto::proximadb_v1::CollectionConfig) -> Option<bool> {
    let mut latest: Option<bool> = None;
    for tag in &config.tags {
        if let Some(rest) = tag.strip_prefix(PAX_F32_TIER_TAG_PREFIX) {
            latest = match rest.trim().to_ascii_lowercase().as_str() {
                "on" | "true" | "1" | "yes" => Some(true),
                "off" | "false" | "0" | "no" => Some(false),
                _ => latest,
            };
        }
    }
    latest
}

/// Tag prefix encoding the per-collection row-group Region D layout switch
/// (TD-PAXRG-1). Values: `on`, `off`.
const PAX_RG_LAYOUT_TAG_PREFIX: &str = "pax_rg_layout:";

/// Read the per-collection `pax_rg_layout:on|off` tag from a tag list.
fn pax_rg_layout_tag(tags: &[String]) -> Option<bool> {
    for tag in tags {
        if let Some(rest) = tag.strip_prefix(PAX_RG_LAYOUT_TAG_PREFIX) {
            return match rest.trim().to_ascii_lowercase().as_str() {
                "on" | "true" | "yes" | "1" => Some(true),
                "off" | "false" | "no" | "0" => Some(false),
                _ => None,
            };
        }
    }
    None
}

/// Resolve the row-group Region D write switch. Precedence: per-collection
/// `pax_rg_layout` tag > env `PROXIMADB_PAX_WRITE_RG_LAYOUT` > default ON
/// (flipped 2026-08-28 on the TD-PAXRG-1 Phase-G evidence; the doc once said
/// OFF — the code and its test say ON). Only effective for RaBitQ-coalesced
/// writes (Regions A/B are the premise).
pub(crate) fn resolve_pax_rg_layout(tags: &[String]) -> bool {
    let per_collection = pax_rg_layout_tag(tags);
    per_collection.unwrap_or_else(crate::storage::engines::sst::segment_format::rg_layout_enabled)
}

/// Resolve whether a flush emits the exact-f32 tier (P3 Phase D).
///
/// Precedence: per-collection `pax_f32_tier` tag (explicit opt-in/out) > the
/// collection's declared canonical precision > env `PROXIMADB_PAX_F32_TIER` >
/// default ON for the RaBitQ base column (OFF for SQ8/FP16, whose
/// non-coalesced segments are read whole by every query, and for `RawF32`,
/// which is already exact).
///
/// Default ON (2026-10-30): the tier is storage-only — the ANN cascade never
/// reads Region C, so query GETs are unchanged — and at-rest bytes cost
/// cents per million vectors, while without it every compaction and
/// retraining works from SQ8 reconstructions and re-quantizes, a loss that
/// compounds across compaction generations. `PROXIMADB_PAX_F32_TIER=0` or the
/// `pax_f32_tier:off` tag opts out.
///
/// TD-READFID-1: a collection declared `canonical_embedding_precision = fp32`
/// promises that the stored value IS the written f32. When the base embedding
/// column is lossy (RaBitQ/SQ8/FP16/env-`Auto`), the exact tier is the ONLY
/// place that value survives a flush — without it every post-flush point read
/// serves a reconstruction. `RawF32` base columns are already exact, so the
/// tier would only duplicate bytes there. The tier is an existing, footer-
/// declared, mixed-read-safe section: readers that predate it ignore it, and
/// segments without it still read (lossy) exactly as before.
pub(crate) fn resolve_pax_f32_tier(
    collection_config: Option<&crate::proto::proximadb_v1::Collection>,
    quant: proximadb_block_format::VectorQuant,
) -> bool {
    resolve_pax_f32_tier_decision(collection_config, quant).enabled()
}

/// Where a flush's f32-tier decision came from (see [`resolve_pax_f32_tier`]).
/// The search route needs the source: only a tier the collection asked for
/// may make its segments an exact-scan authority for Adaptive queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum F32TierDecision {
    /// The `pax_f32_tier:on|off` tag.
    Tag(bool),
    /// A declared `fp32` canonical precision over a lossy base.
    DeclaredFp32,
    /// `PROXIMADB_PAX_F32_TIER` is set.
    Env(bool),
    /// Nothing asked: on for the RaBitQ base, off otherwise.
    Default(bool),
}

impl F32TierDecision {
    pub(crate) fn enabled(self) -> bool {
        match self {
            Self::Tag(on) | Self::Env(on) | Self::Default(on) => on,
            Self::DeclaredFp32 => true,
        }
    }

    /// The collection explicitly asked for the tier (tag, env or a declared
    /// fp32 precision). Only such a tier may make its segments an exact-scan
    /// authority for Adaptive queries; an opt-out never does.
    pub(crate) fn explicitly_requested(self) -> bool {
        matches!(self, Self::Tag(true) | Self::Env(true) | Self::DeclaredFp32)
    }
}

pub(crate) fn resolve_pax_f32_tier_decision(
    collection_config: Option<&crate::proto::proximadb_v1::Collection>,
    quant: proximadb_block_format::VectorQuant,
) -> F32TierDecision {
    let config = collection_config.as_ref().and_then(|c| c.config.as_ref());
    if let Some(explicit) = config.and_then(pax_f32_tier_tag) {
        return F32TierDecision::Tag(explicit);
    }
    if config.is_some_and(declares_fp32_canonical_precision)
        && quant != proximadb_block_format::VectorQuant::RawF32
    {
        return F32TierDecision::DeclaredFp32;
    }
    match f32_tier_env_decision(std::env::var("PROXIMADB_PAX_F32_TIER").ok().as_deref()) {
        Some(on) => F32TierDecision::Env(on),
        None => F32TierDecision::Default(quant == proximadb_block_format::VectorQuant::RaBitQ),
    }
}

/// `PROXIMADB_PAX_F32_TIER` when set: `1|true|on|yes` is on, any other value
/// off; unset (`None`) leaves the default.
fn f32_tier_env_decision(raw: Option<&str>) -> Option<bool> {
    raw.map(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

/// True when the collection explicitly declares `fp32` as its canonical
/// embedding precision. `Unspecified` is NOT treated as a declaration: the
/// tier is ON by default anyway (see [`resolve_pax_f32_tier`]); a declaration
/// additionally outranks the env setting.
fn declares_fp32_canonical_precision(
    config: &crate::proto::proximadb_v1::CollectionConfig,
) -> bool {
    use crate::proto::proximadb_v1::EmbeddingPrecision;
    config
        .canonical_embedding_precision
        .is_some_and(|p| EmbeddingPrecision::try_from(p) == Ok(EmbeddingPrecision::Fp32))
}

/// TD-FPRUNE-1 (M1): build the P-Shred spec for the SST flush from the in-scope
/// collection config, so declared filterable tags are materialized as typed
/// user-columns (min/max + bloom + the self-describing footer field-map) —
/// making footer-resident filter pruning fire end-to-end for vector collections.
///
/// This reconstructs the SAME `(prop_name, col_id)` pairs the catalog schema
/// assigns (`collection_mapping::catalog_schema_from_collection`): `col_id =
/// 100 + idx` over `config.filterable_columns` (skipping empties), gated on
/// `enable_proxima_record == Some(true)`. It reads the proto config directly
/// (no `CatalogTableSchema` at the flush site) — and the read path resolves via
/// the segment's SELF-DESCRIBING footer field-map, so any consistent id works;
/// matching the catalog assignment is just tidy. Empty spec (non-document
/// collection, or no filterable columns) ⇒ byte-identical, mixed-read-safe.
/// Map the proto's coarse `FilterableDataType` to the exact `ProximaType` a
/// typed shred column can be declared with (TD-FPRUNE-1 P5 slice 2). Only
/// types with an exact physical shred class are mapped; everything else stays
/// `untyped` — such columns can never be authoritative, so their values keep
/// the complete msgpack tail (fail-safe by construction).
fn filterable_shred_column(
    col: &crate::proto::proximadb_v1::FilterableColumnSpec,
    idx: usize,
) -> proximadb_block_format::ShredColumn {
    use proximadb_block_format::ShredColumn;
    use proximadb_data_model::ProximaType;
    let column_id = 100 + idx as i32;
    let data_type = crate::proto::proximadb_v1::FilterableDataType::try_from(col.data_type)
        .unwrap_or(crate::proto::proximadb_v1::FilterableDataType::Unspecified);
    let declared = match data_type {
        crate::proto::proximadb_v1::FilterableDataType::FilterableInteger => {
            Some(ProximaType::Int64)
        }
        crate::proto::proximadb_v1::FilterableDataType::FilterableFloat => {
            Some(ProximaType::Float64)
        }
        crate::proto::proximadb_v1::FilterableDataType::FilterableString => {
            Some(ProximaType::String)
        }
        // Boolean/Datetime/Array types have no exact single physical class —
        // untyped keeps the tail complete for them (conservative).
        _ => None,
    };
    match declared {
        Some(t) => ShredColumn::typed(&col.name, column_id, t),
        None => ShredColumn::untyped(&col.name, column_id),
    }
}

fn resolve_flush_shred_spec(
    collection_config: Option<&crate::proto::proximadb_v1::Collection>,
) -> Vec<proximadb_block_format::ShredColumn> {
    let Some(config) = collection_config.and_then(|c| c.config.as_ref()) else {
        return Vec::new();
    };
    if config.enable_proxima_record != Some(true) {
        return Vec::new();
    }
    let spec: Vec<proximadb_block_format::ShredColumn> = config
        .filterable_columns
        .iter()
        .enumerate()
        .filter(|(_, col)| !col.name.is_empty())
        .map(|(idx, col)| filterable_shred_column(col, idx))
        .collect();
    if !spec.is_empty() {
        tracing::debug!("TD-FPRUNE-1 M1/P5: flush shred spec = {:?}", spec);
    }
    spec
}

/// Tag prefix encoding the per-collection tier-2 rerank quant strategy.
/// Mirrors the `pax_vector_quant:` convention. Values: `sq8`, `fp16`, `f32`.
const PAX_RERANK_QUANT_TAG_PREFIX: &str = "pax_rerank_quant:";

/// Read the per-collection `pax_rerank_quant:sq8|fp16|f32` tag from a tag list.
/// Takes `&[String]` (not the v1 config type) so this does not add a v1-proto
/// reference (TD-123 ratchet) — tag extraction happens at the call site.
fn pax_rerank_quant_tag(tags: &[String]) -> Option<proximadb_block_format::VectorQuant> {
    for tag in tags {
        if let Some(rest) = tag.strip_prefix(PAX_RERANK_QUANT_TAG_PREFIX) {
            return match rest.trim().to_ascii_lowercase().as_str() {
                "sq8" | "sq_8" => Some(proximadb_block_format::VectorQuant::Sq8),
                "fp16" | "f16" => Some(proximadb_block_format::VectorQuant::Fp16),
                "f32" | "raw" | "raw_f32" => Some(proximadb_block_format::VectorQuant::RawF32),
                _ => None,
            };
        }
    }
    None
}

/// Resolve the tier-2 rerank quant strategy. Precedence: per-collection
/// `pax_rerank_quant` tag > env `PROXIMADB_PAX_RERANK_QUANT` > default `Sq8`
/// (the validated tier-2). Only used when tier 1 is RaBitQ. Takes the resolved
/// tag slice (extracted by the caller) to avoid a v1-proto reference (TD-123).
fn resolve_pax_rerank_quant(tags: &[String]) -> proximadb_block_format::VectorQuant {
    const ENV: &str = "PROXIMADB_PAX_RERANK_QUANT";
    let per_collection = pax_rerank_quant_tag(tags);
    per_collection.unwrap_or_else(|| {
        match std::env::var(ENV)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "fp16" | "f16" => proximadb_block_format::VectorQuant::Fp16,
            "f32" | "raw" | "raw_f32" => proximadb_block_format::VectorQuant::RawF32,
            _ => proximadb_block_format::VectorQuant::Sq8,
        }
    })
}

#[cfg(test)]
mod statistics_observe_tests {
    use super::{scalar_text, tokenize_into};
    use proximadb_records::ProximaValue;

    #[test]
    fn tokenizer_lowercases_and_splits_on_non_alphanumeric() {
        let mut out = Vec::new();
        tokenize_into("Checkout 500s on payment-submit!", &mut out);
        assert_eq!(out, vec!["checkout", "500s", "on", "payment", "submit"]);
    }

    #[test]
    fn tokenizer_drops_empties_and_overlong_tokens() {
        let mut out = Vec::new();
        let long = "x".repeat(100);
        tokenize_into(&format!("ok   {long} fine"), &mut out);
        assert_eq!(out, vec!["ok", "fine"]);
    }

    #[test]
    fn scalar_text_only_for_string_like() {
        assert_eq!(scalar_text(&ProximaValue::String("hi".into())), Some("hi"));
        assert_eq!(
            scalar_text(&ProximaValue::Symbol("sym".into())),
            Some("sym")
        );
        assert_eq!(scalar_text(&ProximaValue::Int64(7)), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::storage::engines::sst::SstConfig;
    use crate::storage::persistence::filesystem::FilesystemFactory;
    use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
    use std::sync::Arc;

    // TD-READFID-1: a declared `fp32` collection retains the exact tier unless
    // its base column is already exact or it explicitly opts out by tag.
    #[test]
    fn fp32_declaration_resolves_the_exact_tier() {
        use crate::proto::proximadb_v1::{Collection, CollectionConfig, EmbeddingPrecision};
        use proximadb_block_format::VectorQuant;
        let mk = |precision: Option<EmbeddingPrecision>, tags: &[&str]| Collection {
            config: Some(CollectionConfig {
                canonical_embedding_precision: precision.map(|p| p as i32),
                tags: tags.iter().map(|t| t.to_string()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let fp32 = mk(Some(EmbeddingPrecision::Fp32), &[]);
        for lossy in [
            VectorQuant::RaBitQ,
            VectorQuant::Sq8,
            VectorQuant::Fp16,
            VectorQuant::Auto,
        ] {
            assert!(
                resolve_pax_f32_tier(Some(&fp32), lossy),
                "fp32 + lossy {lossy:?} base must keep the exact tier"
            );
        }
        // RawF32 base is already the exact authority: no duplicate tier.
        assert!(!resolve_pax_f32_tier(Some(&fp32), VectorQuant::RawF32));
        // An explicit per-collection tag wins over the declaration.
        let opted_out = mk(Some(EmbeddingPrecision::Fp32), &["pax_f32_tier:off"]);
        assert!(!resolve_pax_f32_tier(Some(&opted_out), VectorQuant::RaBitQ));
        // Undeclared / non-fp32 precisions take the default: ON for a lossy
        // base (compaction and retraining then work from exact vectors), OFF
        // for a RawF32 base (already exact; the tier would only duplicate it).
        // Only asserted when the env override is absent.
        if std::env::var("PROXIMADB_PAX_F32_TIER").is_err() {
            for precision in [
                None,
                Some(EmbeddingPrecision::Unspecified),
                Some(EmbeddingPrecision::Fp16),
                Some(EmbeddingPrecision::Int8),
            ] {
                assert!(
                    resolve_pax_f32_tier(Some(&mk(precision, &[])), VectorQuant::RaBitQ),
                    "{precision:?} with a RaBitQ base keeps the exact tier by default"
                );
                for quant in [VectorQuant::RawF32, VectorQuant::Sq8, VectorQuant::Fp16] {
                    assert!(
                        !resolve_pax_f32_tier(Some(&mk(precision, &[])), quant),
                        "{precision:?} with a {quant:?} base stays opt-in"
                    );
                }
            }
            assert!(resolve_pax_f32_tier(None, VectorQuant::RaBitQ));
            // The opt-out tag still wins over the new default.
            let off = mk(None, &["pax_f32_tier:off"]);
            assert!(!resolve_pax_f32_tier(Some(&off), VectorQuant::RaBitQ));
        }
    }

    /// The decision records WHY the tier is on, so the search route can tell a
    /// requested tier from the default one.
    #[test]
    fn f32_tier_decision_names_its_source() {
        use crate::proto::proximadb_v1::{Collection, CollectionConfig};
        use proximadb_block_format::VectorQuant;
        let mk = |tags: &[&str]| Collection {
            config: Some(CollectionConfig {
                tags: tags.iter().map(|t| t.to_string()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        };
        if std::env::var("PROXIMADB_PAX_F32_TIER").is_err() {
            let default = resolve_pax_f32_tier_decision(Some(&mk(&[])), VectorQuant::RaBitQ);
            assert_eq!(default, F32TierDecision::Default(true));
            assert!(default.enabled() && !default.explicitly_requested());
            for quant in [VectorQuant::RawF32, VectorQuant::Sq8, VectorQuant::Fp16] {
                let other = resolve_pax_f32_tier_decision(Some(&mk(&[])), quant);
                assert_eq!(other, F32TierDecision::Default(false), "{quant:?}");
            }
        }
        let tagged =
            resolve_pax_f32_tier_decision(Some(&mk(&["pax_f32_tier:on"])), VectorQuant::RaBitQ);
        assert_eq!(tagged, F32TierDecision::Tag(true));
        assert!(tagged.enabled() && tagged.explicitly_requested());
        let opted_out =
            resolve_pax_f32_tier_decision(Some(&mk(&["pax_f32_tier:off"])), VectorQuant::RaBitQ);
        assert_eq!(opted_out, F32TierDecision::Tag(false));
        assert!(
            !opted_out.explicitly_requested(),
            "an opt-out never unlocks the exact route"
        );
    }

    /// The env value decides when set (`1|true|on|yes` on, anything else off);
    /// unset means the default.
    #[test]
    fn f32_tier_env_value_decides_when_set() {
        assert_eq!(f32_tier_env_decision(None), None);
        for on in ["1", "true", "on", "yes", " ON "] {
            assert_eq!(f32_tier_env_decision(Some(on)), Some(true), "{on}");
        }
        for off in ["0", "false", "off", "no", "garbage"] {
            assert_eq!(f32_tier_env_decision(Some(off)), Some(false), "{off}");
        }
    }

    // TD-FPRUNE-1 M1: the flush-side shred spec reconstructs the SAME
    // `(name, 100+idx)` columns the catalog schema assigns, gated on
    // `enable_proxima_record`. This is what makes footer filter-pruning fire for
    // vector collections (the write path previously shredded nothing).
    // P5 slice 2: columns whose coarse proto type maps to an exact ProximaType
    // are TYPED (residual-eligible); everything else stays untyped (complete
    // tail, fail-safe).
    #[test]
    fn resolve_flush_shred_spec_from_filterable_columns() {
        use crate::proto::proximadb_v1::{
            Collection, CollectionConfig, FilterableColumnSpec, FilterableDataType,
        };
        use proximadb_block_format::ShredColumn;
        use proximadb_data_model::ProximaType;
        let col = |name: &str| FilterableColumnSpec {
            name: name.to_string(),
            ..Default::default()
        };
        let typed_col = |name: &str, t: i32| FilterableColumnSpec {
            name: name.to_string(),
            data_type: t,
            ..Default::default()
        };
        let mk = |enable: Option<bool>, cols: Vec<FilterableColumnSpec>| Collection {
            config: Some(CollectionConfig {
                filterable_columns: cols,
                enable_proxima_record: enable,
                ..Default::default()
            }),
            ..Default::default()
        };

        // enable_proxima_record + two unspecified-type columns → untyped
        // (name, 100+idx) — same as pre-P5, never residual-eligible.
        let c = mk(Some(true), vec![col("partition"), col("lang")]);
        assert_eq!(
            resolve_flush_shred_spec(Some(&c)),
            vec![
                ShredColumn::untyped("partition", 100),
                ShredColumn::untyped("lang", 101)
            ]
        );
        // Exact-type columns carry their declared ProximaType (P5 slice 2).
        let c = mk(
            Some(true),
            vec![
                typed_col("category", FilterableDataType::FilterableInteger as i32),
                typed_col("score", FilterableDataType::FilterableFloat as i32),
                typed_col("lang", FilterableDataType::FilterableString as i32),
                typed_col("flag", FilterableDataType::FilterableBoolean as i32),
            ],
        );
        assert_eq!(
            resolve_flush_shred_spec(Some(&c)),
            vec![
                ShredColumn::typed("category", 100, ProximaType::Int64),
                ShredColumn::typed("score", 101, ProximaType::Float64),
                ShredColumn::typed("lang", 102, ProximaType::String),
                // Boolean has no exact physical class → untyped (tail kept).
                ShredColumn::untyped("flag", 103),
            ]
        );
        // Empty column names are skipped but still advance the index (mirrors
        // catalog_schema_from_collection's enumerate-then-skip).
        let c = mk(Some(true), vec![col(""), col("lang")]);
        assert_eq!(
            resolve_flush_shred_spec(Some(&c)),
            vec![ShredColumn::untyped("lang", 101)]
        );
        // Not a document collection ⇒ no shredding (byte-identical write).
        assert!(
            resolve_flush_shred_spec(Some(&mk(Some(false), vec![col("partition")]))).is_empty()
        );
        assert!(resolve_flush_shred_spec(Some(&mk(None, vec![col("partition")]))).is_empty());
        // No config / no collection ⇒ empty.
        assert!(resolve_flush_shred_spec(Some(&Collection::default())).is_empty());
        assert!(resolve_flush_shred_spec(None).is_empty());
    }

    #[tokio::test]
    async fn test_sort_vectors_for_sstable_encoding() {
        let engine = create_test_engine().await;

        let vectors = vec![
            create_test_vector("vector_3", vec![3.0, 4.0]),
            create_test_vector("vector_1", vec![1.0, 2.0]),
            create_test_vector("vector_2", vec![2.0, 3.0]),
        ];

        let (sorted, stats) = engine
            .sort_vectors_for_sstable_encoding(vectors)
            .await
            .unwrap();

        // Convert to tuples and verify sorting
        let sorted_tuples: Vec<(String, ProximaRecord)> = sorted
            .into_iter()
            .map(|record| (record.oid.clone(), record))
            .collect();
        assert_eq!(sorted_tuples[0].0, "vector_1");
        assert_eq!(sorted_tuples[1].0, "vector_2");
        assert_eq!(sorted_tuples[2].0, "vector_3");

        // Verify stats
        assert_eq!(stats.records_sorted, 3);
        assert!(stats.compression_estimate > 0.0);
    }

    async fn create_test_engine() -> SstEngine {
        let config = SstConfig::default();
        create_test_engine_with_config(config).await
    }

    async fn create_test_engine_with_config(config: SstConfig) -> SstEngine {
        let filesystem_config =
            crate::storage::persistence::filesystem::FilesystemConfig::default();
        let filesystem = Arc::new(FilesystemFactory::create(filesystem_config).await.unwrap());
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());

        SstEngine::new_with_config(config, filesystem, distance_compute)
            .await
            .unwrap()
    }

    fn create_test_vector(id: &str, vector: Vec<f32>) -> ProximaRecord {
        ProximaRecord {
            oid: id.to_string(),
            created_at_ns: 12_345_000_000,
            updated_at_ns: 12_345_000_000,
            record_version: 1,
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                vector.len() as u32,
                vector,
            )],
            ..ProximaRecord::default()
        }
    }

    #[tokio::test]
    async fn flush_does_not_promote_an_abandoned_staging_object() -> Result<()> {
        use crate::proto::proximadb_v1::{Collection, CollectionConfig, StorageAssignment};
        use crate::storage::traits::UnifiedStorageFormat;

        let root = tempfile::tempdir()?;
        let collection_id = "isolated-flush-attempt";
        let params = FlushParameters {
            collection_id: Some(collection_id.into()),
            vector_records: vec![create_test_vector("current", vec![0.1; 16])],
            collection_config: Some(Collection {
                id: collection_id.into(),
                config: Some(CollectionConfig {
                    dimension: 16,
                    tags: vec!["compaction:off".into()],
                    ..Default::default()
                }),
                storage_assignment: Some(StorageAssignment {
                    base_location: root.path().display().to_string(),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            force: true,
            synchronous: true,
            ..Default::default()
        };
        let data =
            std::path::PathBuf::from(SstEngine::get_collection_storage_url_from_params(&params)?);
        let old_name = "L0_20260802T010203_deadbeef.pax";
        let orphan = data.join("__flush").join(old_name);
        tokio::fs::create_dir_all(data.join("__flush")).await?;
        tokio::fs::write(&orphan, b"orphan from an earlier attempt").await?;

        let engine = create_test_engine().await;
        assert!(engine.do_flush(&params).await?.success);
        assert!(!data.join(old_name).exists());
        assert_eq!(
            tokio::fs::read(&orphan).await?,
            b"orphan from an earlier attempt"
        );
        assert_eq!(
            engine
                .discover_sstable_files(&data.display().to_string())
                .await?
                .len(),
            1
        );
        Ok(())
    }

    #[test]
    fn flush_storage_path_matches_search_layout_policy() {
        use crate::proto::proximadb_v1::{Collection, StorageAssignment};
        use crate::storage::trait_components::path_resolver::{
            collection_data_path_typed, typed_identity_from_storage_assignment, typed_path_identity,
        };

        let assignment = StorageAssignment {
            base_location: "file:///base".to_string(),
            typed_account_id: Some(7),
            typed_namespace_id: Some(11),
            typed_collection_id: Some(13),
            ..Default::default()
        };
        let params = FlushParameters {
            collection_id: Some("13".to_string()),
            collection_config: Some(Collection {
                id: "13".to_string(),
                storage_assignment: Some(assignment.clone()),
                ..Default::default()
            }),
            ..Default::default()
        };

        let expected = collection_data_path_typed(
            &assignment.base_location,
            "13",
            typed_path_identity(typed_identity_from_storage_assignment(Some(&assignment))),
        );
        assert_eq!(
            SstEngine::get_collection_storage_url_from_params(&params).unwrap(),
            expected
        );
        // TD-OEDIRWM-1: the shared resolver must produce the explicit
        // identity + typed-path composition. (A reader once composed its own
        // root from the raw base_location and never found what the writer
        // wrote; new readers must call this resolver.)
        assert_eq!(
            crate::storage::trait_components::path_resolver::collection_data_path_for_assignment(
                &assignment,
                "13",
            ),
            expected,
            "the shared resolver must equal the explicit identity + typed-path composition"
        );
    }

    #[test]
    fn flush_storage_path_preserves_legacy_collection_layout() {
        use crate::proto::proximadb_v1::{Collection, StorageAssignment};

        let assignment = StorageAssignment {
            base_location: "file:///base".to_string(),
            ..Default::default()
        };
        let params = FlushParameters {
            collection_id: Some("legacy-id".to_string()),
            collection_config: Some(Collection {
                id: "legacy-id".to_string(),
                storage_assignment: Some(assignment.clone()),
                ..Default::default()
            }),
            ..Default::default()
        };

        assert_eq!(
            SstEngine::get_collection_storage_url_from_params(&params).unwrap(),
            proximadb_storage_common::storage_path::StoragePath::collection_data_path(
                &assignment.base_location,
                "legacy-id"
            )
        );
    }

    #[tokio::test]
    async fn adr081_l0_stop_rejects_before_sort_and_ignores_stable_levels() {
        use crate::proto::proximadb_v1::{
            Collection, CollectionConfig, StorageAssignment, StorageEngine,
        };
        use crate::storage::traits::UnifiedStorageFormat;

        let mut config = SstConfig::default();
        config.l0_stop_trigger = 1;
        config.l0_slowdown_trigger = 0;
        config.background_thread_count = 1;
        let engine = create_test_engine_with_config(config).await;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let collection_id = "adr081_preflight";
        let data_dir = proximadb_storage_common::storage_path::StoragePath::collection_data_path(
            temp_dir.path().to_string_lossy().as_ref(),
            collection_id,
        );
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::write(
            std::path::Path::new(&data_dir).join("L1_20260729T000000_stable.pax"),
            b"stable",
        )
        .unwrap();

        let collection = Collection {
            id: collection_id.to_string(),
            config: Some(CollectionConfig {
                name: collection_id.to_string(),
                dimension: 2,
                storage_engine: Some(StorageEngine::Sst as i32),
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: temp_dir.path().to_string_lossy().into_owned(),
                engine: StorageEngine::Sst as i32,
                ..Default::default()
            }),
            ..Default::default()
        };
        let params = FlushParameters {
            collection_id: Some(collection_id.to_string()),
            vector_records: vec![create_test_vector("v0", vec![1.0, 0.0])],
            force: true,
            synchronous: true,
            collection_config: Some(collection),
            ..Default::default()
        };

        engine
            .preflight_flush(&params)
            .await
            .expect("a stable L1 segment must not consume the L0 admission budget");
        std::fs::write(
            std::path::Path::new(&data_dir).join("L0_20260729T000001_blocked.pax"),
            b"l0",
        )
        .unwrap();
        // Direct fixture writes bypass the flush publication hook.
        crate::storage::engines::sst::search::invalidate_segment_listing_cache(
            engine.filesystem(),
            &data_dir,
        );

        let before = engine
            .flush_sort_invocations
            .load(std::sync::atomic::Ordering::Relaxed);
        let error = engine
            .do_flush(&params)
            .await
            .expect_err("L0 stop watermark must reject the flush");
        let after = engine
            .flush_sort_invocations
            .load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            error.to_string().contains("L0 admission stop"),
            "unexpected rejection: {error:#}"
        );
        assert_eq!(
            after, before,
            "admission rejection must occur before vector sorting"
        );
    }

    /// TD-112: the LIVE flush path (`do_flush` -> `flush_implementation`) must
    /// register flushed vectors into the per-collection AXIS index, so post-flush
    /// search is served by the ANN index instead of a brute-force segment scan.
    /// (The `FlushCoordinator` is test-only scaffolding; the hook lives on the
    /// real path exercised here.)
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn td112_live_flush_indexes_vectors_into_axis() {
        use crate::index::axis::management::manager::AxisManager;
        use crate::proto::proximadb_v1::{
            Collection, CollectionConfig, StorageAssignment, StorageEngine,
        };
        use crate::storage::traits::UnifiedStorageEngine;
        use proximadb_distance_kernel::DistanceMetric;
        use proximadb_index_types::AxisConfig;

        // Attach an AXIS manager (process-global OnceLock; a no-op if a prior test
        // already set one). We read the effective manager back from the engine so
        // the assertion targets whatever the live flush path will use.
        crate::storage::engines::sst::core::set_sst_axis_manager(Arc::new(
            AxisManager::new(AxisConfig::default()).await.unwrap(),
        ));
        let engine = create_test_engine().await;
        let axis = engine
            .axis_manager()
            .expect("an AXIS manager must be attached for index-on-flush");

        let temp_dir = tempfile::TempDir::new().unwrap();
        let collection_id = "td112_live_flush";
        let collection = Collection {
            id: collection_id.to_string(),
            config: Some(CollectionConfig {
                name: collection_id.to_string(),
                dimension: 4,
                distance_metric: Some(DistanceMetric::Cosine as i32),
                storage_engine: Some(StorageEngine::Sst as i32),
                // This test asserts flush indexes into AXIS, so declare an
                // explicit collection index. Format tags are not index intent.
                index_configs: vec![crate::proto::proximadb_v1::IndexConfig::default()],
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: temp_dir.path().to_str().unwrap().to_string(),
                ..Default::default()
            }),
            ..Default::default()
        };

        let records = vec![
            create_test_vector("v0", vec![1.0, 0.0, 0.0, 0.0]),
            create_test_vector("v1", vec![0.0, 1.0, 0.0, 0.0]),
            create_test_vector("v2", vec![0.0, 0.0, 1.0, 0.0]),
        ];

        let params = FlushParameters {
            collection_id: Some(collection_id.to_string()),
            vector_records: records,
            force: true,
            synchronous: true,
            hints: std::collections::HashMap::new(),
            timeout_ms: None,
            trigger_compaction: false,
            batch_ids: vec![],
            collection_config: Some(collection),
            estimated_size: 0,
            collection_properties: None,
        };

        let result = engine
            .do_flush(&params)
            .await
            .expect("flush should succeed");
        assert!(result.success, "flush should succeed");

        assert_eq!(
            axis.registered_vector_count(collection_id).await,
            3,
            "the live flush path must index all flushed vectors into AXIS (TD-112)"
        );
    }

    #[tokio::test]
    async fn cancelled_flush_refreshes_listing_after_durable_move() -> anyhow::Result<()> {
        use crate::observability::io_trace;
        use crate::proto::proximadb_v1::{
            Collection, CollectionConfig, StorageAssignment, StorageEngine,
        };
        use crate::storage::traits::UnifiedStorageFormat;
        // SAFETY: nextest runs this storage-state test in its own process.
        unsafe { std::env::set_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS", "300000") };
        let engine = create_test_engine().await;
        let root = tempfile::tempdir()?;
        let collection_id = "cancelled_flush_publication";
        let directory = proximadb_storage_common::storage_path::StoragePath::collection_data_path(
            root.path().to_string_lossy().as_ref(),
            collection_id,
        );
        std::fs::create_dir_all(&directory)?;
        for expected_lists in [1, 0] {
            io_trace::scope(async {
                assert!(engine.discover_sstable_files(&directory).await?.is_empty());
                assert_eq!(
                    io_trace::snapshot().expect("listing trace").list_ops,
                    expected_lists
                );
                Ok::<(), anyhow::Error>(())
            })
            .await?;
        }
        let params = FlushParameters {
            collection_id: Some(collection_id.to_string()),
            vector_records: vec![create_test_vector("v0", vec![1.0, 0.0, 0.0, 0.0])],
            force: true,
            synchronous: true,
            trigger_compaction: false,
            collection_config: Some(Collection {
                id: collection_id.to_string(),
                config: Some(CollectionConfig {
                    name: collection_id.to_string(),
                    dimension: 4,
                    storage_engine: Some(StorageEngine::Sst as i32),
                    ..Default::default()
                }),
                storage_assignment: Some(StorageAssignment {
                    base_location: root.path().to_string_lossy().into_owned(),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let published = Arc::new(tokio::sync::Notify::new());
        let resume = Arc::new(tokio::sync::Notify::new());
        let mut flush = Box::pin(
            crate::storage::transaction_coordinator::FINALIZE_DURABLE_MOVE_CHECKPOINT
                .scope((published.clone(), resume), engine.do_flush(&params)),
        );
        tokio::time::timeout(std::time::Duration::from_secs(30), async {
            tokio::select! {
                result = &mut flush => anyhow::bail!("flush exited before durable-move checkpoint: {result:?}"),
                () = published.notified() => Ok::<(), anyhow::Error>(()),
            }
        }).await??;
        drop(flush);
        for expected_lists in [1, 0] {
            io_trace::scope(async {
                let files = engine.discover_sstable_files(&directory).await?;
                assert_eq!(
                    files.len(),
                    1,
                    "cancelled flush already durably published its segment"
                );
                assert_eq!(
                    io_trace::snapshot().expect("listing trace").list_ops,
                    expected_lists
                );
                Ok::<(), anyhow::Error>(())
            })
            .await?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn recovery_materialization_is_idempotent() {
        use crate::proto::proximadb_v1::{
            Collection, CollectionConfig, StorageAssignment, StorageEngine,
        };
        use crate::storage::traits::UnifiedStorageFormat;

        let engine = create_test_engine().await;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let collection_id = "recovery_idempotence";
        let collection = Collection {
            id: collection_id.to_string(),
            config: Some(CollectionConfig {
                name: collection_id.to_string(),
                dimension: 4,
                storage_engine: Some(StorageEngine::Sst as i32),
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: temp_dir.path().to_string_lossy().into_owned(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut hints = std::collections::HashMap::new();
        hints.insert(
            "recovery_materialization_id".to_string(),
            serde_json::Value::String("00000000000000000001-00000000000000000007-digest".into()),
        );
        hints.insert(
            "recovery_content_digest".to_string(),
            serde_json::Value::String("digest".into()),
        );
        hints.insert(
            "suppress_compaction_until_wal_retired".to_string(),
            serde_json::Value::Bool(true),
        );
        let params = FlushParameters {
            collection_id: Some(collection_id.to_string()),
            vector_records: vec![
                create_test_vector("v0", vec![1.0, 0.0, 0.0, 0.0]),
                create_test_vector("v1", vec![0.0, 1.0, 0.0, 0.0]),
            ],
            force: true,
            synchronous: true,
            hints,
            timeout_ms: None,
            trigger_compaction: false,
            batch_ids: vec![],
            collection_config: Some(collection),
            estimated_size: 0,
            collection_properties: None,
        };

        let first = engine
            .do_flush(&params)
            .await
            .expect("first materialization");
        assert_eq!(first.files_created, Some(1));

        let replay = engine.do_flush(&params).await.expect("idempotent replay");
        assert_eq!(replay.files_created, Some(0));
        assert_eq!(
            replay
                .engine_metrics
                .get("already_materialized")
                .and_then(serde_json::Value::as_bool),
            Some(true)
        );
        assert_eq!(replay.file_paths, first.file_paths);
    }

    // ---- Phase C: per-collection PAX opt-out tag + global kill-switch ----

    #[test]
    fn pax_vector_format_tag_parses_on_off_and_aliases() {
        use crate::proto::proximadb_v1::CollectionConfig;
        let cfg = |tags: &[&str]| CollectionConfig {
            tags: tags.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        };
        // canonical on/off
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format:on"])),
            Some(true)
        );
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format:off"])),
            Some(false)
        );
        // accepted aliases (case-insensitive, whitespace-trimmed)
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format: TRUE"])),
            Some(true)
        );
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format:0"])),
            Some(false)
        );
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format:Yes"])),
            Some(true)
        );
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format:no"])),
            Some(false)
        );
        // unrecognized value / unrelated tag / absent → None (defer to global)
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format:maybe"])),
            None
        );
        assert_eq!(pax_vector_format_tag(&cfg(&["recall_target:0.95"])), None);
        assert_eq!(pax_vector_format_tag(&cfg(&[])), None);
        // last matching tag wins
        assert_eq!(
            pax_vector_format_tag(&cfg(&["pax_vector_format:on", "pax_vector_format:off"])),
            Some(false)
        );
    }

    fn collect_exts(dir: &std::path::Path, out: &mut std::collections::HashSet<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_exts(&path, out);
            } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                out.insert(ext.to_string());
            }
        }
    }

    /// Flush `records` for a collection carrying `tags` and return the set of
    /// segment-file extensions written under `base_location`.
    async fn flush_segment_exts(
        engine: &SstEngine,
        collection_id: &str,
        base_location: &str,
        tags: Vec<String>,
        records: Vec<ProximaRecord>,
    ) -> std::collections::HashSet<String> {
        use crate::proto::proximadb_v1::{
            Collection, CollectionConfig, StorageAssignment, StorageEngine,
        };
        use crate::storage::traits::UnifiedStorageFormat;
        let collection = Collection {
            id: collection_id.to_string(),
            config: Some(CollectionConfig {
                name: collection_id.to_string(),
                dimension: 4,
                storage_engine: Some(StorageEngine::Sst as i32),
                tags,
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: base_location.to_string(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let params = FlushParameters {
            collection_id: Some(collection_id.to_string()),
            vector_records: records,
            force: true,
            synchronous: true,
            hints: std::collections::HashMap::new(),
            timeout_ms: None,
            trigger_compaction: false,
            batch_ids: vec![],
            collection_config: Some(collection),
            estimated_size: 0,
            collection_properties: None,
        };
        let result = engine
            .do_flush(&params)
            .await
            .expect("flush should succeed");
        assert!(result.success, "flush should succeed");

        let mut exts = std::collections::HashSet::new();
        collect_exts(std::path::Path::new(base_location), &mut exts);
        assert!(
            !exts.is_empty(),
            "expected at least one flushed segment under {base_location}"
        );
        exts
    }

    /// TD-FLUSH-9: a delete has no embedding, and can sort before the rows that have several.
    /// Raw vectors, because the default encoding keeps one embedding per row (TD-SST-5).
    #[tokio::test]
    async fn a_delete_in_front_does_not_cost_the_rows_their_second_embedding() {
        let engine = create_test_engine().await;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let mut deleted = create_test_vector("a", vec![]);
        deleted.embeddings.clear();
        deleted.valid_to_ns = Some(0);
        let mut row = create_test_vector("b", vec![1.0, 0.0, 0.0, 0.0]);
        let mut second = row.embeddings[0].clone();
        second.modality = "second".to_string();
        row.embeddings.push(second);
        let base = temp_dir.path().to_str().unwrap();
        flush_segment_exts(
            &engine,
            "two_embeddings",
            base,
            vec!["pax_vector_format:off".to_string()],
            vec![deleted, row],
        )
        .await;

        let segment = walkdir::WalkDir::new(base)
            .into_iter()
            .flatten()
            .find(|file| file.path().extension().is_some_and(|ext| ext == "pax"))
            .expect("segment");
        let bytes = std::fs::read(segment.path()).unwrap();
        let rows = crate::storage::engines::sst::segment_format::read_segment_records(
            &bytes,
            &[],
            &[],
            None,
        )
        .unwrap();
        let count = |id: &str| rows.iter().find(|r| r.oid == id).unwrap().embeddings.len();
        assert_eq!((count("a"), count("b")), (0, 2));
    }

    /// R6 (TD-FPRUNE-1 liveness): an untrained L0 beside a levelled ladder
    /// whose TOTAL file count reaches the L0 threshold must still arm the
    /// training compaction (threshold 1). Before the fix the all-levels count
    /// arm returned first with the L0 threshold, the executor (which counts
    /// L0s only) found nothing due, and the untrained L0 stranded.
    #[tokio::test]
    async fn training_arm_fires_even_when_all_level_count_reaches_threshold() {
        unsafe {
            std::env::remove_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV);
            std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
            std::env::set_var("PROXIMADB_TRAINING_COMPACTION_MIN_MB", "0");
        }
        let engine = create_test_engine().await;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let base = temp_dir.path().to_str().unwrap();
        let tags = vec![
            "pax_vector_format:on".to_string(),
            "compaction:on".to_string(),
        ];
        let records = (0..8)
            .map(|i| create_test_vector(&format!("v{i}"), vec![i as f32, 1.0, 0.0, 0.0]))
            .collect();
        flush_segment_exts(&engine, "r6_liveness", base, tags.clone(), records).await;

        let mut paxes = Vec::new();
        collect_files_with_ext(std::path::Path::new(base), "pax", &mut paxes);
        assert_eq!(paxes.len(), 1, "one flushed L0: {paxes:?}");
        let flushed = paxes.remove(0);
        let data_dir = flushed.parent().unwrap().to_path_buf();
        let storage_url = data_dir.to_str().unwrap();
        assert!(
            engine
                .segment_is_untrained(flushed.to_str().unwrap(), None, 0)
                .await
                .unwrap(),
            "a flush-written L0 carries no A0 directory (the premise)"
        );
        // A levelled ladder L1..L4 (one file each): the total reaches the
        // default L0 threshold of 5, yet only one file is at L0. The ladder
        // files are byte copies, so they are untrained too — the block after
        // this one proves only the L0 can arm the training arm.
        for level in 1..=4 {
            std::fs::copy(
                &flushed,
                data_dir.join(format!("L{level}_20261029T00000{level}_0000000{level}.pax")),
            )
            .unwrap();
        }
        // Each direct fixture mutation changes the live segment set.
        crate::storage::engines::sst::search::invalidate_segment_listing_cache(
            engine.filesystem(),
            storage_url,
        );
        let no_properties = std::collections::HashMap::new();
        let due_threshold = async || {
            engine
                .should_trigger_compaction(storage_url, &tags, Some(&no_properties), None)
                .await
                .unwrap()
        };
        assert_eq!(
            due_threshold().await,
            Some(1),
            "the training arm must win over the all-levels count arm"
        );

        // Without the untrained L0, untrained L1+ files must NOT arm training
        // (a threshold-1 L0 morsel cannot rewrite them, so the arm would
        // re-fire every flush): only the count arm remains.
        let parked = data_dir.join("parked.l0");
        std::fs::rename(&flushed, &parked).unwrap();
        let fifth = data_dir.join("L1_20261029T000005_00000005.pax");
        std::fs::copy(&parked, &fifth).unwrap();
        crate::storage::engines::sst::search::invalidate_segment_listing_cache(
            engine.filesystem(),
            storage_url,
        );
        assert_eq!(
            due_threshold().await,
            Some(L0_COMPACTION_THRESHOLD),
            "untrained L1+ files alone fall back to the count arm"
        );
        std::fs::remove_file(&fifth).unwrap();
        std::fs::rename(&parked, &flushed).unwrap();
        crate::storage::engines::sst::search::invalidate_segment_listing_cache(
            engine.filesystem(),
            storage_url,
        );

        // With a training compaction in flight the arm stays suppressed
        // (TD-COMPACT-8) and the count arm is the fallback, as before.
        engine
            .training_in_flight
            .lock()
            .unwrap()
            .insert(storage_url.to_string());
        assert_eq!(due_threshold().await, Some(L0_COMPACTION_THRESHOLD));
        unsafe {
            std::env::remove_var("PROXIMADB_PAX_WRITE_A0_TRAIN");
            std::env::remove_var("PROXIMADB_TRAINING_COMPACTION_MIN_MB");
        }
    }

    #[test]
    fn l0_segment_url_follows_the_executor_codec() {
        assert!(is_l0_segment_url(
            "s3://b/c/1/data/L0_20261029T000457_66765e2a.pax"
        ));
        assert!(is_l0_segment_url("/tmp/x/L00_20261029T000457_66765e2a.pax"));
        assert!(!is_l0_segment_url(
            "s3://b/c/1/data/L1_20261029T000435_7423d2ce.pax"
        ));
        // Not tiered ⇒ the executor never discovers it ⇒ never arms training.
        assert!(!is_l0_segment_url("/tmp/x/L0_recovery_col1.pax"));
        assert!(!is_l0_segment_url("/tmp/x/legacy_segment.pax"));
        assert!(!is_l0_segment_url("/tmp/x/L0_20261029T000457_66765e2a.sst"));
    }

    fn collect_files_with_ext(dir: &std::path::Path, ext: &str, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_files_with_ext(&path, ext, out);
            } else if path.extension().is_some_and(|e| e == ext) {
                out.push(path);
            }
        }
    }

    /// Staged adoption: with no PAX env set, a `pax_vector_format:on` tag opts
    /// the collection INTO PAX — the flush emits a `.pax` segment.
    #[tokio::test]
    async fn pax_optin_tag_writes_pax_segment_without_env() {
        // nextest isolates each test in its own process; `set_var`/`remove_var`
        // are `unsafe` (edition 2024).
        unsafe {
            std::env::remove_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV);
        }
        let engine = create_test_engine().await;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let base = temp_dir.path().to_str().unwrap();
        let records = vec![
            create_test_vector("v0", vec![1.0, 0.0, 0.0, 0.0]),
            create_test_vector("v1", vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let exts = flush_segment_exts(
            &engine,
            "pax_optin_tag",
            base,
            vec!["pax_vector_format:on".to_string()],
            records,
        )
        .await;
        assert!(
            exts.contains("pax"),
            "opt-in tag should write a .pax segment (got {exts:?})"
        );
    }

    /// Global kill-switch selects the recall-exact RawF32-PAX quant — M1-3: it
    /// no longer forces legacy `.sst` (the streaming write path is retired); the
    /// flushed segment is still `.pax`, just RawF32-coded so `search_pax_file_exact`
    /// scans it exactly. The (now-redundant) opt-in tag is kept here to prove the
    /// kill-switch still wins the quant decision.
    #[tokio::test]
    async fn pax_kill_switch_writes_rawf32_pax_segment() {
        unsafe {
            std::env::set_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV, "1");
        }
        let engine = create_test_engine().await;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let base = temp_dir.path().to_str().unwrap();
        let records = vec![
            create_test_vector("v0", vec![1.0, 0.0, 0.0, 0.0]),
            create_test_vector("v1", vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let exts = flush_segment_exts(
            &engine,
            "pax_kill_switch",
            base,
            vec!["pax_vector_format:on".to_string()],
            records,
        )
        .await;
        assert!(
            exts.contains("pax") && !exts.contains("sst"),
            "kill-switch must still write a .pax segment (RawF32-PAX), not legacy .sst (got {exts:?})"
        );
        unsafe {
            std::env::remove_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV);
        }
    }

    /// A per-collection `pax_vector_format:off` tag opts the collection to the
    /// recall-exact RawF32-PAX quant — M1-3: it no longer forces legacy `.sst`.
    #[tokio::test]
    async fn pax_optout_tag_writes_rawf32_pax_segment() {
        unsafe {
            std::env::remove_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV);
        }
        let engine = create_test_engine().await;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let base = temp_dir.path().to_str().unwrap();
        let records = vec![
            create_test_vector("v0", vec![1.0, 0.0, 0.0, 0.0]),
            create_test_vector("v1", vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let exts = flush_segment_exts(
            &engine,
            "pax_optout_tag",
            base,
            vec!["pax_vector_format:off".to_string()],
            records,
        )
        .await;
        assert!(
            exts.contains("pax") && !exts.contains("sst"),
            "opt-out tag should write a RawF32-PAX .pax segment, not legacy .sst (got {exts:?})"
        );
    }

    /// Quant resolution. M1-3: kill-switch / `pax_vector_format:off` → RawF32
    /// (recall-exact escape); else per-collection `pax_vector_quant` > env > default
    /// RaBitQ (Phase F: the cascade's stage-1 ranks RaBitQ-coded segments). An
    /// unrecognized per-collection value falls back to `Auto` (defensive), NOT the
    /// RaBitQ default; only the deployment default (no config, no env) is RaBitQ.
    #[test]
    fn resolve_pax_vector_quant_default_and_precedence() {
        use crate::proto::proximadb_v1::{Collection, CollectionConfig};
        use proximadb_block_format::VectorQuant;
        unsafe {
            std::env::remove_var("PROXIMADB_PAX_VECTOR_QUANT");
            std::env::remove_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV);
        }
        let none: Option<&Collection> = None;
        // default → RaBitQ
        assert_eq!(resolve_pax_vector_quant(none), VectorQuant::RaBitQ);
        // env overrides the default
        unsafe {
            std::env::set_var("PROXIMADB_PAX_VECTOR_QUANT", "sq8");
        }
        assert_eq!(resolve_pax_vector_quant(none), VectorQuant::Sq8);
        unsafe {
            std::env::set_var("PROXIMADB_PAX_VECTOR_QUANT", "rawf32");
        }
        assert_eq!(resolve_pax_vector_quant(none), VectorQuant::RawF32);
        unsafe {
            std::env::remove_var("PROXIMADB_PAX_VECTOR_QUANT");
        }
        // per-collection overrides env + default
        let coll_sq8 = Collection {
            config: Some(CollectionConfig {
                pax_vector_quant: Some("sq8".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(resolve_pax_vector_quant(Some(&coll_sq8)), VectorQuant::Sq8);
        // M1-3: per-collection rawf32 config is honored.
        let coll_raw = Collection {
            config: Some(CollectionConfig {
                pax_vector_quant: Some("raw_f32".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            resolve_pax_vector_quant(Some(&coll_raw)),
            VectorQuant::RawF32
        );
        let coll_rabitq = Collection {
            config: Some(CollectionConfig {
                pax_vector_quant: Some("rabitq".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            resolve_pax_vector_quant(Some(&coll_rabitq)),
            VectorQuant::RaBitQ
        );
        // unrecognized per-collection value → Auto (defensive), NOT the RaBitQ default
        let coll_bad = Collection {
            config: Some(CollectionConfig {
                pax_vector_quant: Some("nonsense".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(resolve_pax_vector_quant(Some(&coll_bad)), VectorQuant::Auto);
        // M1-3: the kill-switch selects RawF32 even when a collection asks for
        // RaBitQ (the recall-exact escape outranks the per-collection quant).
        unsafe {
            std::env::set_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV, "1");
        }
        assert_eq!(
            resolve_pax_vector_quant(Some(&coll_rabitq)),
            VectorQuant::RawF32
        );
        unsafe {
            std::env::remove_var(PAX_VECTOR_SEGMENTS_DISABLE_ENV);
        }
        // M1-3: a per-collection `pax_vector_format:off` tag also selects RawF32.
        let coll_optout = Collection {
            config: Some(CollectionConfig {
                tags: vec!["pax_vector_format:off".into()],
                pax_vector_quant: Some("rabitq".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            resolve_pax_vector_quant(Some(&coll_optout)),
            VectorQuant::RawF32
        );
    }

    #[test]
    fn parse_pax_vector_quant_accepts_canonical_aliases_and_rejects_unknown() {
        use proximadb_block_format::VectorQuant;

        for (raw, expected_label, expected_quant) in [
            ("rabitq", "rabitq", VectorQuant::RaBitQ),
            ("RaBitQ", "rabitq", VectorQuant::RaBitQ),
            ("  rabitq  ", "rabitq", VectorQuant::RaBitQ),
            ("sq8", "sq8", VectorQuant::Sq8),
            ("SQ8", "sq8", VectorQuant::Sq8),
            ("rawf32", "rawf32", VectorQuant::RawF32),
            ("raw_f32", "rawf32", VectorQuant::RawF32),
            ("raw", "rawf32", VectorQuant::RawF32),
            ("f32", "rawf32", VectorQuant::RawF32),
            ("RAW_F32", "rawf32", VectorQuant::RawF32),
            ("auto", "auto", VectorQuant::Auto),
            ("AUTO", "auto", VectorQuant::Auto),
        ] {
            let parsed = parse_pax_vector_quant(raw);
            assert_eq!(
                parsed,
                Some((expected_label, expected_quant)),
                "input '{raw}' should parse to ({expected_label}, {expected_quant:?})"
            );
            assert_eq!(pax_vector_quant_label(expected_quant), expected_label);
        }

        for invalid in ["", "   ", "fp16", "pq8", "rabitq2", "invalid"] {
            assert_eq!(
                parse_pax_vector_quant(invalid),
                None,
                "unrecognized value '{invalid}' must be rejected fail-closed"
            );
        }
    }

    /// Tier-2 rerank quant default is SQ8 (the validated tier-2). Precedence:
    /// per-collection `pax_rerank_quant` tag > env `PROXIMADB_PAX_RERANK_QUANT` >
    /// default SQ8. Only the 3 valid values (sq8/fp16/f32) are accepted;
    /// anything else falls back to the default.
    #[test]
    fn resolve_pax_rerank_quant_default_and_precedence() {
        use proximadb_block_format::VectorQuant;
        unsafe {
            std::env::remove_var("PROXIMADB_PAX_RERANK_QUANT");
        }
        // no tags → default Sq8
        assert_eq!(resolve_pax_rerank_quant(&[]), VectorQuant::Sq8);
        // env overrides the default
        unsafe {
            std::env::set_var("PROXIMADB_PAX_RERANK_QUANT", "fp16");
        }
        assert_eq!(resolve_pax_rerank_quant(&[]), VectorQuant::Fp16);
        unsafe {
            std::env::set_var("PROXIMADB_PAX_RERANK_QUANT", "f32");
        }
        assert_eq!(resolve_pax_rerank_quant(&[]), VectorQuant::RawF32);
        unsafe {
            std::env::remove_var("PROXIMADB_PAX_RERANK_QUANT");
        }
        // per-collection tag overrides env + default
        let tags_fp16 = ["pax_rerank_quant:fp16".to_string()];
        assert_eq!(resolve_pax_rerank_quant(&tags_fp16), VectorQuant::Fp16);
        let tags_f32 = ["pax_rerank_quant:f32".to_string()];
        assert_eq!(resolve_pax_rerank_quant(&tags_f32), VectorQuant::RawF32);
        let tags_sq8 = ["pax_rerank_quant:sq8".to_string()];
        assert_eq!(resolve_pax_rerank_quant(&tags_sq8), VectorQuant::Sq8);
        // unrecognized tag value → None → default Sq8 (RaBitQ rerank is invalid
        // and rejected at the parser: the tag only accepts sq8/fp16/f32).
        let tags_bad = ["pax_rerank_quant:rabitq".to_string()];
        assert_eq!(resolve_pax_rerank_quant(&tags_bad), VectorQuant::Sq8);
    }

    /// TD-PAXRG-1 (post-flip): the row-group Region D resolver — default ON,
    /// `PROXIMADB_PAX_WRITE_RG_LAYOUT=0` kill-switch, per-collection
    /// `pax_rg_layout:on|off` tag outranks the env, and an unrecognized tag
    /// value falls through to the env.
    #[test]
    fn resolve_pax_rg_layout_default_and_precedence() {
        use crate::storage::engines::sst::segment_format::rg_layout_enabled;
        const ENV: &str = "PROXIMADB_PAX_WRITE_RG_LAYOUT";

        // Default ON (flipped 2026-08-28 on the TD-PAXRG-1 Phase-G evidence).
        unsafe { std::env::remove_var(ENV) };
        assert!(resolve_pax_rg_layout(&[]));

        // Kill-switch.
        unsafe { std::env::set_var(ENV, "0") };
        assert!(!resolve_pax_rg_layout(&[]));

        // Per-collection tag outranks the env — including ON against env OFF.
        let tags_on = ["pax_rg_layout:on".to_string()];
        assert!(resolve_pax_rg_layout(&tags_on));
        let tags_off = ["pax_rg_layout:off".to_string()];
        assert!(!resolve_pax_rg_layout(&tags_off));

        // Unrecognized tag value falls through to the kill-switch env.
        let tags_bad = ["pax_rg_layout:maybe".to_string()];
        assert!(!resolve_pax_rg_layout(&tags_bad));

        // And with the env removed the default-ON holds.
        unsafe { std::env::remove_var(ENV) };
        assert!(resolve_pax_rg_layout(&tags_on));
        assert!(resolve_pax_rg_layout(&[]));
        assert!(rg_layout_enabled());
    }

    /// An SST engine whose `s3://` is `store`.
    async fn engine_over(
        store: Arc<crate::storage::persistence::filesystem::test_object_store::TestObjectStore>,
    ) -> SstEngine {
        let mut fs = FilesystemFactory::create(Default::default()).await.unwrap();
        fs.register_test_backend("s3", store);
        SstEngine::new_with_config(
            SstConfig::default(),
            Arc::new(fs),
            Arc::new(UnifiedDistanceCompute::default()),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn ownerless_flush_skips_publication_before_listing() {
        use crate::observability::io_trace::with_collection_scope;
        use crate::storage::persistence::filesystem::test_object_store::{
            RequestKind, TestObjectStore,
        };
        let store = TestObjectStore::new();
        let engine = engine_over(store.clone()).await;
        let publish = || engine.refresh_directory_after_flush("s3://bucket/segments/test.pax");
        with_collection_scope(None, "bg:flush", publish()).await;
        assert!(store.requests().is_empty(), "no owner, no directory I/O");
        with_collection_scope(Some("pax-flush"), "bg:flush", publish()).await;
        assert!(
            store.requests().iter().any(|r| r.kind == RequestKind::List
                && r.owner == Some(("pax-flush".into(), String::new())))
        );
    }

    const HANDOVER_DIR: &str = "s3://handover/7/data";

    fn handover_segment(number: usize) -> String {
        format!("{HANDOVER_DIR}/L0_20261225T00000{number}_0000000{number}.pax")
    }

    /// An SST engine over an object store that holds segment 1, which this
    /// server's flush has just published.
    async fn handover_engine() -> (
        Arc<crate::storage::persistence::filesystem::test_object_store::TestObjectStore>,
        Arc<SstEngine>,
    ) {
        let store =
            crate::storage::persistence::filesystem::test_object_store::TestObjectStore::new();
        store.put_unrecorded(&handover_segment(1), vec![7; 64]);
        let engine = engine_over(store.clone()).await;
        (store, Arc::new(engine))
    }

    /// The directory publish of a flush that published segment 1.
    async fn handover_refresh(
        engine: &SstEngine,
    ) -> Option<Vec<crate::storage::engines::sst::search::DiscoveredSstFile>> {
        crate::observability::io_trace::with_collection_scope(
            Some("handover"),
            "bg:flush",
            engine.refresh_directory_after_flush(&handover_segment(1)),
        )
        .await
    }

    fn handover_lists(
        store: &crate::storage::persistence::filesystem::test_object_store::TestObjectStore,
    ) -> usize {
        use crate::storage::persistence::filesystem::test_object_store::RequestKind;
        let requests = store.requests();
        requests
            .iter()
            .filter(|r| r.kind == RequestKind::List)
            .count()
    }

    /// A segment another flush of this server publishes after the LIST is not in
    /// the listing handed over. That flush invalidated, so the listing is not
    /// cached and the next query lists again.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_listing_that_raced_a_local_publish_is_not_cached() {
        let (store, engine) = handover_engine().await;
        let (peer, peer_engine) = (store.clone(), engine.clone());
        store.after_next_list(move || async move {
            peer.put_unrecorded(&handover_segment(2), vec![7; 64]);
            crate::storage::engines::sst::search::invalidate_segment_listing_cache(
                peer_engine.filesystem(),
                HANDOVER_DIR,
            );
        });
        let listed = handover_refresh(&engine).await.expect("listing");
        assert_eq!(listed.len(), 1, "the premise: the LIST came first");
        let live = engine.discover_sstable_files(HANDOVER_DIR).await.unwrap();
        assert_eq!(live.len(), 2, "both acknowledged segments are served");
    }

    /// Another server's publish does not invalidate here. A query that already
    /// served its segment cached a later LIST, which the flush's older listing
    /// must not replace.
    #[tokio::test]
    #[serial_test::serial]
    async fn an_older_flush_listing_does_not_hide_a_segment_already_served() {
        let (store, engine) = handover_engine().await;
        let (peer, reader) = (store.clone(), engine.clone());
        store.after_next_list(move || async move {
            peer.put_unrecorded(&handover_segment(2), vec![7; 64]);
            let served = reader.discover_sstable_files(HANDOVER_DIR).await.unwrap();
            assert_eq!(served.len(), 2, "the query sees the other server's segment");
        });
        let listed = handover_refresh(&engine).await.expect("listing");
        assert_eq!(listed.len(), 1, "the premise: the flush listed first");
        assert_eq!(handover_lists(&store), 2, "the flush and the query");
        let live = engine.discover_sstable_files(HANDOVER_DIR).await.unwrap();
        assert_eq!(live.len(), 2, "a served segment stays served");
    }

    /// A publish that loses the create-only race lists again and hands over that
    /// second listing; one that loses every race hands over none.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_lost_publish_race_hands_over_the_winning_attempts_listing_or_none() {
        use proximadb_storage_common::centroid_directory::object_name;
        for (lost, expected) in [(1, Some(2)), (3, None)] {
            crate::storage::engines::sst::search::clear_segment_listing_cache_for_tests();
            let (store, engine) = handover_engine().await;
            for generation in 1..=lost {
                let winner = store.clone();
                store.after_next_list(move || async move {
                    winner.put_unrecorded(&handover_segment(2), vec![7; 64]);
                    let directory = format!("{HANDOVER_DIR}/{}", object_name(generation));
                    winner.put_unrecorded(&directory, b"unreadable".to_vec());
                });
            }
            let listed = handover_refresh(&engine).await;
            assert_eq!(listed.map(|files| files.len()), expected, "{lost} lost");
            let live = engine.discover_sstable_files(HANDOVER_DIR).await.unwrap();
            assert_eq!(live.len(), 2, "{lost} lost: both segments are served");
        }
    }

    /// The compaction check counts the listing handed over, without a LIST.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_compaction_check_counts_the_listing_handed_over() {
        // SAFETY: #[serial]; restored at the end. Off, only the count arm decides.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "0") };
        let tags = ["compaction:on".to_string(), "l0_threshold:2".to_string()];
        for (segments, due) in [(1, None), (2, Some(2))] {
            crate::storage::engines::sst::search::clear_segment_listing_cache_for_tests();
            let (store, engine) = handover_engine().await;
            store.put_unrecorded(&handover_segment(segments), vec![7; 64]);
            let listed = handover_refresh(&engine).await;
            // What the check would read if it listed for itself.
            crate::storage::engines::sst::search::clear_segment_listing_cache_for_tests();
            store.put_unrecorded(&handover_segment(8), vec![7; 64]);
            store.put_unrecorded(&handover_segment(9), vec![7; 64]);
            let decision = engine
                .should_trigger_compaction(HANDOVER_DIR, &tags, Some(&Default::default()), listed)
                .await
                .unwrap();
            assert_eq!(decision, due, "{segments} segments");
            assert_eq!(handover_lists(&store), 1, "{segments} segments");
        }
        unsafe { std::env::remove_var("PROXIMADB_PAX_WRITE_A0_TRAIN") };
    }

    /// A retirement ledger that never answers does not hold up the directory
    /// refresh. (An armed compaction check then lists for itself and reads the
    /// same ledger, without a bound.)
    #[tokio::test]
    #[serial_test::serial]
    async fn a_hanging_ledger_read_does_not_hold_up_the_directory_refresh() {
        const KNOB: &str = "PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH_TIMEOUT_MS";
        let (store, engine) = handover_engine().await;
        store.put_unrecorded(&format!("{HANDOVER_DIR}/retire-pending.json"), vec![]);
        store.hang_reads_of("retire-pending.json");
        // SAFETY: #[serial]; restored at the end.
        unsafe { std::env::set_var(KNOB, "250") };
        let refreshed = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            handover_refresh(&engine),
        )
        .await;
        unsafe { std::env::remove_var(KNOB) };
        assert!(refreshed.expect("the refresh ends").is_none());
    }

    /// TD-PAXMETA-1 (ADR-098 D2): `PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH`
    /// (default ON, kill switch). Killed (`=0`) a PAX flush publishes NO
    /// directory object; with the gate UNSET (the shipped default) the
    /// flush's untrained segments appear in the directory as `NO_MODEL`
    /// entries carrying their zero-encoded decode keys; and the master
    /// `PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY` kill switch still wins.
    #[tokio::test]
    #[serial_test::serial]
    async fn flush_publishes_the_segment_directory_by_default_unless_killed() {
        use crate::core::search::SearchParams;
        use crate::proto::proximadb_v1::{Collection, CollectionConfig, StorageAssignment};
        use crate::storage::traits::{FlushParameters, StorageQueryContext, UnifiedStorageFormat};
        use proximadb_records::{EmbeddingCell, ProximaRecord};

        // SAFETY: pinned before the engine is constructed; #[serial] keeps
        // the gate world private to this test in the shared `cargo test --lib`
        // process, and the vars are restored at the end.
        unsafe {
            std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH", "0");
            std::env::set_var("PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY", "1");
            std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "1");
            std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1");
        }
        let dim = 8usize;
        let records = |seed: usize| -> Vec<ProximaRecord> {
            (0..64usize)
                .map(|i| ProximaRecord {
                    oid: format!("s{seed}-{i}"),
                    record_version: 1,
                    embeddings: vec![EmbeddingCell::new_fp32(
                        "test",
                        "dense_vector",
                        dim as u32,
                        (0..dim)
                            .map(|j| (((i + seed) * 13 + j * 7) % 31) as f32 * 0.01)
                            .collect(),
                    )],
                    ..ProximaRecord::default()
                })
                .collect()
        };
        let tmp = tempfile::tempdir().unwrap();
        // `compaction:off` keeps the compaction publisher out of the arm —
        // this test isolates the FLUSH publish gate.
        let collection = Collection {
            id: "paxmeta-flush-gate".into(),
            config: Some(CollectionConfig {
                name: "paxmeta-flush-gate".into(),
                dimension: dim as u32,
                tags: vec!["compaction:off".into()],
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: tmp.path().to_str().unwrap().to_string(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine = SstEngine::new_with_config(
            SstConfig::default(),
            Arc::new(
                crate::storage::persistence::filesystem::FilesystemFactory::create({
                    let mut fs_config =
                        crate::storage::persistence::filesystem::FilesystemConfig::default();
                    fs_config.default_fs = Some(format!("file://{}", tmp.path().display()));
                    fs_config
                })
                .await
                .unwrap(),
            ),
            Arc::new(UnifiedDistanceCompute::default()),
        )
        .await
        .unwrap();
        let ctx = StorageQueryContext::new(
            Arc::new(SearchParams::default()),
            Arc::new(collection.clone()),
        );
        let storage_url = ctx.collection_storage_path().unwrap();
        tokio::fs::create_dir_all(&storage_url).await.unwrap();
        let flush = |seed: usize| {
            let engine = &engine;
            let collection = collection.clone();
            async move {
                engine
                    .do_flush(&FlushParameters {
                        collection_id: Some("paxmeta-flush-gate".into()),
                        vector_records: records(seed),
                        force: true,
                        synchronous: true,
                        collection_config: Some(collection),
                        ..Default::default()
                    })
                    .await
                    .unwrap()
            }
        };
        let flush = |seed| {
            crate::observability::io_trace::with_collection_scope(
                Some("pax-flush"),
                "bg:flush",
                flush(seed),
            )
        };
        let directories = || {
            std::fs::read_dir(&storage_url)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".pxcd"))
                .map(|e| e.path())
                .collect::<Vec<_>>()
        };

        // Kill switch set: the flush succeeds and writes NO directory.
        assert!(flush(0).await.success);
        assert!(
            directories().is_empty(),
            "AT_FLUSH=0: no directory object after a PAX flush"
        );

        // Gate UNSET (the shipped default): the next flush publishes
        // generation 1, covering both untrained flush segments with
        // zero-encoded decode keys.
        // SAFETY: see above.
        unsafe { std::env::remove_var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH") };
        assert!(flush(1).await.success);
        let published = directories();
        assert_eq!(published.len(), 1, "exactly the newest generation is kept");
        let bytes = std::fs::read(&published[0]).unwrap();
        let dir = proximadb_storage_common::centroid_directory::PaxCentroidDirectory::parse(&bytes)
            .unwrap();
        assert_eq!(dir.generation, 1);
        assert_eq!(dir.segments.len(), 2, "both flush segments are stamped");
        for segment in &dir.segments {
            assert!(!segment.is_covered(), "flush segments are untrained");
            let key = segment.decode_key.as_ref().expect("untrained decode key");
            assert_eq!(key.row_count, 64);
            assert!(
                key.rabitq_header.is_empty() && key.a0_seed == 0 && key.a0_trained_on == 0,
                "zero-encoded A0 fields"
            );
        }

        // Negative control for the master WRITE kill-switch: AT_FLUSH still
        // on (unset = default ON), but PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY off ⇒ the flush
        // succeeds and publishes no new generation.
        // SAFETY: see above.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY", "0") };
        assert!(flush(2).await.success);
        let after_off = directories();
        assert_eq!(
            after_off, published,
            "master write kill-switch off: no new generation"
        );

        // Restore the gate world for the shared-process runner.
        // SAFETY: see above.
        unsafe {
            std::env::remove_var("PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY");
            std::env::remove_var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH");
            std::env::remove_var("PROXIMADB_PAX_COALESCED_RABITQ");
            std::env::remove_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS");
        }
    }
}
