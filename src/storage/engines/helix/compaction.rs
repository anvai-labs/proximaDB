//! Leveled compaction with liquid clustering for HELIX engine
//!
//! This module implements the core compaction logic that clusters similar
//! vectors together using PCA + Hilbert curves during compaction.

use anyhow::Result;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use crate::proto::proximadb_v1::VectorRecord;
use crate::storage::common::compaction_orchestrator::FilenameCodec;
use crate::storage::persistence::filesystem::{
    FileSystem, FilesystemFactory, caching_filesystem::UnifiedCachingFilesystem,
};
use proximadb_records::ProximaRecord;

use super::clustering::{
    HilbertKey, LiquidClusteringConfig, PCAModel, QueryPatternTracker, sort_by_hilbert,
};
use super::liquid_clustering::LiquidClusteringCoordinator;
use super::proxima::{extract_helix_metadata, write_helix_sstable};
use super::{HelixConfig, SStableMetadata};

/// Leveled compactor for HELIX engine
pub struct LeveledCompactor {
    config: HelixConfig,
    filesystem: Arc<UnifiedCachingFilesystem>,
    data_dir: PathBuf,
    factory: Arc<FilesystemFactory>,
    liquid_config: LiquidClusteringConfig,
    query_tracker: Arc<RwLock<QueryPatternTracker>>,
    filename_codec: FilenameCodec,
}

impl LeveledCompactor {
    /// Create a new compactor
    pub fn new(
        config: HelixConfig,
        filesystem: Arc<UnifiedCachingFilesystem>,
        data_dir: PathBuf,
        factory: Arc<FilesystemFactory>,
    ) -> Self {
        Self {
            config,
            filesystem,
            data_dir,
            factory,
            liquid_config: LiquidClusteringConfig::default(),
            query_tracker: Arc::new(RwLock::new(QueryPatternTracker::default())),
            filename_codec: FilenameCodec::new(),
        }
    }

    /// Compact L0 to L1 with optimized merge for pre-sorted files
    pub async fn compact_l0_to_l1(
        &self,
        levels: Arc<RwLock<HashMap<usize, Vec<SStableMetadata>>>>,
    ) -> Result<(usize, u64)> {
        info!("Starting L0 to L1 compaction (optimized for pre-sorted files)");

        // Get L0 files
        let l0_files = {
            let levels_read = levels.read().await;
            owned(levels_read.get(&0), &self.data_dir, &self.factory)
        };

        self.compact_l0_snapshot(levels, l0_files).await
    }

    pub(super) async fn compact_l0_snapshot(
        &self,
        levels: Arc<RwLock<HashMap<usize, Vec<SStableMetadata>>>>,
        l0_files: Vec<SStableMetadata>,
    ) -> Result<(usize, u64)> {
        if l0_files.len() < self.config.level0_file_num_compaction_trigger {
            return Ok((0, 0));
        }

        // Check if all L0 files have Hilbert ranges (sorted flush optimization)
        let all_sorted = l0_files.iter().all(|f| f.hilbert_range.is_some());

        if all_sorted {
            info!(
                "All {} L0 files are pre-sorted by Hilbert key - using optimized merge",
                l0_files.len()
            );
            // Optimized path: merge pre-sorted files
            return self.merge_sorted_l0_files(levels, l0_files).await;
        }

        info!("Mixed sorted/unsorted L0 files - using full re-clustering");

        // Fallback path: read all records and re-cluster. Newest copy per
        // (collection, id) across the L0 input, dead winners KEPT: older copies
        // may live in L1, outside this input (TD-ENGINE-MVCC-1). Physical GC of
        // dead winners needs collection-scoped compaction plus a compaction
        // mutex (TD-HELIX-COMPACT-SCOPE-1); it is deliberately not done here.
        let l0_paths: Vec<&PathBuf> = l0_files.iter().map(|s| &s.path).collect();
        let (mut all_records, dead_ids) = self.read_sstables_resolved(&l0_paths).await?;

        info!(
            "Read {} vectors from {} L0 files",
            all_records.len(),
            l0_files.len()
        );

        // Train PCA model if we have enough data
        let trainable = pca_training_records(&all_records, &dead_ids);
        let pca_model = if trainable.len() > 100 {
            Some(PCAModel::train(&trainable, self.config.pca_dimensions)?)
        } else {
            None
        };

        // Compute Hilbert keys using configured bits per dimension
        let hilbert_keys: Vec<HilbertKey> = if let Some(ref model) = pca_model {
            all_records
                .iter()
                .map(|record| {
                    model
                        .project_and_compute_hilbert_with_config(
                            &record.vector,
                            self.config.hilbert_bits_per_dimension,
                        )
                        .unwrap_or(0)
                })
                .collect()
        } else {
            // No PCA, use simple hash
            all_records
                .iter()
                .enumerate()
                .map(|(i, _)| i as u64)
                .collect()
        };

        // Sort records by Hilbert key
        sort_by_hilbert(&mut all_records, &hilbert_keys)?;

        // Split into L1 files (target size based on config)
        let target_file_size = 100; // vectors per file
        let mut bytes_written = 0u64;
        let mut new_l1_files = Vec::new();

        for (chunk_idx, chunk) in all_records.chunks(target_file_size).enumerate() {
            let filename = self.filename_codec.generate(1, "helix");
            let file_path = sstable_path(&self.data_dir, &filename);

            // Get Hilbert keys for this chunk
            let chunk_start = chunk_idx * target_file_size;
            let chunk_end = std::cmp::min(chunk_start + chunk.len(), hilbert_keys.len());
            let chunk_keys = &hilbert_keys[chunk_start..chunk_end];

            // Write L1 file with clustering
            let bytes = write_helix_sstable(
                &self.filesystem,
                &file_path,
                chunk,
                self.config.proxima_block_size,
                crate::storage::engines::constants::HELIX_MAGIC,
                Some(chunk_keys),
                Some(256), // Default Hilbert curve size
            )
            .await?;

            bytes_written += bytes;

            // Generate bloom filter for chunk IDs
            let bloom_filter = if !chunk.is_empty() {
                use crate::core::bloom::{BloomFilterConfig, factory::BloomFilterFactory};

                let bloom_config = BloomFilterConfig::for_sstable(chunk.len());
                let mut bloom = BloomFilterFactory::create(&bloom_config);

                for record in chunk {
                    bloom.insert(record.id.as_bytes());
                }

                bloom.serialize().ok()
            } else {
                None
            };

            // Create metadata
            let metadata = SStableMetadata {
                path: file_path,
                level: 1,
                hilbert_range: Some((
                    *chunk_keys.iter().min().unwrap_or(&0),
                    *chunk_keys.iter().max().unwrap_or(&0),
                )),
                num_vectors: chunk.len(),
                size_bytes: bytes,
                created_at: chrono::Utc::now(),
                blocks: extract_helix_metadata(
                    chunk,
                    self.config.proxima_block_size,
                    Some(chunk_keys),
                )
                .into_iter()
                .map(|h| h.proxima_metadata)
                .collect(),
                bloom_filter,
            };

            new_l1_files.push(metadata);
        }

        // Update levels
        {
            let mut levels_write = levels.write().await;

            debug!(
                "HELIX Compaction: Removing {} L0 files from metadata",
                l0_files.len()
            );
            for sstable in &l0_files {
                debug!("  - L0 file marked for removal: {}", sstable.path.display());
            }

            // Remove exactly the consumed files. `remove(&0)` also dropped L0
            // files flushed after this compaction's snapshot (e.g. a tombstone
            // file), which search then never saw again.
            retain_unconsumed(&mut levels_write, 0, &l0_files, &self.factory);

            debug!(
                "HELIX Compaction: Adding {} new L1 files to metadata",
                new_l1_files.len()
            );
            for sstable in &new_l1_files {
                debug!(
                    "  + L1 file created: {} (Hilbert range: {:?})",
                    sstable.path.display(),
                    sstable.hilbert_range
                );
            }

            // Add new L1 files
            levels_write.entry(1).or_default().extend(new_l1_files);
        }

        // Delete old L0 files from disk
        debug!(
            "HELIX Compaction: Deleting {} L0 files from disk",
            l0_files.len()
        );
        for sstable in &l0_files {
            let file_path = sstable.path.to_str().unwrap_or("");
            debug!("  - Deleting L0 file: {}", file_path);
            self.filesystem.delete(file_path).await.map_err(|e| {
                warn!("Failed to delete L0 file {}: {}", file_path, e);
                e
            })?;
            info!("  ✓ Deleted L0 file: {}", file_path);
        }

        info!(
            "✓ HELIX Compaction complete: {} L0 files → L1, {} bytes written, {} L0 files deleted",
            l0_files.len(),
            bytes_written,
            l0_files.len()
        );

        Ok((l0_files.len(), bytes_written))
    }

    /// Optimized merge for pre-sorted L0 files
    async fn merge_sorted_l0_files(
        &self,
        levels: Arc<RwLock<HashMap<usize, Vec<SStableMetadata>>>>,
        l0_files: Vec<SStableMetadata>,
    ) -> Result<(usize, u64)> {
        info!(
            "Performing optimized k-way merge of {} pre-sorted L0 files",
            l0_files.len()
        );

        // Since files are already sorted by Hilbert key, we can do a k-way merge
        // This is much more efficient than reading all records and re-sorting

        // (record, hilbert key) pairs, so resolution keeps the pairing.
        let mut pairs: Vec<(String, ProximaRecord, u64)> = Vec::new();

        // For simplicity, read all records but preserve sorting
        // In production, implement proper k-way merge with iterators
        for sstable in &l0_files {
            let records = self.read_sstable(&sstable.path).await?;
            let scope = collection_scope(&sstable.path, &self.factory);

            // Records are already sorted, just append
            if let Some((min_key, max_key)) = sstable.hilbert_range {
                let num_records = records.len();
                if num_records > 0 {
                    // Generate keys based on range
                    let step = if num_records > 1 {
                        (max_key - min_key) / (num_records as u64 - 1)
                    } else {
                        0
                    };

                    for (i, record) in records.into_iter().enumerate() {
                        let id = scoped_id(&scope, &record.oid);
                        pairs.push((id, record, min_key + (i as u64 * step)));
                    }
                }
            } else {
                // Shouldn't happen with sorted flush
                pairs.extend(
                    records
                        .into_iter()
                        .map(|r| (scoped_id(&scope, &r.oid), r, 0)),
                );
            }
        }

        // Newest copy per id across the whole input, dead winners kept
        // (TD-ENGINE-MVCC-1; see `read_sstables_resolved`).
        let shadowed = shadowed_vectors(pairs.iter().map(|p| (p.0.as_str(), &p.1)));
        let pairs =
            proximadb_records::keep_newest_by(pairs, |p| p.0.as_str(), |p| p.1.version_key());
        let mut all_keys = Vec::with_capacity(pairs.len());
        let mut scoped = Vec::with_capacity(pairs.len());
        for (id, record, key) in pairs {
            all_keys.push(key);
            scoped.push((id, record));
        }
        let (all_records, _dead_ids) = materialize_for_write(scoped, &shadowed);

        info!(
            "Merged {} records from pre-sorted L0 files",
            all_records.len()
        );

        // Write merged L1 files
        let target_file_size = 100; // vectors per file
        let mut bytes_written = 0u64;
        let mut new_l1_files = Vec::new();

        for (chunk_idx, chunk) in all_records.chunks(target_file_size).enumerate() {
            let filename = self.filename_codec.generate(1, "helix");
            let file_path = sstable_path(&self.data_dir, &filename);

            let chunk_start = chunk_idx * target_file_size;
            let chunk_end = std::cmp::min(chunk_start + chunk.len(), all_keys.len());
            let chunk_keys = &all_keys[chunk_start..chunk_end];

            let bytes = write_helix_sstable(
                &self.filesystem,
                &file_path,
                chunk,
                self.config.proxima_block_size,
                crate::storage::engines::constants::HELIX_MAGIC,
                Some(chunk_keys),
                Some(256), // Default Hilbert curve size
            )
            .await?;

            bytes_written += bytes;

            // Generate bloom filter for chunk IDs
            let bloom_filter = if !chunk.is_empty() {
                use crate::core::bloom::{BloomFilterConfig, factory::BloomFilterFactory};

                let bloom_config = BloomFilterConfig::for_sstable(chunk.len());
                let mut bloom = BloomFilterFactory::create(&bloom_config);

                for record in chunk {
                    bloom.insert(record.id.as_bytes());
                }

                bloom.serialize().ok()
            } else {
                None
            };

            let metadata = SStableMetadata {
                path: file_path,
                level: 1,
                hilbert_range: Some((
                    *chunk_keys.iter().min().unwrap_or(&0),
                    *chunk_keys.iter().max().unwrap_or(&0),
                )),
                num_vectors: chunk.len(),
                size_bytes: bytes,
                created_at: chrono::Utc::now(),
                blocks: extract_helix_metadata(
                    chunk,
                    self.config.proxima_block_size,
                    Some(chunk_keys),
                )
                .into_iter()
                .map(|h| h.proxima_metadata)
                .collect(),
                bloom_filter,
            };

            new_l1_files.push(metadata);
        }

        // Update levels
        let num_l1_files = new_l1_files.len();
        let mut levels_write = levels.write().await;

        debug!(
            "HELIX Optimized Merge: Removing {} L0 files from metadata",
            l0_files.len()
        );
        for sstable in &l0_files {
            debug!("  - L0 file marked for removal: {}", sstable.path.display());
        }

        // Remove exactly the consumed files: `remove(&0)` also dropped L0 files
        // flushed after this compaction's snapshot (#2521 review round 4).
        retain_unconsumed(&mut levels_write, 0, &l0_files, &self.factory);

        debug!(
            "HELIX Optimized Merge: Adding {} new L1 files to metadata",
            num_l1_files
        );
        for sstable in &new_l1_files {
            debug!(
                "  + L1 file created: {} (Hilbert range: {:?})",
                sstable.path.display(),
                sstable.hilbert_range
            );
        }

        levels_write.entry(1).or_default().extend(new_l1_files);

        drop(levels_write); // Release lock before filesystem operations

        // Delete L0 files from disk
        debug!(
            "HELIX Optimized Merge: Deleting {} L0 files from disk",
            l0_files.len()
        );
        for sstable in &l0_files {
            let file_path = sstable.path.to_string_lossy();
            debug!("  - Deleting L0 file: {}", file_path);
            self.filesystem.delete(&file_path).await.map_err(|e| {
                warn!("Failed to delete L0 file {}: {}", file_path, e);
                e
            })?;
            info!("  ✓ Deleted L0 file: {}", file_path);
        }

        info!(
            "✓ HELIX Optimized Merge complete: {} L0 files → {} L1 files, {} bytes written, {} L0 files deleted",
            l0_files.len(),
            num_l1_files,
            bytes_written,
            l0_files.len()
        );

        Ok((l0_files.len(), bytes_written))
    }

    /// Compact level i to level i+1 with liquid clustering
    pub async fn compact_level_to_next(
        &self,
        levels: Arc<RwLock<HashMap<usize, Vec<SStableMetadata>>>>,
        level: usize,
        pca_model: Arc<RwLock<Option<PCAModel>>>,
    ) -> Result<(usize, u64)> {
        info!(
            "Starting L{} to L{} compaction with liquid clustering",
            level,
            level + 1
        );

        // Get files from current and next level
        let (curr_files, next_files) = {
            let levels_read = levels.read().await;
            (
                owned(levels_read.get(&level), &self.data_dir, &self.factory),
                owned(levels_read.get(&(level + 1)), &self.data_dir, &self.factory),
            )
        };

        if curr_files.is_empty() {
            return Ok((0, 0));
        }

        // Select files to compact based on overlapping Hilbert ranges
        let files_to_compact = self.select_files_for_compaction(&curr_files, &next_files)?;

        // Read all vectors
        // Newest copy per id across the whole input (TD-ENGINE-MVCC-1).
        let input_paths: Vec<&PathBuf> = files_to_compact.iter().map(|s| &s.path).collect();
        let (mut all_records, _dead_ids) = self.read_sstables_resolved(&input_paths).await?;

        // Apply liquid clustering if enabled (after computing Hilbert keys)
        // This will be done after Hilbert key computation below

        // Re-cluster with PCA if model is available using configured bits
        let mut hilbert_keys: Vec<HilbertKey> = if let Some(ref model) = *pca_model.read().await {
            all_records
                .iter()
                .map(|record| {
                    model
                        .project_and_compute_hilbert_with_config(
                            &record.vector,
                            self.config.hilbert_bits_per_dimension,
                        )
                        .unwrap_or(0)
                })
                .collect()
        } else {
            vec![0; all_records.len()]
        };

        // Apply liquid clustering if enabled (now that we have Hilbert keys)
        if self.liquid_config.enabled {
            let (reorganized_records, reorganized_keys) = self
                .apply_liquid_clustering(all_records, hilbert_keys)
                .await?;
            all_records = reorganized_records;
            hilbert_keys = reorganized_keys;
        }

        // Sort by Hilbert key
        sort_by_hilbert(&mut all_records, &hilbert_keys)?;

        // Write new files at next level
        let mut bytes_written = 0u64;
        let mut new_files = Vec::new();
        let target_file_size = 200 * (level + 1); // Larger files at higher levels

        for (chunk_idx, chunk) in all_records.chunks(target_file_size).enumerate() {
            let filename = self.filename_codec.generate((level + 1) as u32, "helix");
            let file_path = sstable_path(&self.data_dir, &filename);

            // Get Hilbert keys for this chunk
            let chunk_start = chunk_idx * target_file_size;
            let chunk_end = std::cmp::min(chunk_start + chunk.len(), hilbert_keys.len());
            let chunk_keys = &hilbert_keys[chunk_start..chunk_end];

            // Write file
            let bytes = write_helix_sstable(
                &self.filesystem,
                &file_path,
                chunk,
                self.config.proxima_block_size,
                crate::storage::engines::constants::HELIX_MAGIC,
                Some(chunk_keys),
                Some(256), // Default Hilbert curve size
            )
            .await?;

            bytes_written += bytes;

            // Generate bloom filter for chunk IDs
            let bloom_filter = if !chunk.is_empty() {
                use crate::core::bloom::{BloomFilterConfig, factory::BloomFilterFactory};

                let bloom_config = BloomFilterConfig::for_sstable(chunk.len());
                let mut bloom = BloomFilterFactory::create(&bloom_config);

                for record in chunk {
                    bloom.insert(record.id.as_bytes());
                }

                bloom.serialize().ok()
            } else {
                None
            };

            // Create metadata
            let metadata = SStableMetadata {
                path: file_path,
                level: level + 1,
                hilbert_range: if !chunk_keys.is_empty() {
                    // Safe min/max - we already checked chunk_keys is not empty
                    match (chunk_keys.iter().min(), chunk_keys.iter().max()) {
                        (Some(&min), Some(&max)) => Some((min, max)),
                        _ => None, // Should not happen but handle gracefully
                    }
                } else {
                    None
                },
                num_vectors: chunk.len(),
                size_bytes: bytes,
                created_at: chrono::Utc::now(),
                blocks: extract_helix_metadata(
                    chunk,
                    self.config.proxima_block_size,
                    Some(chunk_keys),
                )
                .into_iter()
                .map(|h| h.proxima_metadata)
                .collect(),
                bloom_filter,
            };

            new_files.push(metadata);
        }

        // Update levels
        {
            let mut levels_write = levels.write().await;

            retain_unconsumed(&mut levels_write, level, &files_to_compact, &self.factory);
            retain_unconsumed(
                &mut levels_write,
                level + 1,
                &files_to_compact,
                &self.factory,
            );

            // Add new files to next level
            levels_write.entry(level + 1).or_default().extend(new_files);
        }

        // Delete old files
        for sstable in &files_to_compact {
            self.filesystem
                .delete(sstable.path.to_str().unwrap_or(""))
                .await?;
        }

        info!(
            "Compacted {} files from L{}/L{} into L{}, wrote {} bytes",
            files_to_compact.len(),
            level,
            level + 1,
            level + 1,
            bytes_written
        );

        Ok((files_to_compact.len(), bytes_written))
    }

    /// Select files for compaction based on overlapping ranges
    fn select_files_for_compaction(
        &self,
        curr_files: &[SStableMetadata],
        next_files: &[SStableMetadata],
    ) -> Result<Vec<SStableMetadata>> {
        let mut files_to_compact = curr_files.to_vec();
        let mut selected: std::collections::HashSet<_> = curr_files
            .iter()
            .map(|file| canonical_location(&file.path, &self.factory))
            .collect();

        // Add overlapping files from next level
        for curr_file in curr_files {
            if let Some((curr_min, curr_max)) = curr_file.hilbert_range {
                for next_file in next_files {
                    if let Some((next_min, next_max)) = next_file.hilbert_range {
                        // Check for overlap
                        if curr_max >= next_min
                            && curr_min <= next_max
                            && selected.insert(canonical_location(&next_file.path, &self.factory))
                        {
                            files_to_compact.push(next_file.clone());
                        }
                    }
                }
            }
        }

        Ok(files_to_compact)
    }

    /// Apply liquid clustering based on query patterns
    async fn apply_liquid_clustering(
        &self,
        records: Vec<VectorRecord>,
        hilbert_keys: Vec<HilbertKey>,
    ) -> Result<(Vec<VectorRecord>, Vec<HilbertKey>)> {
        // Create liquid clustering coordinator
        let coordinator = LiquidClusteringCoordinator::new(
            self.liquid_config.clone(),
            self.query_tracker.clone(),
        );

        // Apply liquid clustering to reorganize based on access patterns
        let (reorganized_records, reorganized_keys) = coordinator
            .apply_liquid_clustering(records, &hilbert_keys)
            .await?;

        // Check if we should trigger re-clustering
        if coordinator.should_recluster().await {
            info!("Liquid clustering: Re-clustering triggered based on access patterns");
        }

        // Calculate and log clustering quality
        let quality = coordinator
            .calculate_clustering_quality(&reorganized_records, &reorganized_keys)
            .await;
        info!("Liquid clustering quality: {:.2}", quality);

        // Get optimization suggestions
        let suggestions = coordinator.get_optimization_suggestions().await;
        for suggestion in suggestions {
            debug!(
                "Optimization suggestion: {:?} - {} (estimated improvement: {:.1}%)",
                suggestion.suggestion_type,
                suggestion.reason,
                suggestion.estimated_improvement * 100.0
            );
        }

        Ok((reorganized_records, reorganized_keys))
    }

    /// Read every input SSTable and keep only each id's NEWEST copy across the
    /// whole compaction input (the shared order, `proximadb_records::VersionKey`;
    /// TD-ENGINE-MVCC-1), preserving input order.
    ///
    /// Dead winners (tombstones and TTL-expired copies) are KEPT. A compaction
    /// input is a subset of the collection's SSTables, so a dropped dead winner
    /// would stop shadowing an older live copy in a level outside the input,
    /// and search would resurface it. This used to drop every dead row before
    /// any resolution, which did exactly that. Purging dead winners needs a
    /// full-coverage watermark (TD-DELVEC-2).
    async fn read_sstables_resolved(
        &self,
        paths: &[&PathBuf],
    ) -> Result<(Vec<VectorRecord>, Vec<bool>)> {
        let mut all = Vec::new();
        for path in paths {
            let scope = collection_scope(path, &self.factory);
            all.extend(
                self.read_sstable(path)
                    .await?
                    .into_iter()
                    .map(|r| (scoped_id(&scope, &r.oid), r)),
            );
        }
        let shadowed = shadowed_vectors(all.iter().map(|p| (p.0.as_str(), &p.1)));
        Ok(materialize_for_write(
            proximadb_records::keep_newest_by(all, |p| p.0.as_str(), |p| p.1.version_key()),
            &shadowed,
        ))
    }

    /// Every row of one SSTable, dead or alive, unresolved.
    async fn read_sstable(&self, path: &std::path::Path) -> Result<Vec<ProximaRecord>> {
        super::readers::read_sstable_records(self.filesystem.as_ref(), path).await
    }

    /// Trigger re-clustering at max level
    pub async fn recluster_max_level(
        &self,
        levels: Arc<RwLock<HashMap<usize, Vec<SStableMetadata>>>>,
        pca_model: Arc<RwLock<Option<PCAModel>>>,
    ) -> Result<()> {
        let max_level = self.config.max_levels - 1;

        info!("Starting re-clustering at L{}", max_level);

        // Get files at max level
        let max_level_files = {
            let levels_read = levels.read().await;
            owned(levels_read.get(&max_level), &self.data_dir, &self.factory)
        };

        if max_level_files.is_empty() {
            return Ok(());
        }

        // Read all vectors
        // Newest copy per id across the whole input (TD-ENGINE-MVCC-1).
        let input_paths: Vec<&PathBuf> = max_level_files.iter().map(|s| &s.path).collect();
        let (all_records, dead_ids) = self.read_sstables_resolved(&input_paths).await?;

        // Update PCA model with current data
        let trainable = pca_training_records(&all_records, &dead_ids);
        if !trainable.is_empty() {
            let new_model = PCAModel::train(&trainable, self.config.pca_dimensions)?;
            *pca_model.write().await = Some(new_model);
        }

        // Re-compact with new model
        self.compact_level_to_next(levels, max_level - 1, pca_model)
            .await?;

        Ok(())
    }
}

/// Convert rows for the HELIX writer, and tell which of them have a stand-in vector or are dead.
///
/// The HELIX block encoder requires one dimension per block, so a row without a
/// vector next to rows with one fails the WHOLE write. Such a row gets a
/// stand-in and the mark `NO_VECTOR`, and the decoder takes both away again
/// (TD-FLUSH-9). If no row has a vector, the stand-ins have one value: a search
/// that skips blocks reads a block of another dimension first.
pub(super) fn materialize_for_write(
    scoped: Vec<(String, ProximaRecord)>,
    shadowed: &HashMap<String, Vec<f32>>,
) -> (Vec<VectorRecord>, Vec<bool>) {
    use crate::proto::proximadb_v1::{SqlValue, sql_value::Value};

    // Deadness on the canonical `valid_to_ns` (16a), before conversion.
    let now_ns = proximadb_kernel::time::now_unix_ns();
    let dimension = scoped
        .iter()
        .filter_map(|(_, r)| r.embeddings.first())
        .map(|cell| cell.values.len())
        .find(|&d| d > 0)
        .unwrap_or(1);
    // Positional (one flag per output row), never keyed on the bare id: one
    // compaction input can hold several collections' records with the same id
    // (review round 5, LOW-3).
    let mut unusable = Vec::with_capacity(scoped.len());
    let mut out = Vec::with_capacity(scoped.len());
    for (scoped_id, record) in &scoped {
        let dead = proximadb_records::is_record_dead(record.valid_to_ns, now_ns);
        let mut row = VectorRecord::from(record);
        if row.vector.is_empty() {
            // Prefer the vector of the copy this row shadows (review round
            // 2, M-d): Hilbert keys, block centroids and SSTable ranges are computed
            // from it, so the row lands where the shadowed copy lives and
            // pruning cannot read one without the other. Zero only when no copy of
            // the id is in this input.
            let borrowed = shadowed.get(scoped_id).cloned();
            row.vector = borrowed.unwrap_or_else(|| vec![0.0; dimension]);
            let mark = SqlValue {
                value: Some(Value::BoolValue(true)),
            };
            row.metadata
                .insert(super::readers::NO_VECTOR.to_string(), mark);
        }
        unusable.push(dead || !record.has_vector());
        out.push(row);
    }
    (out, unusable)
}

/// For each (collection, id) whose NEWEST copy in a compaction input carries
/// no vector, the newest LIVE vector of that id: what that copy borrows so it
/// stays co-located with the copy it shadows. Copies only the vectors actually
/// needed.
fn shadowed_vectors<'a, I>(records: I) -> HashMap<String, Vec<f32>>
where
    I: IntoIterator<Item = (&'a str, &'a ProximaRecord)>,
    I::IntoIter: Clone,
{
    let records = records.into_iter();
    let now_ns = proximadb_kernel::time::now_unix_ns();
    let mut newest = proximadb_records::NewestVersionIndex::new();
    for (id, r) in records.clone() {
        newest.observe(id, r.version_key());
    }
    let needed: std::collections::HashSet<&str> = records
        .clone()
        .filter(|(id, r)| r.embeddings.is_empty() && newest.is_newest(id, &r.version_key()))
        .map(|(id, _)| id)
        .collect();
    let mut best: HashMap<String, (proximadb_records::VersionKey, Vec<f32>)> = HashMap::new();
    for (id, r) in records {
        if !needed.contains(id) || proximadb_records::is_record_dead(r.valid_to_ns, now_ns) {
            continue;
        }
        let Some(cell) = r.embeddings.first() else {
            continue;
        };
        let key = r.version_key();
        if best.get(id).is_none_or(|(k, _)| key.supersedes(k)) {
            best.insert(id.to_string(), (key, cell.values.to_fp32_owned()));
        }
    }
    best.into_iter().map(|(id, (_, v))| (id, v)).collect()
}

/// True when `path` is an SSTable of the collection whose data directory is
/// `data_dir` (its direct parent; component-wise, so `coll_1` never matches
/// `coll_10`).
///
/// One HELIX engine and one level map serve every collection of every tenant
/// (the flush coordinator caches one engine per engine type). A compaction
/// must therefore select ONLY its own collection's files. Selecting the whole
/// map merged every collection's L0 into the triggering collection's
/// directory: cross-tenant data movement, a path-isolation violation
/// (TD-HELIX-COMPACT-SCOPE-1).
pub(super) fn owns_sstable(data_dir: &Path, path: &Path, factory: &FilesystemFactory) -> bool {
    sstable_parent(path).is_some_and(|parent| {
        canonical_location(&parent, factory) == collection_directory(data_dir, factory)
    })
}

/// Normalize local paths through the configured filesystem, and fold only
/// backend aliases for remote paths. Object keys retain every key byte.
pub(super) fn canonical_location(location: &Path, factory: &FilesystemFactory) -> String {
    let raw = location.to_string_lossy();
    if !is_object_location(&raw) {
        return factory
            .local_path_identity(&raw)
            .unwrap_or_else(|| raw.into_owned());
    }
    // The cache also recognizes abfss, which is not a registered backend
    // alias here. Keep the unsupported spelling distinct.
    if raw.starts_with("abfss://") {
        return raw.into_owned();
    }
    let canonical = proximadb_cache::canonical_location(&raw);
    if let Some((scheme, bucket, key)) = encoded_store_parts(&canonical) {
        let key = object_store::path::Path::from(key);
        return format!("{scheme}://{bucket}/{key}");
    }
    canonical
}

fn encoded_store_parts(url: &str) -> Option<(&str, &str, &str)> {
    let (scheme, location) = url.split_once("://")?;
    if !matches!(scheme, "s3" | "az") {
        return None;
    }
    let (bucket, key) = location.split_once('/')?;
    Some((scheme, bucket, key))
}

/// S3 and Azure list encoded object_store paths. Reconstruct a matching
/// entry from the original directory so subsequent I/O encodes it once.
pub(super) fn discovered_sstable_path(
    directory: &Path,
    entry: &Path,
    factory: &FilesystemFactory,
) -> Option<PathBuf> {
    let canonical = proximadb_cache::canonical_location(entry.to_str()?);
    if let Some((scheme, bucket, key)) = encoded_store_parts(&canonical) {
        let (parent, filename) = key.rsplit_once('/')?;
        if format!("{scheme}://{bucket}/{parent}") != collection_directory(directory, factory)
            || object_store::path::Path::from(filename).as_ref() != filename
        {
            return None;
        }
        return Some(sstable_path(directory, filename));
    }
    owns_sstable(directory, entry, factory).then(|| entry.to_path_buf())
}

fn is_object_location(path: &str) -> bool {
    path.contains("://") && !path.starts_with("file://")
}

/// Match the single separator used when forming an SSTable URL.
pub(super) fn collection_directory(path: &Path, factory: &FilesystemFactory) -> String {
    if let Some(raw) = path.to_str().filter(|raw| is_object_location(raw)) {
        return canonical_location(Path::new(raw.strip_suffix('/').unwrap_or(raw)), factory);
    }
    canonical_location(path, factory)
}

pub(super) fn sstable_path(directory: &Path, filename: &str) -> PathBuf {
    if let Some(raw) = directory.to_str().filter(|raw| is_object_location(raw)) {
        return PathBuf::from(format!(
            "{}/{filename}",
            raw.strip_suffix('/').unwrap_or(raw)
        ));
    }
    directory.join(filename)
}

fn sstable_parent(path: &Path) -> Option<std::borrow::Cow<'_, Path>> {
    use std::borrow::Cow;
    if let Some(raw) = path.to_str().filter(|raw| is_object_location(raw)) {
        let (scheme, rest) = raw.split_once("://")?;
        let (parent, filename) = rest.rsplit_once('/')?;
        if parent.is_empty() || filename.is_empty() {
            return None;
        }
        return Some(Cow::Borrowed(Path::new(
            &raw[..scheme.len() + 3 + parent.len()],
        )));
    }
    fn local_parent(path: &Path) -> Option<&Path> {
        path.parent().map(|parent| {
            if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            }
        })
    }
    if let Some(raw) = path.to_str().and_then(|raw| raw.strip_prefix("file://")) {
        let parent = local_parent(Path::new(raw))?;
        return Some(Cow::Owned(PathBuf::from(format!(
            "file://{}",
            parent.display()
        ))));
    }
    local_parent(path).map(Cow::Borrowed)
}

/// The L0 compaction trigger for ONE collection: its own L0 files only. The
/// level map is shared by every collection (TD-HELIX-COMPACT-SCOPE-1).
pub(super) fn l0_trigger_reached(
    levels: &HashMap<usize, Vec<SStableMetadata>>,
    data_dir: &std::path::Path,
    trigger: usize,
    factory: &FilesystemFactory,
) -> bool {
    levels.get(&0).is_some_and(|l0| {
        // Distinct physical files: the same SSTable may be registered under
        // two spellings (see `owned`).
        l0.iter()
            .filter(|f| owns_sstable(data_dir, &f.path, factory))
            .map(|f| canonical_location(&f.path, factory))
            .collect::<std::collections::HashSet<_>>()
            .len()
            >= trigger
    })
}

/// ADR-100 D3: run the flush-triggered L0→L1 compaction on its own task, under
/// the flush's owner. `tokio::spawn` carries no task-local trace, so the owner
/// is captured here and rebound in the task: without it every provider request
/// of the compaction reached storage with no owner (strict mode refused it,
/// and the default mode billed `_operator/unscoped`). A flush with no owner
/// leaves the compaction on the operator line (`ownerless_collection`).
pub(super) fn spawn_l0_to_l1(
    owner: Option<String>,
    compactor: Arc<LeveledCompactor>,
    guard: Arc<tokio::sync::Mutex<()>>,
    levels: Arc<RwLock<HashMap<usize, Vec<SStableMetadata>>>>,
) -> tokio::task::JoinHandle<Result<(usize, u64)>> {
    tokio::spawn(async move {
        // One compaction per collection at a time: if one is already
        // running it will see these files on its next trigger.
        let Some(_running) = acquire_compaction(guard, false).await else {
            debug!("HELIX: compaction already running for this collection; skipped");
            return Ok((0, 0));
        };
        let result = crate::observability::io_trace::with_collection_scope(
            owner.as_deref(),
            "bg:compaction",
            compactor.compact_l0_to_l1(levels),
        )
        .await;
        if let Err(e) = &result {
            warn!("Background compaction failed: {}", e);
        }
        result
    })
}

/// Acquire a collection's compaction guard. `wait = false` (flush-triggered):
/// skip when a compaction is already running. `wait = true` (explicit
/// `do_compact`): wait for it. Returns `None` only when skipping.
pub(super) async fn acquire_compaction(
    guard: Arc<tokio::sync::Mutex<()>>,
    wait: bool,
) -> Option<tokio::sync::OwnedMutexGuard<()>> {
    if wait {
        Some(guard.lock_owned().await)
    } else {
        guard.try_lock_owned().ok()
    }
}

/// The files of one level that belong to the collection at `data_dir`.
fn owned(
    files: Option<&Vec<SStableMetadata>>,
    data_dir: &Path,
    factory: &FilesystemFactory,
) -> Vec<SStableMetadata> {
    // One entry per physical file: the level map can hold the same SSTable
    // under two spellings (flushed raw `file://./..` vs rediscovered
    // `file:///abs/..`). Compacting both copies duplicated their records and
    // failed on the second delete (#2530 review r2, M-2).
    let mut seen = std::collections::HashSet::new();
    files
        .map(|v| {
            v.iter()
                .filter(|f| owns_sstable(data_dir, &f.path, factory))
                .filter(|f| seen.insert(canonical_location(&f.path, factory)))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// Drop exactly the `consumed` files from `level` of the level map, keeping
/// any file registered after the compaction's snapshot (e.g. an L0 file flushed
/// mid-compaction, possibly a tombstone file). `remove(&level)` dropped those
/// too, hiding them from search (#2521 review rounds 3-4).
fn retain_unconsumed(
    levels: &mut HashMap<usize, Vec<SStableMetadata>>,
    level: usize,
    consumed: &[SStableMetadata],
    factory: &FilesystemFactory,
) {
    // Canonical match: every spelling of a consumed file goes (otherwise the
    // other spelling would stay registered, pointing at a deleted file).
    let consumed: std::collections::HashSet<String> = consumed
        .iter()
        .map(|s| canonical_location(&s.path, factory))
        .collect();
    if let Some(files) = levels.get_mut(&level) {
        files.retain(|f| !consumed.contains(&canonical_location(&f.path, factory)));
    }
}

/// The collection an SSTable belongs to: its directory. One HELIX engine (and
/// one level map) serves every collection of every tenant
/// (TD-HELIX-COMPACT-SCOPE-1), so a compaction input can mix collections.
/// Version resolution must never let one collection's copy supersede another
/// collection's record with the same id (#2521 review round 4).
fn collection_scope(path: &Path, factory: &FilesystemFactory) -> String {
    // Canonical, so two spellings of one collection directory are ONE scope
    // (#2530 review r2, M-2 probe A).
    sstable_parent(path)
        .map(|parent| canonical_location(&parent, factory))
        .unwrap_or_default()
}

/// Resolution key: (collection directory, id).
fn scoped_id(scope: &str, oid: &str) -> String {
    format!("{scope}\u{0}{oid}")
}

/// The records PCA may train on: live ones with a vector of their own. Dead winners kept by compaction
/// (TD-ENGINE-MVCC-1) carry an all-zero vector or a vector nobody will
/// read again; they must not shape the model. Borrows when nothing is dead.
pub(super) fn pca_training_records<'a>(
    records: &'a [VectorRecord],
    dead: &[bool],
) -> std::borrow::Cow<'a, [VectorRecord]> {
    if !dead.iter().any(|&d| d) {
        std::borrow::Cow::Borrowed(records)
    } else {
        std::borrow::Cow::Owned(
            records
                .iter()
                .zip(dead.iter())
                .filter(|(_, d)| !**d)
                .map(|(r, _)| r.clone())
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn test_compactor_creation() {
        let config = HelixConfig::default();

        // Create filesystem factory with proper config
        let mut fs_config = crate::storage::persistence::filesystem::FilesystemConfig::default();
        fs_config.default_fs = Some("file:///tmp/helix_test".to_string());
        let factory = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(fs_config)
                .await
                .unwrap(),
        );
        let base_filesystem = factory.get_filesystem("file:///tmp/helix_test").unwrap();

        // Wrap in UnifiedCachingFilesystem like production code
        let filesystem = Arc::new(UnifiedCachingFilesystem::new(
            base_filesystem,
            "test_collection".to_string(),
            "helix".to_string(),
        ));

        let data_dir = PathBuf::from("/tmp/helix_test");

        let compactor = LeveledCompactor::new(config, filesystem, data_dir, factory);
        assert!(compactor.liquid_config.enabled);
    }

    // ---- TD-ENGINE-MVCC-1 / #2521 review H1 ----
    // Compaction must resolve each id's newest copy across its whole input and
    // KEEP a dead winner. Dropping dead rows first rewrote the older live copy
    // with nothing left to shadow it, so search resurfaced it.

    const DIM: usize = 8;

    fn vrec(id: &str, ms: i64, version: u32, expires_at: Option<i64>, live: bool) -> VectorRecord {
        let mut vector = vec![0.0_f32; DIM];
        vector[0] = 1.0;
        VectorRecord {
            id: id.to_string(),
            // A tombstone carries no vector (as flush writes it).
            vector: if live { vector } else { Vec::new() },
            metadata: HashMap::new(),
            timestamp: Some(ms),
            updated_at: Some(ms),
            expires_at,
            version: Some(version),
            source: None,
        }
    }

    fn pad(name: &str, i: usize) -> VectorRecord {
        let mut v = vrec(&format!("{name}_{i}"), 500, 1, None, true);
        v.vector[DIM - 1] = 1.0 + i as f32;
        v
    }

    async fn compactor_in(
        dir: &std::path::Path,
    ) -> (LeveledCompactor, Arc<UnifiedCachingFilesystem>) {
        let url = format!("file://{}", dir.display());
        let mut fs_config = crate::storage::persistence::filesystem::FilesystemConfig::default();
        fs_config.default_fs = Some(url.clone());
        let factory = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(fs_config)
                .await
                .unwrap_or_else(|e| panic!("fs factory: {e}")),
        );
        let base = factory
            .get_filesystem(&url)
            .unwrap_or_else(|e| panic!("fs: {e}"));
        let filesystem = Arc::new(UnifiedCachingFilesystem::new(
            base,
            "mvcc_compaction_test".to_string(),
            "helix".to_string(),
        ));
        let compactor = LeveledCompactor::new(
            HelixConfig::default(),
            filesystem.clone(),
            dir.to_path_buf(),
            factory,
        );
        (compactor, filesystem)
    }

    async fn l0_file(
        filesystem: &Arc<UnifiedCachingFilesystem>,
        dir: &std::path::Path,
        name: &str,
        records: &[VectorRecord],
        sorted: bool,
    ) -> SStableMetadata {
        let path = dir.join(name);
        let keys: Vec<u64> = (0..records.len() as u64).collect();
        let size_bytes = write_helix_sstable(
            filesystem,
            &path,
            records,
            HelixConfig::default().proxima_block_size,
            crate::storage::engines::constants::HELIX_MAGIC,
            if sorted { Some(&keys) } else { None },
            Some(256),
        )
        .await
        .unwrap_or_else(|e| panic!("write {name}: {e}"));
        SStableMetadata {
            path,
            level: 0,
            hilbert_range: sorted.then(|| (0, records.len().saturating_sub(1) as u64)),
            num_vectors: records.len(),
            size_bytes,
            created_at: chrono::Utc::now(),
            blocks: Vec::new(),
            bloom_filter: None,
        }
    }

    struct Outcome {
        /// (collection dir, record) for every L1 output row.
        rows: Vec<(String, proximadb_records::ProximaRecord)>,
    }

    impl Outcome {
        fn copies(&self, oid: &str) -> Vec<&proximadb_records::ProximaRecord> {
            self.rows
                .iter()
                .filter(|(_, r)| r.oid == oid)
                .map(|(_, r)| r)
                .collect()
        }
    }

    /// Compact `l0` (each entry: sub-directory, file name, records) with the
    /// compactor rooted at `dir/<root>`; return every L1 output row.
    async fn compact_l0(
        sorted: bool,
        root: &str,
        l0: Vec<(&str, &str, Vec<VectorRecord>)>,
    ) -> Outcome {
        let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let base = tmp.path().to_path_buf();
        let (compactor, fs) = compactor_in(&base.join(root)).await;
        let mut files = Vec::new();
        for (sub, name, records) in &l0 {
            let dir = base.join(sub);
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
            files.push(l0_file(&fs, &dir, name, records, sorted).await);
        }
        let levels = Arc::new(RwLock::new(HashMap::from([(0_usize, files)])));
        let (compacted, _) = compactor
            .compact_l0_to_l1(levels.clone())
            .await
            .unwrap_or_else(|e| panic!("compact: {e}"));
        assert!(
            compacted > 0,
            "positive control: compaction must run (sorted={sorted})"
        );
        let l1 = levels.read().await.get(&1).cloned().unwrap_or_default();
        assert!(
            !l1.is_empty(),
            "positive control: L1 output written (sorted={sorted})"
        );
        let mut rows = Vec::new();
        for file in &l1 {
            let scope = super::collection_scope(&file.path, &compactor.factory);
            for r in compactor
                .read_sstable(&file.path)
                .await
                .unwrap_or_else(|e| panic!("read L1: {e}"))
            {
                rows.push((scope.clone(), r));
            }
        }
        std::mem::forget(tmp);
        Outcome { rows }
    }

    /// ADR-100 D3 (PR-2 review F7): the flush-triggered L0→L1 compaction runs
    /// on its own task and keeps the flush's owner — every request it issues
    /// is the collection's tenant's, never one an owner-less task would have
    /// issued unscoped. Observed at the I/O boundary of a real compaction.
    #[tokio::test]
    async fn the_spawned_compaction_keeps_the_flush_owner() {
        use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};

        let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let dir = tmp.path().to_path_buf();
        let url = format!("file://{}", dir.display());
        let mut fs_config = FilesystemConfig::default();
        fs_config.default_fs = Some(url.clone());
        let mut factory = FilesystemFactory::create(fs_config)
            .await
            .unwrap_or_else(|e| panic!("fs factory: {e}"));
        let recorder =
            crate::storage::persistence::filesystem::test_object_store::record_local_backend(
                &mut factory,
            );
        let factory = Arc::new(factory);
        let base = factory
            .get_filesystem(&url)
            .unwrap_or_else(|e| panic!("fs: {e}"));
        let filesystem = Arc::new(UnifiedCachingFilesystem::new(
            base,
            "spawned_compaction_owner".to_string(),
            "helix".to_string(),
        ));
        let compactor = LeveledCompactor::new(
            HelixConfig::default(),
            filesystem.clone(),
            dir.clone(),
            factory,
        );
        // The compaction trigger's worth of L0 files, or there is nothing to run.
        let trigger = HelixConfig::default().level0_file_num_compaction_trigger;
        let mut l0 = Vec::new();
        for index in 0..trigger {
            l0.push(
                l0_file(
                    &filesystem,
                    &dir,
                    &format!("L0_{index}.sst"),
                    &pads("a", 8),
                    true,
                )
                .await,
            );
        }
        let levels = Arc::new(RwLock::new(HashMap::from([(0_usize, l0)])));
        // The seeding writes above are not the compaction's.
        recorder.take();

        // No owner in scope where the task is spawned from, as once the flush
        // returned; the owner is the one the flush hands over.
        assert!(crate::observability::io_trace::current_handle().is_none());
        super::spawn_l0_to_l1(
            Some("helix-flush-owner".to_string()),
            Arc::new(compactor),
            Arc::new(tokio::sync::Mutex::new(())),
            levels.clone(),
        )
        .await
        .expect("the spawned compaction task joins")
        .expect("the spawned compaction succeeds");
        assert!(
            !levels
                .read()
                .await
                .get(&1)
                .cloned()
                .unwrap_or_default()
                .is_empty(),
            "positive control: the compaction ran and wrote L1"
        );

        let owners = recorder.take();
        let expected = Some(("helix-flush-owner".to_string(), String::new()));
        assert!(!owners.is_empty(), "the compaction issued no I/O");
        assert!(
            owners.iter().all(|owner| owner == &expected),
            "every request of the spawned compaction keeps the flush owner: {owners:?}"
        );
    }

    fn deads() -> [(&'static str, VectorRecord); 2] {
        [
            // v2: newer, TTL already expired (1 ms after the epoch).
            ("expired", vrec("victim", 2_000, 2, Some(1), true)),
            ("tombstone", vrec("victim", 2_000, 0, Some(0), false)),
        ]
    }

    fn pads(name: &str, n: usize) -> Vec<VectorRecord> {
        (0..n).map(|i| pad(name, i)).collect()
    }

    #[tokio::test]
    async fn l0_compaction_keeps_dead_winner_and_drops_older_live_copy() {
        // H1: dropping dead rows before resolving rewrote v1 with nothing left
        // to shadow it. The dead winner must survive (older copies may live in
        // L1, outside the input) and v1 must be gone.
        for sorted in [true, false] {
            for (what, dead) in deads() {
                let tombstone = dead.vector.is_empty();
                let mut f0 = vec![vrec("victim", 1_000, 1, None, true)];
                f0.extend(pads("a", 3));
                let mut f1 = vec![dead];
                if !tombstone {
                    f1.extend(pads("b", 3));
                }
                let out = compact_l0(
                    sorted,
                    "c1",
                    vec![
                        ("c1", "l0_0.helix", f0),
                        ("c1", "l0_1.helix", f1),
                        ("c1", "l0_2.helix", pads("c", 4)),
                        ("c1", "l0_3.helix", pads("d", 4)),
                    ],
                )
                .await;
                let copies = out.copies("victim");
                let now = proximadb_kernel::time::now_unix_ns();
                assert_eq!(
                    copies.len(),
                    1,
                    "[{what}, sorted={sorted}] exactly the newest copy survives"
                );
                assert!(
                    proximadb_records::is_record_dead(copies[0].valid_to_ns, now),
                    "[{what}, sorted={sorted}] the survivor must be the DEAD newest copy, not v1: {:?}",
                    (copies[0].record_version, copies[0].valid_to_ns)
                );
            }
        }
    }

    #[tokio::test]
    async fn resolution_never_lets_one_collection_supersede_another() {
        // Round 4 HIGH-1 (defence in depth): compaction no longer mixes
        // collections (TD-HELIX-COMPACT-SCOPE-1), but the resolver itself must
        // never let one collection's tombstone supersede another collection's
        // record with the same id, whatever input it is handed.
        for sorted in [true, false] {
            let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
            let base = tmp.path().to_path_buf();
            let (dir_a, dir_b) = (base.join("coll_a"), base.join("coll_b"));
            std::fs::create_dir_all(&dir_a).unwrap_or_else(|e| panic!("mkdir: {e}"));
            std::fs::create_dir_all(&dir_b).unwrap_or_else(|e| panic!("mkdir: {e}"));
            let (compactor, fs) = compactor_in(&dir_a).await;
            let a = l0_file(
                &fs,
                &dir_a,
                "l0_a.helix",
                &[vrec("shared", 2_000, 0, Some(0), false)],
                sorted,
            )
            .await;
            let mut b_records = vec![vrec("shared", 1_000, 1, None, true)];
            b_records.extend(pads("b", 3));
            let b = l0_file(&fs, &dir_b, "l0_b.helix", &b_records, sorted).await;
            let (out, _) = compactor
                .read_sstables_resolved(&[&a.path, &b.path])
                .await
                .unwrap_or_else(|e| panic!("resolve: {e}"));
            let now = proximadb_kernel::time::now_unix_ns();
            let shared: Vec<_> = out.iter().filter(|r| r.id == "shared").collect();
            assert_eq!(
                shared.len(),
                2,
                "[sorted={sorted}] both collections' 'shared' survive resolution"
            );
            assert!(
                shared
                    .iter()
                    .any(|r| r.expires_at.is_none() && !r.vector.iter().all(|v| *v == 0.0)),
                "[sorted={sorted}] collection B's LIVE 'shared' must survive A's tombstone"
            );
            let _ = now;
            std::mem::forget(tmp);
        }
    }

    #[tokio::test]
    async fn retain_unconsumed_keeps_files_registered_after_the_snapshot() {
        let factory = FilesystemFactory::create(Default::default()).await.unwrap();
        // Round 3/4 HIGH-2: `remove(&0)` dropped L0 files flushed mid-compaction.
        let meta = |name: &str| SStableMetadata {
            path: PathBuf::from(name),
            level: 0,
            hilbert_range: None,
            num_vectors: 0,
            size_bytes: 0,
            created_at: chrono::Utc::now(),
            blocks: Vec::new(),
            bloom_filter: None,
        };
        let consumed = vec![meta("a"), meta("b")];
        let mut levels = HashMap::from([(0_usize, vec![meta("a"), meta("late"), meta("b")])]);
        super::retain_unconsumed(&mut levels, 0, &consumed, &factory);
        let left: Vec<_> = levels[&0].iter().map(|f| f.path.clone()).collect();
        assert_eq!(left, vec![PathBuf::from("late")]);
    }

    #[test]
    fn pca_trains_on_live_records_only() {
        let live = vrec("live", 1, 1, None, true);
        let dead = vrec("dead", 1, 1, Some(0), true);
        // A live record sharing an id with a dead one (another collection)
        // must still train: the mask is positional, not keyed on the id.
        let mut same_id = vrec("dead", 1, 1, None, true);
        same_id.vector[1] = 0.5;
        let records = vec![live, dead, same_id];
        let trainable = pca_training_records(&records, &[false, true, false]);
        assert_eq!(trainable.len(), 2);
        assert!(trainable.iter().all(|r| r.expires_at != Some(0)));
        assert!(matches!(
            pca_training_records(&records, &[false, false, false]),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn tombstone_winner_takes_the_shadowed_copys_vector_within_its_collection() {
        let scoped = |scope: &str, r: VectorRecord| {
            let r = proximadb_records::ProximaRecord::from(r);
            (super::scoped_id(scope, &r.oid), r)
        };
        let mut v1 = vrec("victim", 1_000, 1, None, true);
        v1.vector = vec![0.5; DIM];
        let mut other_coll = vrec("victim", 1_500, 1, None, true);
        other_coll.vector = vec![0.9; DIM];
        let input = vec![
            scoped("A", v1),
            scoped("A", vrec("victim", 2_000, 0, Some(0), false)),
            scoped("B", other_coll),
        ];
        let shadowed = super::shadowed_vectors(input.iter().map(|p| (p.0.as_str(), &p.1)));
        let resolved =
            proximadb_records::keep_newest_by(input, |p| p.0.as_str(), |p| p.1.version_key());
        let (out, _) = materialize_for_write(resolved, &shadowed);
        let tomb = out
            .iter()
            .find(|r| r.id == "victim" && r.expires_at == Some(0))
            .unwrap_or_else(|| panic!("tombstone kept"));
        assert_eq!(
            tomb.vector,
            vec![0.5; DIM],
            "borrows its OWN collection's shadowed vector"
        );
        assert_eq!(
            out.iter().filter(|r| r.id == "victim").count(),
            2,
            "B's live copy untouched"
        );
    }

    /// TD-FLUSH-9: an update that takes the vector away is a live row with a borrowed vector.
    #[test]
    fn a_live_row_without_a_vector_borrows_it_and_does_not_train() {
        let scoped = |mut r: VectorRecord| {
            r.vector.iter_mut().for_each(|v| *v *= 0.5);
            let r = proximadb_records::ProximaRecord::from(r);
            (r.oid.clone(), r)
        };
        let input = vec![
            scoped(vrec("row", 1_000, 1, None, true)),
            scoped(vrec("row", 2_000, 2, None, false)),
            scoped(vrec("other", 1_000, 1, None, true)),
        ];
        let borrowed = input[0].1.embeddings[0].values.to_fp32_owned();
        let shadowed = super::shadowed_vectors(input.iter().map(|p| (p.0.as_str(), &p.1)));
        let resolved =
            proximadb_records::keep_newest_by(input, |p| p.0.as_str(), |p| p.1.version_key());
        let (out, unusable) = materialize_for_write(resolved, &shadowed);
        let at = out.iter().position(|r| r.id == "row");
        let at = at.unwrap_or_else(|| panic!("the row is kept"));
        assert_eq!(out[at].vector, borrowed);
        assert!(
            out[at]
                .metadata
                .contains_key(super::super::readers::NO_VECTOR)
        );
        assert!(
            unusable[at],
            "a borrowed vector does not train the PCA model"
        );
        assert_eq!(unusable.iter().filter(|&&u| u).count(), 1);
    }

    /// Deletes that were flushed alone have stand-ins of one value. They merge with rows of any
    /// dimension, and take the place of the copy that they hide.
    #[tokio::test]
    async fn deletes_that_were_flushed_alone_are_compacted_with_live_rows() -> Result<()> {
        for sorted in [true, false] {
            let dir = tempfile::tempdir()?;
            let (compactor, fs) = compactor_in(dir.path()).await;
            let live = pads("row", 4);
            let mut deleted = proximadb_records::ProximaRecord::from(live[0].clone());
            deleted.embeddings.clear();
            deleted.valid_to_ns = Some(0);
            deleted.updated_at_ns += 1_000_000;
            let deleted = vec![(deleted.oid.clone(), deleted)];
            let (deleted, _) = materialize_for_write(deleted, &HashMap::new());
            let mut l0 = Vec::new();
            for (name, rows) in [
                ("a.helix", &deleted),
                ("b.helix", &live),
                ("c.helix", &pads("c", 4)),
                ("d.helix", &pads("d", 4)),
            ] {
                l0.push(l0_file(&fs, dir.path(), name, rows, sorted).await);
            }
            let levels = Arc::new(RwLock::new(HashMap::from([(0_usize, l0)])));
            compactor.compact_l0_to_l1(levels.clone()).await?;

            let merged = levels.read().await.get(&1).cloned().unwrap_or_default();
            let (mut rows, mut gone) = (0, None);
            for file in &merged {
                let bytes = tokio::fs::read(&file.path).await?;
                for row in super::super::readers::decode_helix_sstable_records(&bytes)? {
                    rows += 1;
                    if row.oid == live[0].id {
                        gone = Some(row);
                    }
                }
            }
            assert_eq!(rows, 12, "[sorted={sorted}]");
            let gone = gone.unwrap_or_else(|| panic!("[sorted={sorted}] the delete is kept"));
            assert_eq!(gone.valid_to_ns, Some(0), "[sorted={sorted}]");
            assert!(!gone.has_vector(), "[sorted={sorted}] a stand-in got out");
        }
        Ok(())
    }

    #[test]
    fn no_production_path_clears_a_whole_level() {
        // Round 5 LOW-1: the call sites of `retain_unconsumed` cannot be driven
        // deterministically mid-compaction, and `levels_write.remove(&0)` came
        // back once already (rounds 3-4, HIGH-2). Guard the source structurally:
        // no production code may drop a whole level from the map.
        let source = include_str!("compaction.rs");
        let production = source.split("#[cfg(test)]").next().unwrap_or(source);
        assert!(
            !production.contains("levels_write.remove(&"),
            "a production path removes a whole level; use retain_unconsumed"
        );
        // The engine (`do_compact`) shares the same level map (round 6 LOW-1).
        let engine = include_str!("mod.rs");
        let engine = engine.split("#[cfg(test)]").next().unwrap_or(engine);
        assert!(
            !engine.contains("levels_write.remove(&"),
            "helix/mod.rs removes a whole level of the shared map"
        );
        assert!(
            production
                .matches("retain_unconsumed(&mut levels_write")
                .count()
                >= 2,
            "both L0 paths must update the level map through retain_unconsumed"
        );
    }

    #[tokio::test]
    async fn owns_sstable_is_exact_per_collection_directory() {
        let factory = FilesystemFactory::create(Default::default()).await.unwrap();
        use std::path::Path;
        let dir = Path::new("/data/t1/ns/coll_1");
        assert!(super::owns_sstable(
            dir,
            Path::new("/data/t1/ns/coll_1/L0_a.helix"),
            &factory
        ));
        assert!(!super::owns_sstable(
            dir,
            Path::new("/data/t1/ns/coll_10/L0_a.helix"),
            &factory
        ));
        assert!(!super::owns_sstable(
            dir,
            Path::new("/data/t2/ns/coll_1/L0_a.helix"),
            &factory
        ));
        assert!(!super::owns_sstable(
            dir,
            Path::new("/data/t1/ns/coll_1/__model/x.helix"),
            &factory
        ));
    }

    #[tokio::test]
    async fn compaction_never_reads_moves_or_deletes_another_collections_files() {
        // TD-HELIX-COMPACT-SCOPE-1: one level map holds every collection's
        // SSTables. Compacting A must leave B's L0 files in the map and on
        // disk, and write only A's records, only under A's directory.
        for sorted in [true, false] {
            let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
            let base = tmp.path().to_path_buf();
            let dir_a = base.join("tenant_a").join("coll");
            let dir_b = base.join("tenant_b").join("coll");
            std::fs::create_dir_all(&dir_a).unwrap_or_else(|e| panic!("mkdir: {e}"));
            std::fs::create_dir_all(&dir_b).unwrap_or_else(|e| panic!("mkdir: {e}"));
            let (compactor, fs) = compactor_in(&dir_a).await;
            let mut l0 = Vec::new();
            for i in 0..4 {
                l0.push(
                    l0_file(
                        &fs,
                        &dir_a,
                        &format!("a_{i}.helix"),
                        &pads(&format!("a{i}"), 4),
                        sorted,
                    )
                    .await,
                );
            }
            let mut b_files = Vec::new();
            for i in 0..4 {
                let f = l0_file(
                    &fs,
                    &dir_b,
                    &format!("b_{i}.helix"),
                    &pads(&format!("b{i}"), 4),
                    sorted,
                )
                .await;
                b_files.push(f.path.clone());
                l0.push(f);
            }
            let levels = Arc::new(RwLock::new(HashMap::from([(0_usize, l0)])));
            let (compacted, _) = compactor
                .compact_l0_to_l1(levels.clone())
                .await
                .unwrap_or_else(|e| panic!("compact: {e}"));
            assert_eq!(
                compacted, 4,
                "[sorted={sorted}] only A's 4 L0 files are compacted"
            );
            let map = levels.read().await;
            let l0_left: Vec<_> = map
                .get(&0)
                .map(|v| v.iter().map(|f| f.path.clone()).collect())
                .unwrap_or_default();
            for b in &b_files {
                assert!(
                    l0_left.contains(b),
                    "[sorted={sorted}] B's L0 file left the map: {}",
                    b.display()
                );
                assert!(
                    b.exists(),
                    "[sorted={sorted}] B's L0 file was deleted: {}",
                    b.display()
                );
            }
            let l1 = map.get(&1).cloned().unwrap_or_default();
            assert!(
                !l1.is_empty(),
                "[sorted={sorted}] positive control: A's L1 written"
            );
            for f in &l1 {
                assert!(
                    super::owns_sstable(&dir_a, &f.path, &compactor.factory),
                    "[sorted={sorted}] an output landed outside A's directory: {}",
                    f.path.display()
                );
                for r in compactor
                    .read_sstable(&f.path)
                    .await
                    .unwrap_or_else(|e| panic!("read: {e}"))
                {
                    assert!(
                        r.oid.starts_with('a'),
                        "[sorted={sorted}] B's record '{}' was moved into A's L1",
                        r.oid
                    );
                }
            }
            drop(map);
            std::mem::forget(tmp);
        }
    }

    #[tokio::test]
    async fn owns_sstable_matches_rediscovered_files_in_every_data_dir_form() {
        let factory = FilesystemFactory::create(Default::default()).await.unwrap();
        // #2530 review HIGH-1: rediscovered SSTables come back as absolute
        // `file://` URLs, whatever form the collection's data_dir was written
        // in. The default storage URL is the RELATIVE `file://./data`.
        use std::path::{Path, PathBuf};
        let cwd = std::env::current_dir().unwrap_or_else(|e| panic!("cwd: {e}"));
        let abs = cwd.join("rel_data").join("c1");
        let discovered = PathBuf::from(format!("file://{}/L0_x.helix", abs.display()));
        for data_dir in [
            "file://./rel_data/c1".to_string(),
            "./rel_data/c1".to_string(),
            "rel_data/c1".to_string(),
            format!("file://{}", abs.display()),
            format!("file://{}/", abs.display()),
            abs.display().to_string(),
        ] {
            assert!(
                super::owns_sstable(Path::new(&data_dir), &discovered, &factory),
                "data_dir {data_dir} must own {}",
                discovered.display()
            );
        }
        // Flushed form (built from the raw data_dir) still matches.
        let raw = Path::new("file://./rel_data/c1");
        assert!(super::owns_sstable(raw, &raw.join("L0_y.helix"), &factory));
        // Still exact: another collection is never owned.
        assert!(!super::owns_sstable(
            Path::new("file://./rel_data/c1"),
            &PathBuf::from(format!(
                "file://{}/L0_x.helix",
                cwd.join("rel_data").join("c10").display()
            )),
            &factory
        ));
        // Azure aliases resolve to the one flat Blob backend.
        assert!(super::owns_sstable(
            Path::new("adls://cont/t/ns/c1/data"),
            Path::new("az://cont/t/ns/c1/data/L0_z.helix"),
            &factory
        ));
        // GCS: `gcs://` is registered alongside `gs://`, and listing returns `gs://`.
        assert!(super::owns_sstable(
            Path::new("gcs://bucket/t/ns/c1/data"),
            Path::new("gs://bucket/t/ns/c1/data/L0_z.helix"),
            &factory
        ));
    }

    #[tokio::test]
    async fn segment_listing_only_treats_an_absent_local_directory_as_empty() -> Result<()> {
        use crate::storage::persistence::filesystem::FilesystemConfig;

        let root = tempfile::tempdir()?;
        let data_path = root.path().join("data");
        let data_url = format!("file://{}", data_path.display());
        let factory = FilesystemFactory::create(FilesystemConfig::default()).await?;
        let filesystem = factory.get_filesystem(&data_url)?;
        let entries =
            super::super::HelixEngine::list_segment_directory(filesystem.as_ref(), &data_url)
                .await?;
        assert!(entries.is_empty());

        tokio::fs::write(&data_path, b"not a directory").await?;
        assert!(
            super::super::HelixEngine::list_segment_directory(filesystem.as_ref(), &data_url)
                .await
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_second_missing_helix_segment_remains_an_error() {
        use crate::storage::persistence::filesystem::FilesystemError;

        let mut attempts = Vec::new();
        let result = super::super::HelixEngine::retry_after_missing_segment(|refresh| {
            attempts.push(refresh);
            async move {
                Err::<(), _>(
                    FilesystemError::NotFound(if refresh {
                        "replacement.helix".into()
                    } else {
                        "source.helix".into()
                    })
                    .into(),
                )
            }
        })
        .await;
        let error = result.expect_err("a failed retry must reach the caller");
        assert_eq!(attempts, [false, true]);
        assert!(matches!(
            error.downcast_ref::<FilesystemError>(),
            Some(FilesystemError::NotFound(path)) if path == "replacement.helix"
        ));
    }

    #[tokio::test]
    async fn explicit_compaction_discovers_l0_after_shared_engine_restart() -> Result<()> {
        use crate::core::search::SearchMode;
        use crate::proto::proximadb_v1::{Collection, StorageAssignment};
        use crate::storage::traits::{
            CompactionParameters, StorageQueryContext, UnifiedStorageFormat,
        };
        use proximadb_search_types::search_params::SearchParams;

        let root = tempfile::tempdir()?;
        let data = root.path().join("cold").join("data");
        let sibling = root.path().join("cold-old").join("data");
        tokio::fs::create_dir_all(&data).await?;
        tokio::fs::create_dir_all(&sibling).await?;
        let (_, filesystem) = compactor_in(&data).await;
        let record = VectorRecord {
            id: "record".into(),
            vector: vec![1.0, 2.0],
            timestamp: Some(500),
            updated_at: Some(500),
            version: Some(1),
            ..Default::default()
        };
        let first = l0_file(
            &filesystem,
            &data,
            "L0_first.helix",
            std::slice::from_ref(&record),
            false,
        )
        .await;
        let second = l0_file(
            &filesystem,
            &data,
            "L0_second.helix",
            std::slice::from_ref(&record),
            false,
        )
        .await;
        let first_copy =
            super::super::readers::read_sstable_records(filesystem.as_ref(), &first.path).await?;
        let second_copy =
            super::super::readers::read_sstable_records(filesystem.as_ref(), &second.path).await?;
        assert_eq!(first_copy.len(), 1);
        assert_eq!(second_copy.len(), 1);
        assert_eq!(first_copy[0].version_key(), second_copy[0].version_key());
        let prior_l1 = l0_file(
            &filesystem,
            &data,
            "L1_existing.helix",
            &[VectorRecord {
                id: "previous".into(),
                vector: vec![-1.0, -2.0],
                ..record.clone()
            }],
            false,
        )
        .await;
        let other = l0_file(&filesystem, &sibling, "L0_other.helix", &[record], false).await;

        let engine = super::super::HelixEngine::new_with_orchestrator_and_filesystem(
            "shared".into(),
            HelixConfig {
                level0_file_num_compaction_trigger: 2,
                ..HelixConfig::default()
            },
            root.path().join("empty-engine-root"),
            None,
            None,
            None,
            None,
        )
        .await?;
        let params = CompactionParameters {
            collection_id: Some("cold".into()),
            collection_config: Some(Collection {
                id: "cold".into(),
                storage_assignment: Some(StorageAssignment {
                    base_location: root.path().display().to_string(),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };

        for (query, segment) in [(1, &first), (2, &prior_l1), (3, &other)] {
            engine
                .query_optimizer
                .record_execution(
                    query,
                    None,
                    Vec::new(),
                    vec![format!("file://{}", segment.path.display())],
                    25,
                )
                .await;
            assert!(
                engine
                    .query_optimizer
                    .optimize_query(query, None)
                    .await
                    .cached_result
                    .is_some()
            );
        }

        let ctx = StorageQueryContext::new(
            Arc::new(SearchParams {
                search_mode: SearchMode::Exact,
                top_k: Some(2),
                ..SearchParams::single_vector(vec![1.0, 2.0])
            }),
            Arc::new(
                params
                    .collection_config
                    .clone()
                    .expect("test collection config"),
            ),
        );
        // Two published segments can carry the same nearest logical copy.
        // Both neighbors must fit into the engine's top two before retirement.
        let hits = engine.search_vectors_unified(&ctx).await?;
        assert_eq!(
            hits.iter()
                .map(|record| record.id.as_str())
                .collect::<Vec<_>>(),
            ["record", "previous"]
        );

        let result = engine.do_compact(&params).await?;
        assert_eq!(result.input_files, Some(2));
        assert!(!first.path.exists());
        assert!(!second.path.exists());
        assert!(other.path.exists());
        assert!(prior_l1.path.exists());
        for (query, should_remain_cached) in [(1, false), (2, true), (3, true)] {
            assert_eq!(
                engine
                    .query_optimizer
                    .optimize_query(query, None)
                    .await
                    .cached_result
                    .is_some(),
                should_remain_cached,
                "cache state for query {query}"
            );
        }
        let hits = engine.search_vectors_unified(&ctx).await?;
        assert!(hits.iter().any(|record| record.id == "previous"));
        assert!(hits.iter().any(|record| record.id == "record"));
        assert!(std::fs::read_dir(&data)?.any(|entry| {
            entry.is_ok_and(|entry| entry.file_name().to_string_lossy().starts_with("L1_"))
        }));
        Ok(())
    }

    #[tokio::test]
    async fn helix_readers_rediscover_after_compaction_retires_a_listed_source() -> Result<()> {
        use crate::core::search::SearchMode;
        use crate::proto::proximadb_v1::{Collection, StorageAssignment};
        use crate::storage::persistence::filesystem::{DirEntry, FilesystemConfig, FsResult};
        use crate::storage::traits::{StorageQueryContext, UnifiedStorageFormat};
        use proximadb_search_types::search_params::SearchParams;
        use std::sync::atomic::{AtomicUsize, Ordering};

        enum Reader {
            FullScan,
            Lookup,
            Search(SearchMode),
        }

        #[derive(Debug)]
        struct RetireDuringRead {
            inner: Arc<dyn FileSystem>,
            data_url: String,
            source: PathBuf,
            replacement: PathBuf,
            listings: Arc<AtomicUsize>,
            retire_on_list: bool,
            source_ranges: AtomicUsize,
            replacement_ranges: Arc<AtomicUsize>,
            replacement_heads: Arc<AtomicUsize>,
        }

        proximadb_storage_filesystem_types::forward_filesystem_impl! {
            impl FileSystem for RetireDuringRead => inner;
            forward [
                write, append, delete, exists, create_dir,
                create_dir_all, filesystem_type, sync, sync_file, sync_data, open_file,
            ];
            {
                fn as_any(&self) -> &dyn std::any::Any {
                    self
                }

                async fn metadata(&self, path: &str) -> FsResult<crate::storage::persistence::filesystem::FileMetadata> {
                    if path.ends_with("/L1_replacement.helix") {
                        self.replacement_heads.fetch_add(1, Ordering::Relaxed);
                    }
                    self.inner.metadata(path).await
                }

                async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
                    self.inner.read(path).await
                }

                async fn read_range(&self, path: &str, offset: u64, length: u64) -> FsResult<Vec<u8>> {
                    let data = self.inner.read_range(path, offset, length).await?;
                    if path.ends_with("/L1_replacement.helix") {
                        self.replacement_ranges.fetch_add(1, Ordering::Relaxed);
                    }
                    // A search reads the footer and then the header.
                    // Retire the source before it can read the data block.
                    if !self.retire_on_list
                        && path.ends_with("/L0_source.helix")
                        && self.source_ranges.fetch_add(1, Ordering::Relaxed) == 1
                    {
                        tokio::fs::rename(&self.source, &self.replacement).await?;
                    }
                    Ok(data)
                }

                async fn list(&self, path: &str) -> FsResult<Vec<DirEntry>> {
                    let entries = self.inner.list(path).await?;
                    if path == self.data_url
                        && self.listings.fetch_add(1, Ordering::Relaxed) == 0
                        && self.retire_on_list
                    {
                        tokio::fs::rename(&self.source, &self.replacement).await?;
                    }
                    Ok(entries)
                }
            }
        }

        for reader in [
            Reader::FullScan,
            Reader::Lookup,
            Reader::Search(SearchMode::Exact),
            Reader::Search(SearchMode::approximate()),
        ] {
            let root = tempfile::tempdir()?;
            let data = root.path().join("test_collection/data");
            tokio::fs::create_dir_all(&data).await?;
            let base_url = format!("file://{}", root.path().display());
            let data_url = format!("{base_url}/test_collection/data");
            let source = data.join("L0_source.helix");
            let replacement = data.join("L1_replacement.helix");
            let listings = Arc::new(AtomicUsize::new(0));
            let replacement_ranges = Arc::new(AtomicUsize::new(0));
            let replacement_heads = Arc::new(AtomicUsize::new(0));
            let searches = matches!(reader, Reader::Search(_));
            let mut factory = FilesystemFactory::create(FilesystemConfig::default()).await?;
            let (_, fs) = compactor_in(&data).await;
            let record = vrec("retained", 500, 1, None, true);
            l0_file(
                &fs,
                &data,
                "L0_source.helix",
                std::slice::from_ref(&record),
                false,
            )
            .await;

            factory.wrap_test_backend("file", |inner| {
                Arc::new(RetireDuringRead {
                    inner,
                    data_url: data_url.clone(),
                    source,
                    replacement,
                    listings: listings.clone(),
                    retire_on_list: !matches!(reader, Reader::Search(_)),
                    source_ranges: AtomicUsize::new(0),
                    replacement_ranges: replacement_ranges.clone(),
                    replacement_heads: replacement_heads.clone(),
                })
            });
            let engine = super::super::HelixEngine::new_with_orchestrator_and_filesystem(
                "test_collection".to_string(),
                HelixConfig {
                    parallel_search_enabled: true,
                    parallel_search_threshold: 1,
                    ..HelixConfig::default()
                },
                root.path().join("engine"),
                None,
                None,
                Some(Arc::new(factory)),
                None,
            )
            .await?;

            match reader {
                Reader::Search(mode) => {
                    let ctx = StorageQueryContext::new(
                        Arc::new(SearchParams {
                            search_mode: mode,
                            top_k: Some(1),
                            ..SearchParams::single_vector(record.vector)
                        }),
                        Arc::new(Collection {
                            id: "test_collection".to_string(),
                            storage_assignment: Some(StorageAssignment {
                                base_location: base_url,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }),
                    );
                    let rows = engine.search_vectors_unified(&ctx).await?;
                    assert_eq!(rows.len(), 1);
                    assert_eq!(rows[0].id, "retained");
                }
                Reader::Lookup => {
                    let row = engine
                        .vector_by_id("test_collection", &base_url, "retained")
                        .await?;
                    assert_eq!(
                        row.as_ref().map(|record| record.oid.as_str()),
                        Some("retained")
                    );
                }
                Reader::FullScan => {
                    let rows = engine
                        .read_all_records("test_collection", Some(&data_url))
                        .await?;
                    assert_eq!(rows.len(), 1);
                    assert_eq!(rows[0].oid, "retained");
                }
            }
            assert_eq!(listings.load(Ordering::Relaxed), 2);
            if searches {
                assert_eq!(replacement_heads.load(Ordering::Relaxed), 1);
                assert_eq!(
                    replacement_ranges.load(Ordering::Relaxed),
                    3,
                    "a search reads the footer, header, and block once"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn ownership_matches_local_root_and_preserves_object_key_bytes() -> Result<()> {
        use crate::storage::persistence::filesystem::{FilesystemConfig, local::LocalConfig};
        let root = tempfile::tempdir()?;
        let factory = FilesystemFactory::create(FilesystemConfig {
            local: Some(LocalConfig {
                root_dir: Some(root.path().to_path_buf()),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await?;

        let rooted = root.path().join("c").join("L0.helix");
        assert!(owns_sstable(Path::new("c"), &rooted, &factory));
        let listed = PathBuf::from(format!("file://{}", rooted.display()));
        assert!(owns_sstable(Path::new("c"), &listed, &factory));
        assert!(!owns_sstable(Path::new("file://c"), &rooted, &factory));
        #[cfg(unix)]
        assert!(owns_sstable(
            Path::new("/"),
            Path::new("file:///L0.helix"),
            &factory
        ));

        let with_slash = Path::new("gs://bucket/a//c/L0.helix");
        assert_eq!(
            sstable_path(Path::new("gs://bucket/a//c/"), "L0.helix").to_str(),
            with_slash.to_str(),
        );
        let with_dot = Path::new("gs://bucket/a/./c/L0.helix");
        let plain = Path::new("gs://bucket/a/c/L0.helix");
        assert!(owns_sstable(
            Path::new("gcs://bucket/a//c"),
            with_slash,
            &factory
        ));
        assert!(!owns_sstable(
            Path::new("gcs://bucket/a/c"),
            with_slash,
            &factory
        ));
        assert!(!owns_sstable(
            Path::new("gs://bucket/a/c"),
            with_dot,
            &factory
        ));
        assert_ne!(
            canonical_location(with_slash, &factory),
            canonical_location(plain, &factory)
        );
        assert_ne!(
            collection_scope(with_dot, &factory),
            collection_scope(plain, &factory)
        );
        assert!(owns_sstable(
            Path::new("gs://bucket/d//"),
            Path::new("gs://bucket/d//L0.helix"),
            &factory
        ));
        assert!(!owns_sstable(
            Path::new("gs://bucket/d/"),
            Path::new("gs://bucket/d//L0.helix"),
            &factory
        ));
        for (uri, listed) in [
            ("s3://bucket/a//b%q", "s3://bucket/a/b%25q/L0.helix"),
            ("adls://bucket/a//b%q", "az://bucket/a/b%25q/L0.helix"),
        ] {
            let directory = Path::new(uri);
            let path = discovered_sstable_path(directory, Path::new(listed), &factory)
                .expect("listing must round-trip through the encoded backend");
            assert_eq!(path, sstable_path(directory, "L0.helix"));
            assert!(owns_sstable(directory, &path, &factory));
            assert!(
                discovered_sstable_path(
                    directory,
                    Path::new(&listed.replace("b%25q", "b%2525q")),
                    &factory,
                )
                .is_none()
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn l0_trigger_counts_only_the_collections_own_files_in_any_form() {
        let factory = FilesystemFactory::create(Default::default()).await.unwrap();
        // Round review MEDIUM-1 (M3): the trigger must count only this
        // collection, including its rediscovered (URL-form) files.
        let meta = |p: &str| SStableMetadata {
            path: PathBuf::from(p),
            level: 0,
            hilbert_range: None,
            num_vectors: 0,
            size_bytes: 0,
            created_at: chrono::Utc::now(),
            blocks: Vec::new(),
            bloom_filter: None,
        };
        let dir = std::path::Path::new("/d/t1/c1");
        let mut l0 = vec![
            meta("/d/t1/c1/a.helix"),
            meta("file:///d/t1/c1/b.helix"),
            meta("/d/t1/c1/c.helix"),
        ];
        l0.extend((0..5).map(|i| meta(&format!("/d/t2/c9/{i}.helix"))));
        let levels = HashMap::from([(0_usize, l0)]);
        assert!(
            !super::l0_trigger_reached(&levels, dir, 4, &factory),
            "3 own files < 4 (others ignored)"
        );
        assert!(
            super::l0_trigger_reached(&levels, dir, 3, &factory),
            "rediscovered URL form counts"
        );
    }

    #[tokio::test]
    async fn acquire_compaction_skips_or_waits_while_one_runs() {
        // MEDIUM-1 (M4/M6): one compaction per collection at a time.
        let guard = Arc::new(tokio::sync::Mutex::new(()));
        let held = super::acquire_compaction(guard.clone(), true)
            .await
            .unwrap_or_else(|| panic!("first acquire"));
        assert!(
            super::acquire_compaction(guard.clone(), false)
                .await
                .is_none(),
            "flush-triggered compaction must skip while one runs"
        );
        let waiter = tokio::spawn(super::acquire_compaction(guard.clone(), true));
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished(), "explicit compaction must wait");
        drop(held);
        assert!(
            waiter
                .await
                .unwrap_or_else(|e| panic!("join: {e}"))
                .is_some()
        );
    }

    #[test]
    fn engine_sites_use_the_scoped_trigger_and_the_guard() {
        // Structural: both compaction entry points go through the guard (skip
        // for flush, wait for do_compact) and the scoped trigger. The flush
        // path spawns through `spawn_l0_to_l1`, which takes the skip guard.
        let engine = include_str!("mod.rs");
        let engine = engine.split("#[cfg(test)]").next().unwrap_or(engine);
        let this = include_str!("compaction.rs");
        let spawned = this
            .split("pub(super) fn spawn_l0_to_l1(")
            .nth(1)
            .and_then(|rest| rest.split("\n}\n").next())
            .expect("spawn_l0_to_l1");
        assert!(
            engine.contains("compaction::spawn_l0_to_l1("),
            "the flush path must spawn through spawn_l0_to_l1"
        );
        assert!(
            spawned.contains("acquire_compaction(guard, false)"),
            "flush must skip"
        );
        assert!(
            spawned.contains("crate::observability::io_trace::with_collection_scope("),
            "the spawned compaction must keep the flush's owner (ADR-100 D3)"
        );
        assert!(
            engine.contains("compaction::acquire_compaction(guard, true)"),
            "do_compact must wait"
        );
        assert!(
            engine.contains("compaction::l0_trigger_reached("),
            "per-collection trigger"
        );
        // The restart test verifies optimizer invalidation against real files.
        assert!(
            engine
                .contains("compaction::owns_sstable(data_dir, &f.path, &self.filesystem_factory)"),
            "the size-ratio trigger must count only this collection's files"
        );
    }

    #[tokio::test]
    async fn one_file_registered_under_two_spellings_compacts_once() {
        // #2530 review r2, M-2 probe B: the level map can hold one SSTable as
        // both its raw path and its rediscovered `file://` URL. Compaction must
        // use it once, write its records once, and drop every spelling.
        for sorted in [true, false] {
            let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
            let dir = tmp.path().join("coll");
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
            let (compactor, fs) = compactor_in(&dir).await;
            let g0 = l0_file(&fs, &dir, "g0.helix", &pads("g0", 4), sorted).await;
            let mut g0_url = g0.clone();
            g0_url.path = PathBuf::from(format!("file://{}", g0.path.display()));
            let mut l0 = vec![g0, g0_url];
            for i in 1..4 {
                l0.push(
                    l0_file(
                        &fs,
                        &dir,
                        &format!("g{i}.helix"),
                        &pads(&format!("g{i}"), 4),
                        sorted,
                    )
                    .await,
                );
            }
            let levels = Arc::new(RwLock::new(HashMap::from([(0_usize, l0)])));
            compactor
                .compact_l0_to_l1(levels.clone())
                .await
                .unwrap_or_else(|e| panic!("[sorted={sorted}] compaction must not fail: {e}"));
            let map = levels.read().await;
            assert!(
                map.get(&0).is_none_or(|v| v.is_empty()),
                "[sorted={sorted}] every spelling of every consumed L0 file must leave the map"
            );
            let mut ids = Vec::new();
            for f in map.get(&1).cloned().unwrap_or_default() {
                for r in compactor
                    .read_sstable(&f.path)
                    .await
                    .unwrap_or_else(|e| panic!("read: {e}"))
                {
                    ids.push(r.oid);
                }
            }
            let unique: std::collections::HashSet<_> = ids.iter().cloned().collect();
            assert_eq!(
                ids.len(),
                unique.len(),
                "[sorted={sorted}] a record was written twice"
            );
            assert_eq!(
                ids.len(),
                16,
                "[sorted={sorted}] all 4 files x 4 records, once each"
            );
            drop(map);
            std::mem::forget(tmp);
        }
    }

    #[tokio::test]
    async fn mixed_spellings_of_one_collection_resolve_as_one_scope() {
        // #2530 review r2, M-2 probe A: v1 (live) under the raw path and a newer
        // expired v2 under the URL spelling are the SAME collection: only the
        // dead winner may survive.
        let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let dir = tmp.path().join("coll");
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
        let (compactor, fs) = compactor_in(&dir).await;
        let f0 = l0_file(
            &fs,
            &dir,
            "f0.helix",
            &[vrec("victim", 1_000, 1, None, true)],
            false,
        )
        .await;
        let f1 = l0_file(
            &fs,
            &dir,
            "f1.helix",
            &[vrec("victim", 2_000, 2, Some(1), true)],
            false,
        )
        .await;
        let f1_url = PathBuf::from(format!("file://{}", f1.path.display()));
        let (out, dead) = compactor
            .read_sstables_resolved(&[&f0.path, &f1_url])
            .await
            .unwrap_or_else(|e| panic!("resolve: {e}"));
        let victims: Vec<usize> = out
            .iter()
            .enumerate()
            .filter(|(_, r)| r.id == "victim")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(victims.len(), 1, "one collection, one newest copy");
        assert!(
            dead[victims[0]],
            "the survivor is the dead newest copy, not v1"
        );
        std::mem::forget(tmp);
    }
}
