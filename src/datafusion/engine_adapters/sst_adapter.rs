//! # SST Engine TableProvider Adapter
//!
//! Implements `ProximaTableProvider` and `SplitReader` for the SST (Sorted String Table)
//! storage engine. SST is optimized for write-heavy workloads with real-time queries.
//!
//! ## Key Features
//!
//! - **Block-based splits**: Each SST file is divided into blocks for parallel reading
//! - **Bloom filter support**: Membership testing for ID-based predicates
//! - **Three-stage filtering**: Bloom -> Zone maps -> Full scan
//! - **Predicate pushdown**: Supports basic comparison predicates
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────────┐
//! │                         SST TABLE PROVIDER                                   │
//! │  ┌───────────────────────────────────────────────────────────────────────┐  │
//! │  │  SstTableProvider                                                      │  │
//! │  │  - Maps SST files to FileSplit (block granularity)                    │  │
//! │  │  - Provides bloom filter statistics for pruning                        │  │
//! │  │  - Supports projection and predicate pushdown                          │  │
//! │  └───────────────────────────────────────────────────────────────────────┘  │
//! │                                      │                                       │
//! │                                      ▼                                       │
//! │  ┌───────────────────────────────────────────────────────────────────────┐  │
//! │  │  SstSplitReader                                                        │  │
//! │  │  - Reads blocks from SST files                                         │  │
//! │  │  - Applies projection pushdown (column selection)                      │  │
//! │  │  - Uses bloom filters for membership testing                           │  │
//! │  └───────────────────────────────────────────────────────────────────────┘  │
//! └─────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Usage
//!
//! ```rust,ignore
//! use proximadb::datafusion::engine_adapters::SstTableProvider;
//!
//! let provider = SstTableProvider::new(collection_info, base_path, filesystem)?;
//! ctx.register_table("vectors", Arc::new(provider))?;
//!
//! let results = ctx.sql("SELECT * FROM vectors WHERE id = 'vec_001'").await?;
//! ```

#![allow(dead_code)] // forward-scaffolding fields pending wiring

use std::collections::VecDeque;
use std::fmt::Debug;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream};
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::ExecutionPlan;
use futures::Stream;
use tracing::{debug, trace};

use crate::datafusion::proxima_scan_exec::SplitReader;
use crate::datafusion::proxima_table_provider::{
    CollectionInfo, EngineType, ProximaTableProvider, PruningStatistics,
};
use crate::storage::formats::{CacheStatus, ColumnBounds, FileSplit, StorageTier};
use crate::storage::persistence::filesystem::FilesystemFactory;

use super::common::{
    current_time_ns, project_schema, records_to_vector_batches, resolve_newest_live_records,
    vector_collection_schema,
};

// ============================================================================
// SST Table Provider
// ============================================================================

/// SST engine-specific TableProvider implementation.
///
/// Maps SST files to DataFusion's TableProvider interface, enabling SQL queries
/// on SST-backed vector collections.
#[derive(Debug)]
pub struct SstTableProvider {
    /// Collection metadata
    info: CollectionInfo,
    /// Base storage path for this collection
    base_path: String,
    /// Arrow schema for the collection
    schema: SchemaRef,
    /// Filesystem factory for file access
    filesystem_factory: Arc<FilesystemFactory>,
    /// Cached pruning statistics
    pruning_stats: Option<PruningStatistics>,
    /// Cached file list (lazily populated)
    cached_files: tokio::sync::RwLock<Option<Vec<SstFileMetadata>>>,
}

/// Metadata for an SST file
#[derive(Debug, Clone)]
struct SstFileMetadata {
    /// File path
    path: String,
    /// File size in bytes
    size_bytes: u64,
    /// Number of blocks in the file
    block_count: usize,
    /// Block size in bytes
    block_size: usize,
    /// Number of records in the file
    record_count: u64,
    /// Whether the file has a bloom filter
    has_bloom_filter: bool,
    /// Column statistics (if available)
    column_stats: std::collections::HashMap<String, ColumnBounds>,
}

impl SstTableProvider {
    /// Create a new SST table provider.
    ///
    /// # Arguments
    /// * `info` - Collection metadata
    /// * `base_path` - Base storage path for the collection
    /// * `filesystem_factory` - Factory for creating filesystem instances
    pub fn new(
        info: CollectionInfo,
        base_path: String,
        filesystem_factory: Arc<FilesystemFactory>,
    ) -> Self {
        let schema = vector_collection_schema(info.dimension);
        Self {
            info,
            base_path,
            schema,
            filesystem_factory,
            pruning_stats: None,
            cached_files: tokio::sync::RwLock::new(None),
        }
    }

    /// Create with pre-computed pruning statistics.
    pub fn with_pruning_stats(mut self, stats: PruningStatistics) -> Self {
        self.pruning_stats = Some(stats);
        self
    }

    /// Discover SST files in the collection directory.
    ///
    /// Lists all .sst files and extracts metadata from file headers/footers.
    async fn discover_files(&self) -> DFResult<Vec<SstFileMetadata>> {
        // Check cache first
        {
            let cache = self.cached_files.read().await;
            if let Some(ref files) = *cache {
                return Ok(files.clone());
            }
        }

        // Discover files from filesystem
        let filesystem = self
            .filesystem_factory
            .get_filesystem(&self.base_path)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let entries = match filesystem.list(&self.base_path).await {
            Ok(entries) => entries,
            Err(crate::storage::persistence::filesystem::FilesystemError::NotFound(_)) => {
                Vec::new()
            }
            Err(crate::storage::persistence::filesystem::FilesystemError::Io(e))
                if e.kind() == std::io::ErrorKind::NotFound =>
            {
                Vec::new()
            }
            Err(e) => return Err(DataFusionError::External(Box::new(e))),
        };

        let base = self.base_path.trim_end_matches('/');
        let mut files = Vec::new();
        for entry in entries {
            // Process published `.sst` and `.pax` segment files (skip staging files).
            let is_segment = entry.name.ends_with(".sst") || entry.name.ends_with(".pax");
            if !is_segment
                || !crate::storage::common::compaction_orchestrator::StagingDetector
                    .is_published_entry(&self.base_path, &entry)
            {
                continue;
            }

            let file_path = format!("{base}/{}", entry.name);

            let size_bytes = entry.metadata.size;
            let estimated_block_size = 64 * 1024; // 64KB default block size
            let block_count = (size_bytes as usize / estimated_block_size).max(1);

            // Estimate record count based on vector size
            let vector_size = self.info.dimension * 4; // f32 = 4 bytes
            let record_overhead = 128; // ID, metadata, timestamps
            let bytes_per_record = (vector_size + record_overhead).max(1);
            let record_count = size_bytes / bytes_per_record as u64;

            files.push(SstFileMetadata {
                path: file_path,
                size_bytes,
                block_count,
                block_size: estimated_block_size,
                record_count,
                has_bloom_filter: true, // SST engine always has bloom filters
                column_stats: std::collections::HashMap::new(),
            });
        }

        // Update cache
        {
            let mut cache = self.cached_files.write().await;
            *cache = Some(files.clone());
        }

        debug!(
            "SST: Discovered {} files for collection '{}' at {}",
            files.len(),
            self.info.name,
            self.base_path
        );

        Ok(files)
    }

    /// Generate splits from discovered files.
    ///
    /// Emits one segment-level split per SST/PAX file so each file is decoded
    /// once via the canonical segment reader (PAX / ProximaBlock / Parquet)
    /// without duplicating rows across synthetic byte-offset slices.
    async fn generate_splits_from_files(
        &self,
        files: &[SstFileMetadata],
        _filters: &[Expr],
    ) -> DFResult<Vec<FileSplit>> {
        let mut splits = Vec::with_capacity(files.len());

        for file in files {
            let mut split =
                FileSplit::new_block(file.path.clone(), 0, 0, file.size_bytes, file.record_count)
                    .with_object_size(file.size_bytes);

            // Copy column statistics if available
            if !file.column_stats.is_empty() {
                split.statistics.column_stats = file.column_stats.clone();
            }

            // Set cache status based on storage tier
            split.locality.storage_tier = StorageTier::Hot;
            split.locality.cache_status = CacheStatus::Unknown;

            splits.push(split);
        }

        trace!(
            "SST: Generated {} splits from {} files for collection '{}'",
            splits.len(),
            files.len(),
            self.info.name
        );

        Ok(splits)
    }
}

#[async_trait]
impl TableProvider for SstTableProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        // Validate projection indices upfront even when the collection has no segments.
        let _ = project_schema(&self.schema, projection)?;

        // Discover all published segment files and execute a single collection-wide
        // MVCC-merged split so newer tombstones/updates in one segment always
        // supersede older copies in other segments (Core Directives #16a/#16d).
        let files = self.discover_files().await?;
        let (splits, reader) = if files.is_empty() {
            (
                Vec::new(),
                Arc::new(SstSplitReader::new(
                    self.schema.clone(),
                    self.filesystem_factory.clone(),
                    self.info.dimension,
                )),
            )
        } else {
            let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
            let total_records: u64 = files.iter().map(|f| f.record_count).sum();
            let file_paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
            let merged_split =
                FileSplit::new_block(self.base_path.clone(), 0, 0, total_bytes, total_records)
                    .with_object_size(total_bytes);
            (
                vec![merged_split],
                Arc::new(SstSplitReader::for_collection_files(
                    self.schema.clone(),
                    self.filesystem_factory.clone(),
                    self.info.dimension,
                    file_paths,
                )),
            )
        };

        super::build_scan_exec(
            self.schema.clone(),
            self.info.name.clone(),
            splits,
            reader,
            projection,
            filters,
            limit,
        )
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DFResult<Vec<TableProviderFilterPushDown>> {
        // SST supports filter pushdown for:
        // - Equality predicates (via bloom filter)
        // - Range predicates on numeric columns (via zone maps)
        // - ID-based lookups (via bloom filter)

        let pushdown_support = filters
            .iter()
            .map(|_filter| {
                // For now, mark all filters as "inexact" - they help with pruning
                // but still need to be evaluated on results
                TableProviderFilterPushDown::Inexact
            })
            .collect();

        Ok(pushdown_support)
    }
}

#[async_trait]
impl ProximaTableProvider for SstTableProvider {
    fn engine_type(&self) -> EngineType {
        EngineType::Sst
    }

    fn collection_info(&self) -> &CollectionInfo {
        &self.info
    }

    async fn get_splits(&self, filters: &[Expr]) -> DFResult<Vec<FileSplit>> {
        let files = self.discover_files().await?;
        self.generate_splits_from_files(&files, filters).await
    }

    fn pruning_stats(&self) -> Option<PruningStatistics> {
        self.pruning_stats.clone()
    }
}

// ============================================================================
// SST Split Reader
// ============================================================================

/// Split reader for SST files.
///
/// Reads individual blocks from SST files and returns RecordBatch streams.
#[derive(Debug)]
pub struct SstSplitReader {
    /// Arrow schema for records
    schema: SchemaRef,
    /// Filesystem factory
    filesystem_factory: Arc<FilesystemFactory>,
    /// Vector dimension (for validation)
    dimension: usize,
    /// When set, `read_split` decodes all listed segments and resolves MVCC
    /// newest-version-per-`oid` across the entire collection before dead-record
    /// filtering. When `None`, reads only `split.file_path` (still MVCC-merged).
    collection_files: Option<Vec<String>>,
}

impl SstSplitReader {
    /// Create a new SST split reader for single-split reads.
    pub fn new(
        schema: SchemaRef,
        filesystem_factory: Arc<FilesystemFactory>,
        dimension: usize,
    ) -> Self {
        Self {
            schema,
            filesystem_factory,
            dimension,
            collection_files: None,
        }
    }

    /// Create an SST split reader that merges MVCC versions across all `files`
    /// in the collection before applying dead-record filtering.
    pub fn for_collection_files(
        schema: SchemaRef,
        filesystem_factory: Arc<FilesystemFactory>,
        dimension: usize,
        files: Vec<String>,
    ) -> Self {
        Self {
            schema,
            filesystem_factory,
            dimension,
            collection_files: Some(files),
        }
    }
}

#[async_trait]
impl SplitReader for SstSplitReader {
    async fn read_split(
        &self,
        split: &FileSplit,
        projection: Option<&[usize]>,
        batch_size: usize,
    ) -> DFResult<SendableRecordBatchStream> {
        debug!(
            "SST: Reading split {} (path={}, offset={}, length={}, records={:?})",
            split.split_id, split.file_path, split.offset, split.length, split.statistics.row_count
        );

        let output_schema = project_schema(&self.schema, projection)?;

        let paths: Vec<&str> = match &self.collection_files {
            Some(files) => files.iter().map(String::as_str).collect(),
            None => vec![split.file_path.as_str()],
        };

        let mut all_records = Vec::new();
        for path in paths {
            let bytes = self
                .filesystem_factory
                .read_resident(path)
                .await
                .map_err(|e| {
                    DataFusionError::Execution(format!("SST split read of '{path}' failed: {e}"))
                })?;

            let records = crate::storage::engines::sst::segment_format::read_segment_records(
                &bytes,
                &[],
                &[],
                None,
            )
            .map_err(|e| {
                DataFusionError::Execution(format!("SST segment decode of '{path}' failed: {e}"))
            })?;
            all_records.extend(records);
        }

        let now_ns = current_time_ns();
        let live_records = resolve_newest_live_records(all_records, now_ns);
        let batches = records_to_vector_batches(
            &live_records,
            &self.schema,
            self.dimension,
            projection,
            batch_size,
            now_ns,
        )?;

        let stream = SstBlockStream::from_batches(output_schema, split.clone(), batches);
        Ok(Box::pin(stream))
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn engine_type(&self) -> EngineType {
        EngineType::Sst
    }

    fn supports_filter_pushdown(&self) -> bool {
        true // SST supports bloom filter-based pushdown
    }

    fn supports_projection_pushdown(&self) -> bool {
        true // SST supports column projection
    }
}

// ============================================================================
// SST Block Stream
// ============================================================================

/// RecordBatch stream for reading decoded SST/PAX segment batches.
pub struct SstBlockStream {
    /// Output schema (after projection)
    schema: SchemaRef,
    /// Split being read
    split: FileSplit,
    /// Pending decoded batches to yield
    batches: VecDeque<RecordBatch>,
    /// Records yielded so far
    records_yielded: u64,
}

impl SstBlockStream {
    fn from_batches(schema: SchemaRef, split: FileSplit, batches: VecDeque<RecordBatch>) -> Self {
        Self {
            schema,
            split,
            batches,
            records_yielded: 0,
        }
    }
}

impl Stream for SstBlockStream {
    type Item = DFResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(batch) = self.batches.pop_front() {
            self.records_yielded += batch.num_rows() as u64;
            return Poll::Ready(Some(Ok(batch)));
        }

        trace!(
            "SST: Stream finished for split {} (yielded {} records)",
            self.split.split_id, self.records_yielded
        );

        Poll::Ready(None)
    }
}

impl RecordBatchStream for SstBlockStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_collection_info() -> CollectionInfo {
        CollectionInfo::new("test_sst_collection".to_string(), 128, EngineType::Sst)
            .with_vector_count(10000)
            .with_storage_size(1024 * 1024 * 100) // 100MB
            .with_file_count(10)
            .with_base_path("/data/test".to_string())
    }

    #[test]
    fn test_sst_table_provider_creation() {
        // Note: This test would require a mock filesystem factory
        // For now, we just verify the structure compiles correctly
        let info = test_collection_info();
        assert_eq!(info.engine_type, EngineType::Sst);
        assert_eq!(info.dimension, 128);
    }

    #[test]
    fn test_sst_file_metadata() {
        let metadata = SstFileMetadata {
            path: "/data/test/file.sst".to_string(),
            size_bytes: 1024 * 1024,
            block_count: 16,
            block_size: 64 * 1024,
            record_count: 10000,
            has_bloom_filter: true,
            column_stats: std::collections::HashMap::new(),
        };

        assert_eq!(metadata.block_count, 16);
        assert_eq!(metadata.block_size, 64 * 1024);
        assert!(metadata.has_bloom_filter);
    }

    #[test]
    fn test_sst_split_reader_creation() {
        let schema = vector_collection_schema(128);

        // Verify schema structure
        assert_eq!(schema.fields().len(), 7);
        assert_eq!(schema.field(0).name(), "id");
        assert_eq!(schema.field(1).name(), "vector");
    }

    #[test]
    fn test_collection_info_builder() {
        let info = CollectionInfo::new("test".to_string(), 768, EngineType::Sst)
            .with_vector_count(50000)
            .with_storage_size(1024 * 1024 * 500)
            .with_file_count(25);

        assert_eq!(info.vector_count, 50000);
        assert_eq!(info.storage_size_bytes, 1024 * 1024 * 500);
        assert_eq!(info.file_count, 25);
        assert_eq!(info.avg_vector_size_bytes(), 768 * 4);
    }

    #[tokio::test]
    async fn sst_table_provider_reads_real_rows_from_flushed_pax_segment() {
        use crate::storage::engines::sst::segment_format::write_pax_segment;
        use arrow_array::{Array, Int64Array, StringArray};
        use datafusion::prelude::SessionContext;
        use proximadb_block_format::VectorQuant;
        use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};

        let tmp = tempfile::tempdir().unwrap();
        let make_rec = |oid: &str, vec: Vec<f32>, tag: &str, valid_to_ns: Option<i64>| {
            let dim = vec.len() as u32;
            let mut rec = ProximaRecord {
                oid: oid.to_string(),
                tenant_id: "t1".to_string(),
                created_at_ns: 1_000,
                updated_at_ns: 2_000,
                valid_to_ns,
                record_version: 7,
                embeddings: vec![EmbeddingCell::new_fp32("default", "dense", dim, vec)],
                ..Default::default()
            };
            rec.props.insert(
                "tag".to_string(),
                ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(tag.to_string())),
            );
            rec
        };

        let records = vec![
            make_rec("v1", vec![1.0, 2.0, 3.0, 4.0], "alpha", None),
            make_rec("v2", vec![5.0, 6.0, 7.0, 8.0], "beta", None),
            // Tombstoned record must be filtered out on read.
            make_rec("v3_dead", vec![9.0, 9.0, 9.0, 9.0], "gone", Some(0)),
        ];
        write_pax_segment(
            &tmp.path().join("seg_0001.pax"),
            &records,
            "vecs",
            1,
            VectorQuant::Auto,
            None,
            None,
        )
        .unwrap();

        let fs_factory = Arc::new(FilesystemFactory::create_default().await.unwrap());
        let info = CollectionInfo::new("vecs".to_string(), 4, EngineType::Sst)
            .with_base_path(tmp.path().display().to_string());
        let provider = Arc::new(SstTableProvider::new(
            info,
            tmp.path().display().to_string(),
            fs_factory,
        ));

        let ctx = SessionContext::new();
        ctx.register_table("vecs", provider).unwrap();

        let batches = ctx
            .sql("SELECT id, version FROM vecs ORDER BY id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut ids = Vec::new();
        for batch in &batches {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..col.len() {
                ids.push(col.value(i).to_string());
            }
        }
        assert_eq!(ids, vec!["v1".to_string(), "v2".to_string()]);

        let cnt = ctx
            .sql("SELECT COUNT(*) FROM vecs")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let count_val = cnt[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(count_val, 2);
    }

    #[tokio::test]
    async fn sst_table_provider_fails_explicitly_on_corrupt_segment() {
        use datafusion::prelude::SessionContext;

        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("corrupt.sst"), b"not-a-valid-segment").unwrap();

        let fs_factory = Arc::new(FilesystemFactory::create_default().await.unwrap());
        let info = CollectionInfo::new("bad_sst".to_string(), 4, EngineType::Sst);
        let provider = Arc::new(SstTableProvider::new(
            info,
            tmp.path().display().to_string(),
            fs_factory,
        ));

        let ctx = SessionContext::new();
        ctx.register_table("bad_sst", provider).unwrap();
        let res = ctx
            .sql("SELECT id FROM bad_sst")
            .await
            .unwrap()
            .collect()
            .await;
        assert!(
            res.is_err(),
            "corrupt SST segment must fail explicitly, never return 0 rows"
        );
    }

    #[tokio::test]
    async fn sst_table_provider_cross_segment_mvcc_suppresses_tombstone_and_deduplicates_updates() {
        use crate::storage::engines::sst::segment_format::write_pax_segment;
        use arrow_array::{Array, Int64Array, StringArray};
        use datafusion::prelude::SessionContext;
        use proximadb_block_format::VectorQuant;
        use proximadb_records::{EmbeddingCell, ProximaRecord};

        let tmp = tempfile::tempdir().unwrap();
        let make_rec = |oid: &str,
                        vec: Vec<f32>,
                        version: u64,
                        updated_at_ns: i64,
                        valid_to_ns: Option<i64>| {
            let dim = vec.len() as u32;
            ProximaRecord {
                oid: oid.to_string(),
                tenant_id: "t1".to_string(),
                created_at_ns: 1_000,
                updated_at_ns,
                valid_to_ns,
                record_version: version,
                embeddings: vec![EmbeddingCell::new_fp32("default", "dense", dim, vec)],
                ..Default::default()
            }
        };

        // Older segment (L1): v1 live @ ver 1, v2 live @ ver 1.
        write_pax_segment(
            &tmp.path().join("seg_0001_old.pax"),
            &[
                make_rec("v1", vec![1.0, 0.0, 0.0, 0.0], 1, 100, None),
                make_rec("v2", vec![0.0, 1.0, 0.0, 0.0], 1, 100, None),
            ],
            "vecs_mvcc",
            1,
            VectorQuant::Auto,
            None,
            None,
        )
        .unwrap();

        // Newer segment (L0): v1 tombstoned @ ver 2, v2 updated @ ver 2.
        write_pax_segment(
            &tmp.path().join("seg_0002_new.pax"),
            &[
                make_rec("v1", vec![1.0, 0.0, 0.0, 0.0], 2, 200, Some(0)),
                make_rec("v2", vec![0.0, 0.0, 1.0, 0.0], 2, 200, None),
            ],
            "vecs_mvcc",
            1,
            VectorQuant::Auto,
            None,
            None,
        )
        .unwrap();

        let fs_factory = Arc::new(FilesystemFactory::create_default().await.unwrap());
        let info = CollectionInfo::new("vecs_mvcc".to_string(), 4, EngineType::Sst)
            .with_base_path(tmp.path().display().to_string());
        let provider = Arc::new(SstTableProvider::new(
            info,
            tmp.path().display().to_string(),
            fs_factory,
        ));

        let ctx = SessionContext::new();
        ctx.register_table("vecs_mvcc", provider).unwrap();

        let batches = ctx
            .sql("SELECT id, updated_at FROM vecs_mvcc ORDER BY id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut rows: Vec<(String, i64)> = Vec::new();
        for batch in &batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let updated_ats = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..ids.len() {
                rows.push((ids.value(i).to_string(), updated_ats.value(i)));
            }
        }
        assert_eq!(
            rows,
            vec![("v2".to_string(), 200)],
            "v1 must be suppressed by its newer tombstone and v2 must appear once at updated_at=200"
        );
    }
}
