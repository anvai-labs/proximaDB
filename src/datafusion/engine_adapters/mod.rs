//! # Engine-Specific TableProvider Adapters
//!
//! This module provides engine-specific implementations of the `ProximaTableProvider` trait
//! for SST and HELIX storage engines.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────────┐
//! │                      ENGINE ADAPTERS MODULE                                  │
//! │  ┌───────────────────────────────────────────────────────────────────────┐  │
//! │  │                    ProximaTableProvider Trait                          │  │
//! │  │  (defined in proxima_table_provider.rs)                                │  │
//! │  └───────────────────────────────────────────────────────────────────────┘  │
//! │                                    ▲                                        │
//! │         ┌────────────────────────────────────────────────────┐              │
//! │         │                   Implementations                   │              │
//! │  ┌──────┴──────┐    ┌──────────────┐    ┌────────────────┐   │              │
//! │  │ SST Adapter │    │ HELIX Adapter │                  │              │
//! │  │ Block-based │    │ Hilbert-based │    │ Parquet-based │   │              │
//! │  │ + Bloom     │    │ + Spatial     │    │ + Columnar    │   │              │
//! │  └─────────────┘    └──────────────┘    └────────────────┘   │              │
//! └─────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Design Principles
//!
//! Following SOLID principles:
//! - **S (Single Responsibility)**: Each adapter handles one engine type
//! - **O (Open/Closed)**: New engines can add adapters without modifying existing code
//! - **L (Liskov Substitution)**: All adapters are interchangeable via ProximaTableProvider
//! - **I (Interface Segregation)**: Adapters implement only required traits
//! - **D (Dependency Inversion)**: Adapters depend on abstract traits, not concrete engines
//!
//! ## Usage
//!
//! ```rust,ignore
//! use proximadb::datafusion::engine_adapters::{
//!     SstTableProvider, HelixTableProvider
//! };
//!
//! // Create SST table provider
//! let sst_provider = SstTableProvider::new(collection_info, base_path);
//!
//! // Use as DataFusion TableProvider
//! ctx.register_table("vectors", Arc::new(sst_provider))?;
//! ```

pub mod abac_table_provider;
#[cfg(unix)]
mod confined_delta_engine;
#[cfg(unix)]
mod confined_file_store;
pub mod filesystem_parquet_reader;
pub mod helix_adapter;
pub(crate) mod manifest_plan_cache;
pub mod object_store_parquet_reader;
pub mod pax_adapter;
pub mod pax_segment_locator;
pub mod pax_table_provider;
#[cfg(unix)]
pub(crate) mod pinned_delta;
pub(crate) mod pinned_external;
pub mod pinned_iceberg;
#[cfg(unix)]
pub(crate) mod pinned_ndjson;
pub mod pinned_table;
pub mod sst_adapter;
pub mod table_open_cache;

// Re-export main types for convenience
pub use abac_table_provider::{
    ABAC_PARQUET_DECLINE_MARKER, AbacTableProvider, can_lower_abac_filter_for_schema,
    lower_abac_filter_to_df_expr,
};
pub use filesystem_parquet_reader::{
    FilesystemParquetSplitReader, FilesystemParquetTable, register_parquet_path,
};
pub use helix_adapter::{HelixSplitReader, HelixTableProvider};
pub use object_store_parquet_reader::{
    ObjectStoreParquetSplitReader, ObjectStoreParquetTable, open_object_store_parquet_location,
    register_object_store_parquet_location,
};
pub use pax_adapter::PaxSplitReader;
pub use pax_segment_locator::discover_pax_segments;
pub use pax_table_provider::{PaxTableProvider, register_pax_location};
pub use sst_adapter::{SstSplitReader, SstTableProvider};

use std::sync::Arc;

use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::ExecutionPlan;

use crate::datafusion::proxima_scan_exec::{ProximaScanExec, SplitReader};
use crate::datafusion::proxima_table_provider::EngineType;
use crate::storage::formats::FileSplit;

/// Fail-explicit [`TableProvider`] for storage engines without a DataFusion
/// batch reader.
///
/// Registration and schema inspection succeed, while any scan returns
/// [`DataFusionError::Plan`] rather than silently yielding 0 rows for a
/// populated collection.
#[derive(Debug)]
pub struct UnsupportedEngineTableProvider {
    table_name: String,
    engine_type: EngineType,
    schema: SchemaRef,
}

impl UnsupportedEngineTableProvider {
    /// Construct a fail-explicit table provider for `table_name` backed by an
    /// unsupported storage engine.
    pub fn new(table_name: String, engine_type: EngineType, schema: SchemaRef) -> Self {
        Self {
            table_name,
            engine_type,
            schema,
        }
    }
}

#[async_trait]
impl TableProvider for UnsupportedEngineTableProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        _projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Err(DataFusionError::Plan(format!(
            "storage engine {:?} for collection '{}' is unsupported for embedded DataFusion scans (supported: sst, helix, parquet)",
            self.engine_type, self.table_name
        )))
    }
}

/// Shared body of the engine-adapter `TableProvider::scan` implementations
/// (SST / HELIX): feed the discovered `splits` and the per-engine
/// `reader` into the `ProximaScanExec` builder seam (ADR-052).
///
/// The engine-specific part — constructing the `SplitReader` — stays at the
/// call site; everything from `.schema(...)` to `.build()` is identical
/// across adapters.
pub(crate) fn build_scan_exec(
    schema: SchemaRef,
    collection_name: String,
    splits: Vec<FileSplit>,
    reader: Arc<dyn SplitReader>,
    projection: Option<&[usize]>,
    filters: &[Expr],
    limit: Option<usize>,
) -> DFResult<Arc<dyn ExecutionPlan>> {
    let exec = ProximaScanExec::builder()
        .schema(schema)
        .splits(splits)
        .reader(reader)
        .projection(projection.map(<[usize]>::to_vec))
        .filters(filters.to_vec())
        .limit(limit)
        .collection_name(collection_name)
        .batch_size(8192)
        .build()?;

    Ok(Arc::new(exec))
}

/// Common schema/utility helpers shared across the engine adapters.
pub mod common {
    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use std::sync::Arc;

    /// Standard vector collection schema used across all engines.
    ///
    /// This schema matches ProximaDB's VectorRecord structure:
    /// - id: UTF8 (primary key)
    /// - vector: FixedSizeList<Float32> (embedding)
    /// - metadata: Map<UTF8, UTF8> (JSON-encoded metadata)
    /// - timestamp: Int64 (creation time)
    /// - updated_at: Int64 (last update time, optional)
    /// - expires_at: Int64 (TTL expiry, optional)
    /// - version: Int64 (MVCC version, optional)
    pub fn vector_collection_schema(dimension: usize) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    dimension as i32,
                ),
                false,
            ),
            Field::new(
                "metadata",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                Field::new("key", DataType::Utf8, false),
                                Field::new("value", DataType::Utf8, true),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false, // keys_sorted
                ),
                true,
            ),
            Field::new("timestamp", DataType::Int64, true),
            Field::new("updated_at", DataType::Int64, true),
            Field::new("expires_at", DataType::Int64, true),
            Field::new("version", DataType::Int64, true),
        ]))
    }

    /// Simplified flat schema for basic vector operations.
    ///
    /// Used when full metadata mapping is not needed:
    /// - id: UTF8
    /// - vector: FixedSizeBinary (raw bytes)
    /// - metadata: UTF8 (JSON string)
    pub fn flat_vector_schema(dimension: usize) -> SchemaRef {
        // FixedSizeBinary size = dimension * 4 (f32 = 4 bytes)
        let vector_bytes = dimension * 4;
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(
                "vector",
                DataType::FixedSizeBinary(vector_bytes as i32),
                false,
            ),
            Field::new("metadata", DataType::Utf8, true),
        ]))
    }

    /// Calculate estimated storage size for a vector record.
    ///
    /// Returns bytes estimate including:
    /// - ID: average 32 bytes
    /// - Vector: dimension * 4 bytes (f32)
    /// - Metadata: average 256 bytes
    /// - Timestamps/version: 32 bytes
    pub fn estimate_record_size(dimension: usize) -> usize {
        32 + (dimension * 4) + 256 + 32
    }

    /// Current wall-clock time in nanoseconds since Unix epoch for dead-record
    /// TTL checks (`ProximaRecord::is_dead`).
    pub fn current_time_ns() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
            .unwrap_or(0)
    }

    /// Project an Arrow schema by optional column indices, failing closed on
    /// out-of-bounds indices rather than silently dropping them.
    pub fn project_schema(
        schema: &SchemaRef,
        projection: Option<&[usize]>,
    ) -> datafusion::error::Result<SchemaRef> {
        match projection {
            Some(proj) => Ok(Arc::new(schema.project(proj)?)),
            None => Ok(schema.clone()),
        }
    }

    /// Resolve MVCC newest-version-per-`oid` across decoded segment records
    /// using the canonical `ProximaRecord::version_key().supersedes()` order,
    /// and ONLY THEN filter dead/expired records (`!r.is_dead(now_ns)`).
    ///
    /// Enforces Core Directives #16a and #16d: a newer tombstone in any segment
    /// suppresses an older live copy in the same or another segment, and an
    /// updated `oid` across segments is emitted once (newest version only).
    pub fn resolve_newest_live_records(
        records: Vec<proximadb_records::ProximaRecord>,
        now_ns: i64,
    ) -> Vec<proximadb_records::ProximaRecord> {
        let mut newest_by_oid: std::collections::HashMap<String, proximadb_records::ProximaRecord> =
            std::collections::HashMap::with_capacity(records.len());
        for rec in records {
            match newest_by_oid.entry(rec.oid.clone()) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(rec);
                }
                std::collections::hash_map::Entry::Occupied(mut slot) => {
                    if rec.version_key().supersedes(&slot.get().version_key()) {
                        slot.insert(rec);
                    }
                }
            }
        }
        newest_by_oid
            .into_values()
            .filter(|r| !r.is_dead(now_ns))
            .collect()
    }

    /// Convert decoded [`proximadb_records::ProximaRecord`]s into Arrow
    /// [`arrow_array::RecordBatch`]es conforming to [`vector_collection_schema`],
    /// validating `projection` upfront, filtering dead/expired records
    /// (`ProximaRecord::is_dead`), and applying column projection and batch chunking.
    pub fn records_to_vector_batches(
        records: &[proximadb_records::ProximaRecord],
        full_schema: &SchemaRef,
        dimension: usize,
        projection: Option<&[usize]>,
        batch_size: usize,
        now_ns: i64,
    ) -> datafusion::error::Result<std::collections::VecDeque<arrow_array::RecordBatch>> {
        use arrow_array::builder::{MapBuilder, MapFieldNames, StringBuilder};
        use arrow_array::{
            ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch,
            RecordBatchOptions, StringArray,
        };
        use datafusion::error::DataFusionError;
        use proximadb_records::ProximaTreeNode;

        // Validate projection indices before any early empty-result return.
        let _validated_schema = project_schema(full_schema, projection)?;

        let live: Vec<&proximadb_records::ProximaRecord> =
            records.iter().filter(|r| !r.is_dead(now_ns)).collect();
        if live.is_empty() {
            return Ok(std::collections::VecDeque::new());
        }

        let chunk_len = batch_size.max(1);
        let item_field = Arc::new(Field::new("item", DataType::Float32, false));
        let dim_i32 = i32::try_from(dimension).map_err(|_| {
            DataFusionError::Execution(format!("vector dimension {dimension} exceeds i32::MAX"))
        })?;
        let mut batches = std::collections::VecDeque::with_capacity(live.len().div_ceil(chunk_len));

        for chunk in live.chunks(chunk_len) {
            let n = chunk.len();
            let mut ids = Vec::with_capacity(n);
            let mut flat_vecs = Vec::with_capacity(n.saturating_mul(dimension));
            let mut map_builder = MapBuilder::new(
                Some(MapFieldNames {
                    entry: "entries".to_string(),
                    key: "key".to_string(),
                    value: "value".to_string(),
                }),
                StringBuilder::new(),
                StringBuilder::new(),
            );
            let mut timestamps = Vec::with_capacity(n);
            let mut updated_ats = Vec::with_capacity(n);
            let mut expires_ats = Vec::with_capacity(n);
            let mut versions = Vec::with_capacity(n);

            for rec in chunk {
                ids.push(rec.oid.as_str());

                if let Some(cell) = rec.embeddings.first() {
                    let vals = cell.as_fp32_cow();
                    let copy_len = vals.len().min(dimension);
                    flat_vecs.extend_from_slice(&vals[..copy_len]);
                    if copy_len < dimension {
                        flat_vecs.resize(flat_vecs.len() + (dimension - copy_len), 0.0_f32);
                    }
                } else {
                    flat_vecs.resize(flat_vecs.len() + dimension, 0.0_f32);
                }

                for (k, node) in &rec.props {
                    map_builder.keys().append_value(k);
                    match node {
                        ProximaTreeNode::Value(proximadb_data_model::ProximaValue::Null) => {
                            map_builder.values().append_null();
                        }
                        ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(s)) => {
                            map_builder.values().append_value(s);
                        }
                        ProximaTreeNode::Value(pv) => {
                            let lit = crate::core::search::sql_value_filter::proxima_value_to_filter_literal(pv);
                            map_builder.values().append_value(lit.to_string());
                        }
                        other => {
                            let s = serde_json::to_string(other).unwrap_or_default();
                            map_builder.values().append_value(s);
                        }
                    }
                }
                map_builder.append(true)?;

                timestamps.push(Some(rec.created_at_ns));
                updated_ats.push(Some(rec.updated_at_ns));
                expires_ats.push(rec.valid_to_ns.filter(|&v| v > 0));
                versions.push(i64::try_from(rec.record_version).ok());
            }

            let vector_array = FixedSizeListArray::try_new(
                item_field.clone(),
                dim_i32,
                Arc::new(Float32Array::from(flat_vecs)),
                None,
            )?;

            let columns: Vec<ArrayRef> = vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(vector_array),
                Arc::new(map_builder.finish()),
                Arc::new(Int64Array::from(timestamps)),
                Arc::new(Int64Array::from(updated_ats)),
                Arc::new(Int64Array::from(expires_ats)),
                Arc::new(Int64Array::from(versions)),
            ];

            let full_batch = RecordBatch::try_new(full_schema.clone(), columns)?;
            let projected = match projection {
                None => full_batch,
                Some([]) => {
                    let empty_schema = Arc::new(Schema::empty());
                    let options =
                        RecordBatchOptions::new().with_row_count(Some(full_batch.num_rows()));
                    RecordBatch::try_new_with_options(empty_schema, Vec::new(), &options)?
                }
                Some(proj) => full_batch.project(proj)?,
            };
            batches.push_back(projected);
        }

        Ok(batches)
    }
}

#[cfg(test)]
mod tests {
    use super::common::*;

    #[test]
    fn test_vector_collection_schema() {
        let schema = vector_collection_schema(128);
        assert_eq!(schema.fields().len(), 7);
        assert_eq!(schema.field(0).name(), "id");
        assert_eq!(schema.field(1).name(), "vector");
        assert_eq!(schema.field(2).name(), "metadata");
    }

    #[test]
    fn test_flat_vector_schema() {
        let schema = flat_vector_schema(768);
        assert_eq!(schema.fields().len(), 3);
        // 768 * 4 = 3072 bytes
        assert!(matches!(
            schema.field(1).data_type(),
            arrow_schema::DataType::FixedSizeBinary(3072)
        ));
    }

    #[test]
    fn test_estimate_record_size() {
        let size = estimate_record_size(128);
        // 32 + 512 + 256 + 32 = 832
        assert_eq!(size, 832);
    }

    #[tokio::test]
    async fn unsupported_engine_table_provider_fails_explicitly_not_zero_rows() {
        use super::*;
        use datafusion::prelude::SessionContext;

        let schema = vector_collection_schema(4);
        let provider = Arc::new(UnsupportedEngineTableProvider::new(
            "nova_coll".to_string(),
            EngineType::Nova,
            schema,
        ));
        let ctx = SessionContext::new();
        ctx.register_table("nova_coll", provider).unwrap();
        let err = ctx
            .sql("SELECT id FROM nova_coll")
            .await
            .unwrap()
            .collect()
            .await
            .expect_err("unsupported engine scan must fail explicitly with Plan error");
        assert!(
            matches!(err, DataFusionError::Plan(_))
                && err
                    .to_string()
                    .contains("unsupported for embedded DataFusion scans"),
            "expected explicit Plan error for unsupported engine, got: {err:?}"
        );
    }

    #[test]
    fn project_schema_and_batches_reject_out_of_bounds_projection() {
        let schema = vector_collection_schema(4);
        assert!(project_schema(&schema, Some(&[99])).is_err());
        assert!(
            records_to_vector_batches(&[], &schema, 4, Some(&[99]), 16, 0).is_err(),
            "out-of-bounds projection must fail even when records slice is empty"
        );
    }
}
