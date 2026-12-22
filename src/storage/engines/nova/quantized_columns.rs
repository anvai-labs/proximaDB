//! Quantized columns for NOVA - Progressive columnar storage with multi-level quantization
//!
//! This module delegates all quantization operations to the unified quantization module
//! in compute/quantization, eliminating duplication and ensuring consistency across engines.

use anyhow::{Result, anyhow};
use arrow::array::ArrayRef;
use arrow_array::RecordBatch;
use arrow_array::array::{BinaryArray, Float32Array, Int8Array};
use arrow_schema::{DataType, Field};
use std::sync::Arc;

// Use unified quantization from compute module
use crate::compute::quantization::quantization_engine::{Codebook, UnifiedQuantizationEngine};

/// Metadata for quantized columns in Parquet
#[derive(Debug, Clone, Default)]
pub struct QuantizedColumnMetadata {
    /// Binary column info
    pub binary_column: Option<BinaryColumnInfo>,

    /// INT8 column info  
    pub int8_column: Option<Int8ColumnInfo>,

    /// PQ column info
    pub pq_column: Option<PQColumnInfo>,

    /// Original vector dimension
    pub dimension: usize,

    /// Statistics
    pub stats: NovaQuantizedColumnsQuantizationStats,
}

#[derive(Debug, Clone, Default)]
pub struct BinaryColumnInfo {
    pub column_name: String,
    pub bits_per_vector: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Int8ColumnInfo {
    pub column_name: String,
    pub global_scale: f32,
    pub global_zero_point: i8,
}

#[derive(Debug, Clone, Default)]
pub struct PQColumnInfo {
    pub column_name: String,
    pub num_segments: usize,
    pub bits_per_code: u8,
    pub codebook_id: String,
}

/// Backwards-compat alias for [`NovaQuantizedColumnsQuantizationStats`].
pub type QuantizationStats = NovaQuantizedColumnsQuantizationStats;

#[derive(Debug, Clone, Default)]
pub struct NovaQuantizedColumnsQuantizationStats {
    pub num_vectors: usize,
    pub compression_ratio: f32,
    pub avg_reconstruction_error: Option<f32>,
}

/// Container for all quantized columns - delegates to unified engine
pub struct QuantizedColumns {
    /// Reference to unified quantization engine
    quantization_engine: Arc<UnifiedQuantizationEngine>,

    /// Binary quantized data
    pub binary_data: Option<Vec<Vec<u8>>>,

    /// INT8 quantized data with metadata
    pub int8_data: Option<Int8QuantizedData>,

    /// PQ quantized data with metadata
    pub pq_data: Option<PQQuantizedData>,

    /// Metadata
    pub metadata: QuantizedColumnMetadata,
}

/// INT8 quantized data container
#[derive(Debug, Clone)]
pub struct Int8QuantizedData {
    pub vectors: Vec<Vec<u8>>,
    pub scales: Vec<f32>,
    pub zero_points: Vec<i8>,
}

/// PQ quantized data container
#[derive(Debug, Clone)]
pub struct PQQuantizedData {
    pub codes: Vec<Vec<u8>>,
    pub codebook_id: String,
    pub num_segments: usize,
    pub bits_per_code: u8,
}

impl QuantizedColumns {
    /// Create new quantized columns using unified engine
    pub fn new(quantization_engine: Arc<UnifiedQuantizationEngine>) -> Self {
        Self {
            quantization_engine,
            binary_data: None,
            int8_data: None,
            pq_data: None,
            metadata: QuantizedColumnMetadata::default(),
        }
    }

    /// Build binary quantized column using unified engine
    pub async fn build_binary_column(&mut self, vectors: &[Vec<f32>]) -> Result<()> {
        if vectors.is_empty() {
            return Ok(());
        }

        let mut binary_vectors = Vec::with_capacity(vectors.len());

        for vector in vectors {
            // Use unified engine's binary quantization
            let binary = self.quantization_engine.quantize_to_binary(vector)?;
            binary_vectors.push(binary);
        }

        self.binary_data = Some(binary_vectors);
        self.metadata.binary_column = Some(BinaryColumnInfo {
            column_name: "binary_sketch".to_string(),
            bits_per_vector: vectors[0].len(),
        });

        Ok(())
    }

    /// Build INT8 quantized column using unified engine
    pub async fn build_int8_column(&mut self, vectors: &[Vec<f32>]) -> Result<()> {
        if vectors.is_empty() {
            return Ok(());
        }

        let mut int8_vectors = Vec::with_capacity(vectors.len());
        let mut scales = Vec::with_capacity(vectors.len());
        let mut zero_points = Vec::with_capacity(vectors.len());

        for vector in vectors {
            // Use unified engine's INT8 quantization
            let (quantized, min_val, max_val) = self.quantization_engine.quantize_to_u8(vector)?;

            // Calculate scale and zero point from min/max
            let range = max_val - min_val;
            let scale = if range > 0.0 { range / 255.0 } else { 1.0 };
            let zero_point = (min_val / scale).round() as i8;

            int8_vectors.push(quantized);
            scales.push(scale);
            zero_points.push(zero_point);
        }

        // Store global scale/zero_point as first values
        let global_scale = scales.first().copied().unwrap_or(1.0);
        let global_zero_point = zero_points.first().copied().unwrap_or(0);

        self.int8_data = Some(Int8QuantizedData {
            vectors: int8_vectors,
            scales,
            zero_points,
        });

        self.metadata.int8_column = Some(Int8ColumnInfo {
            column_name: "int8_vectors".to_string(),
            global_scale,
            global_zero_point,
        });

        Ok(())
    }

    /// Build PQ quantized column using unified engine
    pub async fn build_pq_column(
        &mut self,
        vectors: &[Vec<f32>],
        num_segments: usize,
        bits_per_code: u8,
    ) -> Result<()> {
        if vectors.is_empty() {
            return Ok(());
        }

        // Generate codebook ID
        let codebook_id = format!("nova_pq_{}_{}", num_segments, bits_per_code);

        // Train PQ codebook using unified engine
        self.quantization_engine
            .train_pq_codebook(vectors, num_segments, bits_per_code, &codebook_id)
            .await?;

        // Quantize vectors against the codebook just trained: nearest-centroid
        // codes, which the engine finds by this id. (Until 2026-12 the call
        // named no codebook and hashed each subvector.)
        let mut pq_codes = Vec::with_capacity(vectors.len());

        for vector in vectors {
            let codes = self.quantization_engine.quantize_to_pq(
                vector,
                &codebook_id,
                num_segments,
                bits_per_code as u32,
            )?;
            pq_codes.push(codes);
        }

        self.pq_data = Some(PQQuantizedData {
            codes: pq_codes,
            codebook_id: codebook_id.clone(),
            num_segments,
            bits_per_code,
        });

        self.metadata.pq_column = Some(PQColumnInfo {
            column_name: "pq_codes".to_string(),
            num_segments,
            bits_per_code,
            codebook_id,
        });

        Ok(())
    }

    /// Convert to Arrow RecordBatch for storage
    pub fn to_record_batch(&self) -> Result<RecordBatch> {
        let mut fields = Vec::new();
        let mut arrays: Vec<ArrayRef> = Vec::new();

        // Add binary column if present
        if let Some(ref binary_data) = self.binary_data {
            fields.push(Field::new("binary_sketch", DataType::Binary, false));
            let binary_array: BinaryArray =
                binary_data.iter().map(|v| Some(v.as_slice())).collect();
            arrays.push(Arc::new(binary_array));
        }

        // Add INT8 column if present
        if let Some(ref int8_data) = self.int8_data {
            fields.push(Field::new("int8_vectors", DataType::Binary, false));
            let int8_array: BinaryArray = int8_data
                .vectors
                .iter()
                .map(|v| Some(v.as_slice()))
                .collect();
            arrays.push(Arc::new(int8_array));

            // Add scales
            fields.push(Field::new("int8_scales", DataType::Float32, false));
            let scales_array = Float32Array::from(int8_data.scales.clone());
            arrays.push(Arc::new(scales_array));

            // Add zero points
            fields.push(Field::new("int8_zero_points", DataType::Int8, false));
            let zero_points_array = Int8Array::from(int8_data.zero_points.clone());
            arrays.push(Arc::new(zero_points_array));
        }

        // Add PQ column if present
        if let Some(ref pq_data) = self.pq_data {
            fields.push(Field::new("pq_codes", DataType::Binary, false));
            let pq_array: BinaryArray = pq_data.codes.iter().map(|v| Some(v.as_slice())).collect();
            arrays.push(Arc::new(pq_array));
        }

        if fields.is_empty() {
            anyhow::bail!("No quantized columns to convert");
        }

        let schema = Arc::new(arrow_schema::Schema::new(fields));
        RecordBatch::try_new(schema, arrays)
            .map_err(|e| anyhow!("Failed to create RecordBatch: {}", e))
    }
}

/// Builder for creating quantized columns with configuration
pub struct QuantizedColumnBuilder {
    vectors: Vec<Vec<f32>>,
    dimension: usize,
    config: NovaQuantizationConfig,
    quantization_engine: Arc<UnifiedQuantizationEngine>,
}

/// NOVA quantized-column builder configuration (which quantization columns to emit).
///
/// Distinct from the canonical `proximadb_quantization_types::QuantizationConfig`;
/// renamed from the former `QuantizationConfig` to remove the cross-module name
/// collision (LLD duplication watch).
#[derive(Debug, Clone)]
pub struct NovaQuantizationConfig {
    pub enable_binary: bool,
    pub enable_int8: bool,
    pub enable_pq: bool,
    pub pq_segments: i32,
    pub pq_bits: i32,
}

impl Default for NovaQuantizationConfig {
    fn default() -> Self {
        Self {
            enable_binary: true,
            enable_int8: true,
            enable_pq: false,
            pq_segments: 8,
            pq_bits: 8,
        }
    }
}

impl QuantizedColumnBuilder {
    /// Create new builder with unified quantization engine
    pub fn new(
        vectors: Vec<Vec<f32>>,
        config: NovaQuantizationConfig,
        quantization_engine: Arc<UnifiedQuantizationEngine>,
    ) -> Self {
        let dimension = vectors.first().map_or(0, |v| v.len());
        Self {
            vectors,
            dimension,
            config,
            quantization_engine,
        }
    }

    /// Build all configured quantized columns
    pub async fn build(self) -> Result<QuantizedColumns> {
        let mut columns = QuantizedColumns::new(self.quantization_engine.clone());
        columns.metadata.dimension = self.dimension;
        columns.metadata.stats.num_vectors = self.vectors.len();

        // Build binary column if enabled
        if self.config.enable_binary {
            columns.build_binary_column(&self.vectors).await?;
        }

        // Build INT8 column if enabled
        if self.config.enable_int8 {
            columns.build_int8_column(&self.vectors).await?;
        }

        // Build PQ column if enabled
        if self.config.enable_pq {
            columns
                .build_pq_column(
                    &self.vectors,
                    self.config.pq_segments as usize,
                    self.config.pq_bits as u8,
                )
                .await?;
        }

        // Calculate compression ratio
        let original_size = self.vectors.len() * self.dimension * std::mem::size_of::<f32>();
        let compressed_size = Self::calculate_compressed_size(&columns);
        columns.metadata.stats.compression_ratio = original_size as f32 / compressed_size as f32;

        Ok(columns)
    }

    fn calculate_compressed_size(columns: &QuantizedColumns) -> usize {
        let mut size = 0;

        if let Some(ref binary) = columns.binary_data {
            size += binary.iter().map(|v| v.len()).sum::<usize>();
        }

        if let Some(ref int8) = columns.int8_data {
            size += int8.vectors.iter().map(|v| v.len()).sum::<usize>();
            size += int8.scales.len() * std::mem::size_of::<f32>();
            size += int8.zero_points.len();
        }

        if let Some(ref pq) = columns.pq_data {
            size += pq.codes.iter().map(|v| v.len()).sum::<usize>();
        }

        size
    }
}

/// Helper to compute Hamming distance between binary vectors
pub fn hamming_distance(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x ^ y).count_ones())
        .sum()
}

/// Fails closed: this helper has no engine to score with, and the 0.0 it
/// returned until 2026-12 tied every pair at one "distance". Score PQ codes
/// with `UnifiedQuantizationEngine::calculate_distance`, whose lookup tables
/// are the one PQ distance implementation (TD-QTIER-7 part 2).
pub fn asymmetric_distance_pq(
    _query: &[f32],
    _pq_code: &[u8],
    _codebook: &Codebook,
) -> Result<f32> {
    Err(anyhow!(
        "asymmetric_distance_pq is not wired to a distance engine; score PQ codes with \
         UnifiedQuantizationEngine::calculate_distance (TD-QTIER-7 part 2)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::distance_computation::engine::UnifiedDistanceCompute;
    use crate::compute::quantization::quantization_engine::InMemoryCodebookStore;

    fn engine() -> Arc<UnifiedQuantizationEngine> {
        Arc::new(UnifiedQuantizationEngine::new(
            Arc::new(UnifiedDistanceCompute::default()),
            Arc::new(InMemoryCodebookStore::new()),
        ))
    }

    fn vectors(rows: usize) -> Vec<Vec<f32>> {
        (0..rows)
            .map(|i| {
                (0..16)
                    .map(|j| ((i * 7 + j * 3) % 23) as f32 / 4.0)
                    .collect()
            })
            .collect()
    }

    /// The helper has no distance engine: an error, not the `0.0` that tied
    /// every pair.
    #[tokio::test]
    async fn asymmetric_pq_distance_fails_closed() -> Result<()> {
        let engine = engine();
        engine
            .train_pq_codebook(&vectors(16), 4, 2, "refused")
            .await?;
        let codebook = engine.codebook("refused").await?;
        assert!(asymmetric_distance_pq(&[0.0; 16], &[0; 4], &codebook).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_binary_quantization() {
        // Test will use unified quantization engine
        // Placeholder for now
    }

    #[tokio::test]
    async fn test_int8_quantization() {
        // Test will use unified quantization engine
        // Placeholder for now
    }

    /// The PQ column's codes are the nearest-centroid codes of the codebook
    /// the builder trained (TD-QTIER-7 part 2): every code is inside its
    /// subspace's codebook, the same code encodes the same vector through the
    /// engine by the column's codebook id, and the id is named in the column
    /// metadata. Until 2026-12 the builder encoded without the id, so the
    /// codes were hashes of the subvectors.
    #[tokio::test]
    async fn test_pq_quantization() {
        let rows = vectors(64);
        let engine = engine();
        let mut columns = QuantizedColumns::new(engine.clone());
        columns.build_pq_column(&rows, 4, 8).await.unwrap();
        let pq = columns.pq_data.as_ref().expect("pq column");
        let id = &pq.codebook_id;
        assert_eq!(pq.codes.len(), rows.len());
        for (row, codes) in rows.iter().zip(&pq.codes) {
            assert_eq!(codes.len(), 4, "one byte per segment");
            let again = engine.quantize_to_pq(row, id, 4, 8).unwrap();
            assert_eq!(
                &again, codes,
                "the engine encodes the same codes by the column's codebook id"
            );
        }
        let info = columns.metadata.pq_column.as_ref().expect("pq column info");
        assert_eq!(&info.codebook_id, id);
        // A vector of another width is refused, not hashed.
        assert!(engine.quantize_to_pq(&rows[0][..15], id, 4, 8).is_err());
    }
}
