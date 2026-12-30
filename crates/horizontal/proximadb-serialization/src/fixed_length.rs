//! Fixed-length vector optimizations for known dimensions
//!
//! Provides highly optimized serialization for vectors with known, fixed dimensions.
//! Eliminates length prefixes and enables direct memory mapping for maximum performance.

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable, cast_slice, try_cast_slice};
use std::marker::PhantomData;
use std::mem::size_of;
use tracing::{debug, trace};
use zstd::{decode_all, encode_all};

/// Marker trait for fixed-length vector dimensions
pub trait FixedDimension: Send + Sync + 'static {
    /// Number of f32 elements in the vector
    const DIMENSION: usize;
    /// Total size in bytes (DIMENSION * 4)
    const BYTE_SIZE: usize = Self::DIMENSION * size_of::<f32>();
}

/// 64-dimensional vector marker
pub struct Dim64;
impl FixedDimension for Dim64 {
    const DIMENSION: usize = 64;
}

/// 128-dimensional vector marker
pub struct Dim128;
impl FixedDimension for Dim128 {
    const DIMENSION: usize = 128;
}

/// 256-dimensional vector marker
pub struct Dim256;
impl FixedDimension for Dim256 {
    const DIMENSION: usize = 256;
}

/// 512-dimensional vector marker
pub struct Dim512;
impl FixedDimension for Dim512 {
    const DIMENSION: usize = 512;
}

/// 768-dimensional vector marker (BERT embeddings)
pub struct Dim768;
impl FixedDimension for Dim768 {
    const DIMENSION: usize = 768;
}

/// 1024-dimensional vector marker
pub struct Dim1024;
impl FixedDimension for Dim1024 {
    const DIMENSION: usize = 1024;
}

/// 1536-dimensional vector marker (OpenAI embeddings)
pub struct Dim1536;
impl FixedDimension for Dim1536 {
    const DIMENSION: usize = 1536;
}

/// 2048-dimensional vector marker
pub struct Dim2048;
impl FixedDimension for Dim2048 {
    const DIMENSION: usize = 2048;
}

/// Fixed-length vector wrapper for zero-copy operations
#[repr(C)]
#[derive(Debug, Clone, PartialEq)]
pub struct FixedVector<D: FixedDimension> {
    data: Vec<f32>,
    _dimension: PhantomData<D>,
}

impl<D: FixedDimension> FixedVector<D> {
    /// Create a new fixed vector from a Vec<f32>
    pub fn new(data: Vec<f32>) -> Result<Self> {
        if data.len() != D::DIMENSION {
            return Err(anyhow::anyhow!(
                "Vector dimension mismatch: expected {}, got {}",
                D::DIMENSION,
                data.len()
            ));
        }

        Ok(Self {
            data,
            _dimension: PhantomData,
        })
    }

    /// Create from slice
    pub fn from_slice(slice: &[f32]) -> Result<Self> {
        Self::new(slice.to_vec())
    }

    /// Get the vector data
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Get the dimension of this fixed vector
    pub fn dimension(&self) -> usize {
        D::DIMENSION
    }

    /// Get mutable vector data
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Convert to Vec<f32>
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }

    /// Get dimension at compile time - static version
    pub const fn dimension_const() -> usize {
        D::DIMENSION
    }

    /// Get byte size at compile time
    pub const fn byte_size() -> usize {
        D::BYTE_SIZE
    }
}

impl<D: FixedDimension> TryFrom<Vec<f32>> for FixedVector<D> {
    type Error = anyhow::Error;

    fn try_from(data: Vec<f32>) -> Result<Self> {
        Self::new(data)
    }
}

impl<D: FixedDimension> AsRef<[f32]> for FixedVector<D> {
    fn as_ref(&self) -> &[f32] {
        &self.data
    }
}

impl<D: FixedDimension> std::ops::Index<usize> for FixedVector<D> {
    type Output = f32;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<D: FixedDimension> std::ops::IndexMut<usize> for FixedVector<D> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

/// Configuration for fixed-length vector serialization
#[derive(Debug, Clone)]
pub struct FixedLengthConfig {
    /// Enable compression for vectors above this sparsity threshold
    pub compression_sparsity_threshold: f32,
    /// ZSTD compression level (1-22)
    pub compression_level: i32,
    /// Enable checksum validation
    pub enable_checksum: bool,
    /// Alignment for memory operations (must be power of 2)
    pub alignment: usize,
}

impl Default for FixedLengthConfig {
    fn default() -> Self {
        Self {
            compression_sparsity_threshold: 0.7, // Compress if >70% sparse
            compression_level: 3,                // Balanced speed/compression
            enable_checksum: true,
            alignment: 32, // 32-byte alignment for SIMD
        }
    }
}

/// Fixed-length vector serializer for maximum performance
pub struct FixedLengthSerializer<D: FixedDimension> {
    config: FixedLengthConfig,
    _dimension: PhantomData<D>,
}

/// Serialization format markers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FixedSerializationFormat {
    /// Raw bytes, no compression
    Raw = 0x10,
    /// ZSTD compressed bytes
    ZstdCompressed = 0x11,
    /// Sparse representation (value + index pairs)
    Sparse = 0x12,
}

/// Header for fixed-length serialized data
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct FixedHeader {
    /// Format marker
    pub format: u8,
    /// Checksum (CRC32)
    pub checksum: u32,
    /// Data length in bytes
    pub data_len: u32,
    /// Reserved for future use
    pub reserved: u8,
}

unsafe impl Pod for FixedHeader {}
unsafe impl Zeroable for FixedHeader {}

impl<D: FixedDimension> FixedLengthSerializer<D> {
    /// Create new serializer
    pub fn new(config: FixedLengthConfig) -> Self {
        Self {
            config,
            _dimension: PhantomData,
        }
    }

    /// Create with default configuration
    pub fn with_default_config() -> Self {
        Self::new(FixedLengthConfig::default())
    }

    /// Serialize fixed vector with maximum performance
    pub fn serialize(&self, vector: &FixedVector<D>) -> Result<Vec<u8>> {
        let data = vector.data();

        // Analyze vector characteristics
        let sparsity = self.calculate_sparsity(data);
        let should_compress = sparsity >= self.config.compression_sparsity_threshold;

        // Convert to bytes using bytemuck (zero-copy)
        let raw_bytes = cast_slice(data);
        let checksum = if self.config.enable_checksum {
            proximadb_kernel::checksum::crc32_fast(raw_bytes)
        } else {
            0
        };

        let (format, serialized_data) = if should_compress {
            // Use ZSTD compression for sparse vectors
            let compressed = encode_all(raw_bytes, self.config.compression_level)
                .context("Failed to compress fixed vector")?;
            (FixedSerializationFormat::ZstdCompressed, compressed)
        } else {
            // Raw format for dense vectors
            (FixedSerializationFormat::Raw, raw_bytes.to_vec())
        };

        // Create header
        let header = FixedHeader {
            format: format as u8,
            checksum,
            data_len: serialized_data.len() as u32,
            reserved: 0,
        };

        // Combine header and data
        let mut result = Vec::with_capacity(size_of::<FixedHeader>() + serialized_data.len());
        result.extend_from_slice(bytemuck::bytes_of(&header));
        result.extend_from_slice(&serialized_data);

        trace!(
            "📦 Fixed-length serialized: {}D vector, {} bytes, format={:?}, sparsity={:.3}",
            D::DIMENSION,
            result.len(),
            format,
            sparsity
        );

        Ok(result)
    }

    /// Deserialize fixed vector with validation
    pub fn deserialize(&self, data: &[u8]) -> Result<FixedVector<D>> {
        if data.len() < size_of::<FixedHeader>() {
            return Err(anyhow::anyhow!("Invalid fixed vector data: too short"));
        }

        // Extract header
        let header_bytes = &data[..size_of::<FixedHeader>()];
        let header: &FixedHeader = bytemuck::from_bytes(header_bytes);
        let payload = &data[size_of::<FixedHeader>()..];

        if payload.len() != header.data_len as usize {
            return Err(anyhow::anyhow!("Fixed vector data length mismatch"));
        }

        // Parse format
        let format = match header.format {
            0x10 => FixedSerializationFormat::Raw,
            0x11 => FixedSerializationFormat::ZstdCompressed,
            0x12 => FixedSerializationFormat::Sparse,
            _ => {
                return Err(anyhow::anyhow!(
                    "Unknown fixed serialization format: {}",
                    header.format
                ));
            }
        };

        // Decompress if needed
        let raw_bytes = match format {
            FixedSerializationFormat::Raw => payload.to_vec(),
            FixedSerializationFormat::ZstdCompressed => {
                decode_all(payload).context("Failed to decompress fixed vector")?
            }
            FixedSerializationFormat::Sparse => {
                // Sparse format: stores indices and values for non-zero elements
                // Format: [num_non_zero (u32)] [indices (u32 array)] [values (T array)]

                if payload.len() < 4 {
                    return Err(anyhow::anyhow!("Sparse data too short"));
                }

                let num_non_zero =
                    u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                let mut offset = 4;

                // Read indices
                let indices_size = num_non_zero * 4;
                if offset + indices_size > payload.len() {
                    return Err(anyhow::anyhow!("Sparse indices data truncated"));
                }

                let mut indices = Vec::with_capacity(num_non_zero);
                for i in 0..num_non_zero {
                    let idx_start = offset + i * 4;
                    let idx = u32::from_le_bytes([
                        payload[idx_start],
                        payload[idx_start + 1],
                        payload[idx_start + 2],
                        payload[idx_start + 3],
                    ]) as usize;
                    indices.push(idx);
                }
                offset += indices_size;

                // Read values based on element type (assuming f32 for now)
                let element_size = std::mem::size_of::<f32>();
                let values_size = num_non_zero * element_size;

                if offset + values_size > payload.len() {
                    return Err(anyhow::anyhow!("Sparse values data truncated"));
                }

                // Reconstruct dense vector
                let mut dense_data = vec![0u8; D::DIMENSION * element_size];

                for (i, &idx) in indices.iter().enumerate() {
                    if idx >= D::DIMENSION {
                        return Err(anyhow::anyhow!("Sparse index {} out of bounds", idx));
                    }

                    let src_start = offset + i * element_size;
                    let src_end = src_start + element_size;
                    let dst_start = idx * element_size;
                    let dst_end = dst_start + element_size;

                    dense_data[dst_start..dst_end].copy_from_slice(&payload[src_start..src_end]);
                }

                dense_data
            }
        };

        // Validate checksum
        if self.config.enable_checksum && header.checksum != 0 {
            let actual_checksum = proximadb_kernel::checksum::crc32_fast(&raw_bytes);
            if actual_checksum != header.checksum {
                return Err(anyhow::anyhow!("Fixed vector checksum mismatch"));
            }
        }

        // Convert bytes back to f32 slice
        if raw_bytes.len() != D::BYTE_SIZE {
            return Err(anyhow::anyhow!(
                "Fixed vector size mismatch: expected {} bytes, got {}",
                D::BYTE_SIZE,
                raw_bytes.len()
            ));
        }

        let floats = try_cast_slice::<u8, f32>(&raw_bytes)
            .map_err(|e| anyhow::anyhow!("Failed to cast bytes to f32: {}", e))?;

        FixedVector::new(floats.to_vec())
    }

    /// Serialize batch of fixed vectors efficiently  
    pub fn serialize_batch(&self, vectors: &[FixedVector<D>]) -> Result<Vec<u8>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }

        // Pre-allocate buffer
        let estimated_size = vectors.len() * (D::BYTE_SIZE + size_of::<FixedHeader>() + 16);
        let mut result = Vec::with_capacity(estimated_size);

        // Write batch header
        result.extend_from_slice(&(vectors.len() as u32).to_le_bytes());

        for vector in vectors {
            let serialized = self.serialize(vector)?;
            result.extend_from_slice(&(serialized.len() as u32).to_le_bytes());
            result.extend_from_slice(&serialized);
        }

        debug!(
            "📦 Fixed-length batch serialized: {} vectors, {} bytes",
            vectors.len(),
            result.len()
        );

        Ok(result)
    }

    /// Deserialize batch of fixed vectors
    pub fn deserialize_batch(&self, data: &[u8]) -> Result<Vec<FixedVector<D>>> {
        if data.len() < 4 {
            return Ok(vec![]);
        }

        let mut cursor = 0;

        // Read vector count
        let count_bytes = &data[cursor..cursor + 4];
        let count = u32::from_le_bytes([
            count_bytes[0],
            count_bytes[1],
            count_bytes[2],
            count_bytes[3],
        ]) as usize;
        cursor += 4;

        let mut vectors = Vec::with_capacity(count);

        for _ in 0..count {
            if cursor + 4 > data.len() {
                return Err(anyhow::anyhow!("Invalid batch data: truncated length"));
            }

            // Read vector data length
            let len_bytes = &data[cursor..cursor + 4];
            let len = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                as usize;
            cursor += 4;

            if cursor + len > data.len() {
                return Err(anyhow::anyhow!("Invalid batch data: truncated vector"));
            }

            // Deserialize vector
            let vector_data = &data[cursor..cursor + len];
            let vector = self.deserialize(vector_data)?;
            vectors.push(vector);
            cursor += len;
        }

        debug!(
            "📦 Fixed-length batch deserialized: {} vectors",
            vectors.len()
        );

        Ok(vectors)
    }

    /// Calculate sparsity (ratio of zero/near-zero elements)
    fn calculate_sparsity(&self, data: &[f32]) -> f32 {
        let zero_count = data.iter().filter(|&&x| x.abs() < 1e-6).count();

        zero_count as f32 / data.len() as f32
    }

    /// Get compression ratio for a vector
    pub fn compression_ratio(&self, vector: &FixedVector<D>) -> Result<f32> {
        let original_size = D::BYTE_SIZE;
        let compressed = self.serialize(vector)?;
        Ok(compressed.len() as f32 / original_size as f32)
    }

    /// Analyze performance characteristics
    pub fn analyze_vector(&self, vector: &FixedVector<D>) -> FixedVectorAnalysis {
        let data = vector.data();
        let sparsity = self.calculate_sparsity(data);

        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        let mut sum = 0.0;
        let mut sum_squares = 0.0;

        for &val in data {
            min_val = min_val.min(val);
            max_val = max_val.max(val);
            sum += val;
            sum_squares += val * val;
        }

        let mean = sum / data.len() as f32;
        let variance = (sum_squares / data.len() as f32) - (mean * mean);

        FixedVectorAnalysis {
            dimension: D::DIMENSION,
            sparsity,
            min_value: min_val,
            max_value: max_val,
            mean,
            variance,
            l2_norm: sum_squares.sqrt(),
        }
    }
}

/// Analysis results for fixed-length vectors
#[derive(Debug, Clone)]
pub struct FixedVectorAnalysis {
    /// Vector dimension
    pub dimension: usize,
    /// Fraction of zero-valued elements (0.0 to 1.0)
    pub sparsity: f32,
    /// Minimum element value
    pub min_value: f32,
    /// Maximum element value
    pub max_value: f32,
    /// Arithmetic mean of all elements
    pub mean: f32,
    /// Variance of element values
    pub variance: f32,
    /// L2 (Euclidean) norm of the vector
    pub l2_norm: f32,
}

impl FixedVectorAnalysis {
    /// Log a summary of the vector analysis to debug output
    pub fn print_summary(&self) {
        debug!("📊 Fixed Vector Analysis ({}D):", self.dimension);
        debug!("   Sparsity: {:.3}", self.sparsity);
        debug!("   Range: [{:.6}, {:.6}]", self.min_value, self.max_value);
        debug!("   Mean: {:.6}, Variance: {:.6}", self.mean, self.variance);
        debug!("   L2 norm: {:.6}", self.l2_norm);
    }
}

/// Fixed 64-dimensional vector
pub type Vector64 = FixedVector<Dim64>;
/// Fixed 128-dimensional vector
pub type Vector128 = FixedVector<Dim128>;
/// Fixed 256-dimensional vector
pub type Vector256 = FixedVector<Dim256>;
/// Fixed 512-dimensional vector
pub type Vector512 = FixedVector<Dim512>;
/// Fixed 768-dimensional vector (BERT)
pub type Vector768 = FixedVector<Dim768>;
/// Fixed 1024-dimensional vector
pub type Vector1024 = FixedVector<Dim1024>;
/// Fixed 1536-dimensional vector (OpenAI)
pub type Vector1536 = FixedVector<Dim1536>;
/// Fixed 2048-dimensional vector
pub type Vector2048 = FixedVector<Dim2048>;

/// Serializer for 64-dimensional vectors
pub type Serializer64 = FixedLengthSerializer<Dim64>;
/// Serializer for 128-dimensional vectors
pub type Serializer128 = FixedLengthSerializer<Dim128>;
/// Serializer for 256-dimensional vectors
pub type Serializer256 = FixedLengthSerializer<Dim256>;
/// Serializer for 512-dimensional vectors
pub type Serializer512 = FixedLengthSerializer<Dim512>;
/// Serializer for 768-dimensional vectors
pub type Serializer768 = FixedLengthSerializer<Dim768>;
/// Serializer for 1024-dimensional vectors
pub type Serializer1024 = FixedLengthSerializer<Dim1024>;
/// Serializer for 1536-dimensional vectors
pub type Serializer1536 = FixedLengthSerializer<Dim1536>;
/// Serializer for 2048-dimensional vectors
pub type Serializer2048 = FixedLengthSerializer<Dim2048>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fixed_vector_creation() {
        let _data = [1.0, 2.0, 3.0, 4.0];
        let vector = Vector64::new(vec![0.0; 64])
            .expect("vector creation should succeed with correct dimension");
        assert_eq!(vector.dimension(), 64);
        assert_eq!(vector.data().len(), 64);
    }

    #[test]
    fn test_dimension_mismatch() {
        let data = vec![1.0, 2.0, 3.0]; // Wrong size for 64D
        let result = Vector64::new(data);
        assert!(result.is_err());
    }

    #[test]
    fn test_fixed_serialization_roundtrip() {
        let serializer = Serializer128::with_default_config();

        let mut data = vec![0.0; 128];
        for i in 0..10 {
            data[i] = i as f32 * 0.1;
        }

        let vector = Vector128::new(data.clone())
            .expect("vector creation should succeed with correct dimension");
        let serialized = serializer
            .serialize(&vector)
            .expect("serialization should succeed");
        let deserialized = serializer
            .deserialize(&serialized)
            .expect("deserialization should succeed for valid data");

        assert_eq!(vector.data(), deserialized.data());
    }

    #[test]
    fn test_sparse_vector_compression() {
        let mut config = FixedLengthConfig::default();
        config.compression_sparsity_threshold = 0.5;
        let serializer = Serializer512::new(config);

        // Create sparse vector (90% zeros)
        let mut data = vec![0.0; 512];
        for i in (0..512).step_by(10) {
            data[i] = i as f32 * 0.001;
        }

        let vector =
            Vector512::new(data).expect("vector creation should succeed with correct dimension");
        let analysis = serializer.analyze_vector(&vector);
        analysis.print_summary();

        assert!(analysis.sparsity > 0.8);

        let ratio = serializer
            .compression_ratio(&vector)
            .expect("compression ratio calculation should succeed");
        assert!(ratio < 0.8, "Sparse vector should compress well");
    }

    #[test]
    fn test_batch_serialization() {
        let serializer = Serializer256::with_default_config();

        let vectors = (0..5)
            .map(|i| {
                let mut data = vec![0.0; 256];
                for j in 0..10 {
                    data[j] = (i * 10 + j) as f32 * 0.01;
                }
                Vector256::new(data).expect("vector creation should succeed with correct dimension")
            })
            .collect::<Vec<_>>();

        let serialized = serializer
            .serialize_batch(&vectors)
            .expect("batch serialization should succeed");
        let deserialized = serializer
            .deserialize_batch(&serialized)
            .expect("batch deserialization should succeed for valid data");

        assert_eq!(vectors.len(), deserialized.len());

        for (original, recovered) in vectors.iter().zip(deserialized.iter()) {
            assert_eq!(original.data(), recovered.data());
        }
    }

    #[test]
    fn test_performance_characteristics() {
        let serializer = Serializer768::with_default_config();

        // Dense vector
        let dense_data: Vec<f32> = (0..768).map(|i| i as f32 * 0.001).collect();
        let dense_vector = Vector768::new(dense_data)
            .expect("vector creation should succeed with correct dimension");

        // Sparse vector
        let mut sparse_data = vec![0.0; 768];
        for i in (0..768).step_by(20) {
            sparse_data[i] = i as f32 * 0.001;
        }
        let sparse_vector = Vector768::new(sparse_data)
            .expect("vector creation should succeed with correct dimension");

        let dense_ratio = serializer
            .compression_ratio(&dense_vector)
            .expect("compression ratio calculation should succeed");
        let sparse_ratio = serializer
            .compression_ratio(&sparse_vector)
            .expect("compression ratio calculation should succeed");

        debug!(
            "Dense ratio: {:.3}, Sparse ratio: {:.3}",
            dense_ratio, sparse_ratio
        );

        assert!(sparse_ratio < dense_ratio, "Sparse should compress better");
    }

    #[test]
    fn test_checksum_validation() {
        let mut config = FixedLengthConfig::default();
        config.enable_checksum = true;
        let serializer = Serializer128::new(config);

        let vector = Vector128::new(vec![1.0; 128])
            .expect("vector creation should succeed with correct dimension");
        let mut serialized = serializer
            .serialize(&vector)
            .expect("serialization should succeed");

        // Corrupt the data
        if serialized.len() > 20 {
            serialized[20] = !serialized[20];
        }

        let result = serializer.deserialize(&serialized);
        assert!(result.is_err(), "Should fail checksum validation");
    }
}
