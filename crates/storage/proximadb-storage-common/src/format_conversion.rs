#![allow(dead_code)]
//! Format conversion utilities for storage format and quantization format interop.

use anyhow::Result;
use proximadb_runtime_common::pool::VectorMemoryPool;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, trace, warn};

/// Storage formats supported by the universal adapter
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StorageFormat {
    FP32,
    FP16,
    QuantizedINT8 {
        scale: f32,
        zero_point: i32,
    },
    QuantizedPQ {
        segments: usize,
        bits: usize,
    },
    Binary,
    Custom {
        format_name: String,
        metadata: HashMap<String, String>,
    },
}

/// Quantization formats for computation
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum QuantizedFormat {
    INT8 {
        scale: f32,
        zero_point: i32,
    },
    PQ {
        segments: usize,
        bits: usize,
        codebook: Option<Vec<Vec<Vec<f32>>>>,
    },
    Binary {
        threshold: f32,
    },
    Scalar {
        min_value: f32,
        max_value: f32,
        levels: usize,
    },
}

/// Compression formats for storage
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CompressionFormat {
    None,
    ZSTD {
        level: i32,
    },
    LZ4,
    Snappy,
    Custom {
        algorithm: String,
        parameters: HashMap<String, String>,
    },
}

/// Format converter for storage and quantization formats
pub struct FormatConverter {
    conversion_cache: HashMap<String, Vec<u8>>,
    conversion_stats: ConversionStatistics,
    memory_pool: Arc<VectorMemoryPool>,
}

impl std::fmt::Debug for FormatConverter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FormatConverter")
            .field("conversion_cache_size", &self.conversion_cache.len())
            .field("conversion_stats", &self.conversion_stats)
            .field("memory_pool", &"<VectorMemoryPool>")
            .finish()
    }
}

/// Statistics for format conversions
#[derive(Debug, Clone, Default)]
pub struct ConversionStatistics {
    pub total_conversions: u64,
    pub conversions_per_format: HashMap<String, u64>,
    pub average_conversion_time_us: u64,
    pub cache_hit_rate: f32,
    pub total_conversion_time_us: u64,
}

/// Error types for format conversion
#[derive(Debug, thiserror::Error)]
pub enum ConversionError {
    #[error("Unsupported conversion from {from} to {to}")]
    UnsupportedConversion { from: String, to: String },

    #[error("Invalid format parameters: {0}")]
    InvalidParameters(String),

    #[error("Data size mismatch: expected {expected}, got {actual}")]
    DataSizeMismatch { expected: usize, actual: usize },

    #[error("Quantization error: {0}")]
    QuantizationError(String),

    #[error("Compression error: {0}")]
    CompressionError(String),

    #[error("Internal conversion error: {0}")]
    Internal(String),
}

/// Result type for conversion operations
pub type ConversionResult<T> = Result<T, ConversionError>;

/// The error every PQ conversion bucket of [`FormatConverter`] fails with.
fn pq_conversion_unsupported(segments: usize, bits: usize) -> ConversionError {
    ConversionError::UnsupportedConversion {
        from: "FP32".to_string(),
        to: format!(
            "QuantizedPQ ({{segments: {segments}, bits: {bits}}}): product quantization needs a \
             trained codebook and FormatConverter holds no quantization engine; encode with \
             UnifiedQuantizationEngine::quantize_to_pq against a trained codebook"
        ),
    }
}

impl FormatConverter {
    pub async fn new() -> ConversionResult<Self> {
        Ok(Self {
            conversion_cache: HashMap::new(),
            conversion_stats: ConversionStatistics::default(),
            memory_pool: Arc::new(VectorMemoryPool::new()),
        })
    }

    pub async fn with_memory_pool(memory_pool: Arc<VectorMemoryPool>) -> ConversionResult<Self> {
        Ok(Self {
            conversion_cache: HashMap::new(),
            conversion_stats: ConversionStatistics::default(),
            memory_pool,
        })
    }

    pub async fn to_int8(&self, data: &[u8]) -> ConversionResult<Vec<i8>> {
        let start_time = std::time::Instant::now();
        trace!("Converting {} bytes to INT8 format", data.len());

        let result = if data.len().is_multiple_of(4) {
            self.fp32_to_int8(data).await?
        } else {
            data.iter().map(|&b| b as i8).collect()
        };

        let conversion_time = start_time.elapsed().as_micros() as u64;
        debug!("INT8 conversion completed in {}μs", conversion_time);
        Ok(result)
    }

    /// Fails closed: product quantization needs a trained codebook, and a
    /// `FormatConverter` holds no quantization engine or codebook — the
    /// `StorageFormat::QuantizedPQ` it would convert to names none. Until
    /// 2026-12 this bucket bin-coded each segment's mean into a code index
    /// for a codebook that did not exist. Encode PQ through
    /// `UnifiedQuantizationEngine::quantize_to_pq` with a trained codebook
    /// instead (TD-QTIER-7 part 2).
    pub async fn to_pq(
        &self,
        _data: &[u8],
        segments: usize,
        bits: usize,
    ) -> ConversionResult<Vec<u8>> {
        Err(pq_conversion_unsupported(segments, bits))
    }

    pub async fn to_binary(&self, data: &[u8]) -> ConversionResult<Vec<u8>> {
        let start_time = std::time::Instant::now();
        trace!("Converting {} bytes to binary format", data.len());

        let float_data = if data.len().is_multiple_of(4) {
            self.bytes_to_fp32(data)?
        } else {
            return Err(ConversionError::InvalidParameters(
                "Binary conversion requires FP32 input data".to_string(),
            ));
        };

        let binary_data = self.quantize_to_binary(&float_data, 0.0).await?;
        let conversion_time = start_time.elapsed().as_micros() as u64;
        debug!("Binary conversion completed in {}μs", conversion_time);
        Ok(binary_data)
    }

    pub async fn convert_storage_format(
        &self,
        data: &[u8],
        from_format: &StorageFormat,
        to_format: &StorageFormat,
    ) -> ConversionResult<Vec<u8>> {
        let start_time = std::time::Instant::now();
        trace!("Converting from {:?} to {:?}", from_format, to_format);

        if from_format == to_format {
            return Ok(data.to_vec());
        }

        let result = match (from_format, to_format) {
            (StorageFormat::FP32, StorageFormat::QuantizedINT8 { scale, zero_point }) => {
                let float_data = self.bytes_to_fp32(data)?;
                let int8_data = self.fp32_to_int8_with_params(&float_data, *scale, *zero_point)?;
                int8_data.into_iter().map(|i| i as u8).collect()
            }
            (StorageFormat::FP32, StorageFormat::QuantizedPQ { segments, bits }) => {
                return Err(pq_conversion_unsupported(*segments, *bits));
            }
            (StorageFormat::FP32, StorageFormat::Binary) => {
                let float_data = self.bytes_to_fp32(data)?;
                self.quantize_to_binary(&float_data, 0.0).await?
            }
            (StorageFormat::QuantizedINT8 { scale, zero_point }, StorageFormat::FP32) => {
                let int8_data: Vec<i8> = data.iter().map(|&b| b as i8).collect();
                let float_data = self.int8_to_fp32(&int8_data, *scale, *zero_point)?;
                self.fp32_to_bytes(&float_data)?
            }
            _ => {
                return Err(ConversionError::UnsupportedConversion {
                    from: format!("{:?}", from_format),
                    to: format!("{:?}", to_format),
                });
            }
        };

        let conversion_time = start_time.elapsed().as_micros() as u64;
        debug!(
            "Storage format conversion completed in {}μs",
            conversion_time
        );
        Ok(result)
    }

    pub async fn compress_data(
        &self,
        data: &[u8],
        format: &CompressionFormat,
    ) -> ConversionResult<Vec<u8>> {
        let start_time = std::time::Instant::now();
        trace!("Compressing {} bytes using {:?}", data.len(), format);

        let result = match format {
            CompressionFormat::None => data.to_vec(),
            CompressionFormat::ZSTD { level } => self.compress_zstd_pooled(data, *level).await?,
            CompressionFormat::LZ4 => self.compress_lz4_pooled(data).await?,
            CompressionFormat::Snappy => self.compress_snappy_pooled(data).await?,
            CompressionFormat::Custom { algorithm, .. } => {
                warn!(
                    "Custom compression algorithm '{}' not implemented, using no compression",
                    algorithm
                );
                data.to_vec()
            }
        };

        let compression_time = start_time.elapsed().as_micros() as u64;
        debug!(
            "Compression completed in {}μs, ratio: {:.2}",
            compression_time,
            data.len() as f32 / result.len() as f32
        );
        Ok(result)
    }

    pub async fn compress_data_into(
        &self,
        data: &[u8],
        format: &CompressionFormat,
        output: &mut Vec<u8>,
    ) -> ConversionResult<usize> {
        output.clear();
        match format {
            CompressionFormat::None => {
                output.extend_from_slice(data);
                Ok(data.len())
            }
            _ => {
                let compressed = self.compress_data(data, format).await?;
                let size = compressed.len();
                output.extend_from_slice(&compressed);
                Ok(size)
            }
        }
    }

    pub async fn decompress_data(
        &self,
        data: &[u8],
        format: &CompressionFormat,
    ) -> ConversionResult<Vec<u8>> {
        let start_time = std::time::Instant::now();
        trace!("Decompressing {} bytes using {:?}", data.len(), format);

        let result = match format {
            CompressionFormat::None => data.to_vec(),
            CompressionFormat::ZSTD { level: _ } => self.decompress_zstd_pooled(data).await?,
            CompressionFormat::LZ4 => self.decompress_lz4_pooled(data).await?,
            CompressionFormat::Snappy => self.decompress_snappy_pooled(data).await?,
            CompressionFormat::Custom { algorithm, .. } => {
                warn!(
                    "Custom compression algorithm '{}' not implemented",
                    algorithm
                );
                return Err(ConversionError::CompressionError(format!(
                    "Unsupported compression algorithm: {}",
                    algorithm
                )));
            }
        };

        let decompression_time = start_time.elapsed().as_micros() as u64;
        debug!("Decompression completed in {}μs", decompression_time);
        Ok(result)
    }

    pub fn get_statistics(&self) -> &ConversionStatistics {
        &self.conversion_stats
    }

    async fn fp32_to_int8(&self, data: &[u8]) -> ConversionResult<Vec<i8>> {
        let float_data = self.bytes_to_fp32(data)?;
        let min_val = float_data.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let max_val = float_data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let scale = if max_val > min_val {
            (max_val - min_val) / 255.0
        } else {
            1.0
        };
        let zero_point = (-min_val / scale).round() as i32 - 128;
        self.fp32_to_int8_with_params(&float_data, scale, zero_point)
    }

    fn fp32_to_int8_with_params(
        &self,
        data: &[f32],
        scale: f32,
        zero_point: i32,
    ) -> ConversionResult<Vec<i8>> {
        let result = data
            .iter()
            .map(|&value| {
                let quantized = (value / scale + zero_point as f32).round();
                quantized.clamp(-128.0, 127.0) as i8
            })
            .collect();
        Ok(result)
    }

    fn int8_to_fp32(&self, data: &[i8], scale: f32, zero_point: i32) -> ConversionResult<Vec<f32>> {
        let result = data
            .iter()
            .map(|&value| (value as f32 - zero_point as f32) * scale)
            .collect();
        Ok(result)
    }

    async fn quantize_to_binary(&self, data: &[f32], threshold: f32) -> ConversionResult<Vec<u8>> {
        let mut result = Vec::new();
        for chunk in data.chunks(8) {
            let mut byte = 0u8;
            for (i, &value) in chunk.iter().enumerate() {
                if value > threshold {
                    byte |= 1 << i;
                }
            }
            result.push(byte);
        }
        Ok(result)
    }

    fn bytes_to_fp32(&self, data: &[u8]) -> ConversionResult<Vec<f32>> {
        if !data.len().is_multiple_of(4) {
            return Err(ConversionError::DataSizeMismatch {
                expected: data.len() - (data.len() % 4),
                actual: data.len(),
            });
        }
        let mut result = Vec::new();
        for chunk in data.chunks(4) {
            let bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
            result.push(f32::from_le_bytes(bytes));
        }
        Ok(result)
    }

    fn fp32_to_bytes(&self, data: &[f32]) -> ConversionResult<Vec<u8>> {
        let mut result = Vec::new();
        for &value in data {
            result.extend_from_slice(&value.to_le_bytes());
        }
        Ok(result)
    }

    async fn compress_zstd_pooled(&self, data: &[u8], _level: i32) -> ConversionResult<Vec<u8>> {
        let mut pooled_buffer = self.memory_pool.compression_buffers.acquire();
        let buffer = &mut *pooled_buffer;
        buffer.clear();
        buffer.reserve(data.len());
        buffer.extend_from_slice(data);
        Ok(buffer.clone())
    }

    async fn decompress_zstd_pooled(&self, data: &[u8]) -> ConversionResult<Vec<u8>> {
        let mut pooled_buffer = self.memory_pool.compression_buffers.acquire();
        let buffer = &mut *pooled_buffer;
        buffer.clear();
        buffer.reserve(data.len() * 2);
        buffer.extend_from_slice(data);
        Ok(buffer.clone())
    }

    async fn compress_lz4_pooled(&self, data: &[u8]) -> ConversionResult<Vec<u8>> {
        let mut pooled_buffer = self.memory_pool.compression_buffers.acquire();
        let buffer = &mut *pooled_buffer;
        buffer.clear();
        buffer.reserve(data.len());
        buffer.extend_from_slice(data);
        Ok(buffer.clone())
    }

    async fn decompress_lz4_pooled(&self, data: &[u8]) -> ConversionResult<Vec<u8>> {
        let mut pooled_buffer = self.memory_pool.compression_buffers.acquire();
        let buffer = &mut *pooled_buffer;
        buffer.clear();
        buffer.reserve(data.len() * 2);
        buffer.extend_from_slice(data);
        Ok(buffer.clone())
    }

    async fn compress_snappy_pooled(&self, data: &[u8]) -> ConversionResult<Vec<u8>> {
        let mut pooled_buffer = self.memory_pool.compression_buffers.acquire();
        let buffer = &mut *pooled_buffer;
        buffer.clear();
        buffer.reserve(data.len());
        buffer.extend_from_slice(data);
        Ok(buffer.clone())
    }

    async fn decompress_snappy_pooled(&self, data: &[u8]) -> ConversionResult<Vec<u8>> {
        let mut pooled_buffer = self.memory_pool.compression_buffers.acquire();
        let buffer = &mut *pooled_buffer;
        buffer.clear();
        buffer.reserve(data.len() * 2);
        buffer.extend_from_slice(data);
        Ok(buffer.clone())
    }
}

impl StorageFormat {
    pub fn data_size_per_vector(&self, dimension: usize) -> usize {
        match self {
            StorageFormat::FP32 => dimension * 4,
            StorageFormat::FP16 => dimension * 2,
            StorageFormat::QuantizedINT8 { .. } => dimension,
            StorageFormat::QuantizedPQ { segments, .. } => *segments,
            StorageFormat::Binary => dimension.div_ceil(8),
            StorageFormat::Custom { .. } => dimension * 4,
        }
    }

    pub fn supports_hardware_acceleration(&self) -> bool {
        matches!(
            self,
            StorageFormat::FP32 | StorageFormat::QuantizedINT8 { .. } | StorageFormat::Binary
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[tokio::test]
    async fn converter_creation_preserves_empty_statistics_and_debug_shape() {
        let converter = FormatConverter::new().await.unwrap();

        assert_eq!(converter.get_statistics().total_conversions, 0);
        assert!(format!("{converter:?}").contains("FormatConverter"));

        let pool = Arc::new(VectorMemoryPool::new());
        let converter = FormatConverter::with_memory_pool(pool).await.unwrap();
        assert_eq!(converter.get_statistics().conversions_per_format.len(), 0);
    }

    #[tokio::test]
    async fn int8_conversion_handles_raw_bytes_and_fp32_input() {
        let converter = FormatConverter::new().await.unwrap();

        assert_eq!(
            converter.to_int8(&[1, 255, 128]).await.unwrap(),
            vec![1, -1, -128]
        );

        let converted = converter
            .to_int8(&fp32_bytes(&[-1.0, 0.0, 1.0]))
            .await
            .unwrap();
        assert_eq!(converted.len(), 3);
        assert!(converted[0] <= converted[1]);
        assert!(converted[1] <= converted[2]);
    }

    #[tokio::test]
    async fn pq_and_binary_conversions_validate_fp32_input_and_emit_compact_codes() {
        let converter = FormatConverter::new().await.unwrap();
        let data = fp32_bytes(&[-1.0, -0.5, 0.5, 1.0]);

        assert_eq!(converter.to_pq(&data, 2, 4).await.unwrap().len(), 2);
        assert_eq!(converter.to_binary(&data).await.unwrap(), vec![0b0000_1100]);

        assert!(matches!(
            converter.to_pq(&[1, 2, 3], 2, 4).await.unwrap_err(),
            ConversionError::InvalidParameters(message)
                if message == "PQ conversion requires FP32 input data"
        ));
        assert!(matches!(
            converter.to_binary(&[1, 2, 3]).await.unwrap_err(),
            ConversionError::InvalidParameters(message)
                if message == "Binary conversion requires FP32 input data"
        ));
        assert!(matches!(
            converter.to_pq(&data, 3, 4).await.unwrap_err(),
            ConversionError::InvalidParameters(message)
                if message.contains("not divisible by segments")
        ));
    }

    #[tokio::test]
    async fn storage_format_conversion_covers_identity_quantization_and_rejection() {
        let converter = FormatConverter::new().await.unwrap();
        let data = fp32_bytes(&[-1.0, 0.0, 1.0, 2.0]);

        assert_eq!(
            converter
                .convert_storage_format(&data, &StorageFormat::FP32, &StorageFormat::FP32)
                .await
                .unwrap(),
            data
        );

        let int8 = converter
            .convert_storage_format(
                &data,
                &StorageFormat::FP32,
                &StorageFormat::QuantizedINT8 {
                    scale: 0.5,
                    zero_point: 0,
                },
            )
            .await
            .unwrap();
        assert_eq!(int8.len(), 4);

        let restored = converter
            .convert_storage_format(
                &int8,
                &StorageFormat::QuantizedINT8 {
                    scale: 0.5,
                    zero_point: 0,
                },
                &StorageFormat::FP32,
            )
            .await
            .unwrap();
        assert_eq!(restored.len(), data.len());

        assert!(matches!(
            converter
                .convert_storage_format(&data, &StorageFormat::Binary, &StorageFormat::FP16)
                .await
                .unwrap_err(),
            ConversionError::UnsupportedConversion { .. }
        ));
    }

    #[tokio::test]
    async fn compression_round_trips_supported_identity_codecs_and_rejects_custom_decompress() {
        let converter = FormatConverter::new().await.unwrap();
        let data = b"payload bytes";
        let formats = [
            CompressionFormat::None,
            CompressionFormat::ZSTD { level: 3 },
            CompressionFormat::LZ4,
            CompressionFormat::Snappy,
        ];

        for format in formats {
            let compressed = converter.compress_data(data, &format).await.unwrap();
            assert_eq!(compressed, data);
            assert_eq!(
                converter
                    .decompress_data(&compressed, &format)
                    .await
                    .unwrap(),
                data
            );

            let mut output = vec![1, 2, 3];
            let written = converter
                .compress_data_into(data, &format, &mut output)
                .await
                .unwrap();
            assert_eq!(written, data.len());
            assert_eq!(output, data);
        }

        let mut parameters = HashMap::new();
        parameters.insert("level".to_string(), "fast".to_string());
        let custom = CompressionFormat::Custom {
            algorithm: "external".to_string(),
            parameters,
        };
        assert_eq!(converter.compress_data(data, &custom).await.unwrap(), data);
        assert!(matches!(
            converter.decompress_data(data, &custom).await.unwrap_err(),
            ConversionError::CompressionError(message)
                if message.contains("Unsupported compression algorithm")
        ));
    }

    #[test]
    fn fp32_byte_helpers_validate_alignment_and_round_trip_values() {
        let converter = futures::executor::block_on(FormatConverter::new()).unwrap();
        let values = vec![-1.0, 0.25, 42.0];
        let bytes = converter.fp32_to_bytes(&values).unwrap();

        assert_eq!(converter.bytes_to_fp32(&bytes).unwrap(), values);
        assert!(matches!(
            converter.bytes_to_fp32(&[1, 2, 3]).unwrap_err(),
            ConversionError::DataSizeMismatch {
                expected: 0,
                actual: 3
            }
        ));
    }

    #[test]
    fn storage_format_size_and_hardware_acceleration_policy_is_stable() {
        assert_eq!(StorageFormat::FP32.data_size_per_vector(9), 36);
        assert_eq!(StorageFormat::FP16.data_size_per_vector(9), 18);
        assert_eq!(
            StorageFormat::QuantizedINT8 {
                scale: 1.0,
                zero_point: 0
            }
            .data_size_per_vector(9),
            9
        );
        assert_eq!(
            StorageFormat::QuantizedPQ {
                segments: 3,
                bits: 8
            }
            .data_size_per_vector(9),
            3
        );
        assert_eq!(StorageFormat::Binary.data_size_per_vector(9), 2);

        assert!(StorageFormat::FP32.supports_hardware_acceleration());
        assert!(StorageFormat::Binary.supports_hardware_acceleration());
        assert!(!StorageFormat::FP16.supports_hardware_acceleration());
        assert!(
            !StorageFormat::Custom {
                format_name: "external".to_string(),
                metadata: HashMap::new(),
            }
            .supports_hardware_acceleration()
        );
    }
}
