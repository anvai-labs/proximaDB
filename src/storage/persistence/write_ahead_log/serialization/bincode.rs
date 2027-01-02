//! Bincode serialization for WAL
//!
//! Provides maximum performance for native Rust serialization.

use anyhow::{Context, Result};
use proximadb_records::wire_v2::ProximaRecordV2;
use proximadb_records::{EmbeddingScalarType, EmbeddingValues, ProximaRecord, schema_version};

use crate::storage::persistence::write_ahead_log::v2_segment_header::{
    PWAL_MAGIC, PeekedSegmentVersion, V2SegmentHeader, peek_segment_version,
};

/// Bincode serializer - optimized for performance
#[derive(Debug, Clone, Default)]
pub struct BincodeSerializer;

impl BincodeSerializer {
    /// Create a new Bincode serializer
    pub fn new() -> Self {
        Self
    }
}

/// The header of the v2 form of `records`, or none for a batch of fp32 embeddings only.
fn v2_header_of(records: &[ProximaRecord]) -> Option<V2SegmentHeader> {
    let precision: EmbeddingScalarType = records
        .iter()
        .flat_map(|record| &record.embeddings)
        .find(|cell| !matches!(cell.values, EmbeddingValues::Fp32(_)))?
        .values
        .scalar_type();
    let created_at_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as i64)
        .unwrap_or(0);
    Some(V2SegmentHeader {
        flags: 0,
        segment_id: 0,
        created_at_ns,
        canonical_default_precision: precision,
        precision_epoch: 0,
        policy_id: String::new(),
        policy_version: 0,
    })
}

impl super::VectorBatchSerializer for BincodeSerializer {
    fn serialize_batch(&self, records: &[ProximaRecord]) -> Result<Vec<u8>> {
        let Some(header) = v2_header_of(records) else {
            return bincode::serialize(records)
                .context("Failed to serialize ProximaRecords to Bincode format");
        };
        let v2: Vec<ProximaRecordV2> = records.iter().map(Into::into).collect();
        let mut bytes = header.encode();
        bytes.extend(
            bincode::serialize(&v2)
                .context("Failed to serialize ProximaRecords to Bincode v2 format")?,
        );
        Ok(bytes)
    }

    fn deserialize_batch(&self, data: &[u8]) -> Result<Vec<ProximaRecord>> {
        // A bare batch starts with its record count, which the magic is no plausible value of.
        if !data.starts_with(PWAL_MAGIC) || peek_segment_version(data)? != PeekedSegmentVersion::V2
        {
            return bincode::deserialize(data)
                .context("Failed to deserialize Bincode ProximaRecords");
        }
        let (_, consumed) = V2SegmentHeader::decode(data)?;
        let v2: Vec<ProximaRecordV2> = bincode::deserialize(&data[consumed..])
            .context("Failed to deserialize Bincode v2 ProximaRecords")?;
        Ok(v2
            .into_iter()
            .map(|record| ProximaRecord {
                schema_version: schema_version::V2,
                ..record.into()
            })
            .collect())
    }

    fn format(&self) -> super::SerializationFormat {
        super::SerializationFormat::Bincode
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::persistence::write_ahead_log::serialization::VectorBatchSerializer;
    use proximadb_records::{EmbeddingCell, ProximaRecord};

    fn create_test_vector() -> ProximaRecord {
        ProximaRecord {
            oid: "test_vector_1".to_string(),
            embeddings: vec![EmbeddingCell::new_fp32(
                "default",
                "vector",
                4,
                vec![0.1, 0.2, 0.3, 0.4],
            )],
            origin: Some("test".to_string()),
            record_version: 1,
            ..Default::default()
        }
    }

    #[test]
    fn test_bincode_round_trip() {
        let serializer = BincodeSerializer::new();
        let vectors = vec![create_test_vector()];

        // Serialize
        let serialized = serializer
            .serialize_batch(&vectors)
            .expect("Failed to serialize batch");
        assert!(!serialized.is_empty());

        // Deserialize
        let deserialized = serializer
            .deserialize_batch(&serialized)
            .expect("Failed to deserialize batch");
        assert_eq!(deserialized.len(), 1);
        assert_eq!(deserialized[0].oid, vectors[0].oid);
        assert_eq!(
            deserialized[0].embeddings.first().map(|e| e.values.clone()),
            vectors[0].embeddings.first().map(|e| e.values.clone())
        );
    }

    #[test]
    fn test_multiple_vectors_batch() {
        let serializer = BincodeSerializer::new();
        let vectors = vec![
            create_test_vector(),
            create_test_vector(),
            create_test_vector(),
        ];

        let serialized = serializer
            .serialize_batch(&vectors)
            .expect("Failed to serialize batch");
        let deserialized = serializer
            .deserialize_batch(&serialized)
            .expect("Failed to deserialize batch");

        assert_eq!(deserialized.len(), 3);
    }

    #[test]
    fn test_high_dimensional_vector() {
        let serializer = BincodeSerializer::new();
        let mut vector = create_test_vector();
        vector.embeddings = vec![EmbeddingCell::new_fp32(
            "default",
            "vector",
            1024,
            vec![0.1; 1024],
        )];

        let vectors = vec![vector];
        let serialized = serializer
            .serialize_batch(&vectors)
            .expect("Failed to serialize high-dimensional vector");
        let deserialized = serializer
            .deserialize_batch(&serialized)
            .expect("Failed to deserialize high-dimensional vector");

        assert_eq!(
            deserialized[0].embeddings.first().map(|e| e.values.len()),
            Some(1024)
        );
    }

    #[test]
    fn test_format_identifier() {
        let serializer = BincodeSerializer::new();
        assert_eq!(
            serializer.format(),
            super::super::SerializationFormat::Bincode
        );
    }

    // === PR 2: schema_version dispatch (LLD §schema-version-dispatch) ===

    #[test]
    fn deserialize_batch_default_stamps_v1() {
        let serializer = BincodeSerializer::new();
        let bytes = serializer.serialize_batch(&[create_test_vector()]).unwrap();
        let records = serializer.deserialize_batch(&bytes).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(
            records[0].schema_version,
            proximadb_records::schema_version::V1,
            "PR 2 WAL frames must read as V1 by default"
        );
    }

    #[test]
    fn a_typed_batch_has_a_header_that_names_its_precision() {
        let mut record = create_test_vector();
        record.embeddings = vec![EmbeddingCell::new_typed(
            "default",
            "vector",
            2,
            EmbeddingValues::from_fp32_lossy(&[0.5, -1.25], EmbeddingScalarType::Fp16),
        )];
        let serializer = BincodeSerializer::new();

        let bytes = serializer
            .serialize_batch(std::slice::from_ref(&record))
            .unwrap();

        let (header, _) = V2SegmentHeader::decode(&bytes).unwrap();
        assert_eq!(
            header.canonical_default_precision,
            EmbeddingScalarType::Fp16
        );
        let read = serializer.deserialize_batch(&bytes).unwrap();
        assert_eq!(read[0].schema_version, schema_version::V2);
        assert_eq!(read[0].embeddings, record.embeddings);
    }

    #[test]
    fn bytes_too_short_for_either_form_are_an_error() {
        let serializer = BincodeSerializer::new();
        for data in [&b""[..], b"PWA", b"PWAL"] {
            assert!(serializer.deserialize_batch(data).is_err(), "{data:?}");
        }
    }
}
