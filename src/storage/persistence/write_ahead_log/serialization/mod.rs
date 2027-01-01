//! Pure serialization layer for WAL operations
//!
//! This module provides clean serialization/deserialization interfaces
//! without any I/O operations, memtable management, or other concerns.

use anyhow::Result;
use proximadb_records::ProximaRecord;

/// Trait for vector batch serialization
///
/// Implementations should ONLY handle data format conversion,
/// not I/O, memtable operations, or any other concerns.
pub trait VectorBatchSerializer: Send + Sync {
    /// The bytes the log keeps for `records`. A batch of fp32 embeddings only is the bare
    /// bincode of the records; a batch that holds another precision is a `PWAL` segment
    /// header and the records in their v2 form, which keeps each embedding as it is typed.
    fn serialize_batch(&self, records: &[ProximaRecord]) -> Result<Vec<u8>>;

    /// The records of either form, told apart by the `PWAL` magic, each stamped with the
    /// schema version it was read under.
    fn deserialize_batch(&self, data: &[u8]) -> Result<Vec<ProximaRecord>>;

    /// Get the serialization format identifier.
    fn format(&self) -> SerializationFormat;
}

/// Supported serialization formats.
///
/// Per ADR-098 D4 (TD-WAL-6), `Bincode` is the single canonical WAL wire
/// format. `ProtocolBuffers` and `Avro` are retained as parse-only legacy
/// aliases for existing configs and `.pbwal`/`.avwal` recovery files; both
/// resolve to [`BincodeSerializer`] via [`SerializerFactory::create`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SerializationFormat {
    /// Legacy parse-only alias for [`Self::Bincode`] (ADR-098 D4 / TD-WAL-6).
    /// Retained for backwards-compatible config parsing and `.pbwal` recovery;
    /// no protobuf WAL encoding exists.
    ProtocolBuffers,
    /// Bincode — the single canonical WAL wire format (v1 legacy + v2
    /// precision-aware wire path).
    Bincode,
    /// Legacy parse-only alias for [`Self::Bincode`] (ADR-098 D4 / TD-WAL-6).
    /// Retained for backwards-compatible config parsing and `.avwal` recovery;
    /// no Avro WAL encoding exists (Avro is used only at the Iceberg export seam).
    Avro,
}

impl SerializationFormat {
    /// Get string representation for logging and storage
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ProtocolBuffers => "proto",
            Self::Bincode => "bincode",
            Self::Avro => "avro",
        }
    }

    /// Parse from string
    pub fn parse_format(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "proto" | "protobuf" | "protocol-buffers" => Ok(Self::ProtocolBuffers),
            "bincode" => Ok(Self::Bincode),
            "avro" => Ok(Self::Avro),
            _ => Err(anyhow::anyhow!("Unknown serialization format: {}", s)),
        }
    }
}

// Module exports
mod bincode;
pub use bincode::BincodeSerializer;

/// Legacy type alias for [`BincodeSerializer`] (ADR-098 D4 / TD-WAL-6).
///
/// Retained so existing call sites continue to compile without a duplicate
/// facade struct; no protobuf WAL encoding exists.
pub type ProtocolBuffersSerializer = BincodeSerializer;

/// Legacy type alias for [`BincodeSerializer`] (ADR-098 D4 / TD-WAL-6).
///
/// Retained so existing call sites continue to compile without a duplicate
/// facade struct; no Avro WAL encoding exists.
pub type AvroSerializer = BincodeSerializer;

/// Factory to create serializers by format
pub struct SerializerFactory;

impl SerializerFactory {
    /// Create a serializer for the specified format.
    ///
    /// Per ADR-098 D4 (TD-WAL-6), all WAL format slots resolve to the single
    /// canonical [`BincodeSerializer`].
    pub fn create(format: SerializationFormat) -> Box<dyn VectorBatchSerializer> {
        match format {
            SerializationFormat::ProtocolBuffers
            | SerializationFormat::Bincode
            | SerializationFormat::Avro => Box::new(BincodeSerializer::new()),
        }
    }

    /// Create a serializer from a format string
    pub fn from_string(format: &str) -> Result<Box<dyn VectorBatchSerializer>> {
        let format = SerializationFormat::parse_format(format)?;
        Ok(Self::create(format))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::persistence::write_ahead_log::v2_segment_header;
    use proximadb_data_model::ProximaValue;
    use proximadb_records::{EmbeddingCell, EmbeddingValues, ProximaTree, ProximaTreeNode};

    fn create_test_vector() -> ProximaRecord {
        let mut props = ProximaTree::new();
        props.insert(
            "category".to_string(),
            ProximaTreeNode::Value(ProximaValue::String("test".to_string())),
        );

        ProximaRecord {
            oid: "test_vector_1".to_string(),
            embeddings: vec![EmbeddingCell::new_fp32(
                "default",
                "vector",
                4,
                vec![0.1, 0.2, 0.3, 0.4],
            )],
            props,
            record_version: 1,
            ..Default::default()
        }
    }

    /// A record with every field set, and one embedding of each stored precision. Written
    /// without `..`, so that a new field has to be named here.
    fn every_field_set() -> ProximaRecord {
        use proximadb_records::{
            EdgeDirection, EdgeShape, EmbeddingScalarType, LabelSet, TokenSequence, TypedRef,
        };
        let some = |text: &str| Some(text.to_string());
        let cell = |model: &str, values: EmbeddingValues, precision| EmbeddingCell {
            model_id: model.to_string(),
            modality: "dense_vector".to_string(),
            dim: 2,
            values,
            precision,
            precision_epoch: Some(3),
        };
        let fp = |precision| EmbeddingValues::from_fp32_lossy(&[0.5, -1.25], precision);
        let mut labels = LabelSet::new();
        labels.insert("label");
        ProximaRecord {
            schema_version: proximadb_records::schema_version::V1,
            oid: "every".to_string(),
            local_id: some("local"),
            tid: Some(7),
            variation_id: some("variation"),
            record_version: 9,
            spec_version: 2,
            tenant_id: "tenant".to_string(),
            permitted_principals: vec!["principal".to_string()],
            rls_policy_id: some("policy"),
            created_at_ns: 11,
            updated_at_ns: 12,
            valid_from_ns: Some(13),
            valid_to_ns: Some(14),
            origin: some("origin"),
            actor: some("actor"),
            method: some("method"),
            memory_type: Some(proximadb_data_model::MemoryType::Decision),
            props: create_test_vector().props,
            refs: vec![
                TypedRef::ForeignKey {
                    table: "table".to_string(),
                    id: "row".to_string(),
                },
                TypedRef::GraphEdge {
                    edge_id: "edge".to_string(),
                    direction: EdgeDirection::Incoming,
                },
            ],
            edge: Some(EdgeShape {
                source_id: "source".to_string(),
                target_id: "target".to_string(),
                edge_type: "kind".to_string(),
                weight: Some(0.25),
            }),
            embeddings: vec![
                cell(
                    "fp32",
                    fp(EmbeddingScalarType::Fp32),
                    EmbeddingScalarType::Fp32,
                ),
                cell(
                    "fp16",
                    fp(EmbeddingScalarType::Fp16),
                    EmbeddingScalarType::Fp16,
                ),
                cell(
                    "bf16",
                    fp(EmbeddingScalarType::Bf16),
                    EmbeddingScalarType::Bf16,
                ),
                cell(
                    "int8",
                    EmbeddingValues::Int8Scalar {
                        values: vec![-3, 4],
                        scale: 0.5,
                        zero_point: 1,
                    },
                    EmbeddingScalarType::Int8Scalar,
                ),
            ],
            sequence: Some(TokenSequence {
                tokens: vec![1, 2],
                model_id: "tokens".to_string(),
                offset: 5,
            }),
            labels,
            branch_id: some("branch"),
        }
    }

    #[test]
    fn a_batch_with_other_than_fp32_is_read_back_with_every_field() {
        let serializer = BincodeSerializer::new();
        let written = vec![every_field_set(), create_test_vector()];

        let bytes = serializer.serialize_batch(&written).expect("serialize");
        let mut read = serializer.deserialize_batch(&bytes).expect("deserialize");

        for record in &mut read {
            record.schema_version = proximadb_records::schema_version::V1;
        }
        assert_eq!(read, written);
    }

    /// A batch of fp32 only keeps the bytes the log has always written.
    #[test]
    fn a_batch_of_fp32_only_is_the_bare_bincode_of_the_records() {
        let records = vec![create_test_vector()];

        let bytes = BincodeSerializer::new()
            .serialize_batch(&records)
            .expect("serialize");

        assert_eq!(bytes, ::bincode::serialize(&records).expect("bincode"));
    }

    #[test]
    fn test_serialization_format_conversion() {
        assert_eq!(
            SerializationFormat::parse_format("proto").unwrap(),
            SerializationFormat::ProtocolBuffers
        );
        assert_eq!(
            SerializationFormat::parse_format("bincode").unwrap(),
            SerializationFormat::Bincode
        );
        assert_eq!(
            SerializationFormat::parse_format("avro").unwrap(),
            SerializationFormat::Avro
        );
        assert!(SerializationFormat::parse_format("unknown").is_err());
    }

    #[test]
    fn test_format_string_representation() {
        assert_eq!(SerializationFormat::ProtocolBuffers.as_str(), "proto");
        assert_eq!(SerializationFormat::Bincode.as_str(), "bincode");
        assert_eq!(SerializationFormat::Avro.as_str(), "avro");
    }

    #[test]
    fn test_serializer_factory_collapses_all_formats_to_bincode() {
        for format in [
            SerializationFormat::ProtocolBuffers,
            SerializationFormat::Bincode,
            SerializationFormat::Avro,
        ] {
            let serializer = SerializerFactory::create(format);
            assert_eq!(
                serializer.format(),
                SerializationFormat::Bincode,
                "{format:?} must resolve to the canonical BincodeSerializer"
            );
        }

        for name in ["proto", "bincode", "avro"] {
            let serializer = SerializerFactory::from_string(name).unwrap();
            assert_eq!(
                serializer.format(),
                SerializationFormat::Bincode,
                "config string '{name}' must resolve to the canonical BincodeSerializer"
            );
        }
    }

    // ADR-098 D4 / TD-WAL-6: legacy "proto" and "avro" slots resolve directly
    // to BincodeSerializer and emit byte-identical v1 AND v2 bytes, while
    // keeping legacy raw bincode v1 bytes 100% readable.
    #[test]
    fn test_legacy_aliases_emit_canonical_bincode_v1_and_v2_bytes() {
        let v1_records = vec![create_test_vector()];
        let canonical = BincodeSerializer::new();
        let raw_bincode = ::bincode::serialize(&v1_records).expect("raw bincode");
        let canonical_v1 = canonical
            .serialize_batch(&v1_records)
            .expect("canonical v1");
        assert_eq!(canonical_v1, raw_bincode);

        let mut int8_record = create_test_vector();
        int8_record.oid = "int8_vector_1".to_string();
        int8_record.embeddings = vec![EmbeddingCell::new_typed(
            "default",
            "vector",
            4,
            EmbeddingValues::Int8Scalar {
                values: vec![1, -2, 3, -4],
                scale: 0.25,
                zero_point: 0,
            },
        )];
        let v2_records = vec![int8_record];
        let canonical_v2 = canonical
            .serialize_batch(&v2_records)
            .expect("canonical v2");

        for format in [
            SerializationFormat::ProtocolBuffers,
            SerializationFormat::Avro,
        ] {
            let serializer = SerializerFactory::create(format);

            let v1 = serializer.serialize_batch(&v1_records).expect("v1");
            assert_eq!(v1, raw_bincode, "{format:?} v1 must match raw bincode");

            // Mixed-read-safe: raw legacy bincode bytes decode cleanly.
            let decoded_v1 = serializer
                .deserialize_batch(&raw_bincode)
                .expect("legacy v1 decode");
            assert_eq!(decoded_v1.len(), 1);
            assert_eq!(decoded_v1[0].oid, v1_records[0].oid);
            assert_eq!(decoded_v1[0].props, v1_records[0].props);

            // v2 precision-aware wire path works cleanly on legacy aliases too.
            let v2 = serializer.serialize_batch(&v2_records).expect("v2");
            // The header carries the time of the write; the records behind it are the same.
            let payload = |bytes: &[u8]| {
                let (_, consumed) =
                    v2_segment_header::V2SegmentHeader::decode(bytes).expect("v2 header");
                bytes[consumed..].to_vec()
            };
            assert_eq!(
                payload(&v2),
                payload(&canonical_v2),
                "{format:?} v2 must match BincodeSerializer"
            );
            let decoded_v2 = serializer.deserialize_batch(&v2).expect("v2 decode");
            assert_eq!(decoded_v2.len(), 1);
            assert_eq!(decoded_v2[0].oid, v2_records[0].oid);
            assert_eq!(decoded_v2[0].embeddings, v2_records[0].embeddings);
        }

        // Legacy type aliases resolve to BincodeSerializer with zero facade.
        assert_eq!(
            ProtocolBuffersSerializer::new()
                .serialize_batch(&v1_records)
                .expect("proto alias v1"),
            raw_bincode
        );
        assert_eq!(
            AvroSerializer::new()
                .serialize_batch(&v1_records)
                .expect("avro alias v1"),
            raw_bincode
        );
    }

    #[test]
    fn test_empty_batch_and_metadata_round_trip() {
        let serializer = BincodeSerializer::new();

        let empty_bytes = serializer.serialize_batch(&[]).expect("empty serialize");
        let empty_decoded = serializer
            .deserialize_batch(&empty_bytes)
            .expect("empty deserialize");
        assert!(empty_decoded.is_empty());

        let mut vector = create_test_vector();
        vector.props.insert(
            "key1".to_string(),
            ProximaTreeNode::Value(ProximaValue::String("value1".to_string())),
        );
        vector.props.insert(
            "key2".to_string(),
            ProximaTreeNode::Value(ProximaValue::String("value2".to_string())),
        );
        let bytes = serializer
            .serialize_batch(std::slice::from_ref(&vector))
            .expect("serialize with props");
        let decoded = serializer
            .deserialize_batch(&bytes)
            .expect("deserialize with props");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].props, vector.props);
    }
}
