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
    /// Convert a batch of canonical records to serialized bytes.
    ///
    /// PR 2 of the embedding-precision rollout: writers ignore
    /// `schema_version` (the field is `serde(skip)` on ProximaRecord). PR 3
    /// adds a feature-flag-gated v2 writer that prepends a schema byte.
    fn serialize_batch(&self, records: &[ProximaRecord]) -> Result<Vec<u8>>;

    /// Convert serialized bytes back to canonical records.
    ///
    /// Default behavior stamps every record with `schema_version::V1` because
    /// PR 2 WAL frames are bytewise-identical to PR 0. Use
    /// [`Self::deserialize_batch_with_schema_version`] when dispatching from
    /// a v2 segment header (PR 4) or an explicit version-aware reader.
    fn deserialize_batch(&self, data: &[u8]) -> Result<Vec<ProximaRecord>>;

    /// Get the serialization format identifier.
    fn format(&self) -> SerializationFormat;

    /// v2 wire path serialize. Default delegates to v1; the canonical
    /// [`BincodeSerializer`] overrides this with a natural enum-aware encoding
    /// via `proximadb_records::wire_v2::ProximaRecordV2` so fp16 / bf16 / int8
    /// embeddings round-trip losslessly.
    fn serialize_batch_v2(&self, records: &[ProximaRecord]) -> Result<Vec<u8>> {
        self.serialize_batch(records)
    }

    /// v2 wire path deserialize. Default delegates to v1.
    fn deserialize_batch_v2(&self, data: &[u8]) -> Result<Vec<ProximaRecord>> {
        self.deserialize_batch(data)
    }

    /// PR 2 §schema-version-dispatch: deserialize a batch and stamp every
    /// returned record with `schema_version`.
    ///
    /// * `schema_version::V1` — legacy fp32 records. Behavior identical to
    ///   [`Self::deserialize_batch`] because PR 2 storage is still
    ///   `Vec<f32>`.
    /// * `schema_version::V2` — precision-aware records. PR 2 returns
    ///   structurally-identical records (no on-disk format change); PR 4+
    ///   will wire this branch to the `EmbeddingValues` decoder once the
    ///   v2 segment header lands.
    fn deserialize_batch_with_schema_version(
        &self,
        data: &[u8],
        schema_version: u8,
    ) -> Result<Vec<ProximaRecord>> {
        let mut records = self.deserialize_batch(data)?;
        for r in &mut records {
            r.schema_version = schema_version;
        }
        Ok(records)
    }

    /// INT-2a (mini-phase EMBEDDING_PRECISION_INTEGRATION_PLAN): prepend
    /// the PR 4 v2 segment header to a serialized batch.
    ///
    /// Returns `header_bytes || serialize_batch(records)`. The caller
    /// (a disk-manager write path gated on `schema_v2_enabled`) writes
    /// the resulting blob to disk as one file. Readers use
    /// [`Self::deserialize_batch_auto`] to magic-peek + dispatch.
    ///
    /// Default impl is generic across serializers — it doesn't depend on
    /// the bincode shape. The header bytes only live in front of the
    /// payload; no inline framing changes.
    fn serialize_batch_with_v2_segment_header(
        &self,
        records: &[ProximaRecord],
        header: &crate::storage::persistence::write_ahead_log::v2_segment_header::V2SegmentHeader,
    ) -> Result<Vec<u8>> {
        let mut out = header.encode();
        // v2 segment header gates the v2 wire encoding — the per-record
        // shape (`ProximaRecordV2` with natural enum-aware embeddings
        // serde) is what makes fp16 / bf16 / int8 records durable; the
        // header alone just declares the schema bytes ahead.
        out.extend(self.serialize_batch_v2(records)?);
        Ok(out)
    }

    /// INT-2a: deserialize a batch with automatic v1/v2 dispatch.
    ///
    /// * If the bytes start with the PR 4 `PWAL` magic and declare
    ///   `version = 2`, the header is parsed, records are decoded from
    ///   the bytes after the header, and every record is stamped
    ///   `schema_version = V2`.
    /// * Otherwise the bytes are treated as legacy v1 (no header, raw
    ///   bincode batch) and records are stamped `schema_version = V1`.
    ///
    /// Returns `(records, parsed_header)` so the caller can use the
    /// header's `canonical_default_precision`, `policy_id`, and
    /// `precision_epoch` for downstream routing (INT-3+ PAX dispatch,
    /// recall-report tagging, etc.).
    fn deserialize_batch_auto(
        &self,
        data: &[u8],
    ) -> Result<(
        Vec<ProximaRecord>,
        Option<crate::storage::persistence::write_ahead_log::v2_segment_header::V2SegmentHeader>,
    )> {
        use crate::storage::persistence::write_ahead_log::v2_segment_header::{
            PWAL_MAGIC, PWAL_PEEK_LEN, PeekedSegmentVersion, V2SegmentHeader, peek_segment_version,
        };
        // Magic check is bounded: any blob shorter than 4 bytes or that
        // doesn't start with PWAL is treated as legacy v1 and handed to
        // the existing path. This keeps the dispatch safe for all
        // pre-INT-2a writers.
        if data.len() < PWAL_PEEK_LEN || &data[..4] != PWAL_MAGIC {
            let records = self.deserialize_batch_with_schema_version(
                data,
                proximadb_records::schema_version::V1,
            )?;
            return Ok((records, None));
        }
        match peek_segment_version(data)? {
            PeekedSegmentVersion::V1 => {
                // PWAL magic + version=1 is a future-reserved layout
                // (today's v1 writer never prepends magic). Treat as
                // legacy: pass the full blob through. Once that layout
                // ships we'll either route it here or evolve the magic.
                let records = self.deserialize_batch_with_schema_version(
                    data,
                    proximadb_records::schema_version::V1,
                )?;
                Ok((records, None))
            }
            PeekedSegmentVersion::V2 => {
                let (header, consumed) = V2SegmentHeader::decode(data)?;
                let payload = &data[consumed..];
                // v2 payload uses the v2 wire shape (natural enum-aware
                // embeddings). Decode through the typed path, then
                // stamp the schema_version field (serde-skip on
                // ProximaRecord, so the decoder always defaults it).
                let mut records = self.deserialize_batch_v2(payload)?;
                for r in &mut records {
                    r.schema_version = proximadb_records::schema_version::V2;
                }
                Ok((records, Some(header)))
            }
        }
    }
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
            .serialize_batch_v2(&v2_records)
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
            let v2 = serializer.serialize_batch_v2(&v2_records).expect("v2");
            assert_eq!(
                v2, canonical_v2,
                "{format:?} v2 must match BincodeSerializer"
            );
            let decoded_v2 = serializer.deserialize_batch_v2(&v2).expect("v2 decode");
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
