// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! How the document of a [`ProximaValue::Json`](crate::ProximaValue::Json) or
//! [`Jsonb`](crate::ProximaValue::Jsonb) is written.
//!
//! In JSON it is the document itself. A binary format gets one byte string: [`LEAD`] and the
//! document in MessagePack. Bincode stores no types, so it wrote a bare document and could
//! never read it back; a WAL that held one kept the server from starting.
//!
//! Reading also takes the bare document that earlier versions wrote in MessagePack (data
//! files, the SQL and document WAL). The one they wrote in bincode has no types and is
//! refused.

use std::fmt;

use serde::de::value::{MapAccessDeserializer, SeqAccessDeserializer};
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Error as _, Serialize, Serializer};
use serde_json::Value;

use crate::ProximaValue;

/// Tells the byte string from what an earlier version wrote in bincode at the same place.
/// `0xc1` is in no UTF-8 text, and MessagePack never uses it.
const LEAD: &[u8] = b"\xc1JSON\x01";

pub fn serialize<S: Serializer>(document: &Value, to: S) -> Result<S::Ok, S::Error> {
    if to.is_human_readable() {
        return document.serialize(to);
    }
    let content = ProximaValue::to_jsonb_vec(document).map_err(S::Error::custom)?;
    to.serialize_bytes(&[LEAD, &content].concat())
}

pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Value, D::Error> {
    if from.is_human_readable() {
        from.deserialize_any(Document)
    } else {
        // MessagePack ignores the hint and passes on what is there.
        from.deserialize_bytes(Document)
    }
}

struct Document;

impl<'de> Visitor<'de> for Document {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON document")
    }

    fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<Value, E> {
        let content = bytes.strip_prefix(LEAD).ok_or_else(|| {
            E::custom("a JSON document that an earlier version wrote without its types")
        })?;
        ProximaValue::from_jsonb_slice(content).map_err(E::custom)
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, items: A) -> Result<Value, A::Error> {
        Value::deserialize(SeqAccessDeserializer::new(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, fields: A) -> Result<Value, A::Error> {
        Value::deserialize(MapAccessDeserializer::new(fields))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::*;
    use crate::TimeUnit;

    fn documents() -> Vec<Value> {
        let deep = (0..100).fold(json!(0.1), |inner, _| json!([inner]));
        vec![
            json!(null),
            json!(true),
            json!("1"),
            json!(""),
            json!(193),
            json!(u64::MAX),
            json!(i64::MIN),
            json!(0.1),
            json!(1.0),
            json!([]),
            json!([193, 1]),
            json!({"b": {"é": [1, null, {}]}, "a": []}),
            deep,
            json!({"text": "x".repeat(1 << 20), "list": (0..1000).collect::<Vec<_>>()}),
        ]
    }

    /// Every document in both kinds, alone and inside a list, a map and a struct.
    fn values() -> Vec<ProximaValue> {
        use ProximaValue as V;
        let map = |value: &V| HashMap::from([("k".to_string(), value.clone())]);
        documents()
            .into_iter()
            .flat_map(|document| [V::Json(document.clone()), V::Jsonb(document)])
            .flat_map(|value| {
                [
                    V::Array(vec![V::Null, value.clone(), V::Int64(1)]),
                    V::Map(map(&value)),
                    V::Struct(map(&value)),
                    value,
                ]
            })
            .collect()
    }

    #[test]
    fn a_document_is_read_back_from_every_format() {
        for value in values() {
            let bytes = bincode::serialize(&value).expect("bincode");
            assert_eq!(
                bincode::deserialize::<ProximaValue>(&bytes).expect("bincode"),
                value
            );
            let bytes = rmp_serde::to_vec_named(&value).expect("MessagePack");
            assert_eq!(
                rmp_serde::from_slice::<ProximaValue>(&bytes).expect("MessagePack"),
                value
            );
            let text = serde_json::to_string(&value).expect("JSON");
            assert_eq!(
                serde_json::from_str::<ProximaValue>(&text).expect("JSON"),
                value
            );
        }
    }

    /// Both kinds as earlier versions wrote them: the variant and the bare document.
    #[derive(serde::Serialize)]
    enum Earlier {
        Json(Value),
        Jsonb(Value),
    }

    #[test]
    fn a_document_an_earlier_version_wrote_in_messagepack_or_json_is_read() {
        for document in documents() {
            for (earlier, value) in [
                (
                    Earlier::Json(document.clone()),
                    ProximaValue::Json(document.clone()),
                ),
                (
                    Earlier::Jsonb(document.clone()),
                    ProximaValue::Jsonb(document),
                ),
            ] {
                for bytes in [
                    rmp_serde::to_vec_named(&earlier).expect("write"),
                    rmp_serde::to_vec(&earlier).expect("write"),
                ] {
                    let read: ProximaValue = rmp_serde::from_slice(&bytes).expect("read");
                    assert_eq!(read, value);
                }
                let text = serde_json::to_string(&earlier).expect("write");
                assert_eq!(
                    text,
                    serde_json::to_string(&value).expect("JSON is unchanged")
                );
            }
        }
    }

    /// Bincode names a variant by its number, so this puts the bare document after the
    /// number of the kind, and more bytes after it, as in a record.
    #[test]
    fn a_document_an_earlier_version_wrote_in_bincode_is_refused() {
        for document in documents() {
            for kind in [
                ProximaValue::Json(Value::Null),
                ProximaValue::Jsonb(Value::Null),
            ] {
                let mut earlier = bincode::serialize(&kind).expect("write")[..4].to_vec();
                earlier.extend(bincode::serialize(&document).expect("write"));
                earlier.extend([0; 64]);
                assert!(bincode::deserialize::<ProximaValue>(&earlier).is_err());
            }
        }
    }

    /// One value of every other kind. The match makes a new kind a compile error here.
    fn others() -> Vec<ProximaValue> {
        use ProximaValue as V;
        let map = || HashMap::from([("k".to_string(), V::Int64(1))]);
        let all = vec![
            V::Boolean(true),
            V::Int8(-1),
            V::Int16(-2),
            V::Int32(-3),
            V::Int64(i64::MIN),
            V::UInt8(1),
            V::UInt16(2),
            V::UInt32(3),
            V::UInt64(u64::MAX),
            V::Float16(0.5),
            V::Float32(f32::MIN_POSITIVE),
            V::Float64(0.1),
            V::Decimal("12.30".into()),
            V::String("text".into()),
            V::Symbol("symbol".into()),
            V::Binary(LEAD.to_vec()),
            V::Date(-1),
            V::Time(1, TimeUnit::Microsecond),
            V::Timestamp(2, TimeUnit::Nanosecond),
            V::TimestampTz(3, TimeUnit::Second),
            V::Uuid([7; 16]),
            V::ULID([8; 16]),
            V::Array(vec![V::Int64(1), V::Null]),
            V::Map(map()),
            V::Struct(map()),
            V::DenseVector(vec![1.0]),
            V::SparseVector {
                indices: vec![1],
                values: vec![2.0],
            },
            V::BinaryVector(vec![1]),
            V::Null,
        ];
        for value in &all {
            match value {
                V::Json(_) | V::Jsonb(_) => unreachable!("the kinds this module writes"),
                V::Boolean(_) | V::Int8(_) | V::Int16(_) | V::Int32(_) | V::Int64(_) => {}
                V::UInt8(_) | V::UInt16(_) | V::UInt32(_) | V::UInt64(_) => {}
                V::Float16(_) | V::Float32(_) | V::Float64(_) | V::Decimal(_) => {}
                V::String(_) | V::Symbol(_) | V::Binary(_) | V::Uuid(_) | V::ULID(_) => {}
                V::Date(_) | V::Time(..) | V::Timestamp(..) | V::TimestampTz(..) => {}
                V::Array(_) | V::Map(_) | V::Struct(_) | V::Null => {}
                V::DenseVector(_) | V::SparseVector { .. } | V::BinaryVector(_) => {}
            }
        }
        all
    }

    /// What the code before this module wrote for [`others`], in bincode and in MessagePack.
    const EARLIER_BINCODE: &str = "1d00000000000000000000000101000000ff02000000feff03000000fdffffff0400000000000000\
        000000800500000001060000000200070000000300000008000000ffffffffffffffff0900000000\
        00003f0a000000000080000b0000009a9999999999b93f0c000000050000000000000031322e3330\
        0d0000000400000000000000746578740e000000060000000000000073796d626f6c0f0000000600\
        000000000000c14a534f4e0110000000ffffffff1100000001000000000000000200000012000000\
        02000000000000000300000013000000030000000000000000000000140000000707070707070707\
        07070707070707071500000008080808080808080808080808080808180000000200000000000000\
        0400000001000000000000001e00000019000000010000000000000001000000000000006b040000\
        0001000000000000001a000000010000000000000001000000000000006b04000000010000000000\
        00001b00000001000000000000000000803f1c000000010000000000000001000000010000000000\
        0000000000401d0000000100000000000000011e000000";
    const EARLIER_MESSAGEPACK: &str = "dc001d81a7426f6f6c65616ec381a4496e7438ff81a5496e743136fe81a5496e743332fd81a5496e\
        743634d3800000000000000081a555496e74380181a655496e7431360281a655496e7433320381a6\
        55496e743634cfffffffffffffffff81a7466c6f61743136ca3f00000081a7466c6f61743332ca00\
        80000081a7466c6f61743634cb3fb999999999999a81a7446563696d616ca531322e333081a65374\
        72696e67a47465787481a653796d626f6ca673796d626f6c81a642696e61727996ccc14a534f4e01\
        81a444617465ff81a454696d659201ab4d6963726f7365636f6e6481a954696d657374616d709202\
        aa4e616e6f7365636f6e6481ab54696d657374616d70547a9203a65365636f6e6481a455756964dc\
        00100707070707070707070707070707070781a4554c4944dc001008080808080808080808080808\
        08080881a541727261799281a5496e74363401a44e756c6c81a34d617081a16b81a5496e74363401\
        81a653747275637481a16b81a5496e7436340181ab44656e7365566563746f7291ca3f80000081ac\
        537061727365566563746f7282a7696e64696365739101a676616c75657391ca4000000081ac4269\
        6e617279566563746f729101a44e756c6c";

    #[test]
    fn every_other_kind_keeps_its_bytes() {
        let hex = |bytes: Vec<u8>| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let bincode = hex(bincode::serialize(&others()).expect("bincode"));
        let messagepack = hex(rmp_serde::to_vec_named(&others()).expect("MessagePack"));
        assert_eq!(bincode, EARLIER_BINCODE);
        assert_eq!(messagepack, EARLIER_MESSAGEPACK);
        for value in others() {
            let bytes = bincode::serialize(&value).expect("write");
            assert_eq!(
                bincode::deserialize::<ProximaValue>(&bytes).expect("read"),
                value
            );
        }
    }
}
