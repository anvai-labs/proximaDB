// SPDX-License-Identifier: Apache-2.0
//! Values for the tests of every place that stores a [`ProximaValue`].

use std::collections::HashMap;

use crate::document_serde::LEAD;
use crate::{ProximaValue, TimeUnit};

/// One value of every kind, and documents that hold lists and objects.
pub fn every_kind() -> Vec<ProximaValue> {
    let document = serde_json::json!({ "a": [1, 2.5, null, { "b": true }], "c": {} });
    let mut all = others();
    all.extend([
        ProximaValue::Json(document.clone()),
        ProximaValue::Jsonb(document),
        ProximaValue::Json(serde_json::Value::Null),
        ProximaValue::Array(Vec::new()),
        ProximaValue::String(String::new()),
    ]);
    all
}

/// One value of every kind but `Json` and `Jsonb`. The match makes a new kind a compile
/// error here.
pub fn others() -> Vec<ProximaValue> {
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
            V::Json(_) | V::Jsonb(_) => unreachable!("not in this list"),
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
