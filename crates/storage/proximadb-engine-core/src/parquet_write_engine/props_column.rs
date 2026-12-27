// SPDX-License-Identifier: Apache-2.0
//! The column that holds every property of a row.
//!
//! It is written as SST writes the properties of a row: the whole tree in MessagePack, null
//! for a row without properties. The typed columns of filterable properties only serve
//! pruning; they hold no value that their type cannot hold exactly, so no reader takes a
//! property from them.

use anyhow::{Context, Result};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray,
};
use proximadb_data_model::{ProximaValue, TimeUnit};
use proximadb_records::{ProximaRecord, ProximaTree, ProximaTreeNode};
use proximadb_storage_common::columnar_constants::FIELD_PROPS_MSGPACK;
use proximadb_storage_common::columnar_schema_full::{ColumnarFilterableSpec, FilterableData};
use std::sync::Arc;

/// The column for `records`.
pub fn encode(records: &[ProximaRecord]) -> Result<BinaryArray> {
    let rows = records
        .iter()
        .map(|record| {
            (!record.props.is_empty())
                .then(|| rmp_serde::to_vec_named(&record.props))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows.iter().map(|row| row.as_deref()).collect())
}

/// The typed column of one filterable property: null where the row has no such property, or
/// one that the declared type does not hold exactly.
pub fn typed(records: &[ProximaRecord], column: &ColumnarFilterableSpec) -> ArrayRef {
    let values = records
        .iter()
        .map(|record| match record.props.get(&column.name) {
            Some(ProximaTreeNode::Value(value)) => Some(value),
            _ => None,
        });
    match column.data_type {
        FilterableData::Integer => Arc::new(values.map(|v| integer(v?)).collect::<Int64Array>()),
        FilterableData::Float => Arc::new(values.map(|v| float(v?)).collect::<Float64Array>()),
        FilterableData::Boolean => Arc::new(
            values
                .map(|v| match v? {
                    ProximaValue::Boolean(b) => Some(*b),
                    _ => None,
                })
                .collect::<BooleanArray>(),
        ),
        FilterableData::Datetime => Arc::new(
            values
                .map(|v| microseconds(v?))
                .collect::<TimestampMicrosecondArray>(),
        ),
        _ => Arc::new(
            values
                .map(|v| match v? {
                    ProximaValue::String(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect::<StringArray>(),
        ),
    }
}

fn integer(value: &ProximaValue) -> Option<i64> {
    match value {
        ProximaValue::Int8(i) => Some((*i).into()),
        ProximaValue::Int16(i) => Some((*i).into()),
        ProximaValue::Int32(i) => Some((*i).into()),
        ProximaValue::Int64(i) => Some(*i),
        ProximaValue::UInt8(i) => Some((*i).into()),
        ProximaValue::UInt16(i) => Some((*i).into()),
        ProximaValue::UInt32(i) => Some((*i).into()),
        ProximaValue::UInt64(i) => i64::try_from(*i).ok(),
        _ => None,
    }
}

fn float(value: &ProximaValue) -> Option<f64> {
    match value {
        ProximaValue::Float16(f) | ProximaValue::Float32(f) => Some((*f).into()),
        ProximaValue::Float64(f) => Some(*f),
        // A double holds every integer up to 2^53.
        _ => integer(value)
            .filter(|i| i.unsigned_abs() <= 1 << f64::MANTISSA_DIGITS)
            .map(|i| i as f64),
    }
}

fn microseconds(value: &ProximaValue) -> Option<i64> {
    let (ProximaValue::Timestamp(t, unit) | ProximaValue::TimestampTz(t, unit)) = value else {
        return None;
    };
    match unit {
        TimeUnit::Second => t.checked_mul(1_000_000),
        TimeUnit::Millisecond => t.checked_mul(1_000),
        TimeUnit::Microsecond => Some(*t),
        TimeUnit::Nanosecond => (t % 1_000 == 0).then_some(t / 1_000),
    }
}

/// The properties of one row of `batch`.
///
/// A file without the column was written by a version before 0.8.1. Its properties are
/// incomplete, so it is refused rather than read as if they were all there.
pub fn decode(batch: &RecordBatch, row: usize) -> Result<ProximaTree> {
    let column = batch
        .column_by_name(FIELD_PROPS_MSGPACK)
        .with_context(|| {
            format!(
                "the segment has no column '{FIELD_PROPS_MSGPACK}': a version before 0.8.1 \
                 wrote it; load the data again"
            )
        })?
        .as_any()
        .downcast_ref::<BinaryArray>()
        .with_context(|| format!("column '{FIELD_PROPS_MSGPACK}' is not binary"))?;
    if column.is_null(row) {
        return Ok(ProximaTree::new());
    }
    rmp_serde::from_slice(column.value(row))
        .with_context(|| format!("column '{FIELD_PROPS_MSGPACK}', row {row}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read<A: Array + Clone + 'static>(kind: FilterableData, values: Vec<ProximaValue>) -> A {
        let column = ColumnarFilterableSpec {
            name: "p".to_string(),
            data_type: kind,
            nullable: true,
            indexed: false,
            estimated_cardinality: None,
        };
        let records: Vec<_> = values
            .into_iter()
            .map(|value| ProximaRecord {
                props: [("p".to_string(), ProximaTreeNode::Value(value))].into(),
                ..Default::default()
            })
            .collect();
        typed(&records, &column)
            .as_any()
            .downcast_ref::<A>()
            .unwrap()
            .clone()
    }

    /// Pruning compares a filter with these values, so a rounded one would hide rows.
    #[test]
    fn a_typed_column_holds_exact_values_only() {
        use ProximaValue as V;
        let text = || V::String("5".into());
        assert_eq!(
            read::<Int64Array>(
                FilterableData::Integer,
                vec![
                    V::Int8(-1),
                    V::UInt64(7),
                    V::UInt64(u64::MAX),
                    V::Float64(2.5),
                    text()
                ]
            ),
            Int64Array::from(vec![Some(-1), Some(7), None, None, None])
        );
        assert_eq!(
            read::<Float64Array>(
                FilterableData::Float,
                vec![
                    V::Float32(0.5),
                    V::Int64(3),
                    V::Int64((1 << 53) + 1),
                    text()
                ]
            ),
            Float64Array::from(vec![Some(0.5), Some(3.0), None, None])
        );
        assert_eq!(
            read::<TimestampMicrosecondArray>(
                FilterableData::Datetime,
                vec![
                    V::Timestamp(2, TimeUnit::Second),
                    V::TimestampTz(3_000, TimeUnit::Nanosecond),
                    V::Timestamp(3_001, TimeUnit::Nanosecond),
                    V::Timestamp(i64::MAX, TimeUnit::Second),
                    V::Int64(1),
                ]
            ),
            TimestampMicrosecondArray::from(vec![Some(2_000_000), Some(3), None, None, None])
        );
    }
}
