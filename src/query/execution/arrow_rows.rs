// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Unified columnar Arrow → [`RelationalRow`] / [`ExecutionPipelineResult`]
//! conversion shared across execution backends (DataFusion, native vectorized,
//! DuckDB).
//!
//! Zero `datafusion::` imports (ADR-039): depends only on `arrow_array`,
//! `arrow_schema`, `arrow`, and `proximadb_*` crates so `--no-default-features`
//! and `native_engine` compile cleanly without `datafusion-integration`.

use arrow::util::display::{ArrayFormatter, FormatOptions};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal128Array,
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, LargeBinaryArray,
    LargeStringArray, RecordBatch, StringArray, StringViewArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Schema, TimeUnit as ArrowTimeUnit};
use proximadb_data_model::{ProximaType, ProximaValue, TimeUnit};
use proximadb_relational_types::{ColumnInfo, RelationalRow, RelationalSchema};

use crate::query::execution::engine::ExecutionPipelineResult;

/// Map an Arrow [`DataType`] to the canonical relational [`ProximaType`].
pub(crate) fn arrow_type_to_proxima(dt: &DataType) -> ProximaType {
    match dt {
        DataType::Boolean => ProximaType::Boolean,
        DataType::Int8 => ProximaType::Int8,
        DataType::Int16 => ProximaType::Int16,
        DataType::Int32 => ProximaType::Int32,
        DataType::Int64 => ProximaType::Int64,
        DataType::UInt8 => ProximaType::UInt8,
        DataType::UInt16 => ProximaType::UInt16,
        DataType::UInt32 => ProximaType::UInt32,
        DataType::UInt64 => ProximaType::UInt64,
        DataType::Float16 | DataType::Float32 => ProximaType::Float32,
        DataType::Float64 => ProximaType::Float64,
        DataType::Decimal128(precision, scale) if *scale >= 0 => ProximaType::Decimal {
            precision: *precision,
            scale: *scale as u8,
        },
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => ProximaType::String,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => ProximaType::Binary,
        DataType::Date32 => ProximaType::Date,
        DataType::Date64 => ProximaType::Timestamp(TimeUnit::Millisecond),
        DataType::Timestamp(_, _) => ProximaType::Timestamp(TimeUnit::Microsecond),
        _ => ProximaType::String,
    }
}

/// Convert an Arrow [`Schema`] to a [`RelationalSchema`].
pub(crate) fn arrow_schema_to_relational(arrow_schema: &Schema) -> RelationalSchema {
    let columns: Vec<ColumnInfo> = arrow_schema
        .fields()
        .iter()
        .map(|f| {
            ColumnInfo::new(
                f.name().clone(),
                arrow_type_to_proxima(f.data_type()),
                f.is_nullable(),
            )
        })
        .collect();
    RelationalSchema::new(columns)
}

/// Extract a single cell from an Arrow [`Array`] as a [`ProximaValue`].
pub(crate) fn arrow_cell_to_proxima(array: &dyn Array, row: usize) -> ProximaValue {
    if array.is_null(row) {
        return ProximaValue::Null;
    }
    macro_rules! v {
        ($t:ty, $ctor:path) => {
            array
                .as_any()
                .downcast_ref::<$t>()
                .map(|a| $ctor(a.value(row)))
        };
    }
    match array.data_type() {
        // A NULL-typed column (`SELECT NULL`) is null in every row, but carries
        // no validity buffer, so `is_null` above does not see it.
        DataType::Null => Some(ProximaValue::Null),
        DataType::Boolean => v!(BooleanArray, ProximaValue::Boolean),
        DataType::Int8 => v!(Int8Array, ProximaValue::Int8),
        DataType::Int16 => v!(Int16Array, ProximaValue::Int16),
        DataType::Int32 => v!(Int32Array, ProximaValue::Int32),
        DataType::Int64 => v!(Int64Array, ProximaValue::Int64),
        DataType::UInt8 => v!(UInt8Array, ProximaValue::UInt8),
        DataType::UInt16 => v!(UInt16Array, ProximaValue::UInt16),
        DataType::UInt32 => v!(UInt32Array, ProximaValue::UInt32),
        DataType::UInt64 => v!(UInt64Array, ProximaValue::UInt64),
        DataType::Float32 => v!(Float32Array, ProximaValue::Float32),
        DataType::Float64 => v!(Float64Array, ProximaValue::Float64),
        DataType::Decimal128(_, scale) if *scale >= 0 => array
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .map(|a| ProximaValue::Decimal(a.value_as_string(row))),
        DataType::Utf8 => array
            .as_any()
            .downcast_ref::<StringArray>()
            .map(|a| ProximaValue::String(a.value(row).to_string())),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map(|a| ProximaValue::String(a.value(row).to_string())),
        DataType::Utf8View => array
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map(|a| ProximaValue::String(a.value(row).to_string())),
        DataType::Binary => array
            .as_any()
            .downcast_ref::<BinaryArray>()
            .map(|a| ProximaValue::Binary(a.value(row).to_vec())),
        DataType::LargeBinary => array
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .map(|a| ProximaValue::Binary(a.value(row).to_vec())),
        DataType::BinaryView => array
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .map(|a| ProximaValue::Binary(a.value(row).to_vec())),
        DataType::Date32 => v!(Date32Array, ProximaValue::Date),
        DataType::Date64 => array
            .as_any()
            .downcast_ref::<Date64Array>()
            .map(|a| ProximaValue::Timestamp(a.value(row), TimeUnit::Millisecond)),
        DataType::Timestamp(unit, _) => match unit {
            ArrowTimeUnit::Second => array
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .map(|a| ProximaValue::Timestamp(a.value(row), TimeUnit::Second)),
            ArrowTimeUnit::Millisecond => array
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .map(|a| ProximaValue::Timestamp(a.value(row), TimeUnit::Millisecond)),
            ArrowTimeUnit::Microsecond => array
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .map(|a| ProximaValue::Timestamp(a.value(row), TimeUnit::Microsecond)),
            ArrowTimeUnit::Nanosecond => array
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .map(|a| ProximaValue::Timestamp(a.value(row), TimeUnit::Nanosecond)),
        },
        _ => None,
    }
    .unwrap_or_else(
        || match ArrayFormatter::try_new(array, &FormatOptions::default()) {
            Ok(f) => ProximaValue::String(f.value(row).to_string()),
            Err(_) => ProximaValue::Null,
        },
    )
}

/// Push one typed Arrow column into every row with a hoisted null-free fast path.
#[inline]
fn push_typed_column<A, F>(array: &A, rows: &mut [RelationalRow], mut value_at: F)
where
    A: Array,
    F: FnMut(&A, usize) -> ProximaValue,
{
    if array.null_count() == 0 {
        for (r, row) in rows.iter_mut().enumerate() {
            row.push(value_at(array, r));
        }
    } else {
        for (r, row) in rows.iter_mut().enumerate() {
            if array.is_null(r) {
                row.push(ProximaValue::Null);
            } else {
                row.push(value_at(array, r));
            }
        }
    }
}

/// Dispatch one Arrow column once per batch into `rows`, falling back to a
/// single per-column [`ArrayFormatter`] for uncommon display-only types.
fn push_column_any(array: &dyn Array, rows: &mut [RelationalRow]) {
    macro_rules! push_as {
        ($t:ty, |$a:ident, $r:ident| $val:expr) => {
            if let Some(typed) = array.as_any().downcast_ref::<$t>() {
                push_typed_column(typed, rows, |$a, $r| $val);
                return;
            }
        };
    }

    match array.data_type() {
        DataType::Null => {
            for row in rows.iter_mut() {
                row.push(ProximaValue::Null);
            }
            return;
        }
        DataType::Boolean => push_as!(BooleanArray, |a, r| ProximaValue::Boolean(a.value(r))),
        DataType::Int8 => push_as!(Int8Array, |a, r| ProximaValue::Int8(a.value(r))),
        DataType::Int16 => push_as!(Int16Array, |a, r| ProximaValue::Int16(a.value(r))),
        DataType::Int32 => push_as!(Int32Array, |a, r| ProximaValue::Int32(a.value(r))),
        DataType::Int64 => push_as!(Int64Array, |a, r| ProximaValue::Int64(a.value(r))),
        DataType::UInt8 => push_as!(UInt8Array, |a, r| ProximaValue::UInt8(a.value(r))),
        DataType::UInt16 => push_as!(UInt16Array, |a, r| ProximaValue::UInt16(a.value(r))),
        DataType::UInt32 => push_as!(UInt32Array, |a, r| ProximaValue::UInt32(a.value(r))),
        DataType::UInt64 => push_as!(UInt64Array, |a, r| ProximaValue::UInt64(a.value(r))),
        DataType::Float32 => push_as!(Float32Array, |a, r| ProximaValue::Float32(a.value(r))),
        DataType::Float64 => push_as!(Float64Array, |a, r| ProximaValue::Float64(a.value(r))),
        DataType::Decimal128(_, scale) if *scale >= 0 => {
            push_as!(Decimal128Array, |a, r| {
                ProximaValue::Decimal(a.value_as_string(r))
            });
        }
        DataType::Utf8 => {
            push_as!(StringArray, |a, r| ProximaValue::String(
                a.value(r).to_string()
            ));
        }
        DataType::LargeUtf8 => {
            push_as!(LargeStringArray, |a, r| {
                ProximaValue::String(a.value(r).to_string())
            });
        }
        DataType::Utf8View => {
            push_as!(StringViewArray, |a, r| {
                ProximaValue::String(a.value(r).to_string())
            });
        }
        DataType::Binary => {
            push_as!(BinaryArray, |a, r| ProximaValue::Binary(
                a.value(r).to_vec()
            ));
        }
        DataType::LargeBinary => {
            push_as!(LargeBinaryArray, |a, r| {
                ProximaValue::Binary(a.value(r).to_vec())
            });
        }
        DataType::BinaryView => {
            push_as!(BinaryViewArray, |a, r| {
                ProximaValue::Binary(a.value(r).to_vec())
            });
        }
        DataType::Date32 => push_as!(Date32Array, |a, r| ProximaValue::Date(a.value(r))),
        DataType::Date64 => {
            push_as!(Date64Array, |a, r| {
                ProximaValue::Timestamp(a.value(r), TimeUnit::Millisecond)
            });
        }
        DataType::Timestamp(unit, _) => match unit {
            ArrowTimeUnit::Second => {
                push_as!(TimestampSecondArray, |a, r| {
                    ProximaValue::Timestamp(a.value(r), TimeUnit::Second)
                });
            }
            ArrowTimeUnit::Millisecond => {
                push_as!(TimestampMillisecondArray, |a, r| {
                    ProximaValue::Timestamp(a.value(r), TimeUnit::Millisecond)
                });
            }
            ArrowTimeUnit::Microsecond => {
                push_as!(TimestampMicrosecondArray, |a, r| {
                    ProximaValue::Timestamp(a.value(r), TimeUnit::Microsecond)
                });
            }
            ArrowTimeUnit::Nanosecond => {
                push_as!(TimestampNanosecondArray, |a, r| {
                    ProximaValue::Timestamp(a.value(r), TimeUnit::Nanosecond)
                });
            }
        },
        _ => {}
    }

    // Fallback: construct one ArrayFormatter for the whole column.
    match ArrayFormatter::try_new(array, &FormatOptions::default()) {
        Ok(formatter) => {
            if array.null_count() == 0 {
                for (r, row) in rows.iter_mut().enumerate() {
                    row.push(ProximaValue::String(formatter.value(r).to_string()));
                }
            } else {
                for (r, row) in rows.iter_mut().enumerate() {
                    if array.is_null(r) {
                        row.push(ProximaValue::Null);
                    } else {
                        row.push(ProximaValue::String(formatter.value(r).to_string()));
                    }
                }
            }
        }
        Err(_) => {
            for row in rows.iter_mut() {
                row.push(ProximaValue::Null);
            }
        }
    }
}

/// Append one [`RecordBatch`]'s rows into `out` using column-major once-per-batch
/// type dispatch.
fn append_record_batch_rows(batch: &RecordBatch, out: &mut Vec<RelationalRow>) {
    let num_rows = batch.num_rows();
    if num_rows == 0 {
        return;
    }
    let ncols = batch.num_columns();
    let start = out.len();
    out.resize_with(start + num_rows, || Vec::with_capacity(ncols));
    let slice = &mut out[start..];
    for c in 0..ncols {
        push_column_any(batch.column(c).as_ref(), slice);
    }
}

/// Convert a [`RecordBatch`] into [`RelationalRow`]s using column-major
/// once-per-batch type dispatch.
#[cfg_attr(not(feature = "datafusion-integration"), allow(dead_code))]
pub(crate) fn record_batch_to_rows(batch: &RecordBatch) -> Vec<RelationalRow> {
    let mut rows = Vec::with_capacity(batch.num_rows());
    append_record_batch_rows(batch, &mut rows);
    rows
}

/// Convert a slice of [`RecordBatch`]es and their [`Schema`] into an
/// [`ExecutionPipelineResult`], pre-allocating total row capacity upfront.
pub(crate) fn record_batches_to_pipeline_result(
    arrow_schema: &Schema,
    batches: &[RecordBatch],
) -> ExecutionPipelineResult {
    let schema = arrow_schema_to_relational(arrow_schema);
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut rows: Vec<RelationalRow> = Vec::with_capacity(total_rows);
    for batch in batches {
        append_record_batch_rows(batch, &mut rows);
    }
    ExecutionPipelineResult { schema, rows }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        ArrayRef, FixedSizeBinaryArray, NullArray, RecordBatchOptions, builder::ListBuilder,
    };
    use arrow_schema::Field;
    use std::sync::Arc;

    fn assert_batch_matches_cell_by_cell(batch: &RecordBatch) {
        let rows = record_batch_to_rows(batch);
        assert_eq!(rows.len(), batch.num_rows());
        for (r, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), batch.num_columns());
            for (c, cell) in row.iter().enumerate() {
                let expected = arrow_cell_to_proxima(batch.column(c).as_ref(), r);
                assert_eq!(
                    cell,
                    &expected,
                    "row {r} col {c} ({}) mismatch",
                    batch.schema().field(c).name()
                );
            }
        }
    }

    #[test]
    fn empty_and_zero_column_batches() {
        // 0 rows, N columns.
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]));
        let empty = RecordBatch::new_empty(schema.clone());
        assert!(record_batch_to_rows(&empty).is_empty());
        let res = record_batches_to_pipeline_result(&schema, &[empty]);
        assert_eq!(res.schema.columns.len(), 2);
        assert!(res.rows.is_empty());

        // N rows, 0 columns (e.g., COUNT(*) or constant subplan).
        let zero_col_schema = Arc::new(Schema::empty());
        let zero_col_batch = RecordBatch::try_new_with_options(
            zero_col_schema.clone(),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(4)),
        )
        .unwrap();
        let rows = record_batch_to_rows(&zero_col_batch);
        assert_eq!(rows.len(), 4);
        assert!(rows.iter().all(Vec::is_empty));
        let res = record_batches_to_pipeline_result(&zero_col_schema, &[zero_col_batch]);
        assert!(res.schema.columns.is_empty());
        assert_eq!(res.rows.len(), 4);
        assert!(res.rows.iter().all(Vec::is_empty));
    }

    #[test]
    fn all_supported_types_with_nulls_and_fast_paths_match_cell_by_cell() {
        let dec_with_null = Decimal128Array::from(vec![Some(12345_i128), None, Some(-99_i128)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let dec_no_null = Decimal128Array::from(vec![100_i128, 200, 300])
            .with_precision_and_scale(8, 2)
            .unwrap();
        let fixed_bin = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            vec![Some([0xde_u8, 0xad]), None, Some([0xbe, 0xef])].into_iter(),
            2,
        )
        .unwrap();
        let mut list_builder = ListBuilder::new(arrow_array::builder::Int32Builder::new());
        list_builder.values().append_value(1);
        list_builder.values().append_value(2);
        list_builder.append(true);
        list_builder.append(false);
        list_builder.values().append_value(3);
        list_builder.append(true);
        let list_arr = list_builder.finish();

        let columns: Vec<(&str, ArrayRef)> = vec![
            ("null_col", Arc::new(NullArray::new(3))),
            (
                "bool_null",
                Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)])),
            ),
            (
                "bool_fast",
                Arc::new(BooleanArray::from(vec![false, true, false])),
            ),
            (
                "i8",
                Arc::new(Int8Array::from(vec![Some(-8), None, Some(7)])),
            ),
            ("i16", Arc::new(Int16Array::from(vec![-16, 0, 16]))),
            (
                "i32",
                Arc::new(Int32Array::from(vec![Some(1), None, Some(-1)])),
            ),
            ("i64", Arc::new(Int64Array::from(vec![10, 20, 30]))),
            (
                "u8",
                Arc::new(UInt8Array::from(vec![Some(1), None, Some(255)])),
            ),
            ("u16", Arc::new(UInt16Array::from(vec![0, 100, 65535]))),
            (
                "u32",
                Arc::new(UInt32Array::from(vec![Some(42), None, Some(99)])),
            ),
            ("u64", Arc::new(UInt64Array::from(vec![1, 2, 3]))),
            (
                "f32",
                Arc::new(Float32Array::from(vec![Some(1.5), None, Some(-2.25)])),
            ),
            ("f64", Arc::new(Float64Array::from(vec![0.5, -0.5, 3.25]))),
            ("dec_null", Arc::new(dec_with_null)),
            ("dec_fast", Arc::new(dec_no_null)),
            (
                "utf8",
                Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
            ),
            (
                "large_utf8",
                Arc::new(LargeStringArray::from(vec!["x", "y", "z"])),
            ),
            (
                "utf8_view",
                Arc::new(StringViewArray::from(vec![
                    Some("short"),
                    None,
                    Some("a longer string view value"),
                ])),
            ),
            (
                "binary",
                Arc::new(BinaryArray::from_opt_vec(vec![
                    Some(b"ab"),
                    None,
                    Some(b"cd"),
                ])),
            ),
            (
                "large_binary",
                Arc::new(LargeBinaryArray::from_vec(vec![b"1", b"2", b"3"])),
            ),
            (
                "binary_view",
                Arc::new(BinaryViewArray::from(vec![
                    Some(&b"hi"[..]),
                    None,
                    Some(&b"a longer binary view payload"[..]),
                ])),
            ),
            (
                "date32",
                Arc::new(Date32Array::from(vec![Some(100), None, Some(200)])),
            ),
            (
                "date64",
                Arc::new(Date64Array::from(vec![1_000, 2_000, 3_000])),
            ),
            (
                "ts_s",
                Arc::new(TimestampSecondArray::from(vec![Some(1), None, Some(3)])),
            ),
            (
                "ts_ms",
                Arc::new(TimestampMillisecondArray::from(vec![10, 20, 30])),
            ),
            (
                "ts_us",
                Arc::new(
                    TimestampMicrosecondArray::from(vec![Some(100), None, Some(300)])
                        .with_timezone("UTC"),
                ),
            ),
            (
                "ts_ns",
                Arc::new(TimestampNanosecondArray::from(vec![1_000, 2_000, 3_000])),
            ),
            ("fixed_bin_fallback", Arc::new(fixed_bin)),
            ("list_fallback", Arc::new(list_arr)),
        ];

        let fields: Vec<Field> = columns
            .iter()
            .map(|(name, arr)| Field::new(*name, arr.data_type().clone(), true))
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let arrays: Vec<ArrayRef> = columns.into_iter().map(|(_, arr)| arr).collect();
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();

        assert_batch_matches_cell_by_cell(&batch);

        // Spot-check key typed conversions and schema mapping.
        let res = record_batches_to_pipeline_result(&schema, &[batch.clone(), batch]);
        assert_eq!(res.rows.len(), 6);
        assert_eq!(res.rows[0][0], ProximaValue::Null);
        assert_eq!(res.rows[0][1], ProximaValue::Boolean(true));
        assert_eq!(res.rows[1][1], ProximaValue::Null);
        assert_eq!(res.rows[0][13], ProximaValue::Decimal("123.45".into()));
        assert_eq!(res.rows[1][13], ProximaValue::Null);
        assert_eq!(res.rows[2][13], ProximaValue::Decimal("-0.99".into()));
        assert_eq!(res.rows[0][17], ProximaValue::String("short".into()));
        assert_eq!(res.rows[1][17], ProximaValue::Null);
        assert_eq!(
            res.rows[2][17],
            ProximaValue::String("a longer string view value".into())
        );
        assert_eq!(res.rows[0][20], ProximaValue::Binary(b"hi".to_vec()));
        assert_eq!(res.rows[1][20], ProximaValue::Null);
        assert_eq!(
            res.rows[2][20],
            ProximaValue::Binary(b"a longer binary view payload".to_vec())
        );
        assert_eq!(res.rows[0][21], ProximaValue::Date(100));
        assert_eq!(
            res.rows[0][22],
            ProximaValue::Timestamp(1_000, TimeUnit::Millisecond)
        );
        assert_eq!(
            res.rows[0][23],
            ProximaValue::Timestamp(1, TimeUnit::Second)
        );
        assert_eq!(
            res.rows[0][24],
            ProximaValue::Timestamp(10, TimeUnit::Millisecond)
        );
        assert_eq!(
            res.rows[0][25],
            ProximaValue::Timestamp(100, TimeUnit::Microsecond)
        );
        assert_eq!(
            res.rows[0][26],
            ProximaValue::Timestamp(1_000, TimeUnit::Nanosecond)
        );
        // Fallback types format non-nulls as String and preserve Null.
        assert!(matches!(res.rows[0][27], ProximaValue::String(_)));
        assert_eq!(res.rows[1][27], ProximaValue::Null);
        assert_eq!(res.rows[0][28], ProximaValue::String("[1, 2]".into()));
        assert_eq!(res.rows[1][28], ProximaValue::Null);

        // Schema mappings for view types and decimals.
        assert_eq!(
            res.schema.columns[13].ty,
            ProximaType::Decimal {
                precision: 10,
                scale: 2
            }
        );
        assert_eq!(res.schema.columns[17].ty, ProximaType::String);
        assert_eq!(res.schema.columns[20].ty, ProximaType::Binary);
        assert_eq!(res.schema.columns[21].ty, ProximaType::Date);
        assert_eq!(
            res.schema.columns[22].ty,
            ProximaType::Timestamp(TimeUnit::Millisecond)
        );
        assert_eq!(
            res.schema.columns[25].ty,
            ProximaType::Timestamp(TimeUnit::Microsecond)
        );
    }
}
