//! # proxima_arrow — canonical `ProximaRecord` → Arrow `RecordBatch` converter (F1.5)
//!
//! The single, schema-driven home for turning canonical [`ProximaRecord`]s into an Arrow
//! [`RecordBatch`]. It is the data-plane companion to [`ProximaSchema::to_arrow_schema`]
//! (the *schema* plane): the Arrow schema is taken verbatim from the [`ProximaSchema`], and
//! each column's values are materialized into the exact Arrow array type that
//! [`ProximaColumn::to_arrow_type`] declares — so the produced batch always satisfies
//! `RecordBatch::try_new` against `schema.to_arrow_schema()`.
//!
//! ## Why this exists
//!
//! Three ad-hoc converters predate this one and each loses information:
//! - `src/connectors/spark.rs` (`proxima_records_to_record_batch`) — **id + vector only**;
//!   per-record `props` were an explicit "follow-up".
//! - `src/storage/formats/arrow_conversion.rs` — `VectorRecord`-based (legacy edge type).
//! - `codec.rs::vector_records_to_batch` — collapses all props into one `StructArray`.
//!
//! This module fixes the prop-collapse class at the source: every non-deleted
//! [`ProximaColumn`] becomes its own typed, null-masked Arrow column, read from
//! `record.props` (via [`tree_get`]) for scalar columns and from `record.embeddings` for the
//! vector column. It unblocks the warehouse base-tier write path (F2
//! `write_records_to_parquet` = this converter + a parquet write over `ProximaObjectStore`)
//! and read-side schema/row fidelity (F5).
//!
//! ## Mapping contract
//!
//! Columns are emitted in `schema.columns` order, skipping tombstoned (`is_deleted`) ones,
//! matching `to_arrow_schema`. For each column:
//! - **Scalar columns** read `tree_get(&record.props, &col.name)`. An absent key, a
//!   [`ProximaValue::Null`], or a value that cannot be coerced to the column's family yields
//!   an Arrow null (NOT an error — sparse props are normal). Cross-family coercions are
//!   modest and lossless-widening only (any integer → a wider int; any int/float → float).
//! - **Vector columns** ([`ProximaType::DenseVector`]) read the prop named like the column,
//!   else the record's unnamed vector ([`unnamed_vector`]), and
//!   encode the fp32 values as little-endian bytes into a `FixedSizeBinary(dimension * 4)`
//!   array — exactly the Arrow type `to_arrow_type` declares. No vector, or an empty one, is
//!   null; a dimension mismatch is a hard error (it would corrupt the fixed-width layout).
//!
//! Complex/temporal/decimal column types that have no scalar `props` representation yet
//! return a [`StorageError::Serialization`] (with an "unsupported column type" message)
//! rather than silently emitting nulls, so the gap is visible to the caller.

use std::sync::Arc;

use arrow_array::builder::{
    BinaryBuilder, BooleanBuilder, Date32Builder, Decimal128Builder, FixedSizeBinaryBuilder,
    Float32Builder, Float64Builder, Int8Builder, Int16Builder, Int32Builder, Int64Builder,
    StringBuilder, UInt8Builder, UInt16Builder, UInt32Builder, UInt64Builder,
};
use std::collections::HashMap;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, FixedSizeBinaryArray,
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, LargeStringArray,
    RecordBatch, StringArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use proximadb_kernel::error::StorageError;
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode, ProximaValue, tree_get};

use proximadb_data_model::{ProximaType, TimeUnit as DmTimeUnit, VectorElement as DmVectorElement};

use crate::proxima_schema::{ProximaColumn, ProximaSchema};

/// Convert a slice of canonical [`ProximaRecord`]s into an Arrow [`RecordBatch`] whose schema
/// is `schema.to_arrow_schema()` and whose columns are materialized per the mapping contract
/// documented at the module level.
///
/// Returns a [`StorageError::Serialization`] for column types without a scalar `props`
/// materialization yet, and [`StorageError::InvalidDimension`] when an embedding's length
/// does not match its declared vector dimension.
pub fn proxima_records_to_record_batch(
    records: &[ProximaRecord],
    schema: &ProximaSchema,
) -> Result<RecordBatch, StorageError> {
    let arrow_schema = schema.to_arrow_schema();

    let mut columns: Vec<ArrayRef> = Vec::with_capacity(arrow_schema.fields().len());
    for col in schema.columns.iter().filter(|c| !c.is_deleted) {
        columns.push(build_column(records, col, &schema.columns)?);
    }

    RecordBatch::try_new(arrow_schema, columns).map_err(|e| {
        StorageError::Serialization(format!("proxima_arrow: RecordBatch::try_new failed: {e}"))
    })
}

// ---------------------------------------------------------------------------
// TD-USUB-11 — reserved system columns for a FAITHFUL canonical-record round trip
// ---------------------------------------------------------------------------
//
// `proxima_records_to_record_batch` above materializes **only declared schema
// columns**, reading each value out of `props`. Every field that lives on
// `ProximaRecord` itself rather than in `props` — identity and lifecycle — is
// therefore absent from the Parquet copy. `reconstruct_oid` on the record-store
// read path exists precisely because of that gap.
//
// That is survivable while Parquet is only an *export* of rows already filtered
// live: nothing downstream needs the lifecycle fields back. It is NOT survivable
// once Parquet is a **landing** format (ADR-094 Decision 1), because a landed
// segment is immutable — deleting a row already written can no longer remove it,
// so deletion must become a `valid_to_ns` tombstone, and a tombstone that does
// not round-trip is a **resurrected row**: the silent wrong answer mandate #1
// forbids. A faithful encoding is therefore a prerequisite for durable
// relational storage (TD-USUB-1 slice 2), not an optimisation.
//
// **Mixed-read-safe (mandate #8).** These columns are additive and opt-in: the
// legacy writer is untouched and still byte-identical, and the reader lifts a
// system column only when present, falling back to exactly today's behaviour
// otherwise. No flag day and no version byte to coordinate — presence of the
// column IS the marker.

/// Canonical record `oid` (identity). Without it, identity depends on the table
/// declaring a primary key, which `reconstruct_oid` can only infer.
pub const SYS_COL_OID: &str = "__proxima_oid";
/// Canonical record `tenant_id`. Isolation is structural (path/partition), so
/// this is fidelity rather than enforcement — but a record that returns with an
/// empty tenant is not the record that was written.
pub const SYS_COL_TENANT_ID: &str = "__proxima_tenant_id";
/// Canonical record `variation_id`.
pub const SYS_COL_VARIATION_ID: &str = "__proxima_variation_id";
/// Canonical record `created_at_ns`.
pub const SYS_COL_CREATED_AT_NS: &str = "__proxima_created_at_ns";
/// Canonical record `updated_at_ns`.
pub const SYS_COL_UPDATED_AT_NS: &str = "__proxima_updated_at_ns";
/// Canonical record `valid_from_ns`.
pub const SYS_COL_VALID_FROM_NS: &str = "__proxima_valid_from_ns";
/// Canonical record `valid_to_ns` — **the load-bearing one**. This is the
/// tombstone/TTL field the canonical dead-record predicate reads
/// (`ProximaRecord::is_dead`, mandate #16a). Losing it turns a deleted or expired
/// row into a live one on read-back.
pub const SYS_COL_VALID_TO_NS: &str = "__proxima_valid_to_ns";
/// Per-row msgpack residual: the props and embeddings the typed columns do not
/// reproduce exactly (see [`proxima_records_to_record_batch_with_residual`]).
/// Binary, nullable; absent from batches that need none.
pub const SYS_COL_RESIDUAL: &str = "__proxima_residual";

/// Every reserved system column, in the order they are appended to a batch.
pub const SYSTEM_COLUMNS: &[&str] = &[
    SYS_COL_OID,
    SYS_COL_TENANT_ID,
    SYS_COL_VARIATION_ID,
    SYS_COL_CREATED_AT_NS,
    SYS_COL_UPDATED_AT_NS,
    SYS_COL_VALID_FROM_NS,
    SYS_COL_VALID_TO_NS,
    SYS_COL_RESIDUAL,
];

/// True iff `name` is a reserved system column.
///
/// Callers that surface user-visible column lists (projection, `SELECT *`, schema
/// introspection) must exclude these so the encoding stays invisible to SQL.
pub fn is_system_column(name: &str) -> bool {
    SYSTEM_COLUMNS.contains(&name)
}

/// Like [`proxima_records_to_record_batch`], but appends the reserved system
/// columns so the batch round-trips a canonical record **faithfully** — identity
/// and lifecycle included.
///
/// Use this wherever the Parquet object is authoritative for live state (a
/// landing segment). The plain encoder stays correct, and byte-identical, for an
/// export of rows that were already filtered live.
pub fn proxima_records_to_record_batch_with_system_columns(
    records: &[ProximaRecord],
    schema: &ProximaSchema,
) -> Result<RecordBatch, StorageError> {
    let user_schema = schema.to_arrow_schema();

    // A declared user column colliding with a reserved name would put two Arrow
    // fields of the same name in one batch, making read-back ambiguous. Fail
    // closed and name the offender rather than silently shadowing one of them.
    if let Some(clash) = user_schema
        .fields()
        .iter()
        .find(|f| is_system_column(f.name()))
    {
        return Err(StorageError::Serialization(format!(
            "proxima_arrow: user column '{}' collides with a reserved system column; \
             reserved names are {SYSTEM_COLUMNS:?}",
            clash.name()
        )));
    }

    let mut fields: Vec<ArrowField> = user_schema.fields().iter().map(|f| (**f).clone()).collect();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(fields.len() + SYSTEM_COLUMNS.len());
    for col in schema.columns.iter().filter(|c| !c.is_deleted) {
        columns.push(build_column(records, col, &schema.columns)?);
    }

    let str_col = |values: Vec<Option<String>>| -> ArrayRef {
        let mut b = StringBuilder::new();
        for v in values {
            match v {
                Some(s) => b.append_value(s),
                None => b.append_null(),
            }
        }
        Arc::new(b.finish()) as ArrayRef
    };
    let i64_col = |values: Vec<Option<i64>>| -> ArrayRef {
        let mut b = Int64Builder::with_capacity(values.len());
        for v in values {
            match v {
                Some(x) => b.append_value(x),
                None => b.append_null(),
            }
        }
        Arc::new(b.finish()) as ArrayRef
    };

    let sys: Vec<(&str, ArrowDataType, ArrayRef)> = vec![
        (
            SYS_COL_OID,
            ArrowDataType::Utf8,
            str_col(records.iter().map(|r| Some(r.oid.clone())).collect()),
        ),
        (
            SYS_COL_TENANT_ID,
            ArrowDataType::Utf8,
            str_col(records.iter().map(|r| Some(r.tenant_id.clone())).collect()),
        ),
        (
            SYS_COL_VARIATION_ID,
            ArrowDataType::Utf8,
            str_col(records.iter().map(|r| r.variation_id.clone()).collect()),
        ),
        (
            SYS_COL_CREATED_AT_NS,
            ArrowDataType::Int64,
            i64_col(records.iter().map(|r| Some(r.created_at_ns)).collect()),
        ),
        (
            SYS_COL_UPDATED_AT_NS,
            ArrowDataType::Int64,
            i64_col(records.iter().map(|r| Some(r.updated_at_ns)).collect()),
        ),
        (
            SYS_COL_VALID_FROM_NS,
            ArrowDataType::Int64,
            i64_col(records.iter().map(|r| r.valid_from_ns).collect()),
        ),
        (
            SYS_COL_VALID_TO_NS,
            ArrowDataType::Int64,
            i64_col(records.iter().map(|r| r.valid_to_ns).collect()),
        ),
    ];
    for (name, dt, array) in sys {
        fields.push(ArrowField::new(name, dt, true));
        columns.push(array);
    }

    RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).map_err(|e| {
        StorageError::Serialization(format!(
            "proxima_arrow: RecordBatch::try_new (with system columns) failed: {e}"
        ))
    })
}

/// Build one Arrow array for `col` over every record, in row order.
fn build_column(
    records: &[ProximaRecord],
    col: &ProximaColumn,
    columns: &[ProximaColumn],
) -> Result<ArrayRef, StorageError> {
    let n = records.len();
    macro_rules! scalar_col {
        ($builder:ident, $extract:expr) => {{
            let mut b = $builder::with_capacity(n);
            for r in records {
                match tree_get(&r.props, &col.name) {
                    Some(v) => match ($extract)(v) {
                        Some(x) => b.append_value(x),
                        None => b.append_null(),
                    },
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()) as ArrayRef)
        }};
    }

    match &col.data_type {
        ProximaType::Boolean => scalar_col!(BooleanBuilder, pv_as_bool),
        ProximaType::Int8 => scalar_col!(Int8Builder, |v| pv_as_i64(v).map(|x| x as i8)),
        ProximaType::Int16 => scalar_col!(Int16Builder, |v| pv_as_i64(v).map(|x| x as i16)),
        ProximaType::Int32 => scalar_col!(Int32Builder, |v| pv_as_i64(v).map(|x| x as i32)),
        ProximaType::Int64 => scalar_col!(Int64Builder, pv_as_i64),
        ProximaType::UInt8 => scalar_col!(UInt8Builder, |v| pv_as_u64(v).map(|x| x as u8)),
        ProximaType::UInt16 => scalar_col!(UInt16Builder, |v| pv_as_u64(v).map(|x| x as u16)),
        ProximaType::UInt32 => scalar_col!(UInt32Builder, |v| pv_as_u64(v).map(|x| x as u32)),
        ProximaType::UInt64 => scalar_col!(UInt64Builder, pv_as_u64),
        ProximaType::Float32 => scalar_col!(Float32Builder, |v| pv_as_f64(v).map(|x| x as f32)),
        ProximaType::Float64 => scalar_col!(Float64Builder, pv_as_f64),
        ProximaType::Date => scalar_col!(Date32Builder, pv_as_date32),
        // Temporal: build in the column's DECLARED unit, converting each stored
        // value from its own unit (INSERT lowers DATE/TIMESTAMP literals to ms).
        // TimestampTz carries a "UTC" zone so the Arrow type matches `to_arrow_type`.
        ProximaType::Timestamp(unit) => build_timestamp_column(records, col, *unit, false),
        ProximaType::TimestampTz(unit) => build_timestamp_column(records, col, *unit, true),
        // Utf8-backed types per `to_arrow_type` (String, Json).
        ProximaType::String | ProximaType::Json => {
            let mut b = StringBuilder::new();
            for r in records {
                match tree_get(&r.props, &col.name).and_then(pv_as_string) {
                    Some(s) => b.append_value(s),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()) as ArrayRef)
        }
        ProximaType::Binary => {
            let mut b = BinaryBuilder::new();
            for r in records {
                match tree_get(&r.props, &col.name).and_then(pv_as_binary) {
                    Some(bytes) => b.append_value(bytes),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()) as ArrayRef)
        }
        ProximaType::DenseVector { dim, .. } => {
            build_vector_column(records, col, columns, col.dense_dimension().unwrap_or(*dim))
        }
        ProximaType::Decimal { precision, scale } => {
            build_decimal_column(records, col, *precision, *scale)
        }
        other => Err(StorageError::Serialization(format!(
            "proxima_arrow: column `{}` has type {:?}, which has no canonical ProximaValue→Arrow \
             materialization yet",
            col.name, other
        ))),
    }
}

/// Whether [`build_column`] can materialize a column of this type at all.
///
/// Mirrors [`build_column`]'s `ProximaType` match arm for arm: `true` exactly
/// where the match has a dedicated arm, `false` where it falls to the
/// `other =>` serialization-error arm — including with zero rows. The spill
/// encoder's schema gate relies on this staying in sync; the unit test below
/// enumerates every [`ProximaType`] variant to keep the two honest.
pub fn column_materializable(ty: &ProximaType) -> bool {
    matches!(
        ty,
        ProximaType::Boolean
            | ProximaType::Int8
            | ProximaType::Int16
            | ProximaType::Int32
            | ProximaType::Int64
            | ProximaType::UInt8
            | ProximaType::UInt16
            | ProximaType::UInt32
            | ProximaType::UInt64
            | ProximaType::Float32
            | ProximaType::Float64
            | ProximaType::Decimal { .. }
            | ProximaType::String
            | ProximaType::Json
            | ProximaType::Binary
            | ProximaType::Date
            | ProximaType::Timestamp(_)
            | ProximaType::TimestampTz(_)
            | ProximaType::DenseVector { .. }
    )
}

/// The vector a record carries without naming its column, if `column` is the one it
/// belongs to: the first dense vector column.
///
/// A record written through the vector API carries its vector only as an embedding. A
/// relational row names each vector in `props` and repeats the ones it has as embeddings,
/// in order: there the first embedding may be another column's, and a column the row does
/// not name is NULL.
pub fn unnamed_vector<'a>(
    record: &'a ProximaRecord,
    column: &ProximaColumn,
    columns: &[ProximaColumn],
) -> Option<&'a EmbeddingCell> {
    let mut vectors = columns
        .iter()
        .filter(|c| !c.is_deleted && matches!(c.data_type, ProximaType::DenseVector { .. }))
        .peekable();
    if vectors.peek()?.name != column.name
        || vectors.any(|c| tree_get(&record.props, &c.name).is_some())
    {
        return None;
    }
    record.embeddings.first()
}

/// Build the dense-vector column as `FixedSizeBinary(dimension * 4)`: each record's value of
/// that column, else its [`unnamed_vector`], as little-endian fp32 bytes (the layout
/// `to_arrow_type` declares for [`ProximaType::DenseVector`]). No vector, or an empty one →
/// null; length mismatch → hard error.
///
/// NOTE (ADR-024 Step 2b / TD-111 follow-up): this data-plane writer always emits fp32
/// (`dimension * 4`), while `ProximaType::DenseVector::to_arrow_type` now declares
/// `dimension * element.byte_width()`. For Float32 (the only element produced in practice)
/// the declared and written widths agree; a non-f32 element would declare a wider schema than
/// the bytes written. Latent, not a live regression — typed-element encoding is the follow-up.
fn build_vector_column(
    records: &[ProximaRecord],
    col: &ProximaColumn,
    columns: &[ProximaColumn],
    dimension: usize,
) -> Result<ArrayRef, StorageError> {
    let byte_width = dimension.saturating_mul(4);
    let arrow_width = i32::try_from(byte_width).map_err(|_| {
        StorageError::Serialization(format!(
            "proxima_arrow: vector column `{}` is too wide: dimension {dimension}",
            col.name
        ))
    })?;
    let mut b = FixedSizeBinaryBuilder::with_capacity(records.len(), arrow_width);
    for r in records {
        let vals = match tree_get(&r.props, &col.name) {
            Some(ProximaValue::DenseVector(values)) => Some(values.clone()),
            Some(_) => None,
            None => unnamed_vector(r, col, columns).map(|cell| cell.values.to_fp32_owned()),
        };
        match vals.filter(|vals| !vals.is_empty()) {
            Some(vals) => {
                if vals.len() != dimension {
                    return Err(StorageError::InvalidDimension {
                        expected: dimension,
                        actual: vals.len(),
                    });
                }
                let mut bytes = Vec::with_capacity(byte_width);
                for f in &vals {
                    bytes.extend_from_slice(&f.to_le_bytes());
                }
                b.append_value(&bytes).map_err(|e| {
                    StorageError::Serialization(format!(
                        "proxima_arrow: vector column `{}` append failed: {e}",
                        col.name
                    ))
                })?;
            }
            None => b.append_null(),
        }
    }
    Ok(Arc::new(b.finish()) as ArrayRef)
}

/// Nanoseconds per one tick of a [`DmTimeUnit`].
fn time_unit_nanos(u: DmTimeUnit) -> i64 {
    match u {
        DmTimeUnit::Second => 1_000_000_000,
        DmTimeUnit::Millisecond => 1_000_000,
        DmTimeUnit::Microsecond => 1_000,
        DmTimeUnit::Nanosecond => 1,
    }
}

/// Convert a tick count from `from` unit to `to` unit (via nanoseconds).
fn convert_ticks(val: i64, from: DmTimeUnit, to: DmTimeUnit) -> i64 {
    val.saturating_mul(time_unit_nanos(from)) / time_unit_nanos(to)
}

/// Build a Timestamp(unit[, UTC]) column, converting each stored value into the
/// column's declared `unit`. A bare `Int64` is assumed already in `unit`.
fn build_timestamp_column(
    records: &[ProximaRecord],
    col: &ProximaColumn,
    unit: DmTimeUnit,
    tz: bool,
) -> Result<ArrayRef, StorageError> {
    let vals: Vec<Option<i64>> = records
        .iter()
        .map(|r| {
            tree_get(&r.props, &col.name).and_then(|v| match v {
                ProximaValue::Timestamp(t, u) | ProximaValue::TimestampTz(t, u) => {
                    Some(convert_ticks(*t, *u, unit))
                }
                ProximaValue::Int64(t) => Some(*t),
                _ => None,
            })
        })
        .collect();
    let tzopt: Option<String> = if tz { Some("UTC".to_string()) } else { None };
    let arr: ArrayRef = match unit {
        DmTimeUnit::Second => Arc::new(TimestampSecondArray::from(vals).with_timezone_opt(tzopt)),
        DmTimeUnit::Millisecond => {
            Arc::new(TimestampMillisecondArray::from(vals).with_timezone_opt(tzopt))
        }
        DmTimeUnit::Microsecond => {
            Arc::new(TimestampMicrosecondArray::from(vals).with_timezone_opt(tzopt))
        }
        DmTimeUnit::Nanosecond => {
            Arc::new(TimestampNanosecondArray::from(vals).with_timezone_opt(tzopt))
        }
    };
    Ok(arr)
}

// ---------------------------------------------------------------------------
// ProximaValue extractors (None = emit Arrow null; modest, widening-only coercions)
// ---------------------------------------------------------------------------

/// Largest precision a `Decimal128` holds (38 decimal digits).
const MAX_DECIMAL128_PRECISION: u8 = 38;

/// Build a `Decimal128(precision, scale)` column. Values are the exact decimal text
/// INSERT stores (`ProximaValue::Decimal`), decimal-looking strings, integers or
/// floats, rescaled to `scale` (round half away from zero). A value that is not a
/// number, or needs more than `precision` digits, is an error — never a silent
/// truncation or NULL.
fn build_decimal_column(
    records: &[ProximaRecord],
    col: &ProximaColumn,
    precision: u8,
    scale: u8,
) -> Result<ArrayRef, StorageError> {
    if precision == 0 || precision > MAX_DECIMAL128_PRECISION || scale > precision {
        return Err(StorageError::Serialization(format!(
            "proxima_arrow: column `{}` has DECIMAL({precision},{scale}); Decimal128 supports \
             precision 1..=38 with scale <= precision",
            col.name
        )));
    }
    let limit = 10i128.pow(precision as u32);
    let mut b = Decimal128Builder::with_capacity(records.len());
    for r in records {
        let Some(v) = tree_get(&r.props, &col.name) else {
            b.append_null();
            continue;
        };
        if matches!(v, ProximaValue::Null) {
            b.append_null();
            continue;
        }
        let unscaled = pv_as_decimal_unscaled(v, scale)
            .filter(|u| u.unsigned_abs() < limit as u128)
            .ok_or_else(|| {
                StorageError::Serialization(format!(
                    "proxima_arrow: value {v:?} in column `{}` is not representable as \
                     DECIMAL({precision},{scale})",
                    col.name
                ))
            })?;
        b.append_value(unscaled);
    }
    let array = b
        .finish()
        .with_precision_and_scale(precision, scale as i8)
        .map_err(|e| StorageError::Serialization(format!("proxima_arrow: decimal column: {e}")))?;
    Ok(Arc::new(array) as ArrayRef)
}

/// The unscaled `i128` of `v` at `scale` (`12.345` at scale 2 → `1235`).
fn pv_as_decimal_unscaled(v: &ProximaValue, scale: u8) -> Option<i128> {
    match v {
        ProximaValue::Decimal(s) | ProximaValue::String(s) => parse_decimal_unscaled(s, scale),
        ProximaValue::Float16(x) | ProximaValue::Float32(x) if x.is_finite() => {
            parse_decimal_unscaled(&(*x as f64).to_string(), scale)
        }
        ProximaValue::Float64(x) if x.is_finite() => parse_decimal_unscaled(&x.to_string(), scale),
        _ => {
            let int = pv_as_i64(v)
                .map(i128::from)
                .or_else(|| pv_as_u64(v).map(i128::from))?;
            int.checked_mul(10i128.checked_pow(scale as u32)?)
        }
    }
}

/// Parse decimal text (`[+-]digits[.digits]`, optional `e[+-]N` exponent) into its
/// unscaled value at `scale`, rounding half away from zero. `None` if malformed or
/// out of `i128` range.
pub fn parse_decimal_unscaled(text: &str, scale: u8) -> Option<i128> {
    let t = text.trim();
    let (negative, t) = match t.as_bytes().first()? {
        b'-' => (true, &t[1..]),
        b'+' => (false, &t[1..]),
        _ => (false, t),
    };
    let (mantissa, exponent) = match t.find(['e', 'E']) {
        Some(i) => (&t[..i], t[i + 1..].parse::<i32>().ok()?),
        None => (t, 0),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part
        .bytes()
        .chain(frac_part.bytes())
        .all(|c| c.is_ascii_digit())
    {
        return None;
    }
    // Digits of the value with the decimal point shifted `exponent` places right;
    // the point sits `point` digits from the left.
    let digits: Vec<u8> = int_part
        .bytes()
        .chain(frac_part.bytes())
        .map(|c| c - b'0')
        .collect();
    let point = int_part.len() as i64 + exponent as i64;
    let keep = point + scale as i64; // digits left of the rounding position
    let mut unscaled: i128 = 0;
    for i in 0..keep.max(0) {
        let d = if (i as usize) < digits.len() {
            digits[i as usize]
        } else {
            0
        };
        unscaled = unscaled.checked_mul(10)?.checked_add(d as i128)?;
    }
    let next = usize::try_from(keep)
        .ok()
        .and_then(|k| digits.get(k))
        .copied()
        .unwrap_or(0);
    if keep >= 0 && next >= 5 {
        unscaled = unscaled.checked_add(1)?;
    }
    Some(if negative { -unscaled } else { unscaled })
}

/// Render an unscaled decimal at `scale` (`1250`, 2 → `"12.50"`), the same text
/// Arrow's `Decimal128Array::value_as_string` produces.
pub fn format_decimal_unscaled(unscaled: i128, scale: u8) -> String {
    let digits = unscaled.unsigned_abs().to_string();
    let sign = if unscaled < 0 { "-" } else { "" };
    if scale == 0 {
        return format!("{sign}{digits}");
    }
    let scale = scale as usize;
    let padded = format!("{digits:0>width$}", width = scale + 1);
    let (int_part, frac_part) = padded.split_at(padded.len() - scale);
    format!("{sign}{int_part}.{frac_part}")
}

/// Canonical text of a DECIMAL(`precision`,`scale`) value from SQL literal text:
/// rescaled to exactly `scale` digits (round half away from zero). `None` when
/// the text is not a number or needs more than `precision` digits.
pub fn canonical_decimal_text(text: &str, precision: u8, scale: u8) -> Option<String> {
    let unscaled = parse_decimal_unscaled(text, scale)?;
    let limit = 10u128.checked_pow(precision as u32)?;
    (unscaled.unsigned_abs() < limit).then(|| format_decimal_unscaled(unscaled, scale))
}

fn pv_as_bool(v: &ProximaValue) -> Option<bool> {
    match v {
        ProximaValue::Boolean(b) => Some(*b),
        _ => None,
    }
}

/// Any signed/unsigned integer variant widened to `i64`. (`UInt64` is reinterpreted; values
/// above `i64::MAX` are vanishingly rare for relational keys and would only matter for a true
/// `UInt64` column, which routes through [`pv_as_u64`] instead.)
fn pv_as_i64(v: &ProximaValue) -> Option<i64> {
    match v {
        ProximaValue::Int8(x) => Some(*x as i64),
        ProximaValue::Int16(x) => Some(*x as i64),
        ProximaValue::Int32(x) => Some(*x as i64),
        ProximaValue::Int64(x) => Some(*x),
        ProximaValue::UInt8(x) => Some(*x as i64),
        ProximaValue::UInt16(x) => Some(*x as i64),
        ProximaValue::UInt32(x) => Some(*x as i64),
        ProximaValue::UInt64(x) => Some(*x as i64),
        _ => None,
    }
}

fn pv_as_u64(v: &ProximaValue) -> Option<u64> {
    match v {
        ProximaValue::UInt8(x) => Some(*x as u64),
        ProximaValue::UInt16(x) => Some(*x as u64),
        ProximaValue::UInt32(x) => Some(*x as u64),
        ProximaValue::UInt64(x) => Some(*x),
        ProximaValue::Int8(x) if *x >= 0 => Some(*x as u64),
        ProximaValue::Int16(x) if *x >= 0 => Some(*x as u64),
        ProximaValue::Int32(x) if *x >= 0 => Some(*x as u64),
        ProximaValue::Int64(x) if *x >= 0 => Some(*x as u64),
        _ => None,
    }
}

/// Any float or integer variant widened to `f64`.
fn pv_as_f64(v: &ProximaValue) -> Option<f64> {
    match v {
        ProximaValue::Float16(x) | ProximaValue::Float32(x) => Some(*x as f64),
        ProximaValue::Float64(x) => Some(*x),
        ProximaValue::Int8(x) => Some(*x as f64),
        ProximaValue::Int16(x) => Some(*x as f64),
        ProximaValue::Int32(x) => Some(*x as f64),
        ProximaValue::Int64(x) => Some(*x as f64),
        ProximaValue::UInt8(x) => Some(*x as f64),
        ProximaValue::UInt16(x) => Some(*x as f64),
        ProximaValue::UInt32(x) => Some(*x as f64),
        ProximaValue::UInt64(x) => Some(*x as f64),
        _ => None,
    }
}

fn pv_as_string(v: &ProximaValue) -> Option<String> {
    match v {
        ProximaValue::String(s) | ProximaValue::Symbol(s) | ProximaValue::Decimal(s) => {
            Some(s.clone())
        }
        ProximaValue::Json(j) | ProximaValue::Jsonb(j) => Some(j.to_string()),
        ProximaValue::Uuid(b) | ProximaValue::ULID(b) => Some(format_uuid(b)),
        _ => None,
    }
}

fn pv_as_binary(v: &ProximaValue) -> Option<&[u8]> {
    match v {
        ProximaValue::Binary(b) | ProximaValue::BinaryVector(b) => Some(b.as_slice()),
        _ => None,
    }
}

fn pv_as_date32(v: &ProximaValue) -> Option<i32> {
    match v {
        ProximaValue::Date(d) => Some(*d),
        ProximaValue::Int32(d) => Some(*d),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Residual (TD-USUB-6's rule, for Layer A Parquet)
// ---------------------------------------------------------------------------

/// What one row's typed columns do not reproduce exactly, carried beside them
/// in [`SYS_COL_RESIDUAL`] as msgpack. Read-back applies it last, so it wins.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct Residual {
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    props: HashMap<String, ProximaTreeNode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    embeddings: Option<Vec<EmbeddingCell>>,
}

/// Equality that also holds for NaN payloads: `NaN != NaN` would otherwise make
/// every row carrying one look lossy forever.
fn same_bits<T: PartialEq + serde::Serialize>(a: &T, b: &T) -> bool {
    a == b || matches!((rmp_serde::to_vec(a), rmp_serde::to_vec(b)), (Ok(x), Ok(y)) if x == y)
}

impl Residual {
    /// The props and embeddings of `original` that `typed` (its read-back
    /// through the typed columns alone) does not reproduce exactly — value
    /// AND type, so a narrowed float or rescaled DECIMAL is kept too.
    fn between(original: &ProximaRecord, typed: &ProximaRecord) -> Self {
        let props = original
            .props
            .iter()
            .filter(|(key, node)| typed.props.get(*key).is_none_or(|t| !same_bits(*node, t)))
            .map(|(key, node)| (key.clone(), node.clone()))
            .collect();
        let embeddings = (!same_bits(&original.embeddings, &typed.embeddings))
            .then(|| original.embeddings.clone());
        Self { props, embeddings }
    }

    fn is_empty(&self) -> bool {
        self.props.is_empty() && self.embeddings.is_none()
    }

    fn apply(self, record: &mut ProximaRecord) {
        record.props.extend(self.props);
        if let Some(embeddings) = self.embeddings {
            record.embeddings = embeddings;
        }
    }
}

/// [`proxima_records_to_record_batch_with_system_columns`] plus a
/// [`SYS_COL_RESIDUAL`] column holding, per row, every prop and embedding the
/// typed columns do not reproduce exactly (the PAX residual-tail rule of
/// TD-USUB-6, applied to Parquet). Which values those are is decided by
/// decoding the typed batch, not by a predicate mirroring the encoder, so the
/// two cannot drift. The column is omitted when no row needs it.
pub fn proxima_records_to_record_batch_with_residual(
    records: &[ProximaRecord],
    schema: &ProximaSchema,
) -> Result<RecordBatch, StorageError> {
    let typed = proxima_records_to_record_batch_with_system_columns(records, schema)?;
    let read_back = record_batch_to_proxima_records(&typed);
    let mut residuals = BinaryBuilder::new();
    let mut needed = false;
    for (original, back) in records.iter().zip(&read_back) {
        let residual = Residual::between(original, back);
        if residual.is_empty() {
            residuals.append_null();
            continue;
        }
        let bytes = rmp_serde::to_vec_named(&residual).map_err(|e| {
            StorageError::Serialization(format!(
                "proxima_arrow: residual for record '{}': {e}",
                original.oid
            ))
        })?;
        residuals.append_value(bytes);
        needed = true;
    }
    if !needed {
        return Ok(typed);
    }
    let mut fields: Vec<ArrowField> = typed
        .schema()
        .fields()
        .iter()
        .map(|f| (**f).clone())
        .collect();
    fields.push(ArrowField::new(
        SYS_COL_RESIDUAL,
        ArrowDataType::Binary,
        true,
    ));
    let mut columns = typed.columns().to_vec();
    columns.push(Arc::new(residuals.finish()) as ArrayRef);
    RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns)
        .map_err(|e| StorageError::Serialization(format!("proxima_arrow: residual batch: {e}")))
}

/// What one [`SYS_COL_RESIDUAL`] cell overrides: the top-level prop names it
/// carries (each replaces that prop's typed-column value on read-back) and
/// whether it replaces the embeddings. Only the names are decoded.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ResidualOverrides {
    pub props: Vec<String>,
    pub embeddings: bool,
}

/// Decode which props and embeddings a residual cell overrides, without
/// materializing their values.
pub fn residual_overrides(bytes: &[u8]) -> Result<ResidualOverrides, StorageError> {
    // Unknown fields fail the decode: a residual field added later may override
    // something this reader does not account for, and a caller treats an
    // undecodable residual as overriding everything.
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Shape {
        #[serde(default)]
        props: HashMap<String, serde::de::IgnoredAny>,
        #[serde(default)]
        embeddings: Option<serde::de::IgnoredAny>,
    }
    let shape: Shape = rmp_serde::from_slice(bytes)
        .map_err(|e| StorageError::Serialization(format!("proxima_arrow: residual: {e}")))?;
    Ok(ResidualOverrides {
        props: shape.props.into_keys().collect(),
        embeddings: shape.embeddings.is_some(),
    })
}

/// Indices of `records` that would NOT read back identically (props, embeddings
/// and identity) through [`proxima_records_to_record_batch_with_residual`]. A
/// durable writer holds these rather than writing them; with the residual
/// column the set is expected to be empty, so a non-empty answer is a codec
/// defect worth a metric, not a data shape.
pub fn records_not_round_tripping(
    records: &[ProximaRecord],
    schema: &ProximaSchema,
) -> Result<Vec<usize>, StorageError> {
    let batch = proxima_records_to_record_batch_with_residual(records, schema)?;
    let back = record_batch_to_proxima_records(&batch);
    Ok(records
        .iter()
        .zip(&back)
        .enumerate()
        .filter(|(_, (original, back))| {
            original.oid != back.oid
                || original.props.len() != back.props.len()
                || original
                    .props
                    .iter()
                    .any(|(k, v)| back.props.get(k).is_none_or(|b| !same_bits(v, b)))
                || !same_bits(&original.embeddings, &back.embeddings)
        })
        .map(|(i, _)| i)
        .collect())
}

// ---------------------------------------------------------------------------
// Schema inference (for schema-less write paths, e.g. ObjectStoreBridge)
// ---------------------------------------------------------------------------

/// Column name synthesized for the dense-vector column when inferring a schema.
///
/// [`proxima_records_to_record_batch`] reads the vector from `record.embeddings.first()`
/// regardless of the column's *name*, so the exact name is arbitrary — this constant just
/// keeps it stable across a write→read round-trip.
pub const INFERRED_VECTOR_COLUMN: &str = "vector";

/// Map a concrete [`ProximaValue`] to the [`ProximaType`] the canonical converter can
/// materialize. Returns `None` for `Null` and for variants without a scalar Arrow column in
/// [`build_column`] (Decimal — needs a declared precision/scale; Time/Timestamp; Array/Map/Struct;
/// identifier (Uuid/ULID) and sparse/quantized vectors) so inference never produces a column
/// the converter would reject.
fn proxima_value_to_data_type(v: &ProximaValue) -> Option<ProximaType> {
    Some(match v {
        ProximaValue::Boolean(_) => ProximaType::Boolean,
        ProximaValue::Int8(_) => ProximaType::Int8,
        ProximaValue::Int16(_) => ProximaType::Int16,
        ProximaValue::Int32(_) => ProximaType::Int32,
        ProximaValue::Int64(_) => ProximaType::Int64,
        ProximaValue::UInt8(_) => ProximaType::UInt8,
        ProximaValue::UInt16(_) => ProximaType::UInt16,
        ProximaValue::UInt32(_) => ProximaType::UInt32,
        ProximaValue::UInt64(_) => ProximaType::UInt64,
        ProximaValue::Float16(_) | ProximaValue::Float32(_) => ProximaType::Float32,
        ProximaValue::Float64(_) => ProximaType::Float64,
        ProximaValue::String(_) | ProximaValue::Symbol(_) => ProximaType::String,
        ProximaValue::Binary(_) => ProximaType::Binary,
        ProximaValue::Date(_) => ProximaType::Date,
        ProximaValue::Json(_) | ProximaValue::Jsonb(_) => ProximaType::Json,
        _ => return None,
    })
}

/// One prop key that appears with two irreconcilable types across records
/// (TD-USCHEMA-1). Carries enough to act on: which key, which types, and the
/// record that diverged.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeDivergence {
    pub key: String,
    /// Type locked in by the first record that supplied a concrete value.
    pub first: ProximaType,
    /// Conflicting type seen later.
    pub conflicting: ProximaType,
    /// `oid` of the record that diverged, for locating it.
    pub oid: String,
}

/// Every prop key whose inferred type is NOT consistent across `records`.
///
/// [`infer_proxima_schema`] is a **union schema** in the sense of U-Schema
/// (arXiv:2105.06494 §2.3): it collapses the structural variations of a
/// schemaless collection into one column set. That collapse is defined to be
/// lossy, and the paper's union rule 3 says a feature appearing with the same
/// name but a different type must be kept as *two* features. Our inference
/// instead locks the type to the first record that supplies a value, after
/// which `build_column` coerces every non-conforming value to `append_null()`.
///
/// Whether that loses data depends entirely on whether the caller keeps a
/// complete msgpack `PROPS` tail beside the typed columns:
///
/// * the PAX spill path does, so a NULL column cell costs nothing — the value
///   is still recoverable (the same property TD-USUB-6's residual rule relies on);
/// * the schema-less Parquet export does **not**. There the column IS the data,
///   so the value is gone and the file is a well-formed Parquet that silently
///   lacks it.
///
/// Callers on a path with no tail must check this and refuse to write.
pub fn detect_type_divergence(records: &[ProximaRecord]) -> Vec<TypeDivergence> {
    let mut locked: HashMap<String, ProximaType> = HashMap::new();
    let mut out = Vec::new();
    for r in records {
        for (key, node) in &r.props {
            let ProximaTreeNode::Value(v) = node else {
                continue;
            };
            let Some(dt) = proxima_value_to_data_type(v) else {
                continue;
            };
            match locked.get(key) {
                None => {
                    locked.insert(key.clone(), dt);
                }
                Some(first) if *first != dt => {
                    // Report once per (key, conflicting type) so a large batch
                    // does not produce one entry per row.
                    let dup = out
                        .iter()
                        .any(|d: &TypeDivergence| d.key == *key && d.conflicting == dt);
                    if !dup {
                        out.push(TypeDivergence {
                            key: key.clone(),
                            first: first.clone(),
                            conflicting: dt,
                            oid: r.oid.clone(),
                        });
                    }
                }
                Some(_) => {}
            }
        }
    }
    out
}

/// Like [`infer_proxima_schema`], but **fails closed** when a prop key appears
/// with irreconcilable types (TD-USCHEMA-1).
///
/// Use this on any path where the typed columns are the only copy of the data.
/// The error names the key, both types, and a diverging record, because "some
/// value somewhere was dropped" is not actionable.
pub fn infer_proxima_schema_strict(
    records: &[ProximaRecord],
) -> Result<ProximaSchema, StorageError> {
    let divergences = detect_type_divergence(records);
    if !divergences.is_empty() {
        let detail = divergences
            .iter()
            .map(|d| {
                format!(
                    "'{}' is {:?} but record '{}' has {:?}",
                    d.key, d.first, d.oid, d.conflicting
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        return Err(StorageError::Serialization(format!(
            "proxima_arrow: refusing a schema-less write that would silently drop values — \
             {} prop key(s) appear with conflicting types across records: {detail}. \
             This path has no msgpack PROPS tail, so a non-conforming value would be \
             written as NULL and lost. Supply an explicit schema, or split the batch so \
             each key has one type.",
            divergences.len()
        )));
    }
    Ok(infer_proxima_schema(records))
}

/// Best-effort [`ProximaSchema`] inference from a batch of records — for schema-less write
/// paths such as `ObjectStoreBridge::write_records_to_parquet`, which take only `&[ProximaRecord]`
/// (the records are self-describing).
///
/// Rules (conservative — emits only column types [`proxima_records_to_record_batch`] can
/// materialize, so inference + conversion never disagree):
/// - Scalar columns are the union of top-level `props` **leaf** keys, in first-seen order; a
///   column's type is taken from the first non-`Null`, materializable [`ProximaValue`] observed
///   for that key. Keys that are only ever `Null`/complex/unsupported are skipped (documented
///   loss). Nested `Object` props are not flattened in v1.
/// - Every column is nullable (a key absent from some record is a null there).
/// - If any record carries an embedding, one dense-vector column named [`INFERRED_VECTOR_COLUMN`]
///   is appended, its dimension = the first embedding's length, element type `Float32`.
pub fn infer_proxima_schema(records: &[ProximaRecord]) -> ProximaSchema {
    let mut order: Vec<String> = Vec::new();
    let mut types: HashMap<String, ProximaType> = HashMap::new();

    for r in records {
        for (key, node) in &r.props {
            if types.contains_key(key) {
                continue;
            }
            // Null / unsupported leaf: leave unlocked so a later record's concrete value
            // for the same key can still define the column.
            let ProximaTreeNode::Value(v) = node else {
                continue;
            };
            let Some(dt) = proxima_value_to_data_type(v) else {
                continue;
            };
            order.push(key.clone());
            types.insert(key.clone(), dt);
        }
    }

    let mut columns: Vec<ProximaColumn> = Vec::with_capacity(order.len() + 1);
    let mut next_id = 1;
    let mut push = |name: String, data_type: ProximaType, id: &mut i32| {
        columns.push(ProximaColumn {
            id: *id,
            object_id: None,
            name,
            data_type,
            nullable: true,
            default_value: None,
            comment: None,
            properties: HashMap::new(),
            is_deleted: false,
            original_id: None,
        });
        *id += 1;
    };

    for name in order {
        let dt = types.remove(&name).expect("type recorded for ordered key");
        push(name, dt, &mut next_id);
    }

    if let Some(dim) = records
        .iter()
        .find_map(|r| r.embeddings.first().map(|c| c.values.len()))
    {
        push(
            INFERRED_VECTOR_COLUMN.to_string(),
            ProximaType::DenseVector {
                element: DmVectorElement::Float32,
                dim,
            },
            &mut next_id,
        );
    }

    ProximaSchema::from_columns("inferred".to_string(), columns, Vec::new())
}

/// Render a 16-byte UUID/ULID as the canonical hyphenated hex form.
fn format_uuid(b: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

// ---------------------------------------------------------------------------
// Reverse conversion: Arrow RecordBatch -> ProximaRecord (S7 canonical inverse)
// ---------------------------------------------------------------------------

/// Map a single Arrow cell to a [`ProximaValue`] — the scalar inverse of the
/// per-family encoders in [`proxima_records_to_record_batch`]. Null cells and
/// array types without a scalar `ProximaValue` (lists/structs/the vector column)
/// yield `None`, so the key is simply omitted from `props` (sparse props are
/// normal). This is the single canonical Arrow→ProximaValue mapper; consumers
/// reading Proxima-written batches must reuse it rather than re-deriving one.
pub fn arrow_cell_to_proxima_value(array: &ArrayRef, row: usize) -> Option<ProximaValue> {
    if array.is_null(row) {
        return None;
    }
    let any = array.as_any();
    if let Some(a) = any.downcast_ref::<StringArray>() {
        Some(ProximaValue::String(a.value(row).to_string()))
    } else if let Some(a) = any.downcast_ref::<LargeStringArray>() {
        Some(ProximaValue::String(a.value(row).to_string()))
    } else if let Some(a) = any.downcast_ref::<BooleanArray>() {
        Some(ProximaValue::Boolean(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Int8Array>() {
        Some(ProximaValue::Int8(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Int16Array>() {
        Some(ProximaValue::Int16(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Int32Array>() {
        Some(ProximaValue::Int32(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Int64Array>() {
        Some(ProximaValue::Int64(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<UInt8Array>() {
        Some(ProximaValue::UInt8(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<UInt16Array>() {
        Some(ProximaValue::UInt16(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<UInt32Array>() {
        Some(ProximaValue::UInt32(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<UInt64Array>() {
        Some(ProximaValue::UInt64(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Float32Array>() {
        Some(ProximaValue::Float32(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Float64Array>() {
        Some(ProximaValue::Float64(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Date32Array>() {
        Some(ProximaValue::Date(a.value(row)))
    } else if let Some(a) = any.downcast_ref::<Decimal128Array>() {
        // Exact decimal text at the column's scale (`12.50`), the same form INSERT stores.
        Some(ProximaValue::Decimal(a.value_as_string(row)))
    } else if let Some((ticks, unit, zoned)) = timestamp_cell(array.as_ref(), row) {
        // The column's own unit, and `TimestampTz` when the column carries a
        // zone — the inverse of `build_timestamp_column`.
        Some(if zoned {
            ProximaValue::TimestampTz(ticks, unit)
        } else {
            ProximaValue::Timestamp(ticks, unit)
        })
    } else {
        any.downcast_ref::<BinaryArray>()
            .map(|a| ProximaValue::Binary(a.value(row).to_vec()))
    }
}

/// `(ticks, unit, has_zone)` of a timestamp cell, for any of the four units.
fn timestamp_cell(array: &dyn Array, row: usize) -> Option<(i64, DmTimeUnit, bool)> {
    let any = array.as_any();
    let (ticks, unit, zone) = if let Some(a) = any.downcast_ref::<TimestampSecondArray>() {
        (a.value(row), DmTimeUnit::Second, a.timezone())
    } else if let Some(a) = any.downcast_ref::<TimestampMillisecondArray>() {
        (a.value(row), DmTimeUnit::Millisecond, a.timezone())
    } else if let Some(a) = any.downcast_ref::<TimestampMicrosecondArray>() {
        (a.value(row), DmTimeUnit::Microsecond, a.timezone())
    } else {
        let a = any.downcast_ref::<TimestampNanosecondArray>()?;
        (a.value(row), DmTimeUnit::Nanosecond, a.timezone())
    };
    Some((ticks, unit, zone.is_some()))
}

/// Reverse of [`proxima_records_to_record_batch`]: materialize the rows of an
/// Arrow [`RecordBatch`] back into canonical [`ProximaRecord`]s. Scalar columns
/// become `props` (via [`arrow_cell_to_proxima_value`]); a `FixedSizeBinary`
/// column is decoded as the little-endian fp32 dense vector (the layout
/// `proxima_records_to_record_batch` writes for [`ProximaType::DenseVector`]) into
/// `record.embeddings`.
///
/// **Reserved system columns are lifted onto the record, not into `props`**
/// (TD-USUB-11). A batch written by
/// [`proxima_records_to_record_batch_with_system_columns`] therefore restores
/// identity and lifecycle — `oid`, `tenant_id`, `variation_id`, the timestamps
/// and, critically, `valid_to_ns` — so a tombstoned or TTL-expired row does not
/// come back looking live.
///
/// When those columns are ABSENT this behaves exactly as before: identity
/// (`oid`) and `variation_id` are not inferred, because a plain self-describing
/// Arrow batch does not carry them (the canonical write path stores the key as a
/// PK column value), and the catalog-aware caller stamps them after this returns.
/// That fallback is what makes the encoding mixed-read-safe — presence of the
/// column is the marker, so old and new objects coexist with no flag day.
pub fn record_batch_to_proxima_records(batch: &RecordBatch) -> Vec<ProximaRecord> {
    let n = batch.num_rows();
    let mut out: Vec<ProximaRecord> = (0..n).map(|_| ProximaRecord::default()).collect();
    let mut residuals: Vec<Option<Vec<u8>>> = vec![None; n];
    let arrow_schema = batch.schema();

    for (col_idx, field) in arrow_schema.fields().iter().enumerate() {
        let array = batch.column(col_idx);
        if let Some(fsb) = array.as_any().downcast_ref::<FixedSizeBinaryArray>() {
            for (row, record) in out.iter_mut().enumerate() {
                if fsb.is_null(row) {
                    continue;
                }
                let bytes = fsb.value(row);
                let values: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                let dim = values.len() as u32;
                record
                    .embeddings
                    .push(EmbeddingCell::new_fp32("", "", dim, values));
            }
            continue;
        }
        let name = field.name();

        // TD-USUB-11: a reserved system column restores a RECORD FIELD; it must
        // never land in `props`, or it would reappear as a user-visible column.
        if is_system_column(name) {
            for (row, record) in out.iter_mut().enumerate() {
                let Some(value) = arrow_cell_to_proxima_value(array, row) else {
                    continue; // NULL — leave the field at its default.
                };
                match name.as_str() {
                    SYS_COL_OID => {
                        if let ProximaValue::String(s) = value {
                            record.oid = s;
                        }
                    }
                    SYS_COL_TENANT_ID => {
                        if let ProximaValue::String(s) = value {
                            record.tenant_id = s;
                        }
                    }
                    SYS_COL_VARIATION_ID => {
                        if let ProximaValue::String(s) = value {
                            record.variation_id = Some(s);
                        }
                    }
                    SYS_COL_CREATED_AT_NS => {
                        if let Some(n) = pv_as_i64(&value) {
                            record.created_at_ns = n;
                        }
                    }
                    SYS_COL_UPDATED_AT_NS => {
                        if let Some(n) = pv_as_i64(&value) {
                            record.updated_at_ns = n;
                        }
                    }
                    SYS_COL_VALID_FROM_NS => record.valid_from_ns = pv_as_i64(&value),
                    SYS_COL_VALID_TO_NS => record.valid_to_ns = pv_as_i64(&value),
                    SYS_COL_RESIDUAL => {
                        if let ProximaValue::Binary(bytes) = value {
                            residuals[row] = Some(bytes);
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        for (row, record) in out.iter_mut().enumerate() {
            if let Some(value) = arrow_cell_to_proxima_value(array, row) {
                record
                    .props
                    .insert(name.clone(), ProximaTreeNode::Value(value));
            }
        }
    }
    // The residual goes on last, so it wins over the typed columns.
    for (record, bytes) in out.iter_mut().zip(residuals) {
        let Some(bytes) = bytes else { continue };
        match rmp_serde::from_slice::<Residual>(&bytes) {
            Ok(residual) => residual.apply(record),
            Err(e) => tracing::error!(
                oid = %record.oid,
                error = %e,
                "proxima_arrow: undecodable residual; the row reads back from its typed columns only"
            ),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_records::EmbeddingValues;
    use std::collections::HashMap;

    #[test]
    fn residual_overrides_names_exactly_what_the_residual_carries() {
        let with_props = Residual {
            props: HashMap::from([
                (
                    "score".to_string(),
                    ProximaTreeNode::Value(ProximaValue::Int64(3)),
                ),
                (
                    "Extra".to_string(),
                    ProximaTreeNode::Value(ProximaValue::Boolean(true)),
                ),
            ]),
            embeddings: None,
        };
        let bytes = rmp_serde::to_vec_named(&with_props).unwrap();
        let mut got = residual_overrides(&bytes).unwrap();
        got.props.sort();
        assert_eq!(
            got,
            ResidualOverrides {
                props: vec!["Extra".to_string(), "score".to_string()],
                embeddings: false,
            }
        );

        let embeddings_only = Residual {
            props: HashMap::new(),
            embeddings: Some(Vec::new()),
        };
        let bytes = rmp_serde::to_vec_named(&embeddings_only).unwrap();
        assert_eq!(
            residual_overrides(&bytes).unwrap(),
            ResidualOverrides {
                props: Vec::new(),
                embeddings: true,
            }
        );
        assert!(residual_overrides(b"not msgpack").is_err());
        #[derive(serde::Serialize)]
        struct Later {
            props: HashMap<String, ProximaTreeNode>,
            identity: bool,
        }
        let later = rmp_serde::to_vec_named(&Later {
            props: HashMap::new(),
            identity: true,
        })
        .unwrap();
        assert!(
            residual_overrides(&later).is_err(),
            "an unknown residual field fails closed"
        );
    }

    fn col(id: i32, name: &str, dt: ProximaType, nullable: bool) -> ProximaColumn {
        ProximaColumn {
            id,
            object_id: None,
            name: name.to_string(),
            data_type: dt,
            nullable,
            default_value: None,
            comment: None,
            properties: HashMap::new(),
            is_deleted: false,
            original_id: None,
        }
    }

    fn leaf(v: ProximaValue) -> ProximaTreeNode {
        ProximaTreeNode::Value(v)
    }

    fn record_with_props(oid: &str, props: Vec<(&str, ProximaValue)>) -> ProximaRecord {
        let mut r = ProximaRecord {
            oid: oid.to_string(),
            ..Default::default()
        };
        for (k, v) in props {
            r.props.insert(k.to_string(), leaf(v));
        }
        r
    }

    // --- Materializable columns and the residual (spill encoder) ----------

    /// The spill encoder's schema gate trusts `column_materializable` to
    /// mirror `build_column` exactly: a type the predicate accepts must build
    /// (even with zero rows), a type it rejects must error. Enumerating every
    /// [`ProximaType`] variant without a wildcard makes adding one force this
    /// test to decide which side it belongs on.
    #[test]
    fn column_materializable_mirrors_build_column() {
        for (ty, expected) in [
            (ProximaType::Boolean, true),
            (ProximaType::Int8, true),
            (ProximaType::Int16, true),
            (ProximaType::Int32, true),
            (ProximaType::Int64, true),
            (ProximaType::UInt8, true),
            (ProximaType::UInt16, true),
            (ProximaType::UInt32, true),
            (ProximaType::UInt64, true),
            (ProximaType::Float32, true),
            (ProximaType::Float64, true),
            (
                ProximaType::Decimal {
                    precision: 10,
                    scale: 2,
                },
                true,
            ),
            (ProximaType::String, true),
            (ProximaType::Json, true),
            (ProximaType::Binary, true),
            (ProximaType::Date, true),
            (ProximaType::Time(DmTimeUnit::Microsecond), false),
            (ProximaType::Timestamp(DmTimeUnit::Microsecond), true),
            (ProximaType::TimestampTz(DmTimeUnit::Microsecond), true),
            (ProximaType::Interval(DmTimeUnit::Nanosecond), false),
            (ProximaType::Duration(DmTimeUnit::Millisecond), false),
            (ProximaType::Uuid, false),
            (ProximaType::ULID, false),
            (ProximaType::Symbol, false),
            (ProximaType::Jsonb, false),
            (ProximaType::Array(Box::new(ProximaType::Int64)), false),
            (
                ProximaType::Map {
                    key: Box::new(ProximaType::String),
                    value: Box::new(ProximaType::Int64),
                },
                false,
            ),
            (
                ProximaType::Struct {
                    fields: vec![("f".to_string(), ProximaType::Int64)],
                },
                false,
            ),
            (
                ProximaType::DenseVector {
                    element: DmVectorElement::Float32,
                    dim: 3,
                },
                true,
            ),
            (
                ProximaType::SparseVector {
                    element: DmVectorElement::Float32,
                },
                false,
            ),
        ] {
            let column = col(1, "c", ty.clone(), true);
            let built = build_column(&[], &column, std::slice::from_ref(&column));
            assert_eq!(
                built.is_ok(),
                expected,
                "{ty:?}: build_column vs column_materializable disagree"
            );
            assert_eq!(
                column_materializable(&ty),
                expected,
                "{ty:?}: predicate out of sync with build_column"
            );
        }
    }

    /// Every shape the typed columns cannot carry exactly — a nested object, an
    /// integer in a float column, a NaN, extra and named embeddings, an
    /// explicit null — comes back identical through the residual.
    #[test]
    fn the_residual_makes_every_row_round_trip_exactly() {
        let schema = ProximaSchema::from_columns(
            "t".to_string(),
            vec![
                col(1, "f", ProximaType::Float64, true),
                col(2, "s", ProximaType::String, true),
            ],
            vec![1],
        );
        let mut nested = HashMap::new();
        nested.insert("inner".to_string(), leaf(ProximaValue::Int64(7)));
        let mut row = record_with_props(
            "o1",
            vec![
                ("f", ProximaValue::Int64(9_007_199_254_740_993)),
                ("s", ProximaValue::String("kept typed".into())),
                ("gone", ProximaValue::Null),
                ("nan", ProximaValue::Float64(f64::NAN)),
            ],
        );
        row.props
            .insert("obj".to_string(), ProximaTreeNode::Object(nested));
        row.embeddings = vec![
            EmbeddingCell::new_fp32("m1", "text", 2, vec![1.0, 2.0]),
            EmbeddingCell::new_fp32("m2", "image", 3, vec![3.0, 4.0, 5.0]),
        ];
        let plain = record_with_props("o2", vec![("s", ProximaValue::String("x".into()))]);
        let records = vec![row.clone(), plain];

        assert_eq!(
            records_not_round_tripping(&records, &schema).expect("encode"),
            Vec::<usize>::new()
        );
        let batch =
            proxima_records_to_record_batch_with_residual(&records, &schema).expect("encode");
        let back = record_batch_to_proxima_records(&batch);
        assert_eq!(back[0].props.get("f"), row.props.get("f"), "int kept exact");
        assert_eq!(back[0].props.get("obj"), row.props.get("obj"));
        assert_eq!(back[0].props.get("gone"), Some(&leaf(ProximaValue::Null)));
        assert!(matches!(
            back[0].props.get("nan"),
            Some(ProximaTreeNode::Value(ProximaValue::Float64(x))) if x.is_nan()
        ));
        assert_eq!(back[0].embeddings, row.embeddings, "both, names included");
        assert_eq!(back[1].props, records[1].props);
    }

    /// No residual column at all when the typed columns already carry every
    /// row exactly — the common relational case pays nothing.
    #[test]
    fn rows_the_typed_columns_carry_need_no_residual_column() {
        let schema = sys_schema();
        let rows = vec![record_with_props(
            "o",
            vec![("status", ProximaValue::String("open".into()))],
        )];
        let batch = proxima_records_to_record_batch_with_residual(&rows, &schema).expect("encode");
        assert!(batch.schema().field_with_name(SYS_COL_RESIDUAL).is_err());
        assert_eq!(
            record_batch_to_proxima_records(&batch)[0].props,
            rows[0].props
        );
    }

    #[test]
    fn timestamp_columns_decode_in_their_own_unit() {
        let schema = ProximaSchema::from_columns(
            "t".to_string(),
            vec![
                col(
                    1,
                    "at",
                    ProximaType::Timestamp(DmTimeUnit::Microsecond),
                    true,
                ),
                col(
                    2,
                    "at_tz",
                    ProximaType::TimestampTz(DmTimeUnit::Millisecond),
                    true,
                ),
            ],
            vec![1],
        );
        let rec = record_with_props(
            "o",
            vec![
                ("at", ProximaValue::Timestamp(5, DmTimeUnit::Millisecond)),
                (
                    "at_tz",
                    ProximaValue::TimestampTz(9, DmTimeUnit::Millisecond),
                ),
            ],
        );
        let batch = proxima_records_to_record_batch_with_system_columns(
            std::slice::from_ref(&rec),
            &schema,
        )
        .expect("encode");
        let back = record_batch_to_proxima_records(&batch);
        assert_eq!(
            back[0].props.get("at"),
            Some(&leaf(ProximaValue::Timestamp(
                5_000,
                DmTimeUnit::Microsecond
            ))),
            "same instant, the column's unit"
        );
        assert_eq!(
            back[0].props.get("at_tz"),
            Some(&leaf(ProximaValue::TimestampTz(9, DmTimeUnit::Millisecond)))
        );
    }

    // --- TD-USUB-11: faithful canonical-record round trip -------------------

    fn sys_schema() -> ProximaSchema {
        ProximaSchema::from_columns(
            "orders".to_string(),
            vec![col(1, "status", ProximaType::String, true)],
            vec![1],
        )
    }

    /// **The load-bearing test.** A tombstoned row (`valid_to_ns == Some(0)`) must
    /// come back tombstoned. Without the system columns it returns with
    /// `valid_to_ns == None` — i.e. LIVE — which is how a deleted row resurrects
    /// out of an immutable landing segment.
    #[test]
    fn tombstone_survives_the_round_trip_and_is_lost_without_system_columns() {
        let mut deleted =
            record_with_props("o1", vec![("status", ProximaValue::String("x".into()))]);
        deleted.valid_to_ns = Some(0);
        let schema = sys_schema();

        // WITH system columns: the tombstone survives.
        let batch = proxima_records_to_record_batch_with_system_columns(
            std::slice::from_ref(&deleted),
            &schema,
        )
        .expect("encode");
        let back = record_batch_to_proxima_records(&batch);
        assert_eq!(back.len(), 1);
        assert_eq!(
            back[0].valid_to_ns,
            Some(0),
            "tombstone must round-trip, or a deleted row comes back live"
        );
        assert!(
            back[0].is_dead(1),
            "the canonical dead-record predicate must still see it as dead"
        );

        // WITHOUT them: the tombstone is LOST. This is the defect the system
        // columns exist to close — asserted so the gap cannot silently reappear.
        let legacy = proxima_records_to_record_batch(std::slice::from_ref(&deleted), &schema)
            .expect("legacy encode");
        let legacy_back = record_batch_to_proxima_records(&legacy);
        assert_eq!(
            legacy_back[0].valid_to_ns, None,
            "legacy encoding drops the tombstone — this is why the system columns exist"
        );
        assert!(
            !legacy_back[0].is_dead(1),
            "legacy round trip resurrects a deleted row (documented, not endorsed)"
        );
    }

    /// Identity and lifecycle all survive, and the reserved columns stay OUT of
    /// `props` so they never surface as user-visible columns.
    #[test]
    fn system_columns_restore_identity_and_stay_out_of_props() {
        let mut r = record_with_props(
            "order-7",
            vec![("status", ProximaValue::String("open".into()))],
        );
        r.tenant_id = "tenant-a".into();
        r.variation_id = Some("orders".into());
        r.created_at_ns = 111;
        r.updated_at_ns = 222;
        r.valid_from_ns = Some(333);
        r.valid_to_ns = Some(444);

        let batch = proxima_records_to_record_batch_with_system_columns(
            std::slice::from_ref(&r),
            &sys_schema(),
        )
        .expect("encode");
        let back = &record_batch_to_proxima_records(&batch)[0];

        assert_eq!(back.oid, "order-7");
        assert_eq!(back.tenant_id, "tenant-a");
        assert_eq!(back.variation_id.as_deref(), Some("orders"));
        assert_eq!(back.created_at_ns, 111);
        assert_eq!(back.updated_at_ns, 222);
        assert_eq!(back.valid_from_ns, Some(333));
        assert_eq!(back.valid_to_ns, Some(444));

        // The user column is still a prop; no reserved name leaked in.
        assert!(back.props.contains_key("status"));
        for sys in SYSTEM_COLUMNS {
            assert!(
                !back.props.contains_key(*sys),
                "reserved column {sys} must not surface as a user prop"
            );
        }
    }

    /// Mixed-read safety (mandate #8): a batch with no system columns decodes
    /// EXACTLY as it did before this change — same props, no fabricated identity.
    #[test]
    fn legacy_batches_decode_unchanged() {
        let r = record_with_props(
            "ignored",
            vec![("status", ProximaValue::String("open".into()))],
        );
        let batch = proxima_records_to_record_batch(std::slice::from_ref(&r), &sys_schema())
            .expect("encode");
        let back = &record_batch_to_proxima_records(&batch)[0];

        assert_eq!(
            back.oid, "",
            "identity is still not inferred for legacy batches"
        );
        assert_eq!(back.tenant_id, "");
        assert_eq!(back.valid_to_ns, None);
        assert!(back.props.contains_key("status"));
    }

    /// The legacy encoder must remain byte-identical — adding the opt-in variant
    /// must not perturb existing Parquet output (MATERIALIZE included).
    #[test]
    fn legacy_encoder_output_is_unchanged_by_the_new_variant() {
        let r = record_with_props("o", vec![("status", ProximaValue::String("open".into()))]);
        let schema = sys_schema();
        let batch =
            proxima_records_to_record_batch(std::slice::from_ref(&r), &schema).expect("encode");
        assert_eq!(
            batch.num_columns(),
            1,
            "legacy encoder must emit ONLY declared user columns"
        );
        assert_eq!(batch.schema().field(0).name(), "status");
    }

    /// A user column colliding with a reserved name must fail closed and name the
    /// column — two same-named Arrow fields would make read-back ambiguous.
    #[test]
    fn reserved_name_collision_fails_closed() {
        let schema = ProximaSchema::from_columns(
            "orders".to_string(),
            vec![col(1, SYS_COL_VALID_TO_NS, ProximaType::Int64, true)],
            vec![1],
        );
        let r = record_with_props("o", vec![]);
        let err =
            proxima_records_to_record_batch_with_system_columns(std::slice::from_ref(&r), &schema)
                .expect_err("a reserved-name collision must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains(SYS_COL_VALID_TO_NS) && msg.contains("collides"),
            "error must name the colliding column, got: {msg}"
        );
    }

    // --- TD-USCHEMA-1: structural variation across records ------------------

    /// The defect this closes, stated as a test: a prop key with two types
    /// loses one of them through the union schema, because `build_column`
    /// coerces non-conforming values to NULL.
    ///
    /// This is U-Schema's union rule 3 (arXiv:2105.06494 §2.3) — such a feature
    /// should be kept as TWO features, not silently resolved in favour of
    /// whichever record happened to be first. Pinned so the loss is visible and
    /// cannot be mistaken for correct behaviour.
    #[test]
    fn union_schema_drops_the_divergent_value_documented_not_endorsed() {
        let a = record_with_props("a", vec![("v", ProximaValue::Int64(7))]);
        let b = record_with_props("b", vec![("v", ProximaValue::String("hello".into()))]);
        let recs = vec![a, b];

        let schema = infer_proxima_schema(&recs);
        let batch = proxima_records_to_record_batch(&recs, &schema).expect("encode");
        let back = record_batch_to_proxima_records(&batch);

        assert!(
            matches!(
                back[0].props.get("v"),
                Some(ProximaTreeNode::Value(ProximaValue::Int64(7)))
            ),
            "the first-seen type survives"
        );
        assert_eq!(
            back[1].props.get("v"),
            None,
            "the divergent value is LOST by the union schema — the reason \
             infer_proxima_schema_strict exists for tail-less paths"
        );
    }

    /// Divergence is detected, reported once per (key, conflicting type), and
    /// carries enough to act on.
    #[test]
    fn detect_type_divergence_reports_key_types_and_record() {
        let recs = vec![
            record_with_props("a", vec![("v", ProximaValue::Int64(7))]),
            record_with_props("b", vec![("v", ProximaValue::String("x".into()))]),
            record_with_props("c", vec![("v", ProximaValue::String("y".into()))]),
        ];
        let d = detect_type_divergence(&recs);
        assert_eq!(
            d.len(),
            1,
            "one entry per (key, conflicting type), not per row"
        );
        assert_eq!(d[0].key, "v");
        assert_eq!(d[0].first, ProximaType::Int64);
        assert_eq!(d[0].conflicting, ProximaType::String);
        assert_eq!(d[0].oid, "b", "names the first record that diverged");
    }

    /// A homogeneous batch — the overwhelmingly common case — is unaffected.
    #[test]
    fn strict_inference_accepts_consistent_records() {
        let recs = vec![
            record_with_props("a", vec![("v", ProximaValue::Int64(1))]),
            record_with_props("b", vec![("v", ProximaValue::Int64(2))]),
        ];
        assert!(detect_type_divergence(&recs).is_empty());
        let strict = infer_proxima_schema_strict(&recs).expect("consistent batch must pass");
        let lenient = infer_proxima_schema(&recs);
        assert_eq!(
            strict.columns.len(),
            lenient.columns.len(),
            "strict inference must not change the schema it produces"
        );
    }

    /// The tail-less path fails CLOSED, and the error is actionable: it names
    /// the key, both types, and a diverging record.
    #[test]
    fn strict_inference_fails_closed_with_an_actionable_message() {
        let recs = vec![
            record_with_props("a", vec![("v", ProximaValue::Int64(7))]),
            record_with_props("b", vec![("v", ProximaValue::String("hello".into()))]),
        ];
        let err = infer_proxima_schema_strict(&recs)
            .expect_err("a divergent batch must be refused on a tail-less path");
        let msg = err.to_string();
        for needle in ["'v'", "Int64", "String", "'b'"] {
            assert!(msg.contains(needle), "error must name {needle}; got: {msg}");
        }
    }

    /// A key that is merely ABSENT from some records is not divergence — that is
    /// ordinary optionality (U-Schema's `optional` feature flag), and must not
    /// block a write.
    #[test]
    fn absent_is_not_divergent() {
        let recs = vec![
            record_with_props("a", vec![("v", ProximaValue::Int64(1))]),
            record_with_props("b", vec![]),
            record_with_props("c", vec![("v", ProximaValue::Int64(3))]),
        ];
        assert!(detect_type_divergence(&recs).is_empty());
        assert!(infer_proxima_schema_strict(&recs).is_ok());
    }

    #[test]
    fn typed_columns_with_null_masking() {
        // Schema: name:Utf8, age:Int64, score:Float64, active:Boolean.
        let schema = ProximaSchema::from_columns(
            "test".to_string(),
            vec![
                col(1, "name", ProximaType::String, true),
                col(2, "age", ProximaType::Int64, true),
                col(3, "score", ProximaType::Float64, true),
                col(4, "active", ProximaType::Boolean, true),
            ],
            vec![1],
        );

        // Row 0: all present. Row 1: `age` and `active` ABSENT (must become Arrow null).
        let records = vec![
            record_with_props(
                "r0",
                vec![
                    ("name", ProximaValue::String("alice".into())),
                    ("age", ProximaValue::Int64(30)),
                    ("score", ProximaValue::Float64(9.5)),
                    ("active", ProximaValue::Boolean(true)),
                ],
            ),
            record_with_props(
                "r1",
                vec![
                    ("name", ProximaValue::String("bob".into())),
                    ("score", ProximaValue::Float64(1.25)),
                ],
            ),
        ];

        let batch = proxima_records_to_record_batch(&records, &schema).unwrap();
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 4);

        let names = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(names.value(0), "alice");
        assert_eq!(names.value(1), "bob");

        let ages = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ages.value(0), 30);
        assert!(ages.is_null(1), "absent prop must be a null, not 0");

        let scores = batch
            .column(2)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(scores.value(0), 9.5);
        assert_eq!(scores.value(1), 1.25);

        let active = batch
            .column(3)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(active.value(0));
        assert!(active.is_null(1), "absent bool must be a null");
    }

    #[test]
    fn vector_column_encodes_fp32_le_and_nulls() {
        let dim = 3u32;
        let schema = ProximaSchema::from_columns(
            "vec".to_string(),
            vec![
                col(1, "id", ProximaType::String, false),
                col(
                    2,
                    "embedding",
                    ProximaType::DenseVector {
                        element: DmVectorElement::Float32,
                        dim: dim as usize,
                    },
                    true,
                ),
            ],
            vec![1],
        );

        let mut r0 = record_with_props("r0", vec![("id", ProximaValue::String("r0".into()))]);
        r0.embeddings
            .push(EmbeddingCell::new_fp32("", "", 0, vec![1.0, 2.0, 3.0]));
        // r1 has NO embedding -> null vector row.
        let r1 = record_with_props("r1", vec![("id", ProximaValue::String("r1".into()))]);

        let batch = proxima_records_to_record_batch(&[r0, r1], &schema).unwrap();
        let vecs = batch
            .column(1)
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        assert_eq!(vecs.value_length(), (dim * 4) as i32);

        let raw = vecs.value(0);
        let decoded: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(decoded, vec![1.0, 2.0, 3.0]);
        assert!(vecs.is_null(1), "record without embedding must be null");
    }

    /// The catalog keeps a `VECTOR(n)` column's dimension in a property and
    /// leaves the type's at 0: the schema and the values both use the property.
    #[test]
    fn a_vector_column_takes_its_dimension_from_the_property() {
        let mut column = col(
            1,
            "embedding",
            ProximaType::DenseVector {
                element: DmVectorElement::Float32,
                dim: 0,
            },
            true,
        );
        column
            .properties
            .insert("dimension".to_string(), "2".to_string());
        let schema = ProximaSchema::from_columns("vec".to_string(), vec![column], vec![]);
        let mut row = record_with_props("r0", vec![]);
        row.embeddings
            .push(EmbeddingCell::new_fp32("", "", 2, vec![1.0, 2.0]));
        // The form a projected row has: the vector under the column's name.
        let projected = record_with_props(
            "r1",
            vec![("embedding", ProximaValue::DenseVector(vec![3.0, 4.0]))],
        );
        let batch = proxima_records_to_record_batch(&[row, projected], &schema).unwrap();
        assert_eq!(
            batch.schema().field(0).data_type(),
            &ArrowDataType::FixedSizeBinary(8)
        );
        let back = record_batch_to_proxima_records(&batch);
        assert_eq!(back[0].embeddings[0].values.to_fp32_owned(), [1.0, 2.0]);
        assert_eq!(back[1].embeddings[0].values.to_fp32_owned(), [3.0, 4.0]);
    }

    /// A row that names its vectors never lends one to another column, whichever
    /// it leaves out; a record of the vector API fills the first column only.
    #[test]
    fn a_missing_vector_is_null_not_another_columns() {
        let vector = |id, name, dim| {
            let element = DmVectorElement::Float32;
            col(id, name, ProximaType::DenseVector { element, dim }, true)
        };
        let cell = |v: &[f32]| EmbeddingCell::new_fp32("", "", v.len() as u32, v.to_vec());
        let dense = |v: &[f32]| ProximaValue::DenseVector(v.to_vec());
        for b_dim in [2, 3] {
            let schema = ProximaSchema::from_columns(
                "two".to_string(),
                vec![vector(1, "a", 2), vector(2, "b", b_dim)],
                vec![],
            );
            let b_value = vec![5.0; b_dim];
            let mut only_a = record_with_props("a", vec![("a", dense(&[1.0, 2.0]))]);
            only_a.embeddings.push(cell(&[1.0, 2.0]));
            let mut null_b = only_a.clone();
            null_b
                .props
                .insert("b".to_string(), leaf(ProximaValue::Null));
            let mut empty_b = only_a.clone();
            empty_b.props.insert("b".to_string(), leaf(dense(&[])));
            let mut only_b = record_with_props("b", vec![("b", dense(&b_value))]);
            only_b.embeddings.push(cell(&b_value));
            let mut unnamed = record_with_props("u", vec![]);
            unnamed.embeddings.push(cell(&[3.0, 4.0]));

            let rows = [only_a, null_b, empty_b, only_b, unnamed];
            let batch = proxima_records_to_record_batch(&rows, &schema).unwrap();
            let nulls = |at: usize| -> Vec<bool> {
                (0..rows.len())
                    .map(|row| batch.column(at).is_null(row))
                    .collect()
            };
            assert_eq!(
                nulls(0),
                [false, false, false, true, false],
                "a, b is {b_dim} wide"
            );
            assert_eq!(nulls(1), [true, true, true, false, true], "b, {b_dim} wide");
        }
    }

    #[test]
    fn vector_dimension_mismatch_is_error() {
        let schema = ProximaSchema::from_columns(
            "vec".to_string(),
            vec![col(
                1,
                "embedding",
                ProximaType::DenseVector {
                    element: DmVectorElement::Float32,
                    dim: 4,
                },
                true,
            )],
            vec![],
        );
        let mut r0 = ProximaRecord {
            oid: "r0".into(),
            ..Default::default()
        };
        r0.embeddings.push(EmbeddingCell {
            values: EmbeddingValues::Fp32(vec![1.0, 2.0, 3.0]), // 3 != 4
            ..Default::default()
        });
        let err = proxima_records_to_record_batch(&[r0], &schema).unwrap_err();
        assert!(matches!(err, StorageError::InvalidDimension { .. }));
    }

    #[test]
    fn integer_widening_coercion() {
        // Column is Int64 but the prop is an Int32 — widening must succeed, not null out.
        let schema = ProximaSchema::from_columns(
            "coerce".to_string(),
            vec![col(1, "n", ProximaType::Int64, true)],
            vec![],
        );
        let r = record_with_props("r0", vec![("n", ProximaValue::Int32(7))]);
        let batch = proxima_records_to_record_batch(&[r], &schema).unwrap();
        let ns = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ns.value(0), 7);
    }

    #[test]
    fn infer_schema_unions_props_and_appends_vector() {
        // r0 defines name(String)+age(Int64) and an embedding; r1 adds score(Float64) and a
        // value `tags` that is only ever Null in r0 -> tags must NOT become a column from r0,
        // but r1 gives it a concrete String -> it should appear, after the first-seen columns.
        let mut r0 = record_with_props(
            "r0",
            vec![
                ("name", ProximaValue::String("a".into())),
                ("age", ProximaValue::Int64(1)),
                ("tags", ProximaValue::Null),
            ],
        );
        r0.embeddings
            .push(EmbeddingCell::new_fp32("", "", 0, vec![0.0, 1.0]));
        let r1 = record_with_props(
            "r1",
            vec![
                ("name", ProximaValue::String("b".into())),
                ("score", ProximaValue::Float64(2.0)),
                ("tags", ProximaValue::String("x".into())),
            ],
        );

        let schema = infer_proxima_schema(&[r0, r1]);
        let by_name: HashMap<&str, &ProximaColumn> = schema
            .columns
            .iter()
            .map(|c| (c.name.as_str(), c))
            .collect();

        assert_eq!(by_name["name"].data_type, ProximaType::String);
        assert_eq!(by_name["age"].data_type, ProximaType::Int64);
        assert_eq!(by_name["score"].data_type, ProximaType::Float64);
        assert_eq!(by_name["tags"].data_type, ProximaType::String);
        assert!(by_name.values().all(|c| c.nullable));

        let vec_col = by_name[INFERRED_VECTOR_COLUMN];
        assert_eq!(
            vec_col.data_type,
            ProximaType::DenseVector {
                element: DmVectorElement::Float32,
                dim: 2,
            }
        );

        // The inferred schema must round-trip the records through the canonical converter.
        let r0b = {
            let mut r = record_with_props("r0", vec![("name", ProximaValue::String("a".into()))]);
            r.embeddings
                .push(EmbeddingCell::new_fp32("", "", 0, vec![0.0, 1.0]));
            r
        };
        let batch = proxima_records_to_record_batch(&[r0b], &schema).unwrap();
        assert_eq!(batch.num_columns(), schema.columns.len());
    }

    #[test]
    fn infer_schema_skips_only_null_or_complex_columns() {
        // `blob` is an Array (unsupported) and `nothing` is always Null -> neither becomes a column.
        let r = record_with_props(
            "r0",
            vec![
                ("ok", ProximaValue::Int64(1)),
                ("blob", ProximaValue::Array(vec![ProximaValue::Int64(1)])),
                ("nothing", ProximaValue::Null),
            ],
        );
        let schema = infer_proxima_schema(&[r]);
        let names: Vec<&str> = schema.columns.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["ok"]);
    }

    /// S7 inverse identity: forward-encode records then reverse-decode them and
    /// confirm scalar props + the dense vector survive (the vector column round-
    /// trips through `FixedSizeBinary`; an absent embedding decodes to none).
    #[test]
    fn record_batch_reverse_round_trips_scalars_and_vector() {
        let schema = ProximaSchema::from_columns(
            "rt".to_string(),
            vec![
                col(1, "name", ProximaType::String, true),
                col(2, "age", ProximaType::Int64, true),
                col(
                    3,
                    "vector",
                    ProximaType::DenseVector {
                        element: DmVectorElement::Float32,
                        dim: 3,
                    },
                    true,
                ),
            ],
            vec![1],
        );

        let mut r0 = record_with_props(
            "r0",
            vec![
                ("name", ProximaValue::String("alice".into())),
                ("age", ProximaValue::Int64(30)),
            ],
        );
        r0.embeddings
            .push(EmbeddingCell::new_fp32("", "", 3, vec![1.0, 2.0, 3.0]));
        let r1 = record_with_props(
            "r1",
            vec![
                ("name", ProximaValue::String("bob".into())),
                ("age", ProximaValue::Int64(41)),
            ],
        );

        let batch = proxima_records_to_record_batch(&[r0, r1], &schema).unwrap();
        let back = record_batch_to_proxima_records(&batch);

        assert_eq!(back.len(), 2);
        assert_eq!(
            tree_get(&back[0].props, "name"),
            Some(&ProximaValue::String("alice".into()))
        );
        assert_eq!(
            tree_get(&back[0].props, "age"),
            Some(&ProximaValue::Int64(30))
        );
        assert_eq!(
            back[0].embeddings.first().map(|e| e.values.to_fp32_owned()),
            Some(vec![1.0, 2.0, 3.0]),
            "dense vector must survive the FixedSizeBinary round-trip"
        );
        assert!(
            back[1].embeddings.is_empty(),
            "a record without an embedding must decode to no embedding"
        );
        assert_eq!(
            tree_get(&back[1].props, "name"),
            Some(&ProximaValue::String("bob".into()))
        );
    }

    // --- DECIMAL: exact Decimal128 materialization ---------------------------

    #[test]
    fn parse_decimal_unscaled_rescales_and_rounds_half_away_from_zero() {
        let p = parse_decimal_unscaled;
        assert_eq!(p("12.50", 2), Some(1250));
        assert_eq!(p("12.5", 2), Some(1250));
        assert_eq!(p("12", 2), Some(1200));
        assert_eq!(p("-0.995", 2), Some(-100));
        assert_eq!(p("12.344", 2), Some(1234));
        assert_eq!(p("12.345", 2), Some(1235));
        assert_eq!(p(".5", 0), Some(1));
        assert_eq!(p("1e3", 2), Some(100_000));
        assert_eq!(p("5E-3", 2), Some(1));
        assert_eq!(p("4e-4", 2), Some(0));
        assert_eq!(p("+7.25", 2), Some(725));
        for bad in ["", "-", ".", "1.2.3", "12a", "1e", "--1"] {
            assert_eq!(p(bad, 2), None, "{bad:?} is not a decimal");
        }
    }

    #[test]
    fn decimal_column_materializes_and_round_trips_exactly() {
        let records = vec![
            record_with_props("a", vec![("amt", ProximaValue::Decimal("12.50".into()))]),
            record_with_props("b", vec![("amt", ProximaValue::Decimal("-0.99".into()))]),
            record_with_props("c", vec![("amt", ProximaValue::Int64(1000))]),
            record_with_props("d", vec![("amt", ProximaValue::Float64(7.25))]),
            record_with_props("e", vec![]),
        ];
        let column = col(
            1,
            "amt",
            ProximaType::Decimal {
                precision: 10,
                scale: 2,
            },
            true,
        );
        let array =
            build_column(&records, &column, std::slice::from_ref(&column)).expect("decimal column");
        assert_eq!(array.data_type(), &ArrowDataType::Decimal128(10, 2));
        let back: Vec<Option<ProximaValue>> = (0..records.len())
            .map(|i| arrow_cell_to_proxima_value(&array, i))
            .collect();
        assert_eq!(
            back,
            vec![
                Some(ProximaValue::Decimal("12.50".into())),
                Some(ProximaValue::Decimal("-0.99".into())),
                Some(ProximaValue::Decimal("1000.00".into())),
                Some(ProximaValue::Decimal("7.25".into())),
                None,
            ]
        );
    }

    #[test]
    fn canonical_decimal_text_rescales_to_the_declared_scale() {
        assert_eq!(format_decimal_unscaled(1250, 2), "12.50");
        assert_eq!(format_decimal_unscaled(-99, 2), "-0.99");
        assert_eq!(format_decimal_unscaled(5, 3), "0.005");
        assert_eq!(format_decimal_unscaled(42, 0), "42");
        assert_eq!(
            canonical_decimal_text("12.5", 10, 2).as_deref(),
            Some("12.50")
        );
        assert_eq!(
            canonical_decimal_text("1000", 10, 2).as_deref(),
            Some("1000.00")
        );
        assert_eq!(
            canonical_decimal_text("-0.995", 10, 2).as_deref(),
            Some("-1.00")
        );
        assert_eq!(
            canonical_decimal_text("123.45", 4, 2),
            None,
            "exceeds precision"
        );
        assert_eq!(canonical_decimal_text("abc", 10, 2), None);
    }

    #[test]
    fn decimal_overflow_and_garbage_fail_loudly() {
        let column = col(
            1,
            "amt",
            ProximaType::Decimal {
                precision: 4,
                scale: 2,
            },
            true,
        );
        let too_wide = vec![record_with_props(
            "a",
            vec![("amt", ProximaValue::Decimal("123.45".into()))],
        )];
        assert!(
            build_column(&too_wide, &column, std::slice::from_ref(&column)).is_err(),
            "5 digits > DECIMAL(4,2)"
        );
        let garbage = vec![record_with_props(
            "a",
            vec![("amt", ProximaValue::String("abc".into()))],
        )];
        assert!(
            build_column(&garbage, &column, std::slice::from_ref(&column)).is_err(),
            "never a silent NULL"
        );
        let bad_type = col(
            1,
            "amt",
            ProximaType::Decimal {
                precision: 39,
                scale: 2,
            },
            true,
        );
        assert!(
            build_column(&[], &bad_type, std::slice::from_ref(&bad_type)).is_err(),
            "Decimal128 caps at 38 digits"
        );
    }
}
