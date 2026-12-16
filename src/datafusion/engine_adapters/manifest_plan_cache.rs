//! TD-SPINE-4 (ADR-098 D4.3): manifests are planning data.
//!
//! Two pieces, both pure functions of an **immutable** Iceberg metadata
//! version:
//!
//! * [`ManifestPlanCache`] — the parsed snapshot (data files, decoded deletion
//!   vectors, per-file manifest bounds) cached in a byte-weighted,
//!   tenant-fair [`TenantCache`], keyed by the store base plus the LISTed
//!   revision of the metadata object (path, e-tag, last-modified, size). The
//!   latest-version LIST still runs on every open, so freshness and
//!   read-after-write are unchanged (mandate #16); a hit saves the
//!   `metadata.json`, manifest-list, manifest and deletion-vector reads. A
//!   dropped and re-created table restarts at v0 under a NEW object revision,
//!   so it can never hit the old table's entry.
//! * [`FileManifestStats`] — the manifest's per-file `lower_bounds` /
//!   `upper_bounds` / `null_value_counts`, decoded for the conservative subset
//!   of Iceberg types, and [`FileManifestStats::prunes`], which proves that a
//!   pushed-down filter matches NO row of the file. Conservative by
//!   construction: a missing bound keeps the file; a string upper bound of 16
//!   or more characters may be a `truncate(16)` artefact and is never used
//!   (this writer drops truncated upper bounds, a foreign one may not); a
//!   literal whose type is not the column's exact family keeps the file (no
//!   cross-type comparison, no casts); `boolean`, `int`, `long`, `date`,
//!   `timestamp`, `timestamptz`, and `string` are supported (with naive
//!   `timestamp` and tz-aware `timestamptz` kept in distinct families so they
//!   never cross-compare); `float`/`double`/`decimal` remain excluded from
//!   file pruning (NaN ordering and precision hazards).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use datafusion::arrow::datatypes::{
    DataType as ArrowDataType, Schema as ArrowSchema, TimeUnit as ArrowTimeUnit,
};
use datafusion::common::{ColumnStatistics, ScalarValue as DfScalarValue, Statistics};
use datafusion::logical_expr::{Expr, Operator};
use datafusion_common::stats::Precision;
use proximadb_cache::{CacheBudget, CacheKey, CacheKind, TenantCache};
use proximadb_iceberg_engine::deletion_vector::PositionDeletes;
use proximadb_iceberg_engine::iceberg::{ColumnFileStats, IcebergField};
use proximadb_storage_common::format_splits::{ColumnBounds, ScalarPredicate, ScalarValue};

/// Kill-switch for the manifest cache (unset = cache on).
pub(crate) const MANIFEST_CACHE_DISABLE_ENV: &str = "PROXIMADB_OLAP_MANIFEST_CACHE_DISABLE";
/// Kill-switch for manifest-bound file pruning (unset = pruning on).
pub(crate) const MANIFEST_PRUNE_DISABLE_ENV: &str = "PROXIMADB_OLAP_MANIFEST_PRUNE_DISABLE";

/// Pool size of the process-wide manifest cache.
const MANIFEST_CACHE_BYTES: u64 = 64 * 1024 * 1024;
/// Per-tenant hard ceiling inside the pool (fairness).
const MANIFEST_CACHE_TENANT_CEILING_BYTES: u64 = 16 * 1024 * 1024;

/// Iceberg's `truncate(16)` metrics length: a string bound this long may be
/// truncated.
const TRUNCATE_LEN: usize = 16;

fn disabled(env: &str) -> bool {
    proximadb_iceberg_engine::retention::disable_flag(std::env::var(env).ok().as_deref())
}

pub(crate) fn manifest_cache_enabled() -> bool {
    !disabled(MANIFEST_CACHE_DISABLE_ENV)
}

pub(crate) fn manifest_prune_enabled() -> bool {
    !disabled(MANIFEST_PRUNE_DISABLE_ENV)
}

/// The bound family a column prunes in; anything else is not decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    /// Iceberg `boolean`.
    Boolean,
    /// Iceberg `int` / `long`.
    Integer,
    /// Iceberg `date` (days since epoch).
    Date,
    /// Iceberg `timestamp` (naive microseconds since epoch, no timezone).
    Timestamp,
    /// Iceberg `timestamptz` (UTC microseconds since epoch, tz-aware).
    TimestampTz,
    /// Iceberg `string`.
    Text,
}

impl Family {
    fn of(type_name: &str) -> Option<Self> {
        match type_name {
            "boolean" => Some(Self::Boolean),
            "int" | "long" => Some(Self::Integer),
            "date" => Some(Self::Date),
            "timestamp" => Some(Self::Timestamp),
            "timestamptz" => Some(Self::TimestampTz),
            "string" => Some(Self::Text),
            _ => None,
        }
    }

    /// The literal as a comparable value, only when its DataFusion type is
    /// exactly this family (no cross-type comparison).
    fn literal(self, value: &DfScalarValue) -> Option<ScalarValue> {
        match (self, value) {
            (Self::Boolean, DfScalarValue::Boolean(Some(b))) => Some(ScalarValue::Bool(*b)),
            (Self::Integer, DfScalarValue::Int8(Some(v))) => Some(ScalarValue::Int64(*v as i64)),
            (Self::Integer, DfScalarValue::Int16(Some(v))) => Some(ScalarValue::Int64(*v as i64)),
            (Self::Integer, DfScalarValue::Int32(Some(v))) => Some(ScalarValue::Int64(*v as i64)),
            (Self::Integer, DfScalarValue::Int64(Some(v))) => Some(ScalarValue::Int64(*v)),
            (Self::Integer, DfScalarValue::UInt8(Some(v))) => Some(ScalarValue::Int64(*v as i64)),
            (Self::Integer, DfScalarValue::UInt16(Some(v))) => Some(ScalarValue::Int64(*v as i64)),
            (Self::Integer, DfScalarValue::UInt32(Some(v))) => Some(ScalarValue::Int64(*v as i64)),
            (Self::Integer, DfScalarValue::UInt64(Some(v))) => {
                i64::try_from(*v).ok().map(ScalarValue::Int64)
            }
            (Self::Date, DfScalarValue::Date32(Some(days))) => {
                Some(ScalarValue::Int64(*days as i64))
            }
            // Naive `timestamp` matches only `tz == None`; tz-aware `timestamptz`
            // matches only `tz == Some(_)`. Nanosecond literals are rejected to
            // avoid boundary rounding hazards on `<` / `<=` / `>` / `>=`.
            (Self::Timestamp, DfScalarValue::TimestampMicrosecond(Some(us), None))
            | (Self::TimestampTz, DfScalarValue::TimestampMicrosecond(Some(us), Some(_))) => {
                Some(ScalarValue::Int64(*us))
            }
            (Self::Timestamp, DfScalarValue::TimestampMillisecond(Some(ms), None))
            | (Self::TimestampTz, DfScalarValue::TimestampMillisecond(Some(ms), Some(_))) => {
                ms.checked_mul(1_000).map(ScalarValue::Int64)
            }
            (Self::Timestamp, DfScalarValue::TimestampSecond(Some(s), None))
            | (Self::TimestampTz, DfScalarValue::TimestampSecond(Some(s), Some(_))) => {
                s.checked_mul(1_000_000).map(ScalarValue::Int64)
            }
            (
                Self::Text,
                DfScalarValue::Utf8(Some(s))
                | DfScalarValue::Utf8View(Some(s))
                | DfScalarValue::LargeUtf8(Some(s)),
            ) => Some(ScalarValue::String(s.clone())),
            _ => None,
        }
    }

    /// Decode an Iceberg single-value binary bound (Appendix D).
    fn decode(self, type_name: &str, bytes: &[u8], is_upper: bool) -> Option<serde_json::Value> {
        match (self, type_name) {
            (Self::Boolean, "boolean") => {
                if bytes.len() != 1 {
                    return None;
                }
                Some(serde_json::json!(bytes[0] != 0))
            }
            (Self::Integer, "int") | (Self::Date, "date") => {
                let raw: [u8; 4] = bytes.try_into().ok()?;
                Some(serde_json::json!(i32::from_le_bytes(raw) as i64))
            }
            (Self::Integer, "long")
            | (Self::Timestamp, "timestamp")
            | (Self::TimestampTz, "timestamptz") => {
                let raw: [u8; 8] = bytes.try_into().ok()?;
                Some(serde_json::json!(i64::from_le_bytes(raw)))
            }
            (Self::Text, _) => {
                let s = std::str::from_utf8(bytes).ok()?;
                // A truncated lower bound is a prefix (still <= every value);
                // a possibly-truncated upper bound is never trusted.
                if is_upper && s.chars().count() >= TRUNCATE_LEN {
                    return None;
                }
                Some(serde_json::json!(s))
            }
            _ => None,
        }
    }
}

/// Typed, lossless single-value bound decoded from an Iceberg manifest entry
/// for plan-time [`Statistics`] synthesis (TD-PLANSTATS-1).
#[derive(Debug, Clone, PartialEq)]
enum ManifestScalar {
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Float32(f32),
    Float64(f64),
    Date32(i32),
    TimestampMicros(i64),
    TimestampTzMicros(i64),
    Utf8(String),
}

impl ManifestScalar {
    fn decode(type_name: &str, bytes: &[u8], is_upper: bool) -> Option<Self> {
        match type_name {
            "boolean" => {
                if bytes.len() != 1 {
                    return None;
                }
                Some(Self::Bool(bytes[0] != 0))
            }
            "int" => {
                let raw: [u8; 4] = bytes.try_into().ok()?;
                Some(Self::Int32(i32::from_le_bytes(raw)))
            }
            "long" => {
                let raw: [u8; 8] = bytes.try_into().ok()?;
                Some(Self::Int64(i64::from_le_bytes(raw)))
            }
            "float" => {
                let raw: [u8; 4] = bytes.try_into().ok()?;
                let v = f32::from_le_bytes(raw);
                (!v.is_nan()).then_some(Self::Float32(v))
            }
            "double" => {
                let raw: [u8; 8] = bytes.try_into().ok()?;
                let v = f64::from_le_bytes(raw);
                (!v.is_nan()).then_some(Self::Float64(v))
            }
            "date" => {
                let raw: [u8; 4] = bytes.try_into().ok()?;
                Some(Self::Date32(i32::from_le_bytes(raw)))
            }
            "timestamp" => {
                let raw: [u8; 8] = bytes.try_into().ok()?;
                Some(Self::TimestampMicros(i64::from_le_bytes(raw)))
            }
            "timestamptz" => {
                let raw: [u8; 8] = bytes.try_into().ok()?;
                Some(Self::TimestampTzMicros(i64::from_le_bytes(raw)))
            }
            "string" => {
                let s = std::str::from_utf8(bytes).ok()?;
                // A truncated lower bound is a prefix (still <= every value);
                // a possibly-truncated upper bound is never trusted.
                if is_upper && s.chars().count() >= TRUNCATE_LEN {
                    return None;
                }
                Some(Self::Utf8(s.to_string()))
            }
            _ => None,
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Utf8(s) => s.len(),
            _ => 8,
        }
    }

    /// Map losslessly onto a DataFusion [`DfScalarValue`] matching `data_type`.
    /// Returns `None` on any type mismatch or narrowing overflow so statistics
    /// fail closed (`Precision::Absent`).
    fn to_df_scalar(&self, data_type: &ArrowDataType) -> Option<DfScalarValue> {
        match (self, data_type) {
            (Self::Bool(v), ArrowDataType::Boolean) => Some(DfScalarValue::Boolean(Some(*v))),
            (Self::Int32(v), ArrowDataType::Int8) => {
                i8::try_from(*v).ok().map(|x| DfScalarValue::Int8(Some(x)))
            }
            (Self::Int32(v), ArrowDataType::Int16) => i16::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::Int16(Some(x))),
            (Self::Int32(v), ArrowDataType::Int32) => Some(DfScalarValue::Int32(Some(*v))),
            (Self::Int32(v), ArrowDataType::Int64) => Some(DfScalarValue::Int64(Some(*v as i64))),
            (Self::Int32(v), ArrowDataType::UInt8) => {
                u8::try_from(*v).ok().map(|x| DfScalarValue::UInt8(Some(x)))
            }
            (Self::Int32(v), ArrowDataType::UInt16) => u16::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::UInt16(Some(x))),
            (Self::Int32(v), ArrowDataType::UInt32) => u32::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::UInt32(Some(x))),
            (Self::Int32(v), ArrowDataType::UInt64) => u64::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::UInt64(Some(x))),
            (Self::Int64(v), ArrowDataType::Int8) => {
                i8::try_from(*v).ok().map(|x| DfScalarValue::Int8(Some(x)))
            }
            (Self::Int64(v), ArrowDataType::Int16) => i16::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::Int16(Some(x))),
            (Self::Int64(v), ArrowDataType::Int32) => i32::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::Int32(Some(x))),
            (Self::Int64(v), ArrowDataType::Int64) => Some(DfScalarValue::Int64(Some(*v))),
            (Self::Int64(v), ArrowDataType::UInt8) => {
                u8::try_from(*v).ok().map(|x| DfScalarValue::UInt8(Some(x)))
            }
            (Self::Int64(v), ArrowDataType::UInt16) => u16::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::UInt16(Some(x))),
            (Self::Int64(v), ArrowDataType::UInt32) => u32::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::UInt32(Some(x))),
            (Self::Int64(v), ArrowDataType::UInt64) => u64::try_from(*v)
                .ok()
                .map(|x| DfScalarValue::UInt64(Some(x))),
            (Self::Float32(v), ArrowDataType::Float32) => {
                (!v.is_nan()).then_some(DfScalarValue::Float32(Some(*v)))
            }
            (Self::Float32(v), ArrowDataType::Float64) => {
                (!v.is_nan()).then_some(DfScalarValue::Float64(Some(*v as f64)))
            }
            (Self::Float64(v), ArrowDataType::Float64) => {
                (!v.is_nan()).then_some(DfScalarValue::Float64(Some(*v)))
            }
            (Self::Date32(v), ArrowDataType::Date32) => Some(DfScalarValue::Date32(Some(*v))),
            (
                Self::TimestampMicros(us),
                ArrowDataType::Timestamp(ArrowTimeUnit::Microsecond, None),
            ) => Some(DfScalarValue::TimestampMicrosecond(Some(*us), None)),
            (
                Self::TimestampTzMicros(us),
                ArrowDataType::Timestamp(ArrowTimeUnit::Microsecond, Some(tz)),
            ) => Some(DfScalarValue::TimestampMicrosecond(
                Some(*us),
                Some(tz.clone()),
            )),
            (Self::Utf8(s), ArrowDataType::Utf8) => Some(DfScalarValue::Utf8(Some(s.clone()))),
            (Self::Utf8(s), ArrowDataType::LargeUtf8) => {
                Some(DfScalarValue::LargeUtf8(Some(s.clone())))
            }
            (Self::Utf8(s), ArrowDataType::Utf8View) => {
                Some(DfScalarValue::Utf8View(Some(s.clone())))
            }
            _ => None,
        }
    }
}

/// One column's decoded manifest metrics for one data file.
#[derive(Debug, Clone)]
struct ColumnManifestBounds {
    family: Family,
    bounds: ColumnBounds,
    /// `null_value_counts`, when the manifest carries it.
    null_count: Option<i64>,
}

/// One column's decoded manifest metrics for plan-time [`Statistics`]
/// (covers all lossless primitive Iceberg types, including float/double
/// that stay excluded from file pruning).
#[derive(Debug, Clone)]
struct ColumnManifestPlanStat {
    min: Option<ManifestScalar>,
    max: Option<ManifestScalar>,
    null_count: Option<u64>,
}

/// A data file's manifest metrics, by column name.
#[derive(Debug, Clone, Default)]
pub(crate) struct FileManifestStats {
    record_count: Option<u64>,
    file_size_in_bytes: Option<u64>,
    columns: HashMap<String, ColumnManifestBounds>,
    plan_columns: HashMap<String, ColumnManifestPlanStat>,
}

impl FileManifestStats {
    /// Decode one file's manifest metrics against the schema the metrics'
    /// field ids refer to (the same metadata version's current schema).
    #[cfg(test)]
    pub(crate) fn from_manifest(fields: &[IcebergField], stats: &[ColumnFileStats]) -> Self {
        Self::from_manifest_with_totals(fields, stats, None, None)
    }

    /// [`from_manifest`](Self::from_manifest) with the manifest entry's
    /// file-level `record_count` and `file_size_in_bytes` (TD-PLANSTATS-1).
    pub(crate) fn from_manifest_with_totals(
        fields: &[IcebergField],
        stats: &[ColumnFileStats],
        record_count: Option<u64>,
        file_size_in_bytes: Option<u64>,
    ) -> Self {
        let by_id: HashMap<i32, &IcebergField> = fields.iter().map(|f| (f.id, f)).collect();
        let mut columns = HashMap::new();
        let mut plan_columns = HashMap::new();
        for stat in stats {
            let Some(field) = by_id.get(&stat.field_id) else {
                continue;
            };
            let min_scalar = stat
                .lower_bound
                .as_deref()
                .and_then(|b| ManifestScalar::decode(&field.type_name, b, false));
            let max_scalar = stat
                .upper_bound
                .as_deref()
                .and_then(|b| ManifestScalar::decode(&field.type_name, b, true));
            let null_count = stat.null_value_count.and_then(|n| u64::try_from(n).ok());
            if min_scalar.is_some() || max_scalar.is_some() || null_count.is_some() {
                plan_columns.insert(
                    field.name.clone(),
                    ColumnManifestPlanStat {
                        min: min_scalar,
                        max: max_scalar,
                        null_count,
                    },
                );
            }
            let Some(family) = Family::of(&field.type_name) else {
                continue;
            };
            let decode = |b: &Option<Vec<u8>>, upper| {
                b.as_deref()
                    .and_then(|b| family.decode(&field.type_name, b, upper))
            };
            columns.insert(
                field.name.clone(),
                ColumnManifestBounds {
                    family,
                    bounds: ColumnBounds {
                        min: decode(&stat.lower_bound, false),
                        max: decode(&stat.upper_bound, true),
                        // Never read by the comparisons below; IS NULL uses
                        // `null_count` (which may be unknown).
                        null_count: u64::MAX,
                        distinct_count: None,
                    },
                    null_count: stat.null_value_count,
                },
            );
        }
        Self {
            record_count,
            file_size_in_bytes,
            columns,
            plan_columns,
        }
    }

    /// Approximate heap bytes, for the cache weight.
    fn weight(&self) -> usize {
        let prune_bytes: usize = self
            .columns
            .iter()
            .map(|(name, c)| {
                let bound = |v: &Option<serde_json::Value>| {
                    v.as_ref().and_then(|v| v.as_str()).map_or(8, str::len)
                };
                name.len() + 64 + bound(&c.bounds.min) + bound(&c.bounds.max)
            })
            .sum();
        let plan_bytes: usize = self
            .plan_columns
            .iter()
            .map(|(name, c)| {
                name.len()
                    + 48
                    + c.min.as_ref().map_or(0, ManifestScalar::heap_bytes)
                    + c.max.as_ref().map_or(0, ManifestScalar::heap_bytes)
            })
            .sum();
        32 + prune_bytes + plan_bytes
    }

    /// True when the AND of `filters` provably matches no row of this file.
    pub(crate) fn prunes(&self, filters: &[Expr]) -> bool {
        filters.iter().any(|f| self.prunes_expr(f))
    }

    fn prunes_expr(&self, expr: &Expr) -> bool {
        match expr {
            Expr::BinaryExpr(binary) => match binary.op {
                Operator::And => self.prunes_expr(&binary.left) || self.prunes_expr(&binary.right),
                Operator::Or => self.prunes_expr(&binary.left) && self.prunes_expr(&binary.right),
                op => self.prunes_comparison(&binary.left, op, &binary.right),
            },
            Expr::IsNull(inner) => match inner.as_ref() {
                Expr::Column(c) => self
                    .columns
                    .get(&c.name)
                    .is_some_and(|col| col.null_count == Some(0)),
                _ => false,
            },
            Expr::IsNotNull(inner) => match inner.as_ref() {
                Expr::Column(c) => self.record_count.is_some_and(|rc| {
                    self.columns
                        .get(&c.name)
                        .and_then(|col| col.null_count)
                        .and_then(|nc| u64::try_from(nc).ok())
                        == Some(rc)
                }),
                _ => false,
            },
            Expr::Between(between) if !between.negated => {
                self.prunes_comparison(&between.expr, Operator::GtEq, &between.low)
                    || self.prunes_comparison(&between.expr, Operator::LtEq, &between.high)
            }
            Expr::InList(list) if !list.negated => {
                let Expr::Column(c) = list.expr.as_ref() else {
                    return false;
                };
                let Some(col) = self.columns.get(&c.name) else {
                    return false;
                };
                let mut values = Vec::with_capacity(list.list.len());
                for item in &list.list {
                    let Expr::Literal(v, _) = item else {
                        return false;
                    };
                    let Some(v) = col.family.literal(v) else {
                        return false;
                    };
                    values.push(v);
                }
                !values.is_empty() && col.bounds.can_prune(&ScalarPredicate::In(values))
            }
            _ => false,
        }
    }

    /// `column op literal` (either side), bare column and bare literal only.
    fn prunes_comparison(&self, left: &Expr, op: Operator, right: &Expr) -> bool {
        let (column, literal, op) = match (left, right) {
            (Expr::Column(c), Expr::Literal(v, _)) => (c, v, op),
            (Expr::Literal(v, _), Expr::Column(c)) => match op.swap() {
                Some(swapped) => (c, v, swapped),
                None => return false,
            },
            _ => return false,
        };
        let Some(col) = self.columns.get(&column.name) else {
            return false;
        };
        let Some(value) = col.family.literal(literal) else {
            return false;
        };
        let predicate = match op {
            Operator::Eq => ScalarPredicate::Equal(value),
            Operator::NotEq => {
                // `col != value` matches no row when every non-null value in the
                // file equals `value` (NULL rows evaluate `!=` to UNKNOWN).
                let (Some(min), Some(max)) = (&col.bounds.min, &col.bounds.max) else {
                    return false;
                };
                let (Some(min_val), Some(max_val)) =
                    (ScalarValue::from_json(min), ScalarValue::from_json(max))
                else {
                    return false;
                };
                return min_val == value && max_val == value;
            }
            Operator::Lt => ScalarPredicate::LessThan(value),
            Operator::LtEq => ScalarPredicate::LessThanOrEqual(value),
            Operator::Gt => ScalarPredicate::GreaterThan(value),
            Operator::GtEq => ScalarPredicate::GreaterThanOrEqual(value),
            _ => return false,
        };
        col.bounds.can_prune(&predicate)
    }
}

fn manifest_scalar_min(a: DfScalarValue, b: DfScalarValue) -> DfScalarValue {
    match a.partial_cmp(&b) {
        Some(std::cmp::Ordering::Greater) => b,
        _ => a,
    }
}

fn manifest_scalar_max(a: DfScalarValue, b: DfScalarValue) -> DfScalarValue {
    match a.partial_cmp(&b) {
        Some(std::cmp::Ordering::Less) => b,
        _ => a,
    }
}

/// Synthesize whole-table DataFusion [`Statistics`] from cached per-file
/// Iceberg manifest metrics with ZERO extra object-store I/O (TD-PLANSTATS-1).
///
/// Fail-closed invariants:
/// * `StatsTrust::Untrusted` ⇒ returns `None` (external/untrusted manifests are
///   never trusted for CBO or COUNT/MIN/MAX elision).
/// * Empty file list or any file missing from `manifest_file_stats` ⇒ returns
///   `None` (never understate rows, bytes, nulls, or value bounds).
/// * `num_rows` and `total_byte_size` are summed with checked arithmetic across
///   every file (any missing file total or integer overflow ⇒ `Precision::Absent`);
///   snapshot deletion-vector cardinalities are subtracted from `num_rows`, and
///   when deletions are present `total_byte_size` is demoted to `Inexact`.
/// * Per-column `null_count`, `min_value`, and `max_value` are `Precision::Inexact`
///   per ADR-050 D3 and are only emitted when EVERY file in the table carries a
///   valid, losslessly typed value (missing/truncated/mismatched ⇒ `Precision::Absent`).
pub(crate) fn statistics_from_manifest_files(
    file_paths: &[object_store::path::Path],
    manifest_file_stats: &HashMap<String, Arc<FileManifestStats>>,
    deletions: &HashMap<String, Arc<PositionDeletes>>,
    schema: &ArrowSchema,
    collection: Option<&str>,
    stats_trust: proximadb_data_model::StatsTrust,
) -> Option<Statistics> {
    if matches!(stats_trust, proximadb_data_model::StatsTrust::Untrusted) {
        return None;
    }
    if file_paths.is_empty() {
        return None;
    }

    let mut files: Vec<(&str, &FileManifestStats)> = Vec::with_capacity(file_paths.len());
    for path in file_paths {
        let key = path.as_ref();
        let stats = manifest_file_stats.get(key)?;
        files.push((key, stats.as_ref()));
    }

    let mut total_deleted: u64 = 0;
    for &(path, _) in &files {
        if let Some(dv) = deletions.get(path) {
            total_deleted = total_deleted.checked_add(dv.cardinality())?;
        }
    }

    let mut total_rows: Option<u64> = Some(0);
    let mut total_bytes: Option<u64> = Some(0);
    for &(_, stats) in &files {
        total_rows = total_rows
            .zip(stats.record_count)
            .and_then(|(acc, rc)| acc.checked_add(rc));
        total_bytes = total_bytes
            .zip(stats.file_size_in_bytes)
            .and_then(|(acc, b)| acc.checked_add(b));
    }

    let num_rows = total_rows
        .and_then(|rows| rows.checked_sub(total_deleted))
        .and_then(|rows| usize::try_from(rows).ok())
        .map(Precision::Exact)
        .unwrap_or(Precision::Absent);

    let total_byte_size = total_bytes
        .and_then(|bytes| usize::try_from(bytes).ok())
        .map(|bytes| {
            if total_deleted == 0 {
                Precision::Exact(bytes)
            } else {
                Precision::Inexact(bytes)
            }
        })
        .unwrap_or(Precision::Absent);

    let registry_fields = collection
        .and_then(|c| crate::core::statistics::statistics_registry().envelope(c))
        .map(|env| env.fields)
        .unwrap_or_default();

    let mut any_col_stat = false;
    let column_statistics: Vec<ColumnStatistics> = schema
        .fields()
        .iter()
        .map(|field| {
            let mut cs = ColumnStatistics::new_unknown();
            let mut null_sum: Option<u64> = Some(0);
            let mut min_val: Option<DfScalarValue> = None;
            let mut max_val: Option<DfScalarValue> = None;
            let mut all_have_min = true;
            let mut all_have_max = true;

            for &(_, stats) in &files {
                let Some(col) = stats.plan_columns.get(field.name()) else {
                    null_sum = None;
                    all_have_min = false;
                    all_have_max = false;
                    break;
                };
                null_sum = null_sum
                    .zip(col.null_count)
                    .and_then(|(acc, nc)| acc.checked_add(nc));

                if all_have_min {
                    match col
                        .min
                        .as_ref()
                        .and_then(|v| v.to_df_scalar(field.data_type()))
                    {
                        Some(v) => {
                            min_val = Some(match min_val.take() {
                                Some(cur) => manifest_scalar_min(cur, v),
                                None => v,
                            });
                        }
                        None => all_have_min = false,
                    }
                }

                if all_have_max {
                    match col
                        .max
                        .as_ref()
                        .and_then(|v| v.to_df_scalar(field.data_type()))
                    {
                        Some(v) => {
                            max_val = Some(match max_val.take() {
                                Some(cur) => manifest_scalar_max(cur, v),
                                None => v,
                            });
                        }
                        None => all_have_max = false,
                    }
                }
            }

            if let Some(nulls) = null_sum.and_then(|n| usize::try_from(n).ok()) {
                cs.null_count = Precision::Inexact(nulls);
                any_col_stat = true;
            }
            if all_have_min && let Some(min) = min_val {
                cs.min_value = Precision::Inexact(min);
                any_col_stat = true;
            }
            if all_have_max && let Some(max) = max_val {
                cs.max_value = Precision::Inexact(max);
                any_col_stat = true;
            }
            if let Some(ndv) = registry_fields
                .iter()
                .find(|f| f.name == *field.name())
                .and_then(|f| f.distinct_estimate)
            {
                cs.distinct_count = Precision::Inexact(ndv as usize);
                any_col_stat = true;
            }
            cs
        })
        .collect();

    if matches!(num_rows, Precision::Absent)
        && matches!(total_byte_size, Precision::Absent)
        && !any_col_stat
    {
        return None;
    }

    Some(Statistics {
        num_rows,
        total_byte_size,
        column_statistics,
    })
}

/// The parsed, decoded snapshot of one immutable metadata version.
#[derive(Debug, Clone, Default)]
pub(crate) struct CachedSnapshot {
    pub(crate) version: u64,
    /// Bridge-relative parquet data files, sorted.
    pub(crate) paths: Vec<object_store::path::Path>,
    /// Decoded deletion vectors, keyed by FULL data-file path.
    pub(crate) deletions: HashMap<String, Arc<PositionDeletes>>,
    /// Manifest metrics, keyed by FULL data-file path.
    pub(crate) file_stats: HashMap<String, Arc<FileManifestStats>>,
}

impl CachedSnapshot {
    /// Approximate heap bytes (paths, 8 bytes per deleted position, bounds).
    fn weight(&self) -> u32 {
        let paths: usize = self.paths.iter().map(|p| p.as_ref().len() + 32).sum();
        let deletions: usize = self
            .deletions
            .iter()
            .map(|(k, d)| k.len() + 8 * d.cardinality() as usize + 64)
            .sum();
        let stats: usize = self
            .file_stats
            .iter()
            .map(|(k, s)| k.len() + s.weight())
            .sum();
        u32::try_from(256 + paths + deletions + stats).unwrap_or(u32::MAX)
    }
}

/// The process-wide manifest cache (lazily built).
pub(crate) struct ManifestPlanCache {
    inner: TenantCache<Arc<CachedSnapshot>>,
}

impl ManifestPlanCache {
    pub(crate) fn global() -> &'static ManifestPlanCache {
        static CACHE: OnceLock<ManifestPlanCache> = OnceLock::new();
        CACHE.get_or_init(|| ManifestPlanCache {
            inner: TenantCache::new(CacheBudget::new(
                MANIFEST_CACHE_BYTES,
                MANIFEST_CACHE_TENANT_CEILING_BYTES,
            )),
        })
    }

    /// The key of one immutable metadata object: the store base plus its
    /// LISTed revision. Scoped per tenant for fairness; isolation is also
    /// structural (the DrPath base is in the key).
    pub(crate) fn key(tenant: Option<&str>, base: &str, revision: &str) -> CacheKey {
        let key = format!("iceberg-manifest|{base}|{revision}");
        match tenant {
            Some(t) => CacheKey::new(t, CacheKind::Other, key),
            None => CacheKey::shared(CacheKind::Other, key),
        }
    }

    pub(crate) async fn get(&self, key: &CacheKey) -> Option<Arc<CachedSnapshot>> {
        self.inner.get(key).await
    }

    pub(crate) async fn insert(&self, key: CacheKey, snapshot: Arc<CachedSnapshot>) {
        let weight = snapshot.weight();
        self.inner.insert(key, weight, snapshot).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::logical_expr::{col, lit};

    fn fields() -> Vec<IcebergField> {
        let f = |id, name: &str, ty: &str| IcebergField {
            id,
            name: name.into(),
            type_name: ty.into(),
            required: false,
        };
        vec![
            f(1, "k", "long"),
            f(2, "n", "int"),
            f(3, "d", "date"),
            f(4, "s", "string"),
            f(5, "x", "double"),
        ]
    }

    fn stat(
        id: i32,
        lo: Option<Vec<u8>>,
        hi: Option<Vec<u8>>,
        nulls: Option<i64>,
    ) -> ColumnFileStats {
        ColumnFileStats {
            field_id: id,
            null_value_count: nulls,
            lower_bound: lo,
            upper_bound: hi,
            ..Default::default()
        }
    }

    /// A file holding k in [10, 20], n in [1, 5], d in [100, 200] days,
    /// s in ["apple", "melon"], x in [0.5, 1.5]; no nulls in k, unknown
    /// null count elsewhere.
    fn file() -> FileManifestStats {
        FileManifestStats::from_manifest(
            &fields(),
            &[
                stat(
                    1,
                    Some(10i64.to_le_bytes().to_vec()),
                    Some(20i64.to_le_bytes().to_vec()),
                    Some(0),
                ),
                stat(
                    2,
                    Some(1i32.to_le_bytes().to_vec()),
                    Some(5i32.to_le_bytes().to_vec()),
                    None,
                ),
                stat(
                    3,
                    Some(100i32.to_le_bytes().to_vec()),
                    Some(200i32.to_le_bytes().to_vec()),
                    Some(3),
                ),
                stat(4, Some(b"apple".to_vec()), Some(b"melon".to_vec()), None),
                stat(
                    5,
                    Some(0.5f64.to_le_bytes().to_vec()),
                    Some(1.5f64.to_le_bytes().to_vec()),
                    Some(0),
                ),
            ],
        )
    }

    fn date(days: i32) -> Expr {
        lit(DfScalarValue::Date32(Some(days)))
    }

    #[test]
    fn boundary_values_never_prune_a_matching_file() {
        let f = file();
        // Every predicate here is satisfied by a row AT a bound.
        for keep in [
            col("k").eq(lit(10i64)),
            col("k").eq(lit(20i64)),
            col("k").lt_eq(lit(10i64)),
            col("k").gt_eq(lit(20i64)),
            col("k").lt(lit(11i64)),
            col("k").gt(lit(19i64)),
            lit(20i64).gt_eq(col("k")),
            col("n").eq(lit(5i32)),
            col("d").eq(date(100)),
            col("d").gt_eq(date(200)),
            col("s").eq(lit("apple")),
            col("s").eq(lit("melon")),
            col("s").gt_eq(lit("melon")),
        ] {
            assert!(
                !f.prunes(std::slice::from_ref(&keep)),
                "{keep} must keep the file"
            );
        }
        // Just outside the bounds: provably empty.
        for prune in [
            col("k").eq(lit(9i64)),
            col("k").eq(lit(21i64)),
            col("k").lt(lit(10i64)),
            col("k").gt(lit(20i64)),
            lit(9i64).gt_eq(col("k")),
            col("d").lt(date(100)),
            col("s").gt(lit("melon")),
            col("s").lt(lit("apple")),
            col("k").in_list(vec![lit(1i64), lit(30i64)], false),
            col("k").is_null(),
        ] {
            assert!(f.prunes(std::slice::from_ref(&prune)), "{prune} must prune");
        }
    }

    #[test]
    fn and_or_compose_conservatively() {
        let f = file();
        assert!(f.prunes(&[col("k").eq(lit(15i64)).and(col("k").gt(lit(30i64)))]));
        assert!(!f.prunes(&[col("k").gt(lit(30i64)).or(col("k").eq(lit(15i64)))]));
        assert!(f.prunes(&[col("k").gt(lit(30i64)).or(col("k").lt(lit(0i64)))]));
        // Separate pushed filters are ANDed.
        assert!(f.prunes(&[col("k").eq(lit(15i64)), col("k").gt(lit(30i64))]));
        assert!(!f.prunes(&[col("k").eq(lit(15i64)), col("n").eq(lit(3i32))]));
    }

    #[test]
    fn nulls_and_missing_bounds_keep_the_file() {
        let f = file();
        // Unknown null count ⇒ IS NULL keeps; a known nonzero one keeps too.
        assert!(!f.prunes(&[col("n").is_null()]));
        assert!(!f.prunes(&[col("d").is_null()]));
        // A NULL literal never prunes; NOT IN / != never prune.
        assert!(!f.prunes(&[col("k").eq(lit(DfScalarValue::Int64(None)))]));
        assert!(!f.prunes(&[col("k").not_eq(lit(99i64))]));
        assert!(!f.prunes(&[col("k").in_list(vec![lit(99i64)], true)]));
        // A column with no metrics at all keeps.
        assert!(!f.prunes(&[col("missing").eq(lit(1i64))]));
        // An all-null file has no bounds: comparisons keep it.
        let all_null = FileManifestStats::from_manifest(&fields(), &[stat(1, None, None, Some(7))]);
        assert!(!all_null.prunes(&[col("k").eq(lit(1i64))]));
        assert!(!all_null.prunes(&[col("k").is_null()]));
    }

    #[test]
    fn type_mismatch_and_unsupported_families_keep_the_file() {
        let f = file();
        // Float literal against an integer column, string against date, int
        // against string: never compared.
        assert!(!f.prunes(&[col("k").eq(lit(99.0f64))]));
        assert!(!f.prunes(&[col("d").eq(lit("2020-01-01"))]));
        assert!(!f.prunes(&[col("s").eq(lit(5i64))]));
        // A timestamp literal against a date column: unit-ambiguous, kept.
        assert!(!f.prunes(&[col("d").lt(lit(DfScalarValue::TimestampMicrosecond(Some(0), None)))]));
        // Doubles are never pruned (NaN ordering).
        assert!(!f.prunes(&[col("x").gt(lit(99.0f64))]));
        // A cast column is not the column's raw bounds.
        assert!(
            !f.prunes(&[Expr::Cast(datafusion::logical_expr::Cast::new(
                Box::new(col("k")),
                datafusion::arrow::datatypes::DataType::Utf8
            ))
            .eq(lit("zzz"))])
        );
        // A bound whose width does not match the type is dropped.
        let bad = FileManifestStats::from_manifest(
            &fields(),
            &[stat(1, Some(vec![1, 2, 3]), Some(vec![9; 3]), None)],
        );
        assert!(!bad.prunes(&[col("k").eq(lit(1_000_000i64))]));
    }

    #[test]
    fn truncated_string_bounds_never_drop_a_matching_file() {
        // The writer's truncate(16): a 20-char min keeps a 16-char prefix
        // lower bound; the upper bound is dropped. A foreign writer may keep a
        // (truncated) 16-char upper bound — it must not be trusted either.
        let lower = b"abcdefghijklmnop".to_vec(); // prefix of "abcdefghijklmnopqrst"
        let foreign_upper = b"abcdefghijklmnoq".to_vec();
        let f = FileManifestStats::from_manifest(
            &fields(),
            &[stat(4, Some(lower), Some(foreign_upper), None)],
        );
        // The true values are "abcdefghijklmnopqrst" .. "abcdefghijklmnoqzzzz".
        assert!(!f.prunes(&[col("s").eq(lit("abcdefghijklmnopqrst"))]));
        assert!(
            !f.prunes(&[col("s").gt(lit("abcdefghijklmnoqa"))]),
            "upper bound untrusted"
        );
        assert!(!f.prunes(&[col("s").gt_eq(lit("abcdefghijklmnoqzzzz"))]));
        // The truncated lower bound still proves `< prefix` empty.
        assert!(f.prunes(&[col("s").lt(lit("abcdefghijklmnop"))]));
        // Writer-shaped stats (no upper bound) keep every value >= lower.
        let writer = FileManifestStats::from_manifest(
            &fields(),
            &[stat(4, Some(b"abcdefghijklmnop".to_vec()), None, None)],
        );
        assert!(!writer.prunes(&[col("s").eq(lit("zzzz"))]));
        assert!(!writer.prunes(&[col("s").gt(lit("zzzz"))]));
    }

    #[test]
    fn manifest_statistics_aggregates_multi_file_and_handles_overflow_and_trust() {
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use object_store::path::Path;

        let schema = Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("n", DataType::Int32, true),
            Field::new("d", DataType::Date32, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("x", DataType::Float64, true),
        ]);
        let f1 = FileManifestStats::from_manifest_with_totals(
            &fields(),
            &[
                stat(
                    1,
                    Some(10i64.to_le_bytes().to_vec()),
                    Some(20i64.to_le_bytes().to_vec()),
                    Some(1),
                ),
                stat(
                    2,
                    Some((-5i32).to_le_bytes().to_vec()),
                    Some(5i32.to_le_bytes().to_vec()),
                    Some(0),
                ),
                stat(
                    3,
                    Some(100i32.to_le_bytes().to_vec()),
                    Some(150i32.to_le_bytes().to_vec()),
                    Some(2),
                ),
                stat(4, Some(b"berry".to_vec()), Some(b"melon".to_vec()), Some(0)),
                stat(
                    5,
                    Some(0.5f64.to_le_bytes().to_vec()),
                    Some(1.5f64.to_le_bytes().to_vec()),
                    Some(0),
                ),
            ],
            Some(100),
            Some(4096),
        );
        let f2 = FileManifestStats::from_manifest_with_totals(
            &fields(),
            &[
                stat(
                    1,
                    Some(5i64.to_le_bytes().to_vec()),
                    Some(50i64.to_le_bytes().to_vec()),
                    Some(3),
                ),
                stat(
                    2,
                    Some(0i32.to_le_bytes().to_vec()),
                    Some(99i32.to_le_bytes().to_vec()),
                    Some(4),
                ),
                stat(
                    3,
                    Some(90i32.to_le_bytes().to_vec()),
                    Some(250i32.to_le_bytes().to_vec()),
                    Some(1),
                ),
                stat(4, Some(b"apple".to_vec()), Some(b"peach".to_vec()), Some(2)),
                stat(
                    5,
                    Some((-2.5f64).to_le_bytes().to_vec()),
                    Some(9.25f64.to_le_bytes().to_vec()),
                    Some(1),
                ),
            ],
            Some(250),
            Some(8192),
        );
        let p1 = Path::from("data/a.parquet");
        let p2 = Path::from("data/b.parquet");
        let map = HashMap::from([
            (p1.as_ref().to_string(), Arc::new(f1)),
            (p2.as_ref().to_string(), Arc::new(f2)),
        ]);
        let empty_deletions = HashMap::new();

        // Trusted: accurate multi-file merge.
        let stats = statistics_from_manifest_files(
            &[p1.clone(), p2.clone()],
            &map,
            &empty_deletions,
            &schema,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .expect("trusted manifest stats");
        assert_eq!(stats.num_rows, Precision::Exact(350));
        assert_eq!(stats.total_byte_size, Precision::Exact(12_288));
        assert_eq!(stats.column_statistics.len(), 5);
        assert_eq!(stats.column_statistics[0].null_count, Precision::Inexact(4));
        assert_eq!(
            stats.column_statistics[0].min_value,
            Precision::Inexact(DfScalarValue::Int64(Some(5)))
        );
        assert_eq!(
            stats.column_statistics[0].max_value,
            Precision::Inexact(DfScalarValue::Int64(Some(50)))
        );
        assert_eq!(
            stats.column_statistics[1].min_value,
            Precision::Inexact(DfScalarValue::Int32(Some(-5)))
        );
        assert_eq!(
            stats.column_statistics[1].max_value,
            Precision::Inexact(DfScalarValue::Int32(Some(99)))
        );
        assert_eq!(
            stats.column_statistics[2].min_value,
            Precision::Inexact(DfScalarValue::Date32(Some(90)))
        );
        assert_eq!(
            stats.column_statistics[2].max_value,
            Precision::Inexact(DfScalarValue::Date32(Some(250)))
        );
        assert_eq!(
            stats.column_statistics[3].min_value,
            Precision::Inexact(DfScalarValue::Utf8(Some("apple".to_string())))
        );
        assert_eq!(
            stats.column_statistics[3].max_value,
            Precision::Inexact(DfScalarValue::Utf8(Some("peach".to_string())))
        );
        assert_eq!(
            stats.column_statistics[4].min_value,
            Precision::Inexact(DfScalarValue::Float64(Some(-2.5)))
        );
        assert_eq!(
            stats.column_statistics[4].max_value,
            Precision::Inexact(DfScalarValue::Float64(Some(9.25)))
        );

        // Untrusted: fail closed -> None.
        assert!(
            statistics_from_manifest_files(
                &[p1.clone(), p2.clone()],
                &map,
                &empty_deletions,
                &schema,
                None,
                proximadb_data_model::StatsTrust::Untrusted,
            )
            .is_none()
        );

        // Incomplete manifest map (missing p3): fail closed -> None.
        let p3 = Path::from("data/c.parquet");
        assert!(
            statistics_from_manifest_files(
                &[p1.clone(), p2.clone(), p3],
                &map,
                &empty_deletions,
                &schema,
                None,
                proximadb_data_model::StatsTrust::Trusted,
            )
            .is_none()
        );

        // Empty file list: fail closed -> None.
        assert!(
            statistics_from_manifest_files(
                &[],
                &map,
                &empty_deletions,
                &schema,
                None,
                proximadb_data_model::StatsTrust::Trusted,
            )
            .is_none()
        );

        // Overflow safety: u64::MAX + 1 must NOT wrap or panic; falls back to Absent.
        let overflow_f1 = FileManifestStats::from_manifest_with_totals(
            &fields(),
            &[stat(
                1,
                Some(1i64.to_le_bytes().to_vec()),
                Some(2i64.to_le_bytes().to_vec()),
                Some(i64::MAX),
            )],
            Some(u64::MAX),
            Some(u64::MAX),
        );
        let overflow_f2 = FileManifestStats::from_manifest_with_totals(
            &fields(),
            &[stat(
                1,
                Some(3i64.to_le_bytes().to_vec()),
                Some(4i64.to_le_bytes().to_vec()),
                Some(i64::MAX),
            )],
            Some(10),
            Some(10),
        );
        let overflow_map = HashMap::from([
            (p1.as_ref().to_string(), Arc::new(overflow_f1)),
            (p2.as_ref().to_string(), Arc::new(overflow_f2)),
        ]);
        let overflow_stats = statistics_from_manifest_files(
            &[p1, p2],
            &overflow_map,
            &empty_deletions,
            &schema,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .expect("bounds still valid even when row/byte sums overflow");
        assert_eq!(overflow_stats.num_rows, Precision::Absent);
        assert_eq!(overflow_stats.total_byte_size, Precision::Absent);
        assert_eq!(
            overflow_stats.column_statistics[0].min_value,
            Precision::Inexact(DfScalarValue::Int64(Some(1)))
        );
        assert_eq!(
            overflow_stats.column_statistics[0].max_value,
            Precision::Inexact(DfScalarValue::Int64(Some(4)))
        );
    }

    fn ts_us(us: i64, tz: Option<&str>) -> Expr {
        lit(DfScalarValue::TimestampMicrosecond(
            Some(us),
            tz.map(Arc::from),
        ))
    }

    fn ts_ms(ms: i64, tz: Option<&str>) -> Expr {
        lit(DfScalarValue::TimestampMillisecond(
            Some(ms),
            tz.map(Arc::from),
        ))
    }

    fn ts_s(s: i64, tz: Option<&str>) -> Expr {
        lit(DfScalarValue::TimestampSecond(Some(s), tz.map(Arc::from)))
    }

    fn ts_ns(ns: i64, tz: Option<&str>) -> Expr {
        lit(DfScalarValue::TimestampNanosecond(
            Some(ns),
            tz.map(Arc::from),
        ))
    }

    fn extended_fields() -> Vec<IcebergField> {
        let f = |id, name: &str, ty: &str| IcebergField {
            id,
            name: name.into(),
            type_name: ty.into(),
            required: false,
        };
        vec![
            f(1, "flag", "boolean"),
            f(2, "ts", "timestamp"),
            f(3, "tstz", "timestamptz"),
            f(4, "fl", "float"),
            f(5, "dec", "decimal(10, 2)"),
        ]
    }

    #[test]
    fn boolean_pruning_all_false_all_true_mixed_and_nulls() {
        let schema_fields = extended_fields();

        // All-false file with 0 nulls out of 10 rows.
        let all_false = FileManifestStats::from_manifest_with_totals(
            &schema_fields,
            &[stat(1, Some(vec![0]), Some(vec![0]), Some(0))],
            Some(10),
            Some(128),
        );
        for prune in [
            col("flag").eq(lit(true)),
            lit(true).eq(col("flag")),
            col("flag").not_eq(lit(false)),
            lit(false).not_eq(col("flag")),
            col("flag").gt(lit(false)),
            col("flag").gt_eq(lit(true)),
            col("flag").lt(lit(false)),
            col("flag").is_null(),
        ] {
            assert!(
                all_false.prunes(std::slice::from_ref(&prune)),
                "all-false: {prune} must prune"
            );
        }
        for keep in [
            col("flag").eq(lit(false)),
            col("flag").not_eq(lit(true)),
            col("flag").lt_eq(lit(false)),
            col("flag").lt(lit(true)),
            col("flag").gt_eq(lit(false)),
            col("flag").is_not_null(),
        ] {
            assert!(
                !all_false.prunes(std::slice::from_ref(&keep)),
                "all-false: {keep} must keep"
            );
        }

        // All-true file (non-zero Appendix D byte `2` also decodes as true) with 2 nulls.
        let all_true = FileManifestStats::from_manifest_with_totals(
            &schema_fields,
            &[stat(1, Some(vec![1]), Some(vec![2]), Some(2))],
            Some(10),
            Some(128),
        );
        for prune in [
            col("flag").eq(lit(false)),
            col("flag").not_eq(lit(true)),
            col("flag").lt(lit(true)),
            col("flag").lt_eq(lit(false)),
            col("flag").gt(lit(true)),
        ] {
            assert!(
                all_true.prunes(std::slice::from_ref(&prune)),
                "all-true: {prune} must prune"
            );
        }
        for keep in [
            col("flag").eq(lit(true)),
            col("flag").not_eq(lit(false)),
            col("flag").gt_eq(lit(true)),
            col("flag").gt(lit(false)),
            col("flag").lt_eq(lit(true)),
            col("flag").is_null(),
            col("flag").is_not_null(),
        ] {
            assert!(
                !all_true.prunes(std::slice::from_ref(&keep)),
                "all-true: {keep} must keep"
            );
        }

        // Mixed [false, true] file with 0 nulls.
        let mixed = FileManifestStats::from_manifest_with_totals(
            &schema_fields,
            &[stat(1, Some(vec![0]), Some(vec![1]), Some(0))],
            Some(10),
            Some(128),
        );
        assert!(mixed.prunes(&[col("flag").is_null()]));
        for keep in [
            col("flag").eq(lit(true)),
            col("flag").eq(lit(false)),
            col("flag").not_eq(lit(true)),
            col("flag").not_eq(lit(false)),
            col("flag").is_not_null(),
        ] {
            assert!(
                !mixed.prunes(std::slice::from_ref(&keep)),
                "mixed: {keep} must keep"
            );
        }

        // All-null boolean file: IS NOT NULL prunes only when record_count is known.
        let all_null_known = FileManifestStats::from_manifest_with_totals(
            &schema_fields,
            &[stat(1, None, None, Some(10))],
            Some(10),
            Some(64),
        );
        assert!(all_null_known.prunes(&[col("flag").is_not_null()]));
        assert!(!all_null_known.prunes(&[col("flag").is_null()]));
        assert!(!all_null_known.prunes(&[col("flag").eq(lit(true))]));

        let all_null_unknown =
            FileManifestStats::from_manifest(&schema_fields, &[stat(1, None, None, Some(10))]);
        assert!(!all_null_unknown.prunes(&[col("flag").is_not_null()]));
    }

    #[test]
    fn timestamp_and_timestamptz_pruning_ranges_between_and_in() {
        let schema_fields = extended_fields();
        // ts in [1_000_000, 2_000_000] us (1s..2s), tstz in [10_000_000, 20_000_000] us (10s..20s).
        let f = FileManifestStats::from_manifest(
            &schema_fields,
            &[
                stat(
                    2,
                    Some(1_000_000i64.to_le_bytes().to_vec()),
                    Some(2_000_000i64.to_le_bytes().to_vec()),
                    Some(0),
                ),
                stat(
                    3,
                    Some(10_000_000i64.to_le_bytes().to_vec()),
                    Some(20_000_000i64.to_le_bytes().to_vec()),
                    Some(0),
                ),
            ],
        );

        // Out-of-range predicates MUST prune.
        for prune in [
            col("ts").eq(ts_us(999_999, None)),
            col("ts").eq(ts_us(2_000_001, None)),
            col("ts").lt(ts_us(1_000_000, None)),
            col("ts").lt_eq(ts_us(999_999, None)),
            col("ts").gt(ts_us(2_000_000, None)),
            col("ts").gt_eq(ts_us(2_000_001, None)),
            col("ts").between(ts_us(0, None), ts_us(999_999, None)),
            col("ts").between(ts_us(2_000_001, None), ts_us(3_000_000, None)),
            col("ts").in_list(vec![ts_us(500_000, None), ts_us(2_500_000, None)], false),
            // Coarser exact units (ms, s) with matching tz-ness.
            col("ts").lt(ts_ms(1_000, None)),
            col("ts").gt(ts_s(2, None)),
            // Tz-aware timestamptz (UTC or any display tz representing UTC epoch micros).
            col("tstz").eq(ts_us(9_999_999, Some("UTC"))),
            col("tstz").lt(ts_us(10_000_000, Some("UTC"))),
            col("tstz").lt_eq(ts_us(9_999_999, Some("America/New_York"))),
            col("tstz").gt(ts_us(20_000_000, Some("UTC"))),
            col("tstz").gt_eq(ts_us(20_000_001, Some("+00:00"))),
            col("tstz").between(
                ts_us(20_000_001, Some("UTC")),
                ts_us(30_000_000, Some("UTC")),
            ),
            col("tstz").in_list(
                vec![ts_s(5, Some("UTC")), ts_ms(25_000, Some("UTC"))],
                false,
            ),
            col("ts").is_null(),
            col("tstz").is_null(),
        ] {
            assert!(f.prunes(std::slice::from_ref(&prune)), "{prune} must prune");
        }

        // Overlapping and exact-boundary predicates MUST keep.
        for keep in [
            col("ts").eq(ts_us(1_000_000, None)),
            col("ts").eq(ts_us(2_000_000, None)),
            col("ts").lt_eq(ts_us(1_000_000, None)),
            col("ts").gt_eq(ts_us(2_000_000, None)),
            col("ts").lt(ts_us(1_000_001, None)),
            col("ts").gt(ts_us(1_999_999, None)),
            col("ts").between(ts_us(500_000, None), ts_us(1_000_000, None)),
            col("ts").between(ts_us(2_000_000, None), ts_us(2_500_000, None)),
            col("ts").between(ts_us(1_200_000, None), ts_us(1_800_000, None)),
            col("ts").in_list(vec![ts_us(500_000, None), ts_us(1_500_000, None)], false),
            col("ts").gt_eq(ts_ms(2_000, None)),
            col("ts").lt_eq(ts_s(1, None)),
            col("tstz").eq(ts_us(10_000_000, Some("UTC"))),
            col("tstz").eq(ts_us(20_000_000, Some("America/New_York"))),
            col("tstz").between(
                ts_us(5_000_000, Some("UTC")),
                ts_us(10_000_000, Some("UTC")),
            ),
            col("tstz").in_list(
                vec![ts_s(5, Some("UTC")), ts_ms(15_000, Some("UTC"))],
                false,
            ),
        ] {
            assert!(!f.prunes(std::slice::from_ref(&keep)), "{keep} must keep");
        }
    }

    #[test]
    fn timestamp_and_boolean_fail_safe_guards() {
        let schema_fields = extended_fields();
        let f = FileManifestStats::from_manifest(
            &schema_fields,
            &[
                stat(1, Some(vec![0]), Some(vec![0]), Some(0)),
                stat(
                    2,
                    Some(1_000_000i64.to_le_bytes().to_vec()),
                    Some(2_000_000i64.to_le_bytes().to_vec()),
                    Some(0),
                ),
                stat(
                    3,
                    Some(10_000_000i64.to_le_bytes().to_vec()),
                    Some(20_000_000i64.to_le_bytes().to_vec()),
                    Some(0),
                ),
                stat(
                    4,
                    Some(1.0f32.to_le_bytes().to_vec()),
                    Some(2.0f32.to_le_bytes().to_vec()),
                    Some(0),
                ),
                stat(5, Some(vec![0, 1]), Some(vec![0, 2]), Some(0)),
            ],
        );

        for keep in [
            // Naive timestamp column vs tz-aware literal: MUST NOT prune.
            col("ts").gt(ts_us(99_000_000, Some("UTC"))),
            col("ts").gt(ts_ms(99_000, Some("UTC"))),
            col("ts").gt(ts_s(99, Some("UTC"))),
            // Tz-aware timestamptz column vs naive literal: MUST NOT prune.
            col("tstz").gt(ts_us(99_000_000, None)),
            col("tstz").gt(ts_ms(99_000, None)),
            col("tstz").gt(ts_s(99, None)),
            // Nanosecond literal: never rounded/truncated -> MUST NOT prune.
            col("ts").gt(ts_ns(99_000_000_000, None)),
            col("tstz").gt(ts_ns(99_000_000_000, Some("UTC"))),
            // Overflow on coarse unit scaling -> MUST NOT prune.
            col("ts").gt(ts_s(i64::MAX, None)),
            col("ts").lt(ts_s(i64::MIN, None)),
            col("tstz").gt(ts_ms(i64::MAX, Some("UTC"))),
            col("tstz").lt(ts_ms(i64::MIN, Some("UTC"))),
            // Cross-family mismatches -> MUST NOT prune.
            col("flag").eq(lit(1i64)),
            col("ts").eq(lit(99_000_000i64)),
            col("tstz").eq(lit(99_000_000i64)),
            // Float and decimal stay excluded from file pruning.
            col("fl").gt(lit(99.0f32)),
            col("dec").gt(lit(99i64)),
        ] {
            assert!(
                !f.prunes(std::slice::from_ref(&keep)),
                "fail-safe: {keep} must NOT prune"
            );
        }

        // Malformed bound byte lengths must be dropped (fail-safe: never prune).
        let malformed = FileManifestStats::from_manifest(
            &schema_fields,
            &[
                stat(1, Some(vec![]), Some(vec![0, 1]), None),
                stat(2, Some(vec![1, 2, 3, 4]), Some(vec![5, 6, 7, 8]), None),
                stat(3, Some(vec![1, 2, 3]), Some(vec![4, 5, 6]), None),
            ],
        );
        assert!(!malformed.prunes(&[col("flag").eq(lit(true))]));
        assert!(!malformed.prunes(&[col("ts").gt(ts_us(99_000_000, None))]));
        assert!(!malformed.prunes(&[col("tstz").gt(ts_us(99_000_000, Some("UTC")))]));
    }

    #[test]
    fn manifest_statistics_timestamps_and_fail_closed_on_tz_or_unit_mismatch() {
        use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
        use object_store::path::Path;

        let schema_fields = extended_fields();
        let f1 = FileManifestStats::from_manifest_with_totals(
            &schema_fields,
            &[
                stat(1, Some(vec![0]), Some(vec![0]), Some(1)),
                stat(
                    2,
                    Some(1_000_000i64.to_le_bytes().to_vec()),
                    Some(2_000_000i64.to_le_bytes().to_vec()),
                    Some(0),
                ),
                stat(
                    3,
                    Some(10_000_000i64.to_le_bytes().to_vec()),
                    Some(15_000_000i64.to_le_bytes().to_vec()),
                    Some(2),
                ),
            ],
            Some(50),
            Some(1024),
        );
        let f2 = FileManifestStats::from_manifest_with_totals(
            &schema_fields,
            &[
                stat(1, Some(vec![1]), Some(vec![1]), Some(0)),
                stat(
                    2,
                    Some(500_000i64.to_le_bytes().to_vec()),
                    Some(3_000_000i64.to_le_bytes().to_vec()),
                    Some(1),
                ),
                stat(
                    3,
                    Some(12_000_000i64.to_le_bytes().to_vec()),
                    Some(25_000_000i64.to_le_bytes().to_vec()),
                    Some(0),
                ),
            ],
            Some(75),
            Some(2048),
        );
        let p1 = Path::from("data/ts_a.parquet");
        let p2 = Path::from("data/ts_b.parquet");
        let map = HashMap::from([
            (p1.as_ref().to_string(), Arc::new(f1)),
            (p2.as_ref().to_string(), Arc::new(f2)),
        ]);
        let empty_deletions = HashMap::new();

        // Matching Arrow types -> merged min/max populated with matching tz.
        let matching_schema = Schema::new(vec![
            Field::new("flag", DataType::Boolean, true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
            Field::new(
                "tstz",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                true,
            ),
        ]);
        let stats = statistics_from_manifest_files(
            &[p1.clone(), p2.clone()],
            &map,
            &empty_deletions,
            &matching_schema,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .expect("timestamp manifest stats");
        assert_eq!(stats.num_rows, Precision::Exact(125));
        assert_eq!(
            stats.column_statistics[0].min_value,
            Precision::Inexact(DfScalarValue::Boolean(Some(false)))
        );
        assert_eq!(
            stats.column_statistics[0].max_value,
            Precision::Inexact(DfScalarValue::Boolean(Some(true)))
        );
        assert_eq!(
            stats.column_statistics[1].min_value,
            Precision::Inexact(DfScalarValue::TimestampMicrosecond(Some(500_000), None))
        );
        assert_eq!(
            stats.column_statistics[1].max_value,
            Precision::Inexact(DfScalarValue::TimestampMicrosecond(Some(3_000_000), None))
        );
        assert_eq!(
            stats.column_statistics[2].min_value,
            Precision::Inexact(DfScalarValue::TimestampMicrosecond(
                Some(10_000_000),
                Some(Arc::from("UTC"))
            ))
        );
        assert_eq!(
            stats.column_statistics[2].max_value,
            Precision::Inexact(DfScalarValue::TimestampMicrosecond(
                Some(25_000_000),
                Some(Arc::from("UTC"))
            ))
        );

        // Mismatched tz-ness or unit -> fail closed to Precision::Absent.
        let mismatched_schema = Schema::new(vec![
            // Naive Iceberg `timestamp` paired with tz-aware Arrow schema.
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                true,
            ),
            // Tz-aware Iceberg `timestamptz` paired with naive Arrow schema.
            Field::new(
                "tstz",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                true,
            ),
        ]);
        let mismatched_stats = statistics_from_manifest_files(
            &[p1.clone(), p2.clone()],
            &map,
            &empty_deletions,
            &mismatched_schema,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .expect("table totals still present");
        assert_eq!(
            mismatched_stats.column_statistics[0].min_value,
            Precision::Absent
        );
        assert_eq!(
            mismatched_stats.column_statistics[0].max_value,
            Precision::Absent
        );
        assert_eq!(
            mismatched_stats.column_statistics[1].min_value,
            Precision::Absent
        );
        assert_eq!(
            mismatched_stats.column_statistics[1].max_value,
            Precision::Absent
        );

        let wrong_unit_schema = Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Millisecond, None), true),
            Field::new(
                "tstz",
                DataType::Timestamp(TimeUnit::Nanosecond, Some(Arc::from("UTC"))),
                true,
            ),
        ]);
        let wrong_unit_stats = statistics_from_manifest_files(
            &[p1, p2],
            &map,
            &empty_deletions,
            &wrong_unit_schema,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .expect("table totals still present");
        assert_eq!(
            wrong_unit_stats.column_statistics[0].min_value,
            Precision::Absent
        );
        assert_eq!(
            wrong_unit_stats.column_statistics[0].max_value,
            Precision::Absent
        );
        assert_eq!(
            wrong_unit_stats.column_statistics[1].min_value,
            Precision::Absent
        );
        assert_eq!(
            wrong_unit_stats.column_statistics[1].max_value,
            Precision::Absent
        );
    }
}
