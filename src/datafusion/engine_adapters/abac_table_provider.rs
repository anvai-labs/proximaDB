// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed ABAC enforcement wrapper for DataFusion Parquet `TableProvider`s.
//!
//! Lowering a compiled ABAC [`FilterExpression`] into a DataFusion [`Expr`] lets
//! governed Parquet-backed SQL queries execute vectorized on DataFusion instead of
//! falling back to row-wise Volcano, while preserving the strict 3-valued security
//! semantics of [`crate::security::rls::filter_lattice::admits_with_security`]:
//!
//! * **Mandatory enforcement:** [`AbacTableProvider::scan`] always wraps the
//!   inner plan in a [`FilterExec`] evaluating the lowered ABAC predicate — even
//!   when the user query has `OR 1 = 1`, `LIMIT`, aggregates, joins, or a
//!   projection that omits the ABAC column(s).
//! * **No limit pushdown below ABAC:** `limit` is withheld from `inner.scan` so
//!   unauthorized rows can never consume a caller's `LIMIT`.
//! * **No unfiltered statistics leakage:** [`TableProvider::statistics`] returns
//!   `None` whenever a row restriction or deny is active, preventing footer-stats
//!   elision from disclosing unauthorized `COUNT(*)` / `MIN` / `MAX`.
//! * **Fail-closed lowering:** any operator, literal, or Arrow column type that
//!   cannot be lowered with exact 3-valued strict security parity returns an
//!   error carrying [`ABAC_PARQUET_DECLINE_MARKER`] so the caller falls back to
//!   Volcano (or denies) rather than serving unfiltered rows.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::{DataType, SchemaRef};
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::{Column, DFSchema, ScalarValue, Statistics};
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::logical_expr::expr::InList;
use datafusion::logical_expr::{
    BinaryExpr, Expr, Operator, TableProviderFilterPushDown, cast, lit,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::{FilterExec, FilterExecBuilder};
use proximadb_filter_expression::{ComparisonOperator, FilterExpression};

use crate::query::execution::engine::ParquetTableAbacPolicy;

/// Error marker emitted when an ABAC predicate cannot be lowered losslessly to a
/// DataFusion expression for a Parquet table. Callers treat this as a fail-closed
/// decline of the DataFusion Parquet route (fall back to Volcano or deny).
pub const ABAC_PARQUET_DECLINE_MARKER: &str = "abac parquet filter cannot be lowered";

/// Returns `true` iff `expr` can be lowered losslessly to a DataFusion predicate
/// with exact 3-valued strict security semantics against `schema`.
pub fn can_lower_abac_filter_for_schema(expr: &FilterExpression, schema: &SchemaRef) -> bool {
    lower_abac_filter_to_df_expr(expr, schema).is_ok()
}

/// Lower a compiled ABAC [`FilterExpression`] to a DataFusion [`Expr`] and the set
/// of column ordinals in `schema` that must be scanned to evaluate it.
///
/// Mirrors the strict 3-valued security walker
/// (`evaluate_filter_resolved_type_strict_tri`):
/// * Absent fields evaluate to `true` for `IsNull`/`NotExists`, `false` for
///   `IsNotNull`/`Exists`, and SQL `NULL` (UNKNOWN → deny even under `NOT`) for
///   value comparisons.
/// * Cross-class comparisons (e.g. string literal against integer column) evaluate
///   to SQL `NULL` (UNKNOWN → deny even under `NOT`), never permissive coercion.
/// * Unsupported operators (`Regex`, string pattern operators), empty logical
///   connectives, null literals in value comparisons, or unsupported Arrow column
///   types return `Err` (fail-closed).
pub fn lower_abac_filter_to_df_expr(
    expr: &FilterExpression,
    schema: &SchemaRef,
) -> Result<(Expr, HashSet<usize>), String> {
    let mut required_cols = HashSet::new();
    let lowered = lower_expr_inner(expr, schema, &mut required_cols)?;
    Ok((lowered, required_cols))
}

fn unknown_bool_expr() -> Expr {
    lit(ScalarValue::Boolean(None))
}

fn lower_expr_inner(
    expr: &FilterExpression,
    schema: &SchemaRef,
    required_cols: &mut HashSet<usize>,
) -> Result<Expr, String> {
    match expr {
        FilterExpression::And(parts) => {
            if parts.is_empty() {
                return Err("empty AND in ABAC predicate".to_string());
            }
            let mut iter = parts.iter();
            let first = iter
                .next()
                .ok_or_else(|| "empty AND in ABAC predicate".to_string())?;
            let mut acc = lower_expr_inner(first, schema, required_cols)?;
            for part in iter {
                let rhs = lower_expr_inner(part, schema, required_cols)?;
                acc = acc.and(rhs);
            }
            Ok(acc)
        }
        FilterExpression::Or(parts) => {
            if parts.is_empty() {
                return Err("empty OR in ABAC predicate".to_string());
            }
            let mut iter = parts.iter();
            let first = iter
                .next()
                .ok_or_else(|| "empty OR in ABAC predicate".to_string())?;
            let mut acc = lower_expr_inner(first, schema, required_cols)?;
            for part in iter {
                let rhs = lower_expr_inner(part, schema, required_cols)?;
                acc = acc.or(rhs);
            }
            Ok(acc)
        }
        FilterExpression::Not(inner) => {
            let inner_expr = lower_expr_inner(inner, schema, required_cols)?;
            Ok(Expr::Not(Box::new(inner_expr)))
        }
        FilterExpression::Comparison {
            field,
            operator,
            value,
        } => lower_comparison(field, operator, value, schema, required_cols),
    }
}

enum TypedComparison {
    /// Column expression (possibly widened losslessly) and typed literal of the
    /// exact same Arrow type.
    Comparable(Expr, ScalarValue),
    ///Operands belong to different comparable classes (e.g. string vs number).
    /// Under the strict 3-valued security walker this yields SQL UNKNOWN (`NULL`).
    Incomparable,
}

fn lower_comparison(
    field: &str,
    operator: &ComparisonOperator,
    value: &serde_json::Value,
    schema: &SchemaRef,
    required_cols: &mut HashSet<usize>,
) -> Result<Expr, String> {
    let Ok(col_idx) = schema.index_of(field) else {
        // Case-only column drift (e.g. policy references "DEPT" while schema has
        // "dept"): fail closed to Volcano rather than treating the column as
        // absent (which would turn `IsNull`/`NotExists` into `lit(true)`).
        if schema
            .fields()
            .iter()
            .any(|f| f.name().eq_ignore_ascii_case(field))
        {
            return Err(format!(
                "ABAC predicate field '{field}' differs only by case from a schema column"
            ));
        }
        // Truly absent field: presence tests are decided by absence; every value
        // comparison evaluates to SQL UNKNOWN (NULL → deny even under NOT).
        return Ok(match operator {
            ComparisonOperator::IsNull | ComparisonOperator::NotExists => lit(true),
            ComparisonOperator::IsNotNull | ComparisonOperator::Exists => lit(false),
            _ => unknown_bool_expr(),
        });
    };

    required_cols.insert(col_idx);
    let field_dt = schema.field(col_idx).data_type();
    // Non-finite floats (`NaN`, `±Inf`) convert to JSON `Null` (`UNKNOWN → deny`)
    // in Volcano's canonical strict security walker, whereas Arrow/DataFusion uses
    // IEEE `total_cmp` (`+NaN > finite`, `NaN != x`, `NaN IS NOT NULL`). Decline
    // all predicates touching floating-point columns so they fall back fail-closed
    // to Volcano with exact semantic parity.
    if matches!(
        field_dt,
        DataType::Float16 | DataType::Float32 | DataType::Float64
    ) {
        return Err(format!(
            "floating-point column '{field}' ({field_dt:?}) is not lowered to DataFusion"
        ));
    }
    let col_expr = Expr::Column(Column::from_name(field));

    match operator {
        ComparisonOperator::IsNull | ComparisonOperator::NotExists => Ok(col_expr.is_null()),
        ComparisonOperator::IsNotNull | ComparisonOperator::Exists => Ok(col_expr.is_not_null()),
        ComparisonOperator::Equals
        | ComparisonOperator::NotEquals
        | ComparisonOperator::LessThan
        | ComparisonOperator::LessThanOrEqual
        | ComparisonOperator::GreaterThan
        | ComparisonOperator::GreaterThanOrEqual => {
            if value.is_null() {
                return Err(format!(
                    "null literal in ABAC comparison {operator:?} on '{field}'"
                ));
            }
            let df_op = match operator {
                ComparisonOperator::Equals => Operator::Eq,
                ComparisonOperator::NotEquals => Operator::NotEq,
                ComparisonOperator::LessThan => Operator::Lt,
                ComparisonOperator::LessThanOrEqual => Operator::LtEq,
                ComparisonOperator::GreaterThan => Operator::Gt,
                ComparisonOperator::GreaterThanOrEqual => Operator::GtEq,
                _ => {
                    return Err(format!("unsupported ABAC comparison operator {operator:?}"));
                }
            };
            match lower_typed_scalar_pair(&col_expr, field_dt, value)? {
                TypedComparison::Incomparable => Ok(unknown_bool_expr()),
                TypedComparison::Comparable(lhs, rhs) => Ok(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(lhs),
                    df_op,
                    Box::new(lit(rhs)),
                ))),
            }
        }
        ComparisonOperator::In | ComparisonOperator::NotIn => {
            let items = value
                .as_array()
                .ok_or_else(|| format!("ABAC {operator:?} on '{field}' requires an array value"))?;
            if items.is_empty() {
                return Err(format!("ABAC {operator:?} on '{field}' has an empty list"));
            }
            let mut list_exprs = Vec::with_capacity(items.len());
            let mut common_lhs: Option<Expr> = None;
            for item in items {
                if item.is_null() {
                    return Err(format!(
                        "ABAC {operator:?} on '{field}' contains a null literal"
                    ));
                }
                match lower_typed_scalar_pair(&col_expr, field_dt, item)? {
                    TypedComparison::Incomparable => {
                        return Err(format!(
                            "ABAC {operator:?} on '{field}' has a cross-type list element"
                        ));
                    }
                    TypedComparison::Comparable(lhs, rhs) => {
                        if let Some(prev) = &common_lhs {
                            if prev != &lhs {
                                return Err(format!(
                                    "ABAC {operator:?} on '{field}' has mixed numeric widths"
                                ));
                            }
                        } else {
                            common_lhs = Some(lhs);
                        }
                        list_exprs.push(lit(rhs));
                    }
                }
            }
            let lhs = common_lhs
                .ok_or_else(|| format!("ABAC {operator:?} on '{field}' had no comparable items"))?;
            Ok(Expr::InList(InList::new(
                Box::new(lhs),
                list_exprs,
                matches!(operator, ComparisonOperator::NotIn),
            )))
        }
        ComparisonOperator::Between => {
            let bounds = value
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("ABAC Between on '{field}' requires a 2-element array"))?;
            if bounds[0].is_null() || bounds[1].is_null() {
                return Err(format!("ABAC Between on '{field}' has a null bound"));
            }
            let low = lower_typed_scalar_pair(&col_expr, field_dt, &bounds[0])?;
            let high = lower_typed_scalar_pair(&col_expr, field_dt, &bounds[1])?;
            match (low, high) {
                (
                    TypedComparison::Comparable(lhs_lo, rhs_lo),
                    TypedComparison::Comparable(lhs_hi, rhs_hi),
                ) => {
                    if lhs_lo != lhs_hi {
                        return Err(format!(
                            "ABAC Between on '{field}' has mismatched bound types"
                        ));
                    }
                    Ok(lhs_lo.between(lit(rhs_lo), lit(rhs_hi)))
                }
                _ => Ok(unknown_bool_expr()),
            }
        }
        ComparisonOperator::Contains
        | ComparisonOperator::StartsWith
        | ComparisonOperator::EndsWith
        | ComparisonOperator::Like
        | ComparisonOperator::Regex => Err(format!(
            "ABAC operator {operator:?} on '{field}' is not lowered to DataFusion"
        )),
    }
}

/// Pair `col_expr` (of Arrow type `field_dt`) with a JSON literal under strict
/// comparable-class rules (no string↔number or bool↔number coercion).
fn lower_typed_scalar_pair(
    col_expr: &Expr,
    field_dt: &DataType,
    value: &serde_json::Value,
) -> Result<TypedComparison, String> {
    match field_dt {
        DataType::Utf8 => match value.as_str() {
            Some(s) => Ok(TypedComparison::Comparable(
                col_expr.clone(),
                ScalarValue::Utf8(Some(s.to_string())),
            )),
            None => Ok(TypedComparison::Incomparable),
        },
        DataType::LargeUtf8 => match value.as_str() {
            Some(s) => Ok(TypedComparison::Comparable(
                col_expr.clone(),
                ScalarValue::LargeUtf8(Some(s.to_string())),
            )),
            None => Ok(TypedComparison::Incomparable),
        },
        DataType::Boolean => match value.as_bool() {
            Some(b) => Ok(TypedComparison::Comparable(
                col_expr.clone(),
                ScalarValue::Boolean(Some(b)),
            )),
            None => Ok(TypedComparison::Incomparable),
        },
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => lower_integer_scalar(col_expr, field_dt, value),
        other => Err(format!(
            "unsupported Arrow column type {other:?} for ABAC predicate lowering"
        )),
    }
}

fn lower_integer_scalar(
    col_expr: &Expr,
    field_dt: &DataType,
    value: &serde_json::Value,
) -> Result<TypedComparison, String> {
    if !value.is_number() {
        return Ok(TypedComparison::Incomparable);
    }
    if let Some(i) = value.as_i64() {
        match field_dt {
            DataType::Int8 => {
                if let Ok(v) = i8::try_from(i) {
                    return Ok(TypedComparison::Comparable(
                        col_expr.clone(),
                        ScalarValue::Int8(Some(v)),
                    ));
                }
                return Ok(TypedComparison::Comparable(
                    cast(col_expr.clone(), DataType::Int64),
                    ScalarValue::Int64(Some(i)),
                ));
            }
            DataType::Int16 => {
                if let Ok(v) = i16::try_from(i) {
                    return Ok(TypedComparison::Comparable(
                        col_expr.clone(),
                        ScalarValue::Int16(Some(v)),
                    ));
                }
                return Ok(TypedComparison::Comparable(
                    cast(col_expr.clone(), DataType::Int64),
                    ScalarValue::Int64(Some(i)),
                ));
            }
            DataType::Int32 => {
                if let Ok(v) = i32::try_from(i) {
                    return Ok(TypedComparison::Comparable(
                        col_expr.clone(),
                        ScalarValue::Int32(Some(v)),
                    ));
                }
                return Ok(TypedComparison::Comparable(
                    cast(col_expr.clone(), DataType::Int64),
                    ScalarValue::Int64(Some(i)),
                ));
            }
            DataType::Int64 => {
                return Ok(TypedComparison::Comparable(
                    col_expr.clone(),
                    ScalarValue::Int64(Some(i)),
                ));
            }
            DataType::UInt8 => {
                if let Ok(v) = u8::try_from(i) {
                    return Ok(TypedComparison::Comparable(
                        col_expr.clone(),
                        ScalarValue::UInt8(Some(v)),
                    ));
                }
                return Ok(TypedComparison::Comparable(
                    cast(col_expr.clone(), DataType::Int64),
                    ScalarValue::Int64(Some(i)),
                ));
            }
            DataType::UInt16 => {
                if let Ok(v) = u16::try_from(i) {
                    return Ok(TypedComparison::Comparable(
                        col_expr.clone(),
                        ScalarValue::UInt16(Some(v)),
                    ));
                }
                return Ok(TypedComparison::Comparable(
                    cast(col_expr.clone(), DataType::Int64),
                    ScalarValue::Int64(Some(i)),
                ));
            }
            DataType::UInt32 => {
                if let Ok(v) = u32::try_from(i) {
                    return Ok(TypedComparison::Comparable(
                        col_expr.clone(),
                        ScalarValue::UInt32(Some(v)),
                    ));
                }
                return Ok(TypedComparison::Comparable(
                    cast(col_expr.clone(), DataType::Int64),
                    ScalarValue::Int64(Some(i)),
                ));
            }
            DataType::UInt64 => {
                if let Ok(v) = u64::try_from(i) {
                    return Ok(TypedComparison::Comparable(
                        col_expr.clone(),
                        ScalarValue::UInt64(Some(v)),
                    ));
                }
                // Negative integer against UInt64: decline so Volcano handles
                // exact signed/unsigned comparison without overflow.
                return Err("negative integer literal against UInt64 column".to_string());
            }
            _ => {}
        }
    }
    if let Some(u) = value.as_u64() {
        if matches!(field_dt, DataType::UInt64) {
            return Ok(TypedComparison::Comparable(
                col_expr.clone(),
                ScalarValue::UInt64(Some(u)),
            ));
        }
        return Err(format!(
            "u64 literal {u} out of i64 range for {field_dt:?} column"
        ));
    }
    // Floating-point literal against an integer column: lossless in IEEE-754 f64
    // only for <=32-bit integers; decline for 64-bit integers to avoid precision loss.
    if let Some(f) = value.as_f64() {
        if !f.is_finite() {
            return Err("non-finite float literal in ABAC predicate".to_string());
        }
        match field_dt {
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32 => {
                return Ok(TypedComparison::Comparable(
                    cast(col_expr.clone(), DataType::Float64),
                    ScalarValue::Float64(Some(f)),
                ));
            }
            _ => {
                return Err(format!(
                    "float literal against 64-bit integer column {field_dt:?}"
                ));
            }
        }
    }
    Err("unrepresentable JSON number in ABAC predicate".to_string())
}

#[derive(Debug, Clone)]
enum AbacEnforcementMode {
    Denied,
    Filter {
        expr: Expr,
        required_cols: Vec<usize>,
    },
}

/// A `TableProvider` decorator that enforces an ABAC row policy on every scan of
/// `inner` (both bare `ObjectStoreParquetTable` and ADR-025 `OlapMergeTable`).
#[derive(Debug)]
pub struct AbacTableProvider {
    inner: Arc<dyn TableProvider>,
    schema: SchemaRef,
    mode: AbacEnforcementMode,
}

impl AbacTableProvider {
    /// Construct a zero-I/O denied provider directly from a known Arrow schema
    /// (e.g., the catalog schema) so a `Denied` subject never opens or reads
    /// Parquet files/footers on object storage (TD-SHAPE-1 S5 / ADR-105 D7).
    pub fn denied_with_schema(schema: SchemaRef) -> Arc<dyn TableProvider> {
        Arc::new(Self {
            inner: Arc::new(datafusion::datasource::empty::EmptyTable::new(
                schema.clone(),
            )),
            schema,
            mode: AbacEnforcementMode::Denied,
        })
    }

    /// Wrap `inner` with `policy`.
    ///
    /// * [`ParquetTableAbacPolicy::Unrestricted`] returns `inner` unchanged.
    /// * [`ParquetTableAbacPolicy::Denied`] / [`ParquetTableAbacPolicy::DeniedWithSchema`]
    ///   returns a provider whose `scan()` yields an `EmptyExec` (zero rows, zero
    ///   row-group I/O).
    /// * [`ParquetTableAbacPolicy::Restricted`] lowers the filter against
    ///   `inner.schema()` and fails closed with [`ABAC_PARQUET_DECLINE_MARKER`]
    ///   if lowering cannot guarantee exact 3-valued strict parity.
    pub fn wrap(
        inner: Arc<dyn TableProvider>,
        policy: &ParquetTableAbacPolicy,
    ) -> DFResult<Arc<dyn TableProvider>> {
        match policy {
            ParquetTableAbacPolicy::Unrestricted => Ok(inner),
            ParquetTableAbacPolicy::Denied | ParquetTableAbacPolicy::DeniedWithSchema(_) => {
                let schema = inner.schema();
                Ok(Arc::new(Self {
                    inner,
                    schema,
                    mode: AbacEnforcementMode::Denied,
                }))
            }
            ParquetTableAbacPolicy::Restricted(filter_expr) => {
                let schema = inner.schema();
                let (expr, required_set) = lower_abac_filter_to_df_expr(filter_expr, &schema)
                    .map_err(|reason| {
                        DataFusionError::Plan(format!("{ABAC_PARQUET_DECLINE_MARKER}: {reason}"))
                    })?;
                let mut required_cols: Vec<usize> = required_set.into_iter().collect();
                required_cols.sort_unstable();
                Ok(Arc::new(Self {
                    inner,
                    schema,
                    mode: AbacEnforcementMode::Filter {
                        expr,
                        required_cols,
                    },
                }))
            }
        }
    }
}

#[async_trait]
impl TableProvider for AbacTableProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    /// Never forward unfiltered inner statistics when ABAC filtering/denial is
    /// active: doing so would allow DataFusion's optimizer to answer `COUNT(*)`
    /// or `MIN`/`MAX` from unfiltered Parquet footers.
    fn statistics(&self) -> Option<Statistics> {
        None
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DFResult<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        _limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let output_indices: Vec<usize> = projection
            .map(<[usize]>::to_vec)
            .unwrap_or_else(|| (0..self.schema.fields().len()).collect());
        let projected_schema = Arc::new(self.schema.project(&output_indices)?);

        match &self.mode {
            AbacEnforcementMode::Denied => Ok(Arc::new(EmptyExec::new(projected_schema))),
            AbacEnforcementMode::Filter {
                expr,
                required_cols,
            } => {
                // Ensure every column referenced by the ABAC predicate is scanned
                // even when the caller's projection omits it (e.g. `SELECT id` or
                // `SELECT COUNT(*)`). Extra columns are appended after
                // `output_indices` and stripped by `FilterExec::with_projection`.
                let mut inner_projection = output_indices.clone();
                for &col_idx in required_cols {
                    if !inner_projection.contains(&col_idx) {
                        inner_projection.push(col_idx);
                    }
                }

                // Pass both user filters and the ABAC predicate to `inner.scan`
                // so Parquet split/zone-map/page/bloom pruning benefits from the
                // ABAC predicate, while keeping `limit = None` so unauthorized
                // rows can never consume a pushed-down limit.
                let mut combined_filters = Vec::with_capacity(filters.len() + 1);
                combined_filters.extend_from_slice(filters);
                combined_filters.push(expr.clone());

                let inner_plan = self
                    .inner
                    .scan(state, Some(&inner_projection), &combined_filters, None)
                    .await?;

                let df_schema = DFSchema::try_from(inner_plan.schema())?;
                let phys_pred = state.create_physical_expr(expr.clone(), &df_schema)?;

                if inner_projection.len() == output_indices.len() {
                    let filter_exec = FilterExec::try_new(phys_pred, inner_plan)?;
                    Ok(Arc::new(filter_exec))
                } else {
                    let keep_prefix: Vec<usize> = (0..output_indices.len()).collect();
                    let projected_filter = FilterExecBuilder::new(phys_pred, inner_plan)
                        .apply_projection(Some(keep_prefix))?
                        .build()?;
                    Ok(Arc::new(projected_filter))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{Field, Schema};
    use datafusion::datasource::MemTable;
    use datafusion::prelude::SessionContext;
    use serde_json::json;

    fn sample_table() -> Arc<dyn TableProvider> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("dept", DataType::Utf8, true),
            Field::new("clearance", DataType::Int64, true),
            Field::new("salary", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(StringArray::from(vec![
                    Some("eng"),
                    Some("hr"),
                    Some("eng"),
                    None,
                    Some("finance"),
                ])),
                Arc::new(Int64Array::from(vec![
                    Some(2),
                    Some(5),
                    Some(4),
                    Some(1),
                    None,
                ])),
                Arc::new(Int64Array::from(vec![100, 200, 300, 400, 500])),
            ],
        )
        .unwrap();
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())
    }

    async fn query_ids(provider: Arc<dyn TableProvider>, sql: &str) -> Vec<i64> {
        let ctx = SessionContext::new();
        ctx.register_table("emp", provider).unwrap();
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let mut ids = Vec::new();
        for batch in batches {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..col.len() {
                ids.push(col.value(i));
            }
        }
        ids.sort_unstable();
        ids
    }

    #[tokio::test]
    async fn abac_positive_and_or_1_eq_1_bypass_blocked() {
        let filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("eng"),
        };
        let provider =
            AbacTableProvider::wrap(sample_table(), &ParquetTableAbacPolicy::Restricted(filter))
                .unwrap();

        assert_eq!(
            query_ids(provider.clone(), "SELECT id FROM emp").await,
            vec![1, 3]
        );
        // Classic SQL bypass attempt `OR 1=1` must NEVER expose unauthorized rows.
        assert_eq!(
            query_ids(
                provider.clone(),
                "SELECT id FROM emp WHERE dept = 'hr' OR 1 = 1"
            )
            .await,
            vec![1, 3]
        );
    }

    #[tokio::test]
    async fn abac_omitted_projection_limit_and_aggregates_enforced() {
        let filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("eng"),
        };
        let provider =
            AbacTableProvider::wrap(sample_table(), &ParquetTableAbacPolicy::Restricted(filter))
                .unwrap();

        let ctx = SessionContext::new();
        ctx.register_table("emp", provider).unwrap();

        // Projection omits `dept`, plus `LIMIT 2` must still yield 2 authorized rows (not truncated by unauthorized rows).
        let batches = ctx
            .sql("SELECT id, salary FROM emp ORDER BY id LIMIT 2")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let ids: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                let a = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(ids, vec![1, 3]);

        // Empty-column projection `COUNT(*)` + `SUM(salary)` omitting `dept`.
        let agg = ctx
            .sql("SELECT COUNT(*), SUM(salary) FROM emp")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let cnt = agg[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        let sum = agg[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(cnt, 2);
        assert_eq!(sum, 400);
    }

    #[tokio::test]
    async fn abac_strict_3vl_null_and_negation_never_leak() {
        // `NOT (dept = 'hr')` must NOT admit row 4 where dept IS NULL (3VL UNKNOWN → deny).
        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("hr"),
        }));
        let provider =
            AbacTableProvider::wrap(sample_table(), &ParquetTableAbacPolicy::Restricted(filter))
                .unwrap();
        assert_eq!(
            query_ids(provider, "SELECT id FROM emp").await,
            vec![1, 3, 5]
        );

        // Cross-type negation `NOT (clearance = 'secret')` must deny ALL rows (UNKNOWN → deny).
        let cross_type = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "clearance".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("secret"),
        }));
        let provider = AbacTableProvider::wrap(
            sample_table(),
            &ParquetTableAbacPolicy::Restricted(cross_type),
        )
        .unwrap();
        assert!(query_ids(provider, "SELECT id FROM emp").await.is_empty());
    }

    #[tokio::test]
    async fn abac_join_enforces_filter_before_join() {
        let dept_eng = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("eng"),
        };
        let emp = AbacTableProvider::wrap(
            sample_table(),
            &ParquetTableAbacPolicy::Restricted(dept_eng),
        )
        .unwrap();

        let bonus_schema = Arc::new(Schema::new(vec![
            Field::new("emp_id", DataType::Int64, false),
            Field::new("bonus", DataType::Int64, false),
        ]));
        let bonus_batch = RecordBatch::try_new(
            bonus_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])),
            ],
        )
        .unwrap();
        let bonus = Arc::new(MemTable::try_new(bonus_schema, vec![vec![bonus_batch]]).unwrap());

        let ctx = SessionContext::new();
        ctx.register_table("emp", emp).unwrap();
        ctx.register_table("bonus", bonus).unwrap();

        let batches = ctx
            .sql("SELECT b.emp_id, b.bonus FROM emp e JOIN bonus b ON e.id = b.emp_id ORDER BY b.emp_id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let ids: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                let a = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(ids, vec![1, 3]);
    }

    #[tokio::test]
    async fn abac_denied_returns_zero_rows_with_valid_schema() {
        let provider =
            AbacTableProvider::wrap(sample_table(), &ParquetTableAbacPolicy::Denied).unwrap();
        assert!(provider.statistics().is_none());
        assert!(query_ids(provider, "SELECT id FROM emp").await.is_empty());
    }

    #[test]
    fn abac_unlowerable_predicate_fails_closed() {
        let regex_filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Regex,
            value: json!("^eng.*"),
        };
        let err = AbacTableProvider::wrap(
            sample_table(),
            &ParquetTableAbacPolicy::Restricted(regex_filter),
        )
        .expect_err("Regex ABAC filter must fail closed");
        assert!(
            err.to_string().contains(ABAC_PARQUET_DECLINE_MARKER),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn abac_float_column_declines_fail_closed() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("score32", DataType::Float32, true),
            Field::new("score64", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(arrow_array::Float32Array::from(vec![Some(f32::NAN)])),
                Arc::new(arrow_array::Float64Array::from(vec![Some(f64::INFINITY)])),
            ],
        )
        .unwrap();
        let table: Arc<dyn TableProvider> =
            Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap());

        for (field, op, val) in [
            (
                "score64",
                ComparisonOperator::GreaterThanOrEqual,
                json!(3.0),
            ),
            ("score64", ComparisonOperator::NotEquals, json!(5.0)),
            ("score64", ComparisonOperator::IsNotNull, json!(null)),
            ("score64", ComparisonOperator::IsNull, json!(null)),
            ("score32", ComparisonOperator::Equals, json!(1.0)),
            ("score32", ComparisonOperator::IsNotNull, json!(null)),
        ] {
            let filter = FilterExpression::Comparison {
                field: field.to_string(),
                operator: op.clone(),
                value: val,
            };
            let err =
                AbacTableProvider::wrap(table.clone(), &ParquetTableAbacPolicy::Restricted(filter))
                    .expect_err("float column ABAC predicate must fail closed to Volcano");
            assert!(
                err.to_string().contains(ABAC_PARQUET_DECLINE_MARKER),
                "field={field} op={op:?}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn abac_case_mismatched_column_declines_fail_closed() {
        for (op, val) in [
            (ComparisonOperator::IsNull, json!(null)),
            (ComparisonOperator::NotExists, json!(null)),
            (ComparisonOperator::Equals, json!("eng")),
        ] {
            let filter = FilterExpression::Comparison {
                field: "DEPT".to_string(),
                operator: op.clone(),
                value: val,
            };
            let err = AbacTableProvider::wrap(
                sample_table(),
                &ParquetTableAbacPolicy::Restricted(filter),
            )
            .expect_err("case-only column drift must decline fail-closed");
            assert!(
                err.to_string().contains(ABAC_PARQUET_DECLINE_MARKER),
                "op={op:?}: unexpected error: {err}"
            );
        }
    }

    #[tokio::test]
    async fn abac_pure_count_star_empty_projection_enforced() {
        let filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("eng"),
        };
        let provider =
            AbacTableProvider::wrap(sample_table(), &ParquetTableAbacPolicy::Restricted(filter))
                .unwrap();

        let ctx = SessionContext::new();
        ctx.register_table("emp", provider).unwrap();
        let batches = ctx
            .sql("SELECT COUNT(*) FROM emp")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let count = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(count, 2);
    }

    #[tokio::test]
    async fn abac_over_olap_merge_table_filters_both_base_and_wal_delta() {
        use crate::query::execution::layer_a::olap_merge::OlapMergeTable;

        // Base Parquet snapshot has ids 1 (eng), 2 (hr), 3 (eng).
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("dept", DataType::Utf8, true),
        ]));
        let base_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    Some("eng"),
                    Some("hr"),
                    Some("eng"),
                ])),
            ],
        )
        .unwrap();
        let base: Arc<dyn TableProvider> =
            Arc::new(MemTable::try_new(schema.clone(), vec![vec![base_batch]]).unwrap());

        // WAL delta:
        // - id=1 updated from 'eng' -> 'hr' (must be hidden by ABAC post-merge!)
        // - id=3 deleted (suppressed, no append row)
        // - id=4 newly inserted in 'eng' (must be visible!)
        // - id=5 newly inserted in 'hr' (must be hidden by ABAC!)
        let suppress = HashSet::from(["1".to_string(), "3".to_string()]);
        let append_batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 4, 5])),
                Arc::new(StringArray::from(vec![Some("hr"), Some("eng"), Some("hr")])),
            ],
        )
        .unwrap();
        let merged =
            Arc::new(OlapMergeTable::try_new(base, "id", suppress, vec![append_batch]).unwrap());
        let filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("eng"),
        };
        let governed =
            AbacTableProvider::wrap(merged, &ParquetTableAbacPolicy::Restricted(filter)).unwrap();

        assert_eq!(
            query_ids(governed, "SELECT id FROM emp WHERE dept = 'hr' OR 1 = 1").await,
            vec![4]
        );
    }
}
