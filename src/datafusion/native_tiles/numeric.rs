//! SQL exact-number operations for the published execution profile.
//!
//! Keep variable-scale PostgreSQL division rounding separate from Arrow's
//! fixed-scale transport. A successful result is an exact multiple of the
//! SQL rounding unit, padded with zeros only after rounding. Never turn a
//! monetary expression into a floating-point expression to gain precision.

use arrow::datatypes::i256;
use arrow_array::{Array, ArrayRef, Decimal128Array};
use arrow_schema::DataType;
use datafusion::{
    common::{DFSchema, ScalarValue},
    error::{DataFusionError, Result},
    logical_expr::{
        ColumnarValue, ExprSchemable, Volatility, create_udf,
        planner::{ExprPlanner, PlannerResult, RawBinaryExpr},
    },
    sql::sqlparser::ast::BinaryOperator,
};
use std::sync::Arc;

pub(super) const SCALE: i8 = 24;
pub(super) const OUTPUT: DataType = DataType::Decimal128(38, SCALE);
fn overflow() -> DataFusionError {
    DataFusionError::Execution("numeric value outside the native decimal envelope".into())
}

// Weight and leading digit in radix 10,000. A fractional leading group
// is padded on the right, so 0.03 starts with 0300 at position -1.
fn leading(v: u128, scale: i8) -> (i32, u128) {
    if v == 0 {
        return (0, 0);
    }
    let weight = (v.ilog10() as i32 - i32::from(scale)).div_euclid(4);
    let cut = 4 * weight + i32::from(scale);
    let digit = if cut < 0 {
        v * 10u128.pow(cut.unsigned_abs())
    } else {
        v / 10u128.pow(cut as u32)
    };
    (weight, digit)
}

fn scale_up(v: i256, n: u32) -> Result<i256> {
    let factor = i256::from_i128(10).checked_pow(n).ok_or_else(overflow)?;
    v.checked_mul(factor).ok_or_else(overflow)
}

fn narrow(v: i256) -> Result<i128> {
    v.to_i128()
        .filter(|v| v.unsigned_abs() < 10u128.pow(38))
        .ok_or_else(overflow)
}

/// Use PostgreSQL's minimum of 16 significant digits and round halfway
/// away from zero. Work on magnitudes so a negative divisor is symmetric.
pub(super) fn divide(a: i128, sa: i8, b: i128, sb: i8) -> Result<i128> {
    if b == 0 {
        return Err(DataFusionError::Execution("division by zero".into()));
    }
    if a == 0 {
        return Ok(0);
    }
    let (wa, da) = leading(a.unsigned_abs(), sa);
    let (wb, db) = leading(b.unsigned_abs(), sb);
    let qweight = wa - wb - i32::from(da <= db);
    let decimals = (16 - 4 * qweight).max(i32::from(sa.max(sb))).max(0);
    let digits = decimals.min(i32::from(SCALE));
    let delta = digits + i32::from(sb) - i32::from(sa);
    let mut n = i256::from_i128(a).wrapping_abs();
    let mut d = i256::from_i128(b).wrapping_abs();
    if delta >= 0 {
        n = scale_up(n, delta as u32)?;
    } else {
        d = scale_up(d, delta.unsigned_abs())?;
    }
    let (mut q, r) = n.checked_div_rem(d).ok_or_else(overflow)?;
    if decimals > digits && r != i256::ZERO {
        return Err(overflow());
    }
    if r >= d.checked_sub(r).ok_or_else(overflow)? {
        q = q.checked_add(i256::ONE).ok_or_else(overflow)?;
    }
    let coefficient = scale_up(q, (i32::from(SCALE) - digits) as u32)?;
    narrow(if (a < 0) ^ (b < 0) {
        coefficient.checked_neg().ok_or_else(overflow)?
    } else {
        coefficient
    })
}

fn decimal_input(t: &DataType) -> Option<DataType> {
    match t {
        DataType::Decimal128(_, s) if (0..=SCALE).contains(s) => Some(t.clone()),
        _ if t.is_integer() => Some(DataType::Decimal128(20, 0)),
        _ => None,
    }
}

fn calculate(args: &[ColumnarValue], multiply: bool) -> Result<ColumnarValue> {
    let scalar = args.iter().all(|v| matches!(v, ColumnarValue::Scalar(_)));
    let arrays = ColumnarValue::values_to_arrays(args)?;
    let [a, b] = arrays.as_slice() else {
        return Err(overflow());
    };
    let as_decimal = |v: &ArrayRef| {
        v.as_any()
            .downcast_ref::<Decimal128Array>()
            .cloned()
            .ok_or_else(overflow)
    };
    let (a, b) = (as_decimal(a)?, as_decimal(b)?);
    let (sa, sb) = (a.scale(), b.scale());
    let mut out = Decimal128Array::builder(a.len()).with_data_type(OUTPUT);
    for (x, y) in a.iter().zip(b.iter()) {
        match (x, y) {
            (Some(x), Some(y)) if multiply => {
                let p = i256::from_i128(x)
                    .checked_mul(i256::from_i128(y))
                    .ok_or_else(overflow)?;
                out.append_value(narrow(p)?);
            }
            (Some(x), Some(y)) => out.append_value(divide(x, sa, y, sb)?),
            _ => out.append_null(),
        }
    }
    let values = out.finish();
    if scalar {
        Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
            &values, 0,
        )?))
    } else {
        Ok(ColumnarValue::Array(Arc::new(values)))
    }
}

#[derive(Debug)]
pub(super) struct ExactNumbers;
impl ExprPlanner for ExactNumbers {
    fn plan_binary_op(
        &self,
        expr: RawBinaryExpr,
        schema: &DFSchema,
    ) -> Result<PlannerResult<RawBinaryExpr>> {
        let multiply = match expr.op {
            BinaryOperator::Divide => false,
            BinaryOperator::Multiply => true,
            _ => return Ok(PlannerResult::Original(expr)),
        };
        let (Ok(lt), Ok(rt)) = (expr.left.get_type(schema), expr.right.get_type(schema)) else {
            return Ok(PlannerResult::Original(expr));
        };
        if lt.is_integer() && rt.is_integer() {
            return Ok(PlannerResult::Original(expr));
        }
        if multiply && !((lt == OUTPUT && rt.is_integer()) || (rt == OUTPUT && lt.is_integer())) {
            return Ok(PlannerResult::Original(expr));
        }
        let (Some(l), Some(r)) = (decimal_input(&lt), decimal_input(&rt)) else {
            return Ok(PlannerResult::Original(expr));
        };
        let f = create_udf(
            if multiply {
                "__px_scale_integer"
            } else {
                "__px_numeric_divide"
            },
            vec![l.clone(), r.clone()],
            OUTPUT,
            Volatility::Immutable,
            Arc::new(move |args| calculate(args, multiply)),
        );
        Ok(PlannerResult::Planned(f.call(vec![
            expr.left.cast_to(&l, schema)?,
            expr.right.cast_to(&r, schema)?,
        ])))
    }
}
