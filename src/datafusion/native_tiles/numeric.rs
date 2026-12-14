//! SQL exact-number operations for the published execution profile.
//!
//! Keep variable-scale PostgreSQL division rounding separate from Arrow's
//! fixed-scale transport. A successful result is an exact multiple of the
//! SQL rounding unit, padded with zeros only after rounding. Never turn a
//! monetary expression into a floating-point expression to gain precision.

use arrow::datatypes::i256;
use arrow_array::{Array, Decimal128Array};
use arrow_schema::DataType;
use datafusion::{
    common::{DFSchema, ScalarValue},
    error::{DataFusionError, Result},
    logical_expr::{
        ColumnarValue, Expr, ExprSchemable, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
        Signature, Volatility,
        planner::{ExprPlanner, PlannerResult, RawBinaryExpr},
    },
    sql::sqlparser::ast::BinaryOperator,
};
use std::sync::Arc;

pub(super) const SCALE: i8 = 24;
pub(super) const OUTPUT: DataType = DataType::Decimal128(38, SCALE);
pub(super) fn overflow() -> DataFusionError {
    arrow_schema::ArrowError::ArithmeticOverflow(
        "numeric value outside the native decimal envelope".into(),
    )
    .into()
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

pub(super) fn scale_up(v: i256, n: u32) -> Result<i256> {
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
pub(super) fn quotient(a: i128, sa: i8, b: i128, sb: i8) -> Result<(i128, i8)> {
    if b == 0 {
        return Err(arrow_schema::ArrowError::DivideByZero.into());
    }
    let (wa, da) = leading(a.unsigned_abs(), sa);
    let (wb, db) = leading(b.unsigned_abs(), sb);
    let qweight = wa - wb - i32::from(da <= db);
    let decimals = (16 - 4 * qweight).max(i32::from(sa.max(sb))).max(0);
    // Trailing zeros also set the minimum precision of a later
    // division. Dropping them changes chained arithmetic even if
    // this step alone would have a zero remainder.
    if decimals > i32::from(SCALE) {
        return Err(overflow());
    }
    let digits = decimals;
    let delta = digits + i32::from(sb) - i32::from(sa);
    let mut n = i256::from_i128(a).wrapping_abs();
    let mut d = i256::from_i128(b).wrapping_abs();
    if delta >= 0 {
        n = scale_up(n, delta as u32)?;
    } else {
        d = scale_up(d, delta.unsigned_abs())?;
    }
    let (mut q, r) = n.checked_div_rem(d).ok_or_else(overflow)?;
    if r >= d.checked_sub(r).ok_or_else(overflow)? {
        q = q.checked_add(i256::ONE).ok_or_else(overflow)?;
    }
    let abs = narrow(q)?;
    Ok((if (a < 0) ^ (b < 0) { -abs } else { abs }, digits as i8))
}

fn decimal_input(t: &DataType) -> Option<DataType> {
    match t {
        DataType::Decimal128(_, s) if (0..=SCALE).contains(s) => Some(t.clone()),
        _ if t.is_integer() => Some(DataType::Decimal128(20, 0)),
        _ => None,
    }
}

// Fuse a chain before the optimizer folds constants. Each intermediate
// carries its actual display scale in the evaluator. Padding a 20-place
// quotient to 24 places before another division changes its rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Step {
    Input,
    Scaled,
    Packed,
    Divide,
    Multiply,
    Add,
    Subtract,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Arithmetic {
    signature: Signature,
    code: Vec<Step>,
    display: bool,
    name: String,
}

impl ScalarUDFImpl for Arithmetic {
    fn name(&self) -> &str {
        &self.name
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(if self.display {
            super::scales::DISPLAY
        } else {
            OUTPUT
        })
    }
    fn invoke_with_args(&self, input: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let scalar = input
            .args
            .iter()
            .all(|v| matches!(v, ColumnarValue::Scalar(_)));
        // A scalar subquery must still return exactly one column and be
        // evaluated once. Bring its fields back into the input stream here,
        // preserving NULL parents introduced by an unmatched LEFT join.
        let mut arrays = Vec::with_capacity(input.args.len());
        for array in ColumnarValue::values_to_arrays(&input.args)? {
            if let Some(pair) = array.as_any().downcast_ref::<arrow_array::StructArray>() {
                if pair.num_columns() != 2 {
                    return Err(overflow());
                }
                arrays.extend(pair.flatten().1);
            } else {
                arrays.push(array)
            }
        }
        let fields = arrays
            .iter()
            .map(|a| {
                a.as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(overflow)
            })
            .collect::<Result<Vec<_>>>()?;
        let len = fields.first().ok_or_else(overflow)?.len();
        if fields.iter().any(|f| f.len() != len) {
            return Err(overflow());
        }
        let mut out = Decimal128Array::builder(len).with_data_type(self.return_type(&[])?);
        let mut stack = Vec::with_capacity(fields.len());
        for row in 0..len {
            let mut values = fields.iter();
            stack.clear();
            for step in &self.code {
                if matches!(*step, Step::Input | Step::Scaled | Step::Packed) {
                    let a = values.next().ok_or_else(overflow)?;
                    let mut v = a.is_valid(row).then(|| (a.value(row), a.scale()));
                    if *step != Step::Input {
                        let d = values.next().ok_or_else(overflow)?;
                        if a.is_valid(row) && !d.is_valid(row) {
                            return Err(overflow());
                        }
                        if let Some((value, padded)) = v {
                            v = Some(unpad(value, padded, d.value(row))?);
                        }
                    }
                    stack.push(v);
                    continue;
                }
                let rhs = stack.pop().ok_or_else(overflow)?;
                let lhs = stack.pop().ok_or_else(overflow)?;
                let result = match (lhs, rhs) {
                    (Some((x, sx)), Some((y, sy))) if *step == Step::Divide => {
                        Some(quotient(x, sx, y, sy)?)
                    }
                    (Some((x, sx)), Some((y, sy)))
                        if matches!(step, Step::Add | Step::Subtract) =>
                    {
                        let scale = sx.max(sy);
                        let a = scale_up(i256::from_i128(x), (scale - sx) as u32)?;
                        let b = scale_up(i256::from_i128(y), (scale - sy) as u32)?;
                        let z = if *step == Step::Add {
                            a.checked_add(b)
                        } else {
                            a.checked_sub(b)
                        };
                        Some((narrow(z.ok_or_else(overflow)?)?, scale))
                    }
                    (Some((x, sx)), Some((y, sy))) => Some((
                        x.checked_mul(y).ok_or_else(overflow)?,
                        sx.checked_add(sy)
                            .filter(|s| *s <= SCALE)
                            .ok_or_else(overflow)?,
                    )),
                    _ => None,
                };
                stack.push(result);
            }
            let [value] = stack.as_slice() else {
                return Err(overflow());
            };
            if self.display {
                out.append_option(value.map(|(_, s)| i128::from(s)));
            } else {
                out.append_option(value.map(pad).transpose()?);
            }
        }
        let result = out.finish();
        if scalar {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(Arc::new(result)))
        }
    }
}

pub(super) fn pad((coefficient, scale): (i128, i8)) -> Result<i128> {
    narrow(scale_up(
        i256::from_i128(coefficient),
        u32::try_from(SCALE - scale).map_err(|_| overflow())?,
    )?)
}

pub(super) fn unpad(value: i128, padded: i8, display: i128) -> Result<(i128, i8)> {
    let scale = i8::try_from(display)
        .ok()
        .filter(|s| (0..=padded).contains(s) && padded <= SCALE)
        .ok_or_else(overflow)?;
    let factor = 10_i128.pow((padded - scale) as u32);
    if value % factor != 0 {
        return Err(overflow());
    }
    Ok((value / factor, scale))
}

pub(super) fn operands(e: &Expr) -> Option<&[Expr]> {
    let Expr::ScalarFunction(f) = e else {
        return None;
    };
    f.func
        .inner()
        .downcast_ref::<Arithmetic>()
        .map(|_| f.args.as_slice())
}

// A planning-only rewrite. Inputs are ordinary fixed-point values unless
// their producer can also provide the exact display scale for this row.
pub(super) fn rebind(
    e: &Expr,
    schema: &DFSchema,
    mut find: impl FnMut(&Expr) -> Result<Option<super::scales::Display>>,
    display: bool,
) -> Result<Option<Expr>> {
    let Expr::ScalarFunction(f) = e else {
        return Ok(None);
    };
    let Some(arithmetic) = f.func.inner().downcast_ref::<Arithmetic>() else {
        return Ok(None);
    };
    let mut args = Vec::new();
    let mut code = arithmetic.code.clone();
    let mut operands = f.args.iter();
    let mut changed = display;
    for step in &mut code {
        if matches!(*step, Step::Input | Step::Scaled | Step::Packed) {
            let arg = operands.next().ok_or_else(overflow)?;
            use super::scales::Display;
            if *step == Step::Scaled {
                args.push(arg.clone());
                args.push(operands.next().ok_or_else(overflow)?.clone());
            } else if *step == Step::Packed {
                args.push(arg.clone());
            } else if let Some(mode) = find(arg)? {
                match mode {
                    Display::Scale(s) => {
                        args.push(arg.clone());
                        args.push(s);
                        *step = Step::Scaled;
                    }
                    Display::Pair(pair) => {
                        args.push(pair);
                        *step = Step::Packed;
                    }
                }
                changed = true;
            } else {
                args.push(arg.clone());
            }
        }
    }
    if !changed {
        return Ok(None);
    }
    program(schema, args, code, display).map(Some)
}

// A padded average alone no longer contains its SQL display scale. When
// a parent expression needs that scale, expose the same two components
// to the arithmetic program. Both aggregates see the original FILTER,
// partition and frame. A NULL sum on an empty set suppresses division.
pub(super) fn mean_parts(expr: &Expr) -> Option<[Expr; 2]> {
    use datafusion::logical_expr::{AggregateUDF, WindowFunctionDefinition};
    let functions = || {
        [
            Arc::new(AggregateUDF::from(super::average::CheckedSum::new())),
            datafusion::functions_aggregate::count::count_udaf(),
        ]
    };
    match expr {
        Expr::AggregateFunction(avg)
            if matches!(avg.func.name(), "avg" | "mean") && !avg.params.distinct =>
        {
            Some(functions().map(|func| {
                let mut f = avg.clone();
                f.func = func;
                Expr::AggregateFunction(f)
            }))
        }
        Expr::WindowFunction(avg)
            if matches!(avg.fun.name(), "avg" | "mean") && !avg.params.distinct =>
        {
            Some(functions().map(|func| {
                let mut f = avg.clone();
                f.fun = WindowFunctionDefinition::AggregateUDF(func);
                Expr::WindowFunction(f)
            }))
        }
        _ => None,
    }
}

/// AVG of derived decimals uses the participating rows' maximum scale.
/// SUM and COUNT share the same FILTER or window frame as the MAX state.
pub(super) fn scaled_mean(schema: &DFSchema, sum: Expr, scale: Expr, count: Expr) -> Result<Expr> {
    let count = count.cast_to(&DataType::Decimal128(20, 0), schema)?;
    program(
        schema,
        vec![sum, scale, count],
        vec![Step::Scaled, Step::Input, Step::Divide],
        false,
    )
}

fn build(schema: &DFSchema, operands: [(Expr, DataType); 2], op: Step) -> Result<Expr> {
    let mut args = Vec::new();
    let mut code = Vec::new();
    for (expr, ty) in operands {
        if let Expr::ScalarFunction(f) = &expr
            && let Some(inner) = f.func.inner().downcast_ref::<Arithmetic>()
        {
            args.extend(f.args.iter().cloned());
            code.extend_from_slice(&inner.code);
        } else if ty == OUTPUT
            && let Some(parts) = mean_parts(&expr)
        {
            for part in parts {
                let dtype = decimal_input(&part.get_type(schema)?).ok_or_else(overflow)?;
                args.push(part.cast_to(&dtype, schema)?);
                code.push(Step::Input);
            }
            code.push(Step::Divide);
        } else {
            args.push(expr.cast_to(&ty, schema)?);
            code.push(Step::Input);
        }
    }
    code.push(op);
    program(schema, args, code, false)
}
fn program(schema: &DFSchema, args: Vec<Expr>, code: Vec<Step>, display: bool) -> Result<Expr> {
    let types = args
        .iter()
        .map(|e| e.get_type(schema))
        .collect::<Result<Vec<_>>>()?;
    // Distinguish (a / b) / c from a / (b / c) in name-based
    // expression resolution even when all the leaves are identical.
    let mut name = String::from("__px_decimal_");
    if display {
        name.push_str("scale_")
    }
    name.extend(code.iter().map(|s| match s {
        Step::Scaled => 'p',
        Step::Packed => 'q',
        Step::Input => 'v',
        Step::Divide => 'd',
        Step::Multiply => 'm',
        Step::Add => 'a',
        Step::Subtract => 's',
    }));
    let f = ScalarUDF::from(Arithmetic {
        signature: Signature::exact(types, Volatility::Immutable),
        code,
        display,
        name,
    });
    Ok(f.call(args))
}

#[derive(Debug)]
pub(super) struct ExactNumbers;
impl ExprPlanner for ExactNumbers {
    fn plan_aggregate(
        &self,
        mut expr: datafusion::logical_expr::planner::RawAggregateExpr,
    ) -> Result<PlannerResult<datafusion::logical_expr::planner::RawAggregateExpr>> {
        // CAST is omitted from a default aggregate field name. Bind the
        // literal itself so SUM(1) and SUM(1::bigint) stay distinct.
        for value in &mut expr.args {
            if let Expr::Cast(cast) = value
                && cast.field.data_type() == &DataType::Int32
                && let Expr::Literal(ScalarValue::Int64(Some(n)), _) = cast.expr.as_ref()
                && let Ok(n) = i32::try_from(*n)
            {
                *value = datafusion::prelude::lit(n);
            }
        }
        Ok(PlannerResult::Original(expr))
    }

    fn plan_binary_op(
        &self,
        mut expr: RawBinaryExpr,
        schema: &DFSchema,
    ) -> Result<PlannerResult<RawBinaryExpr>> {
        let (Ok(lt), Ok(rt)) = (expr.left.get_type(schema), expr.right.get_type(schema)) else {
            return Ok(PlannerResult::Original(expr));
        };
        if let Some(checked) = super::checked::binary(&mut expr, schema, &lt, &rt)? {
            return Ok(PlannerResult::Planned(checked));
        }
        let op = match expr.op {
            BinaryOperator::Divide => Step::Divide,
            BinaryOperator::Multiply if lt == OUTPUT || rt == OUTPUT => Step::Multiply,
            BinaryOperator::Plus if lt == OUTPUT || rt == OUTPUT => Step::Add,
            BinaryOperator::Minus if lt == OUTPUT || rt == OUTPUT => Step::Subtract,
            _ => return Ok(PlannerResult::Original(expr)),
        };
        if lt.is_integer() && rt.is_integer() {
            return Ok(PlannerResult::Original(expr));
        }
        let (Some(l), Some(r)) = (decimal_input(&lt), decimal_input(&rt)) else {
            if (lt.is_decimal() || lt.is_integer()) && (rt.is_decimal() || rt.is_integer()) {
                return Err(DataFusionError::NotImplemented(
                    "expression exceeds the native exact numeric scale".into(),
                ));
            }
            return Ok(PlannerResult::Original(expr));
        };
        Ok(PlannerResult::Planned(build(
            schema,
            [(expr.left, l), (expr.right, r)],
            op,
        )?))
    }
}
