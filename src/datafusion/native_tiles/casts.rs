//! PostgreSQL uses unconstrained NUMERIC for a bare cast and rounds an
//! exact decimal before converting it to an integer. The generic planner
//! defaults to DECIMAL(38,10) and Arrow integer casts truncate fractions.
//! Keep these SQL decisions in the binder so Describe and Execute agree.
use arrow_array::{Array, Decimal128Array, Float32Array, Float64Array};
use arrow_schema::DataType;
use datafusion::logical_expr::Expr::Placeholder as BindParameter;
use datafusion::{
    common::{
        DFSchema, ScalarValue,
        tree_node::{Transformed, TreeNode},
    },
    error::{DataFusionError, Result},
    logical_expr::{
        ColumnarValue, Expr, ExprSchemable, LogicalPlan, ScalarFunctionArgs, ScalarUDF,
        ScalarUDFImpl, Signature, Volatility,
    },
};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq, Hash)]
struct Coercion {
    integer: bool,
    signature: Signature,
}

pub(super) fn functions() -> [ScalarUDF; 2] {
    [true, false].map(|integer| {
        ScalarUDF::from(Coercion {
            integer,
            signature: Signature::any(1, Volatility::Immutable),
        })
    })
}

impl ScalarUDFImpl for Coercion {
    fn name(&self) -> &str {
        if self.integer {
            "__px_round_integer"
        } else {
            "__px_unbounded_numeric"
        }
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        let [ty] = args else {
            return Err(DataFusionError::Plan("expected one value".into()));
        };
        Ok(match ty {
            DataType::Decimal128(_, _) if self.integer => DataType::Decimal128(38, 0),
            DataType::Decimal128(_, _) => ty.clone(),
            DataType::Decimal256(_, _) => {
                return Err(DataFusionError::NotImplemented(
                    "cast of 256-bit decimal".into(),
                ));
            }
            _ if self.integer => ty.clone(),
            _ if ty.is_integer() || ty.is_null() => DataType::Decimal128(38, 0),
            _ => {
                return Err(DataFusionError::NotImplemented(format!(
                    "unconstrained numeric from {ty}"
                )));
            }
        })
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let value = &args.args[0];
        if !self.integer {
            return value.cast_to(args.return_type(), None);
        }
        if !matches!(
            value.data_type(),
            DataType::Float32 | DataType::Float64 | DataType::Decimal128(_, _)
        ) {
            return Ok(value.clone());
        }
        let scalar = matches!(value, ColumnarValue::Scalar(_));
        let input = value.to_array(if scalar { 1 } else { args.number_rows })?;
        let output: arrow_array::ArrayRef =
            if let Some(a) = input.as_any().downcast_ref::<Decimal128Array>() {
                if a.scale() <= 0 {
                    return value.cast_to(args.return_type(), None);
                }
                let unit = 10_i128
                    .checked_pow(a.scale() as u32)
                    .ok_or_else(|| DataFusionError::Execution("invalid decimal scale".into()))?;
                let rounded = a.unary::<_, arrow_array::types::Decimal128Type>(|n| {
                    let sign = if (n % unit).abs() >= unit / 2 {
                        n.signum()
                    } else {
                        0
                    };
                    n / unit + sign
                });
                Arc::new(rounded.with_precision_and_scale(38, 0)?)
            } else if let Some(a) = input.as_any().downcast_ref::<Float64Array>() {
                Arc::new(a.unary::<_, arrow_array::types::Float64Type>(f64::round_ties_even))
            } else if let Some(a) = input.as_any().downcast_ref::<Float32Array>() {
                Arc::new(a.unary::<_, arrow_array::types::Float32Type>(f32::round_ties_even))
            } else {
                return Err(DataFusionError::Internal(
                    "invalid integral cast argument".into(),
                ));
            };
        Ok(if scalar {
            ColumnarValue::Scalar(ScalarValue::try_from_array(&output, 0)?)
        } else {
            ColumnarValue::Array(output)
        })
    }
}

// Type a quoted fixed-point literal at its own scale. In particular the
// two sides of NUMERIC(8,2) = '1.001' must not both be cast to scale 2.
fn decimal_literal(value: &mut Expr) -> Result<bool> {
    let Expr::Literal(
        ScalarValue::Utf8(Some(text))
        | ScalarValue::Utf8View(Some(text))
        | ScalarValue::LargeUtf8(Some(text)),
        _,
    ) = value
    else {
        return Ok(false);
    };
    let s = text.trim();
    let body = s.strip_prefix(['-', '+']).unwrap_or(s);
    let (whole, frac) = body.split_once('.').unwrap_or((body, ""));
    let whole = whole.trim_start_matches('0');
    let precision = (whole.len() + frac.len()).max(1);
    if body.is_empty()
        || body == "."
        || precision > 38
        || !whole
            .bytes()
            .chain(frac.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return Err(DataFusionError::Plan(
            "expected a fixed-point decimal with at most 38 digits".into(),
        ));
    }
    let ty = DataType::Decimal128(precision as u8, frac.len() as i8);
    *value = Expr::Literal(ScalarValue::try_from_string(s.to_owned(), &ty)?, None);
    Ok(true)
}

fn literal_like(value: &mut Expr, reference: &Expr, schema: &DFSchema) -> Result<bool> {
    // An explicit text type is different from a SQL string literal of
    // unknown type. Do not silently apply a rounded numeric conversion.
    if (matches!(value, Expr::Cast(c) if c.field.data_type().is_string())
        || matches!(value, Expr::ScalarFunction(f) if f.name()=="__px_varchar"))
        && matches!(reference.get_type(schema), Ok(DataType::Decimal128(_, _)))
    {
        return Err(DataFusionError::Plan(
            "comparison of NUMERIC with explicit text needs a numeric cast".into(),
        ));
    }
    if !matches!(value, Expr::Literal(_, _)) {
        return Ok(false);
    }
    match reference.get_type(schema) {
        Ok(DataType::Decimal128(_, _)) => decimal_literal(value),
        // BETWEEN types each bound against its left operand. A timestamp
        // produced by an interval on one side must not force a quoted
        // date on the other through the stricter timestamp parser.
        Ok(ty @ (DataType::Date32 | DataType::Date64)) => {
            if let Expr::Literal(
                ScalarValue::Utf8(Some(s))
                | ScalarValue::Utf8View(Some(s))
                | ScalarValue::LargeUtf8(Some(s)),
                _,
            ) = value
            {
                *value = Expr::Literal(ScalarValue::try_from_string(s.clone(), &ty)?, None);
                return Ok(true);
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

fn reject_variable<'a>(args: impl IntoIterator<Item = &'a Expr>, schema: &DFSchema) -> Result<()> {
    for arg in args {
        if arg.get_type(schema)? == super::numeric::OUTPUT {
            return Err(DataFusionError::NotImplemented(
                "operator needs the selected numeric operand's display scale".into(),
            ));
        }
    }
    Ok(())
}

fn explicit_numeric_text(arg: &mut Expr, schema: &DFSchema) -> Result<bool> {
    if arg.get_type(schema)? == super::numeric::OUTPUT {
        *arg = arg.clone().cast_to(&DataType::Utf8, schema)?;
        return Ok(true);
    }
    Ok(false)
}

// Arrow clamps the output scale to the input scale. PostgreSQL can
// request more digits, including for integers. Widen before rounding,
// without sacrificing any integral digits or truncating the input.
fn pad_numeric(arg: &mut Expr, places: &Expr, schema: &DFSchema) -> Result<bool> {
    let ty = arg.get_type(schema)?;
    let (precision, scale) = match ty {
        DataType::Decimal128(p, s) if s >= 0 => (p, s),
        _ if ty.is_integer() => (20, 0),
        _ => return Ok(false),
    };
    let unknown = || {
        DataFusionError::NotImplemented(
            "numeric precision requires a representable constant scale".into(),
        )
    };
    let digits = integer(places).ok_or_else(unknown)?;
    let requested = i8::try_from(digits.max(0)).map_err(|_| unknown())?;
    let pad = requested.saturating_sub(scale).max(0) as u8;
    if pad == 0 && !ty.is_integer() {
        return Ok(false);
    }
    let p = precision
        .checked_add(pad)
        .filter(|n| *n <= 38)
        .ok_or_else(unknown)?;
    *arg = arg
        .clone()
        .cast_to(&DataType::Decimal128(p, scale.max(requested)), schema)?;
    Ok(true)
}

fn integer(e: &Expr) -> Option<i64> {
    match e {
        Expr::Literal(ScalarValue::Int64(n), _) => *n,
        Expr::Literal(ScalarValue::Int32(n), _) => n.map(i64::from),
        Expr::Cast(c) if c.field.data_type().is_integer() => integer(&c.expr),
        Expr::Negative(v) => integer(v)?.checked_neg(),
        _ => None,
    }
}

fn bind(expr: &mut Expr, schema: &DFSchema) -> Result<bool> {
    use datafusion::logical_expr::Operator as O;
    match expr {
        Expr::ScalarFunction(f) if matches!(f.name(), "date_trunc" | "date_part") => {
            if let [unit, arg, ..] = f.args.as_slice()
                && matches!(
                    arg.get_type(schema),
                    Ok(DataType::Date32 | DataType::Date64)
                )
            {
                let calendar = matches!(unit,Expr::Literal(ScalarValue::Utf8(Some(v))|ScalarValue::Utf8View(Some(v))|ScalarValue::LargeUtf8(Some(v)),_)
                if matches!(v.to_ascii_lowercase().as_str(),"year"|"month"|"day"|"quarter"|"week"|"dow"|"doy"|"isodow"|"isoyear"|"epoch"));
                if f.name() == "date_trunc" || !calendar {
                    return Err(DataFusionError::NotImplemented(
                        "date requires a calendar field and explicit timezone handling".into(),
                    ));
                }
            }
        }
        Expr::Cast(c) if c.field.data_type().is_string() && matches!(&*c.expr, Expr::Case(_)) => {
            // Resolve an exact number's text before CASE can pad
            // every branch to the same Arrow fractional width.
            if let Expr::Case(case) = c.expr.as_mut()
                && case
                    .when_then_expr
                    .iter()
                    .map(|(_, v)| v.as_ref())
                    .chain(case.else_expr.as_deref())
                    .all(|arg| {
                        arg.get_type(schema)
                            .is_ok_and(|ty| ty.is_numeric() && !ty.is_floating() || ty.is_null())
                    })
            {
                for arg in case
                    .when_then_expr
                    .iter_mut()
                    .map(|(_, v)| v.as_mut())
                    .chain(case.else_expr.as_deref_mut())
                {
                    *arg = arg.clone().cast_to(c.field.data_type(), schema)?;
                }
                *expr = *c.expr.clone();
                return Ok(true);
            }
        }
        Expr::BinaryExpr(b) if b.op == O::StringConcat => {
            let mut changed = false;
            for arg in [&mut *b.left, &mut *b.right] {
                changed |= explicit_numeric_text(arg, schema)?;
            }
            return Ok(changed);
        }
        Expr::BinaryExpr(b) if b.op == O::Modulo => {
            reject_variable([b.left.as_ref(), b.right.as_ref()], schema)?;
        }
        Expr::ScalarFunction(f) if matches!(f.name(), "greatest" | "least" | "trunc") => {
            reject_variable(&f.args, schema)?;
            if f.name() == "trunc" {
                let (digits, changed) = match f.args.as_mut_slice() {
                    [arg, places] => (integer(places), pad_numeric(arg, places, schema)?),
                    [_] => (Some(0), false),
                    _ => return Err(DataFusionError::Plan("malformed trunc".into())),
                };
                // The Arrow truncation kernel zeroes discarded digits,
                // but preserves the original decimal storage scale.
                if let Some(n) = digits
                    && let DataType::Decimal128(p, s) = expr.get_type(schema)?
                    && n.max(0) < i64::from(s)
                {
                    *expr = expr
                        .clone()
                        .cast_to(&DataType::Decimal128(p, n.max(0) as i8), schema)?;
                    return Ok(true);
                }
                return Ok(changed);
            }
        }
        Expr::ScalarFunction(f) if matches!(f.name(), "concat" | "concat_ws") => {
            let mut changed = false;
            for arg in &mut f.args {
                changed |= explicit_numeric_text(arg, schema)?;
            }
            return Ok(changed);
        }
        Expr::Negative(value) => {
            let ty = value.get_type(schema)?;
            if ty.is_signed_integer() {
                *expr = super::checked::negate(value, ty)?;
                return Ok(true);
            }
        }
        Expr::BinaryExpr(b)
            if matches!(
                b.op,
                O::Eq
                    | O::NotEq
                    | O::Lt
                    | O::LtEq
                    | O::Gt
                    | O::GtEq
                    | O::IsDistinctFrom
                    | O::IsNotDistinctFrom
            ) =>
        {
            return Ok(literal_like(&mut b.right, &b.left, schema)?
                || literal_like(&mut b.left, &b.right, schema)?);
        }
        Expr::Between(b) => {
            return Ok(literal_like(&mut b.low, &b.expr, schema)?
                | literal_like(&mut b.high, &b.expr, schema)?);
        }
        Expr::InList(b) => {
            let mut updated = false;
            for e in &mut b.list {
                updated |= literal_like(e, &b.expr, schema)?;
            }
            return Ok(updated);
        }
        // PostgreSQL floating round uses the same nearest-even rule as
        // a floating cast to integer. Exact decimals keep their own rule.
        Expr::ScalarFunction(f) if f.name() == "round" => {
            if let [arg, places] = f.args.as_mut_slice()
                && pad_numeric(arg, places, schema)?
            {
                return Ok(true);
            }
            if let Some(first) = f.args.first()
                && let Ok(ty) = first.get_type(schema)
                && (ty.is_floating() || ty.is_integer())
            {
                if f.args.len() != 1 {
                    return Err(DataFusionError::NotImplemented(
                        "round requires one double or an exact numeric input".into(),
                    ));
                }
                f.args[0] = first.clone().cast_to(&DataType::Float64, schema)?;
                let [round, _] = functions();
                f.func = Arc::new(round);
                return Ok(true);
            }
        }
        Expr::ScalarFunction(f) if f.name() == "__px_unbounded_numeric" => {
            if let BindParameter(p) = &mut f.args[0]
                && p.field.is_none()
            {
                p.field = Some(Arc::new(arrow_schema::Field::new(
                    "",
                    DataType::Decimal128(38, 0),
                    true,
                )));
                return Ok(true);
            }
            return decimal_literal(&mut f.args[0]);
        }
        Expr::Cast(c) => {
            if let BindParameter(p) = c.expr.as_mut()
                && p.field.is_none()
            {
                p.field = Some(c.field.clone());
                return Ok(true);
            }
            if let Expr::ScalarFunction(f) = c.expr.as_mut()
                && f.name() == "__px_round_integer"
                && let BindParameter(p) = &mut f.args[0]
                && p.field.is_none()
            {
                p.field = Some(c.field.clone());
                return Ok(true);
            }
        }
        _ => {}
    }
    Ok(false)
}

// A cast or negation can introduce a NaN payload after the scan. Arrow
// total ordering distinguishes those payloads. Normalize producers once
// before comparison, hashing or sorting, while preserving signed zeros.
fn nan_output(expr: &Expr, schema: &DFSchema) -> Result<Option<Expr>> {
    if !matches!(
        expr,
        Expr::Cast(_) | Expr::Negative(_) | Expr::BinaryExpr(_) | Expr::ScalarFunction(_)
    ) {
        return Ok(None);
    }
    let Ok(ty @ (DataType::Float32 | DataType::Float64)) = expr.get_type(schema) else {
        return Ok(None);
    };
    static NORMALIZE: std::sync::LazyLock<datafusion::logical_expr::ScalarFunctionImplementation> =
        std::sync::LazyLock::new(|| {
            Arc::new(|args| {
                let [v] = args else {
                    return Err(DataFusionError::Internal("expected one float".into()));
                };
                let scalar = matches!(v, ColumnarValue::Scalar(_));
                let a = v.to_array(1)?;
                let out: arrow_array::ArrayRef =
                    if let Some(a) = a.as_any().downcast_ref::<Float64Array>() {
                        Arc::new(a.unary::<_, arrow_array::types::Float64Type>(|x| {
                            if x.is_nan() { f64::NAN } else { x }
                        }))
                    } else if let Some(a) = a.as_any().downcast_ref::<Float32Array>() {
                        Arc::new(a.unary::<_, arrow_array::types::Float32Type>(|x| {
                            if x.is_nan() { f32::NAN } else { x }
                        }))
                    } else {
                        return Err(DataFusionError::Internal("expected floating value".into()));
                    };
                if scalar {
                    Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(&out, 0)?))
                } else {
                    Ok(ColumnarValue::Array(out))
                }
            })
        });
    let f = datafusion::logical_expr::create_udf(
        "__px_canonical_float",
        vec![ty.clone()],
        ty,
        Volatility::Immutable,
        NORMALIZE.clone(),
    );
    Ok(Some(f.call(vec![expr.clone()])))
}

pub(super) fn bind_literals(plan: LogicalPlan) -> Result<LogicalPlan> {
    Ok(plan
        .transform_up_with_subqueries(|node| {
            let mut schema = DFSchema::empty();
            for input in node.inputs() {
                schema.merge(input.schema());
            }
            let output = matches!(
                node,
                LogicalPlan::Projection(_) | LogicalPlan::Aggregate(_) | LogicalPlan::Window(_)
            );
            node.map_expressions(|expr| {
                let name = output.then(|| expr.name_for_alias()).transpose()?;
                let mut updated = expr.transform_up(|mut e| {
                    let changed = bind(&mut e, &schema)?;
                    if let Some(value) = nan_output(&e, &schema)? {
                        Ok(Transformed::yes(value))
                    } else if changed {
                        Ok(Transformed::yes(e))
                    } else {
                        Ok(Transformed::no(e))
                    }
                })?;
                if updated.transformed
                    && let Some(name) = name
                {
                    updated.data = updated.data.alias_if_changed(name)?;
                }
                Ok(updated)
            })
        })?
        .data)
}
