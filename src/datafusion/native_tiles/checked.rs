//! Replace wrapping integer operations before constant folding. Calling the
//! checked Arrow kernels here keeps the scalar and array paths identical.
//! A calculation may fail before its surrounding SUM or CAST sees a value.
use arrow::compute::kernels::numeric::{add, div, mul, sub};
use arrow_array::{Array, Float32Array, Float64Array};
use arrow_schema::{DataType, TimeUnit};
use datafusion::{
    common::{DFSchema, ScalarValue},
    error::{DataFusionError, Result},
    logical_expr::{
        ColumnarValue, Expr, ExprSchemable, Operator, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
        Signature, Volatility, planner::RawBinaryExpr, type_coercion::binary::BinaryTypeCoercer,
    },
    sql::sqlparser::ast::BinaryOperator,
};

// The physical unary integer array kernel wraps MIN. Use the same
// overflow-checked subtraction as binary SQL, retaining the operand type.
pub(super) fn negate(value: &Expr, ty: DataType) -> Result<Expr> {
    let zero = Expr::Literal(ScalarValue::new_zero(&ty)?, None);
    let signature = Signature::exact(vec![ty.clone(), ty.clone()], Volatility::Immutable);
    Ok(ScalarUDF::from(Checked {
        op: Operator::Minus,
        ty,
        signature,
    })
    .call(vec![zero, value.clone()]))
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Checked {
    op: Operator,
    ty: DataType,
    signature: Signature,
}

impl ScalarUDFImpl for Checked {
    fn name(&self) -> &str {
        match self.op {
            Operator::Plus => "__px_checked_add",
            Operator::Minus => "__px_checked_sub",
            Operator::Multiply => "__px_checked_mul",
            _ => "__px_checked_div",
        }
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(self.ty.clone())
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let scalar = args
            .args
            .iter()
            .all(|v| matches!(v, ColumnarValue::Scalar(_)));
        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        let [lhs, rhs] = arrays.as_slice() else {
            return Err(DataFusionError::Internal("expected two operands".into()));
        };
        let result = match self.op {
            Operator::Plus => add(lhs, rhs)?,
            Operator::Minus => sub(lhs, rhs)?,
            Operator::Multiply => mul(lhs, rhs)?,
            Operator::Divide => {
                let zero = if let Some(a) = rhs.as_any().downcast_ref::<Float64Array>() {
                    a.iter()
                        .enumerate()
                        .any(|(i, v)| v == Some(0.0) && lhs.is_valid(i))
                } else if let Some(a) = rhs.as_any().downcast_ref::<Float32Array>() {
                    a.iter()
                        .enumerate()
                        .any(|(i, v)| v == Some(0.0) && lhs.is_valid(i))
                } else {
                    false
                };
                if zero {
                    return Err(arrow_schema::ArrowError::DivideByZero.into());
                }
                div(lhs, rhs)?
            }
            _ => return Err(DataFusionError::Internal("invalid checked operator".into())),
        };
        Ok(if scalar {
            ColumnarValue::Scalar(ScalarValue::try_from_array(&result, 0)?)
        } else {
            ColumnarValue::Array(result)
        })
    }
}

pub(super) fn binary(
    expr: &mut RawBinaryExpr,
    schema: &DFSchema,
    left: &DataType,
    right: &DataType,
) -> Result<Option<Expr>> {
    use BinaryOperator as B;
    let op = match expr.op {
        B::Plus => Operator::Plus,
        B::Minus => Operator::Minus,
        B::Multiply => Operator::Multiply,
        B::Divide => Operator::Divide,
        _ => return Ok(None),
    };
    if matches!(op, Operator::Plus | Operator::Minus) {
        let timestamp = DataType::Timestamp(TimeUnit::Microsecond, None);
        if matches!(left, DataType::Date32 | DataType::Date64)
            && matches!(right, DataType::Interval(_))
        {
            expr.left = expr.left.clone().cast_to(&timestamp, schema)?;
        } else if op == Operator::Plus
            && matches!(left, DataType::Interval(_))
            && matches!(right, DataType::Date32 | DataType::Date64)
        {
            expr.right = expr.right.clone().cast_to(&timestamp, schema)?;
        }
    }
    let dates = op == Operator::Minus && left == &DataType::Date32 && right == left;
    if !(dates
        || left.is_signed_integer() && right.is_signed_integer()
        || op == Operator::Divide && (left.is_floating() || right.is_floating()))
    {
        return Ok(None);
    }
    // PostgreSQL date - date counts days in int4, affecting SUM and division.
    let ty = if dates {
        DataType::Int32
    } else {
        BinaryTypeCoercer::new(left, &op, right).get_result_type()?
    };
    let mut args = vec![];
    for e in [&expr.left, &expr.right] {
        args.push(e.clone().cast_to(&ty, schema)?);
    }
    let signature = Signature::exact(vec![ty.clone(), ty.clone()], Volatility::Immutable);
    Ok(Some(
        ScalarUDF::from(Checked { op, ty, signature }).call(args),
    ))
}
