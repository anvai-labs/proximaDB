//! Convert a padded transport coefficient to PostgreSQL text. The SQL
//! scale is supplied by the same producer as for downstream arithmetic.
//! Trimming zeros would discard significant trailing scale, e.g. 2.50.
use super::numeric::{overflow, unpad};
use super::scales::{DISPLAY, Display};
use arrow_array::{
    Array, Decimal128Array,
    builder::StringBuilder,
    types::{Decimal128Type, DecimalType},
};
use arrow_schema::DataType;
use datafusion::{
    common::ScalarValue,
    error::Result,
    functions::core::expr_fn::get_field,
    logical_expr::{
        ColumnarValue, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
    },
};
use std::sync::Arc;

pub(super) fn format(expr: Expr, ty: DataType, display: Display) -> Expr {
    let (value, scale) = match display {
        Display::Scale(s) => (expr, s),
        Display::Pair(p) => (get_field(p.clone(), "value"), get_field(p, "scale")),
    };
    ScalarUDF::from(NumericText(Signature::exact(
        vec![ty, DISPLAY],
        Volatility::Immutable,
    )))
    .call(vec![value, scale])
}

#[derive(Debug, Hash, Eq, PartialEq)]
struct NumericText(Signature);

impl ScalarUDFImpl for NumericText {
    fn name(&self) -> &str {
        "__px_decimal_text"
    }
    fn signature(&self) -> &Signature {
        &self.0
    }
    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Utf8)
    }

    fn return_field_from_args(
        &self,
        args: datafusion::logical_expr::ReturnFieldArgs<'_>,
    ) -> Result<arrow_schema::FieldRef> {
        let first = args.arg_fields.first().ok_or_else(overflow)?;
        Ok(Arc::new(arrow_schema::Field::new(
            self.name(),
            DataType::Utf8,
            first.is_nullable(),
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let scalar = args
            .args
            .iter()
            .all(|v| matches!(v, ColumnarValue::Scalar(_)));
        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        let [values, scales] = arrays.as_slice() else {
            return Err(overflow());
        };
        let values = values
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .ok_or_else(overflow)?;
        let scales = scales
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .ok_or_else(overflow)?;
        if values.len() != scales.len() {
            return Err(overflow());
        }
        let mut out = StringBuilder::with_capacity(values.len(), values.len().saturating_mul(16));
        for (v, s) in values.iter().zip(scales) {
            if let Some(v) = v {
                out.append_value(decimal_string(v, values.scale(), s)?);
            } else {
                out.append_null();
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

fn decimal_string(value: i128, padded: i8, scale: Option<i128>) -> Result<String> {
    let (coefficient, scale) = unpad(value, padded, scale.ok_or_else(overflow)?)?;
    Ok(Decimal128Type::format_decimal(coefficient, 38, scale))
}

/// Decode a public value and a planner-private scale at the PGWire boundary.
/// Neither text rendering nor binary NUMERIC may expose transport padding.
pub(crate) fn wire_decimal(
    batch: &arrow_array::RecordBatch,
    value: usize,
    scale: usize,
    row: usize,
) -> Result<Option<String>> {
    let decimals = |i: usize, ty: &DataType| {
        batch
            .columns()
            .get(i)
            .filter(|a| a.data_type() == ty)
            .and_then(|a| a.as_any().downcast_ref::<Decimal128Array>())
            .ok_or_else(overflow)
    };
    let ty = batch.columns().get(value).ok_or_else(overflow)?.data_type();
    let values = decimals(value, ty)?;
    let scales = decimals(scale, &DISPLAY)?;
    if row >= values.len() {
        return Err(overflow());
    }
    if values.is_null(row) {
        return Ok(None);
    }
    decimal_string(
        values.value(row),
        values.scale(),
        scales.is_valid(row).then(|| scales.value(row)),
    )
    .map(Some)
}
