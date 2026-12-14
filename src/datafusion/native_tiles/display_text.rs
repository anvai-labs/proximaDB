//! Convert a padded transport coefficient to PostgreSQL text. The SQL
//! scale is supplied by the same producer as for downstream arithmetic.
//! Trimming zeros would discard significant trailing scale, e.g. 2.50.
use super::numeric::{OUTPUT, overflow, unpad};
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

pub(super) fn format(expr: Expr, display: Display) -> Expr {
    let (value, scale) = match display {
        Display::Scale(s) => (expr, s),
        Display::Pair(p) => (get_field(p.clone(), "value"), get_field(p, "scale")),
    };
    ScalarUDF::from(NumericText(Signature::exact(
        vec![OUTPUT, DISPLAY],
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
                let (coefficient, scale) = unpad(v, values.scale(), s.ok_or_else(overflow)?)?;
                out.append_value(Decimal128Type::format_decimal(coefficient, 38, scale));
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
