//! Finalize the shared vectorized AVG state as an exact SQL quotient.
//! Accumulation, partial merges, filter masks and sliding retractions stay
//! with the same kernels as the logical planner. No second scan is needed.

use super::{
    numeric::{SCALE, quotient},
    scales::Format,
};
use arrow_array::{Array, ArrayRef, BooleanArray, Decimal128Array, UInt64Array};
use arrow_schema::{DataType, FieldRef};
use datafusion::{
    common::ScalarValue,
    error::{DataFusionError, Result},
    functions_aggregate::{average::Avg, sum::Sum},
    logical_expr::{
        Accumulator, AggregateUDFImpl, EmitTo, GroupsAccumulator, ReversedUDAF, Signature,
        function::{AccumulatorArgs, StateFieldsArgs},
        utils::AggregateOrderSensitivity,
    },
};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Average(Avg, Signature, pub(super) Format);

impl Average {
    pub(super) fn new() -> Self {
        Self(
            Avg::new(),
            Signature::user_defined(datafusion::logical_expr::Volatility::Immutable),
            Format::Value,
        )
    }
}

fn invalid() -> DataFusionError {
    DataFusionError::Execution("unexpected exact AVG state".into())
}

fn precise(t: &DataType) -> bool {
    matches!(t, DataType::Decimal128(1..=38, 0..=SCALE))
}

impl AggregateUDFImpl for Average {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn signature(&self) -> &Signature {
        &self.1
    }
    fn coerce_types(&self, args: &[DataType]) -> Result<Vec<DataType>> {
        match args {
            [ty] if ty.is_integer() => Ok(vec![DataType::Decimal128(20, 0)]),
            [ty] if ty.is_decimal() && !precise(ty) => Err(DataFusionError::NotImplemented(
                "AVG exceeds the native exact numeric scale".into(),
            )),
            _ => ordinary_type(args, &datafusion::functions_aggregate::average::avg_udaf()),
        }
    }
    fn aliases(&self) -> &[String] {
        self.0.aliases()
    }
    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }
    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        self.0.order_sensitivity()
    }

    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        if args.first().is_some_and(precise) {
            Ok(self.2.output())
        } else {
            self.0.return_type(args)
        }
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.0.state_fields(args)
    }

    fn accumulator(&self, mut args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        self.2.plain(&mut args);
        let exact = args
            .expr_fields
            .first()
            .is_some_and(|f| precise(f.data_type()));
        if exact && args.is_distinct {
            return Err(DataFusionError::NotImplemented(
                "exact decimal AVG(DISTINCT) has a list state".into(),
            ));
        }
        let acc = self.0.accumulator(args)?;
        if exact {
            Ok(Box::new(Scalar(acc, Finish::Average(self.2))))
        } else {
            Ok(acc)
        }
    }

    fn groups_accumulator_supported(&self, mut args: AccumulatorArgs) -> bool {
        self.2.plain(&mut args);
        self.0.groups_accumulator_supported(args)
    }

    fn create_groups_accumulator(
        &self,
        mut args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        self.2.plain(&mut args);
        let exact = args
            .expr_fields
            .first()
            .is_some_and(|f| precise(f.data_type()));
        let acc = self.0.create_groups_accumulator(args)?;
        if exact {
            Ok(Box::new(Grouped(acc, Finish::Average(self.2))))
        } else {
            Ok(acc)
        }
    }
}

// An i64 sum can exceed i64 even for two rows. A 38-digit amount
// likewise leaves no headroom for accumulation in i128. Keep the shared
// SIMD kernel for narrow values. Accumulate wider values in 256 bits,
// including merges and sliding retractions, then narrow with an error.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct CheckedSum(Signature);
impl CheckedSum {
    pub(super) fn new() -> Self {
        Self(Signature::user_defined(
            datafusion::logical_expr::Volatility::Immutable,
        ))
    }
}
fn wide_output(fields: &[FieldRef], target: &mut FieldRef) -> Option<DataType> {
    let state = match fields.first()?.data_type() {
        DataType::Decimal256(_, s) => DataType::Decimal256(76, *s),
        DataType::Int8 | DataType::Int16 | DataType::Int32 => DataType::Decimal128(38, 0),
        _ => return None,
    };
    let output = target.data_type().clone();
    *target = Arc::new(target.as_ref().clone().with_data_type(state));
    Some(output)
}

pub(super) fn ordinary_type(
    types: &[DataType],
    func: &datafusion::logical_expr::AggregateUDF,
) -> Result<Vec<DataType>> {
    use datafusion::logical_expr::type_coercion::functions::fields_with_udf;
    let fields = types
        .iter()
        .map(|t| Arc::new(arrow_schema::Field::new("v", t.clone(), true)))
        .collect::<Vec<_>>();
    Ok(fields_with_udf(&fields, func)?
        .into_iter()
        .map(|f| f.data_type().clone())
        .collect())
}

impl AggregateUDFImpl for CheckedSum {
    fn name(&self) -> &str {
        "sum"
    }
    fn signature(&self) -> &Signature {
        &self.0
    }
    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }
    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }
    fn coerce_types(&self, args: &[DataType]) -> Result<Vec<DataType>> {
        match args {
            // Keep the input width stable across repeated optimizer passes.
            // Coercing INT4 to INT8 here would promote SUM a second time.
            [DataType::Int8 | DataType::Int16 | DataType::Int32] => Ok(args.to_vec()),
            [DataType::Int64 | DataType::UInt64] => Ok(vec![DataType::Decimal256(76, 0)]),
            [DataType::Decimal128(19..=38, s)] => Ok(vec![DataType::Decimal256(76, *s)]),
            [DataType::Decimal256(76, _)] => Ok(args.to_vec()),
            _ => ordinary_type(args, &datafusion::functions_aggregate::sum::sum_udaf()),
        }
    }
    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        match args {
            [DataType::Int8 | DataType::Int16 | DataType::Int32] => Ok(DataType::Int64),
            [DataType::Decimal256(_, s)] => Ok(DataType::Decimal128(38, *s)),
            _ => Sum::new().return_type(args),
        }
    }
    fn state_fields(&self, mut args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        wide_output(args.input_fields, &mut args.return_field);
        Sum::new().state_fields(args)
    }
    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        Sum::new().groups_accumulator_supported(args)
    }
    fn create_groups_accumulator(
        &self,
        mut args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let ty = wide_output(args.expr_fields, &mut args.return_field);
        let g = Sum::new().create_groups_accumulator(args)?;
        if let Some(t) = ty {
            Ok(Box::new(Grouped(g, Finish::Narrow(t))))
        } else {
            Ok(g)
        }
    }
    fn accumulator(&self, mut args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let ty = wide_output(args.expr_fields, &mut args.return_field);
        let acc = Sum::new().accumulator(args)?;
        if let Some(t) = ty {
            Ok(Box::new(Scalar(acc, Finish::Narrow(t))))
        } else {
            Ok(acc)
        }
    }
    fn create_sliding_accumulator(
        &self,
        mut args: AccumulatorArgs,
    ) -> Result<Box<dyn Accumulator>> {
        let ty = wide_output(args.expr_fields, &mut args.return_field);
        let acc = Sum::new().create_sliding_accumulator(args)?;
        if let Some(t) = ty {
            Ok(Box::new(Scalar(acc, Finish::Narrow(t))))
        } else {
            Ok(acc)
        }
    }
}

#[derive(Debug)]
enum Finish {
    Average(Format),
    Narrow(DataType),
}

impl Finish {
    // Use the existing vectorized decimal kernel with enough headroom
    // to hold any i32 sum. Cast only the final answer back to BIGINT.
    fn inputs<'a>(&self, values: &'a [ArrayRef]) -> Result<std::borrow::Cow<'a, [ArrayRef]>> {
        use std::borrow::Cow;
        if matches!(self, Self::Narrow(DataType::Int64)) {
            let [v] = values else {
                return Err(invalid());
            };
            return Ok(Cow::Owned(vec![arrow::compute::cast_with_options(
                v,
                &DataType::Decimal128(38, 0),
                &strict_cast(),
            )?]));
        }
        Ok(Cow::Borrowed(values))
    }
}

fn strict_cast() -> arrow::compute::CastOptions<'static> {
    arrow::compute::CastOptions {
        safe: false,
        ..Default::default()
    }
}

struct Grouped(Box<dyn GroupsAccumulator>, Finish);
impl GroupsAccumulator for Grouped {
    fn convert_to_state(
        &self,
        v: &[ArrayRef],
        mask: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        self.0.convert_to_state(&self.1.inputs(v)?, mask)
    }
    fn update_batch(
        &mut self,
        v: &[ArrayRef],
        ids: &[usize],
        mask: Option<&BooleanArray>,
        n: usize,
    ) -> Result<()> {
        self.0.update_batch(&self.1.inputs(v)?, ids, mask, n)
    }
    fn merge_batch(&mut self, v: &[ArrayRef], ids: &[usize], n: usize) -> Result<()> {
        self.0.merge_batch(v, ids, n)
    }
    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        self.0.state(emit)
    }
    fn size(&self) -> usize {
        size_of::<Self>() + self.0.size()
    }
    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        if let Finish::Narrow(t) = &self.1 {
            return Ok(arrow::compute::cast_with_options(
                &self.0.evaluate(emit)?,
                t,
                &strict_cast(),
            )?);
        }
        let parts = self.state(emit)?;
        let [counts, sums] = parts.as_slice() else {
            return Err(invalid());
        };
        let counts = counts
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(invalid)?;
        let narrowed;
        let sums = if let DataType::Decimal256(_, scale) = sums.data_type() {
            narrowed = arrow::compute::cast_with_options(
                sums,
                &DataType::Decimal128(38, *scale),
                &strict_cast(),
            )?;
            &narrowed
        } else {
            sums
        };
        let sums = sums
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .ok_or_else(invalid)?;
        if counts.len() != sums.len() {
            return Err(invalid());
        }
        let Finish::Average(format) = self.1 else {
            return Err(invalid());
        };
        format.array(
            counts
                .iter()
                .zip(sums)
                .map(|(n, sum)| finish(n, sum, sums.scale())),
        )
    }
}

fn finish(count: Option<u64>, sum: Option<i128>, scale: i8) -> Result<Option<(i128, i8)>> {
    match (count, sum) {
        (None | Some(0), None | Some(0)) => Ok(None),
        (Some(n), Some(v)) if n > 0 => quotient(v, scale, i128::from(n), 0).map(Some),
        _ => Err(invalid()),
    }
}

#[derive(Debug)]
struct Scalar(Box<dyn Accumulator>, Finish);
impl Accumulator for Scalar {
    fn update_batch(&mut self, v: &[ArrayRef]) -> Result<()> {
        self.0.update_batch(&self.1.inputs(v)?)
    }
    fn merge_batch(&mut self, v: &[ArrayRef]) -> Result<()> {
        self.0.merge_batch(v)
    }
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.0.state()
    }
    fn size(&self) -> usize {
        size_of::<Self>() + self.0.size()
    }
    fn supports_retract_batch(&self) -> bool {
        self.0.supports_retract_batch()
    }
    fn retract_batch(&mut self, v: &[ArrayRef]) -> Result<()> {
        self.0.retract_batch(&self.1.inputs(v)?)
    }
    fn evaluate(&mut self) -> Result<ScalarValue> {
        if let Finish::Narrow(t) = &self.1 {
            return self.0.evaluate()?.cast_to_with_options(t, &strict_cast());
        }
        let parts = self.state()?;
        let [ScalarValue::UInt64(count), sum] = parts.as_slice() else {
            return Err(invalid());
        };
        let (sum, scale) = match sum {
            ScalarValue::Decimal128(v, _, s) => (*v, *s),
            ScalarValue::Decimal256(v, _, s) => {
                (v.map(|x| x.to_i128().ok_or_else(invalid)).transpose()?, *s)
            }
            _ => return Err(invalid()),
        };
        let Finish::Average(format) = self.1 else {
            return Err(invalid());
        };
        format.scalar(finish(*count, sum, scale)?)
    }
}
