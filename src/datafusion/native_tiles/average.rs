//! Finalize the shared vectorized AVG state as an exact SQL quotient.
//! Accumulation, partial merges, filter masks and sliding retractions stay
//! with the same kernels as the logical planner. No second scan is needed.

use super::numeric::{OUTPUT, SCALE, divide};
use arrow_array::{Array, ArrayRef, BooleanArray, Decimal128Array, UInt64Array};
use arrow_schema::{DataType, FieldRef};
use datafusion::{
    common::ScalarValue,
    error::{DataFusionError, Result},
    functions_aggregate::average::Avg,
    logical_expr::{
        Accumulator, AggregateUDFImpl, EmitTo, GroupsAccumulator, ReversedUDAF, Signature,
        function::{AccumulatorArgs, StateFieldsArgs},
        utils::AggregateOrderSensitivity,
    },
};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Average(pub(super) Avg);

fn invalid() -> DataFusionError {
    DataFusionError::Execution("unexpected exact AVG state".into())
}

fn precise(t: &DataType) -> bool {
    // The upstream decimal kernel reserves 13 digits above its input
    // precision. Only its i128 count/sum form has this finalizer.
    matches!(t, DataType::Decimal128(1..=25, 0..=SCALE))
}

impl AggregateUDFImpl for Average {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn signature(&self) -> &Signature {
        self.0.signature()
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
            Ok(OUTPUT)
        } else {
            self.0.return_type(args)
        }
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.0.state_fields(args)
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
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
            Ok(Box::new(Scalar(acc)))
        } else {
            Ok(acc)
        }
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        self.0.groups_accumulator_supported(args)
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let exact = args
            .expr_fields
            .first()
            .is_some_and(|f| precise(f.data_type()));
        let acc = self.0.create_groups_accumulator(args)?;
        if exact {
            Ok(Box::new(Grouped(acc)))
        } else {
            Ok(acc)
        }
    }
}

struct Grouped(Box<dyn GroupsAccumulator>);
impl GroupsAccumulator for Grouped {
    fn convert_to_state(
        &self,
        v: &[ArrayRef],
        mask: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        self.0.convert_to_state(v, mask)
    }
    fn update_batch(
        &mut self,
        v: &[ArrayRef],
        ids: &[usize],
        mask: Option<&BooleanArray>,
        n: usize,
    ) -> Result<()> {
        self.0.update_batch(v, ids, mask, n)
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
        let parts = self.state(emit)?;
        let [counts, sums] = parts.as_slice() else {
            return Err(invalid());
        };
        let counts = counts
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(invalid)?;
        let sums = sums
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .ok_or_else(invalid)?;
        if counts.len() != sums.len() {
            return Err(invalid());
        }
        let mut out = Decimal128Array::builder(counts.len()).with_data_type(OUTPUT);
        for (count, sum) in counts.iter().zip(sums) {
            out.append_option(finish(count, sum, sums.scale())?);
        }
        Ok(Arc::new(out.finish()))
    }
}

fn finish(count: Option<u64>, sum: Option<i128>, scale: i8) -> Result<Option<i128>> {
    match (count, sum) {
        (None | Some(0), None | Some(0)) => Ok(None),
        (Some(n), Some(v)) if n > 0 => divide(v, scale, i128::from(n), 0).map(Some),
        _ => Err(invalid()),
    }
}

#[derive(Debug)]
struct Scalar(Box<dyn Accumulator>);
impl Accumulator for Scalar {
    fn update_batch(&mut self, v: &[ArrayRef]) -> Result<()> {
        self.0.update_batch(v)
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
        self.0.retract_batch(v)
    }
    fn evaluate(&mut self) -> Result<ScalarValue> {
        let parts = self.state()?;
        let [
            ScalarValue::UInt64(count),
            ScalarValue::Decimal128(sum, _, scale),
        ] = parts.as_slice()
        else {
            return Err(invalid());
        };
        Ok(ScalarValue::Decimal128(
            finish(*count, *sum, *scale)?,
            38,
            SCALE,
        ))
    }
}
