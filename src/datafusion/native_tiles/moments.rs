//! Exact SQL sample and population statistics over fixed-point input.
//! A group owns three mergeable integers. Subtract before division, even
//! for values too close for their difference to survive conversion to f64.
//! Approximate input keeps its ordinary floating-point implementation.

use super::{
    numeric::{SCALE, overflow, quotient, scale_up},
    scales::Format,
};
use arrow::datatypes::i256;
use arrow_array::{Array, ArrayRef, BooleanArray, Decimal128Array, Decimal256Array, UInt64Array};
use arrow_schema::{DataType, Field, FieldRef};
use datafusion::{
    common::ScalarValue,
    error::{DataFusionError, Result},
    functions_aggregate::{
        stddev::{stddev_pop_udaf, stddev_udaf},
        variance::{var_pop_udaf, var_samp_udaf},
    },
    logical_expr::{
        Accumulator, AggregateUDF, AggregateUDFImpl, DistinctHandling, EmitTo, GroupsAccumulator,
        ReversedUDAF, Signature, Volatility,
        function::{AccumulatorArgs, StateFieldsArgs},
        utils::{AggregateOrderSensitivity, format_state_name},
    },
};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct Statistic {
    pub(super) format: Format,
    ordinary: Arc<AggregateUDF>,
    aliases: Vec<String>,
    signature: Signature,
    kind: Kind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Kind {
    sample: bool,
    root: bool,
}

pub(super) fn functions() -> [AggregateUDF; 4] {
    [
        (stddev_udaf(), true, true),
        (stddev_pop_udaf(), false, true),
        (var_samp_udaf(), true, false),
        (var_pop_udaf(), false, false),
    ]
    .map(|(ordinary, sample, root)| {
        let mut aliases = ordinary.aliases().to_vec();
        if sample && !root {
            aliases.retain(|s| s != "var_samp");
            aliases.extend(["variance".to_owned(), "var".to_owned()]);
        }
        AggregateUDF::from(Statistic {
            format: Format::Value,
            ordinary,
            aliases,
            kind: Kind { sample, root },
            signature: Signature::user_defined(Volatility::Immutable),
        })
    })
}

fn scale(types: &[FieldRef]) -> Option<i8> {
    match types.first()?.data_type() {
        DataType::Decimal128(_, s) => Some(*s),
        _ => None,
    }
}

impl AggregateUDFImpl for Statistic {
    fn name(&self) -> &str {
        if self.kind.sample && !self.kind.root {
            "var_samp"
        } else {
            self.ordinary.name()
        }
    }
    fn aliases(&self) -> &[String] {
        &self.aliases
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }
    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }
    fn distinct_handling(&self) -> DistinctHandling {
        DistinctHandling::Unsupported
    }
    fn coerce_types(&self, args: &[DataType]) -> Result<Vec<DataType>> {
        match args {
            [t] if t.is_integer() => Ok(vec![DataType::Decimal128(20, 0)]),
            [DataType::Decimal128(_, s)] if (0..=SCALE / 2).contains(s) => Ok(args.to_vec()),
            [t] if t.is_decimal() => Err(DataFusionError::NotImplemented(
                "squared input exceeds bounded statistics scale".into(),
            )),
            _ => super::average::ordinary_type(args, &self.ordinary),
        }
    }
    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        if matches!(args, [DataType::Decimal128(..)]) {
            Ok(self.format.output())
        } else {
            self.ordinary.return_type(args)
        }
    }
    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let Some(s) = scale(args.input_fields) else {
            return self.ordinary.state_fields(args);
        };
        Ok([
            ("n", DataType::UInt64),
            ("sum", DataType::Decimal256(76, s)),
            ("squares", DataType::Decimal256(76, 2 * s)),
        ]
        .map(|(key, ty)| Arc::new(Field::new(format_state_name(args.name, key), ty, false)))
        .into())
    }
    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let Some(s) = scale(&args.expr_fields) else {
            return self.ordinary.accumulator(args);
        };
        if args.is_distinct {
            return Err(DataFusionError::NotImplemented(
                "statistics require deduplicated input".into(),
            ));
        }
        Ok(Box::new(Moments {
            format: self.format,
            kind: self.kind,
            s,
            groups: vec![Totals::default()],
        }))
    }
    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }
    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let Some(s) = scale(&args.expr_fields) else {
            return self.ordinary.create_groups_accumulator(args);
        };
        Ok(Box::new(Moments {
            format: self.format,
            kind: self.kind,
            s,
            groups: Vec::new(),
        }))
    }
}

fn bad_state() -> DataFusionError {
    DataFusionError::Internal("invalid statistics state".into())
}

// Nearest integer square root, with exact rounding even at a boundary.
// The common radicand fits u128. Newton starts above the root for larger
// inputs. If r is floor(sqrt(v)), round up precisely when v - r*r > r.
fn root(v: i256) -> Result<i128> {
    if v < i256::ZERO {
        return Err(bad_state());
    }
    let (low, high) = v.to_parts();
    if high == 0 {
        let r = low.isqrt();
        return Ok((r + u128::from(low - r * r > r)) as i128);
    }
    let mut r = i256::ONE << (256 - v.leading_zeros()).div_ceil(2);
    loop {
        let next = (r + v / r) >> 1_u32;
        if next >= r {
            break;
        }
        r = next;
    }
    let up = v - r.checked_mul(r).ok_or_else(overflow)? > r;
    (if up { r + i256::ONE } else { r })
        .to_i128()
        .ok_or_else(overflow)
}

#[derive(Debug, Default, Clone, Copy)]
struct Totals {
    n: u64,
    sum: i256,
    squares: i256,
}

impl Totals {
    fn add(&mut self, x: i128, remove: bool) -> Result<()> {
        let x = i256::from_i128(x);
        let square = x.checked_mul(x).ok_or_else(overflow)?;
        if remove {
            self.n = self.n.checked_sub(1).ok_or_else(bad_state)?;
            self.sum = self.sum.checked_sub(x).ok_or_else(overflow)?;
            self.squares = self
                .squares
                .checked_sub(square)
                .filter(|&x| x >= i256::ZERO)
                .ok_or_else(bad_state)?;
            Ok(())
        } else {
            self.combine(1, x, square)
        }
    }
    fn combine(&mut self, n: u64, sum: i256, squares: i256) -> Result<()> {
        self.n = self.n.checked_add(n).ok_or_else(overflow)?;
        self.sum = self.sum.checked_add(sum).ok_or_else(overflow)?;
        self.squares = self.squares.checked_add(squares).ok_or_else(overflow)?;
        Ok(())
    }
    fn value(&self, kind: Kind, scale: i8) -> Result<Option<(i128, i8)>> {
        let n = i128::from(self.n);
        let m = n - i128::from(kind.sample);
        if m <= 0 {
            return Ok(None);
        }
        let numerator = self
            .squares
            .checked_mul(i256::from_i128(n))
            .and_then(|x| x.checked_sub(self.sum.checked_mul(self.sum)?))
            .and_then(|x| x.to_i128())
            .ok_or_else(overflow)?;
        if numerator < 0 {
            return Err(bad_state());
        }
        if numerator == 0 {
            return Ok(Some((0, 0)));
        }
        // The SQL quotient is rounded *before* taking the square root.
        let (v, s) = quotient(
            numerator,
            2 * scale,
            n.checked_mul(m).ok_or_else(overflow)?,
            0,
        )?;
        let v = if kind.root {
            root(scale_up(i256::from_i128(v), s as u32)?)?
        } else {
            v
        };
        Ok(Some((v, s)))
    }
}

#[derive(Debug)]
struct Moments {
    format: Format,
    kind: Kind,
    s: i8,
    groups: Vec<Totals>,
}

fn col<T: 'static>(v: &ArrayRef) -> Result<&T> {
    v.as_any().downcast_ref().ok_or_else(bad_state)
}
impl Moments {
    fn update(
        &mut self,
        v: &[ArrayRef],
        ids: Option<&[usize]>,
        mask: Option<&BooleanArray>,
        remove: bool,
    ) -> Result<()> {
        let [a] = v else { return Err(bad_state()) };
        let input = col::<Decimal128Array>(a)?;
        if ids.is_some_and(|x| x.len() != input.len())
            || mask.is_some_and(|x| x.len() != input.len())
        {
            return Err(bad_state());
        }
        for (i, x) in input.iter().enumerate() {
            let Some(x) = x else { continue };
            if mask.is_some_and(|m| m.is_null(i) || !m.value(i)) {
                continue;
            }
            self.groups
                .get_mut(ids.map_or(0, |d| d[i]))
                .ok_or_else(bad_state)?
                .add(x, remove)?;
        }
        Ok(())
    }
    fn merge(&mut self, v: &[ArrayRef], ids: Option<&[usize]>) -> Result<()> {
        let [n, sum, squares] = v else {
            return Err(bad_state());
        };
        let len = n.len();
        if v.iter().any(|x| x.len() != len || x.null_count() != 0)
            || ids.is_some_and(|x| x.len() != len)
        {
            return Err(bad_state());
        }
        let n = col::<UInt64Array>(n)?;
        let sum = col::<Decimal256Array>(sum)?;
        let squares = col::<Decimal256Array>(squares)?;
        for i in 0..len {
            self.groups
                .get_mut(ids.map_or(0, |d| d[i]))
                .ok_or_else(bad_state)?
                .combine(n.value(i), sum.value(i), squares.value(i))?;
        }
        Ok(())
    }
    fn bytes(&self) -> usize {
        size_of::<Self>() + self.groups.capacity() * size_of::<Totals>()
    }
}

impl Accumulator for Moments {
    fn update_batch(&mut self, v: &[ArrayRef]) -> Result<()> {
        self.update(v, None, None, false)
    }
    fn supports_retract_batch(&self) -> bool {
        true
    }
    fn retract_batch(&mut self, v: &[ArrayRef]) -> Result<()> {
        self.update(v, None, None, true)
    }
    fn merge_batch(&mut self, v: &[ArrayRef]) -> Result<()> {
        self.merge(v, None)
    }
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let g = &self.groups[0];
        Ok(vec![
            ScalarValue::UInt64(Some(g.n)),
            ScalarValue::Decimal256(Some(g.sum), 76, self.s),
            ScalarValue::Decimal256(Some(g.squares), 76, self.s * 2),
        ])
    }
    fn evaluate(&mut self) -> Result<ScalarValue> {
        self.format.scalar(self.groups[0].value(self.kind, self.s)?)
    }
    fn size(&self) -> usize {
        self.bytes()
    }
}

impl GroupsAccumulator for Moments {
    fn convert_to_state(
        &self,
        v: &[ArrayRef],
        mask: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let n = v.first().ok_or_else(bad_state)?.len();
        let mut rows = Self {
            format: self.format,
            kind: self.kind,
            s: self.s,
            groups: vec![Totals::default(); n],
        };
        rows.update(v, Some(&(0..n).collect::<Vec<_>>()), mask, false)?;
        GroupsAccumulator::state(&mut rows, EmitTo::All)
    }
    fn update_batch(
        &mut self,
        v: &[ArrayRef],
        ids: &[usize],
        mask: Option<&BooleanArray>,
        n: usize,
    ) -> Result<()> {
        self.groups.resize(n, Totals::default());
        self.update(v, Some(ids), mask, false)
    }
    fn merge_batch(&mut self, v: &[ArrayRef], ids: &[usize], n: usize) -> Result<()> {
        self.groups.resize(n, Totals::default());
        self.merge(v, Some(ids))
    }
    fn size(&self) -> usize {
        self.bytes()
    }
    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        let groups = emit.take_needed(&mut self.groups);
        let n = UInt64Array::from_iter_values(groups.iter().map(|g| g.n));
        let sum = Decimal256Array::from_iter_values(groups.iter().map(|g| g.sum))
            .with_precision_and_scale(76, self.s)?;
        let squares = Decimal256Array::from_iter_values(groups.iter().map(|g| g.squares))
            .with_precision_and_scale(76, self.s * 2)?;
        Ok(vec![Arc::new(n), Arc::new(sum), Arc::new(squares)])
    }
    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        let groups = emit.take_needed(&mut self.groups);
        self.format
            .array(groups.iter().map(|g| g.value(self.kind, self.s)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(n: usize) -> Moments {
        Moments {
            kind: Kind {
                sample: true,
                root: true,
            },
            s: 0,
            groups: vec![Totals::default(); n],
            format: Format::Value,
        }
    }
    fn input(xs: Vec<Option<i128>>) -> [ArrayRef; 1] {
        [Arc::new(
            Decimal128Array::from(xs)
                .with_precision_and_scale(20, 0)
                .unwrap(),
        )]
    }
    #[test]
    fn partial_states_merge_once_with_empty_groups_and_masked_rows() {
        let mut left = sample(0);
        let mut right = sample(0);
        let mask = BooleanArray::from(vec![Some(true), Some(true), None, Some(false)]);
        GroupsAccumulator::update_batch(
            &mut left,
            &input(vec![Some(5), Some(99), Some(420), Some(88)]),
            &[0, 0, 0, 0],
            Some(&mask),
            2,
        )
        .unwrap();
        GroupsAccumulator::update_batch(
            &mut right,
            &input(vec![Some(7), None, Some(11), Some(13)]),
            &[0, 0, 0, 0],
            None,
            2,
        )
        .unwrap();
        let first = GroupsAccumulator::state(&mut left, EmitTo::First(1)).unwrap();
        let last = GroupsAccumulator::state(&mut left, EmitTo::All).unwrap();
        GroupsAccumulator::merge_batch(&mut right, &first, &[0], 2).unwrap();
        GroupsAccumulator::merge_batch(&mut right, &last, &[1], 2).unwrap();
        let values = GroupsAccumulator::evaluate(&mut right, EmitTo::All).unwrap();
        let values = col::<Decimal128Array>(&values).unwrap();
        assert_eq!(values.value(0), 40_3732584763726991_00000000);
        assert!(values.is_null(1));
        assert!(right.groups.is_empty());
    }
    #[test]
    fn retract_uses_exact_offsets_and_checks_invalid_states() {
        let mut stats = sample(1);
        Accumulator::update_batch(
            &mut stats,
            &input(vec![Some(5), Some(99), Some(7), Some(11), Some(13)]),
        )
        .unwrap();
        Accumulator::retract_batch(&mut stats, &input(vec![Some(99)])).unwrap();
        assert_eq!(
            stats.groups[0].value(stats.kind, 0).unwrap(),
            Some((3_6514837167011074, 16))
        );
        assert!(Accumulator::merge_batch(&mut stats, &[]).is_err());
        assert!(Accumulator::retract_batch(&mut stats, &input(vec![Some(1000)])).is_err());
    }
    #[test]
    fn integer_square_root_matches_both_sides_of_the_rounding_boundary() {
        for n in [0, 1, 2, 3, 10_001, i128::from(u64::MAX), 10_i128.pow(29)] {
            let r = i256::from_i128(n);
            let low = r * r + r;
            assert_eq!(root(low).unwrap(), n);
            assert_eq!(root(low + i256::ONE).unwrap(), n + 1);
        }
        assert!(root(-i256::ONE).is_err());
    }
}
