//! Native streaming reduction. Intern keys once per grouping set and update
//! columnar kernels using dense group IDs. Always keep SQL NULL and the
//! grouping discriminator separate. Global reduction allocates no hash map.

use super::schedule::{State, Stream, fail};
use arrow::compute::filter;
use arrow::datatypes::i256;
use arrow_array::{Array, ArrayRef, BooleanArray, Decimal256Array, Int64Array, RecordBatch};
use arrow_schema::DataType;
use datafusion::error::Result;
use datafusion::logical_expr::{EmitTo, GroupsAccumulator};
use datafusion::physical_expr::GroupsAccumulatorAdapter;
use datafusion::physical_expr::{
    PhysicalExpr,
    expressions::{CastExpr, Column},
};
use datafusion::physical_plan::{
    ExecutionPlan,
    aggregates::{
        AggregateExec, AggregateInputMode, AggregateOutputMode, aggregate_expressions,
        create_accumulators, evaluate_group_by, evaluate_many, finalize_aggregation,
        group_values::new_group_values, order::GroupClustering,
    },
};
use futures::TryStreamExt;
use std::sync::Arc;

/// Bind once per execution. Only the native checked SUM can consume a
/// subtotal in place of its lossless per-row cast. Keep the original
/// expressions for groups, DISTINCT, FILTER, ordered inputs and state merges.
fn bind_bigint_sums(op: &AggregateExec, args: &mut [Vec<Arc<dyn PhysicalExpr>>]) -> Vec<usize> {
    let schema = op.input().schema();
    let mut sums = Vec::new();
    for (i, (agg, inputs)) in op.aggr_expr().iter().zip(args).enumerate() {
        if let [input] = inputs.as_mut_slice()
            && agg.fun().inner().is::<super::average::CheckedSum>()
            && !agg.is_distinct()
            && agg.order_bys().is_empty()
            && op.filter_expr()[i].is_none()
            && let Some(cast) = input.downcast_ref::<CastExpr>()
            && cast.cast_type() == &DataType::Decimal256(76, 0)
            && let Some(col) = cast.expr().downcast_ref::<Column>()
            && schema
                .fields()
                .get(col.index())
                .is_some_and(|f| f.data_type() == &DataType::Int64)
        {
            *input = Arc::clone(cast.expr());
            sums.push(i);
        }
    }
    sums
}

/// Even usize::MAX signed 64-bit values fit in i128 on a 64-bit host.
/// Widen exactly once per batch. The existing accumulator still handles
/// cross-batch accumulation, partial states and final NUMERIC conversion.
fn bigint_subtotal(input: &ArrayRef) -> Result<ArrayRef> {
    let a = input
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| fail("BIGINT sum input changed type"))?;
    let sum = if a.null_count() == a.len() {
        None
    } else if a.null_count() == 0 {
        Some(a.values().iter().copied().map(i128::from).sum())
    } else {
        Some(a.iter().flatten().map(i128::from).sum())
    };
    Ok(Arc::new(
        Decimal256Array::from(vec![sum.map(i256::from_i128)]).with_precision_and_scale(76, 0)?,
    ))
}

pub(super) async fn reduce(
    op: &AggregateExec,
    mut input: Stream,
    state: &Arc<State>,
) -> Result<RecordBatch> {
    let n = op.group_expr().num_group_exprs();
    let raw = matches!(op.mode().input_mode(), AggregateInputMode::Raw);
    let mut args = aggregate_expressions(op.aggr_expr(), op.mode(), n)?;
    let bigint_sums = if n == 0 && raw {
        bind_bigint_sums(op, &mut args)
    } else {
        Vec::new()
    };
    let mut hold = state.permit();
    let mut scratch = Vec::new();
    let mut group_ids = Vec::new();
    let mut groups = if n == 0 {
        None
    } else {
        Some(new_group_values(
            op.group_expr().group_schema(&op.input().schema())?,
            &GroupClustering::None,
        )?)
    };
    let mut scalar = if n == 0 {
        create_accumulators(op.aggr_expr())?
    } else {
        vec![]
    };
    let mut reducers = Vec::<Box<dyn GroupsAccumulator>>::new();
    if n != 0 {
        for f in op.aggr_expr() {
            if f.groups_accumulator_supported() {
                reducers.push(f.create_groups_accumulator()?);
            } else {
                let f = f.clone();
                reducers.push(Box::new(GroupsAccumulatorAdapter::new(move || {
                    f.create_accumulator()
                })));
            }
        }
    }

    let mut paid = 0;
    while let Some(batch) = input.try_next().await? {
        state.check()?;
        let mut batch_work = state.permit();
        batch_work.grow(batch.num_rows().saturating_mul(8 + 16 * (args.len() + n)))?;
        for expr in args
            .iter()
            .flatten()
            .chain(op.filter_expr().iter().flatten())
        {
            super::budget::expression(expr, &batch, &mut batch_work)?;
        }
        for (expr, _) in op.group_expr().expr() {
            super::budget::expression(expr, &batch, &mut batch_work)?;
        }
        let predicates = op
            .filter_expr()
            .iter()
            .map(|test| {
                test.as_ref()
                    .filter(|_| raw)
                    .map(|test| test.evaluate(&batch)?.into_array(batch.num_rows()))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let masks = predicates
            .iter()
            .map(|array| {
                array
                    .as_ref()
                    .map(|a| {
                        a.as_any()
                            .downcast_ref::<BooleanArray>()
                            .ok_or_else(|| fail("aggregate filter type"))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        // FILTER is a guard on argument evaluation. A masked-off row can
        // contain a zero divisor. Keep selected values aligned with the
        // original group IDs and still pass the mask to COUNT(*).
        let mut values = if masks.iter().all(Option::is_none) {
            evaluate_many(&args, &batch)?
        } else {
            batch_work.grow(batch.get_array_memory_size())?;
            args.iter()
                .enumerate()
                .map(|(i, args)| {
                    args.iter()
                        .map(|expr| {
                            let v = match masks[i] {
                                Some(mask) => expr.evaluate_selection(&batch, mask)?,
                                None => expr.evaluate(&batch)?,
                            };
                            v.into_array(batch.num_rows())
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?
        };
        for &i in &bigint_sums {
            // One Decimal256 value, its validity buffer and array header.
            batch_work.grow(size_of::<Decimal256Array>() + 128)?;
            values[i][0] = bigint_subtotal(&values[i][0])?;
        }
        // Group maps and variable-width accumulators may retain the
        // complete batch before reporting a new state size. Precharge
        // the possible payload copies while the previous state is held.
        let mut reserve = |array: &arrow_array::ArrayRef| -> Result<()> {
            if super::budget::variable(array.data_type()) {
                let bytes = super::budget::window_bytes(array, array.len())?;
                batch_work
                    .grow(bytes)
                    .map_err(|e| e.context("before aggregate retention"))?;
            }
            Ok(())
        };
        for array in values.iter().flatten() {
            reserve(array)?;
        }
        if let Some(intern) = &mut groups {
            for keys in evaluate_group_by(op.group_expr(), &batch)? {
                state.check()?;
                group_ids.clear();
                for key in &keys {
                    reserve(key)?;
                }
                intern.intern(&keys, &mut group_ids)?;
                for (i, acc) in reducers.iter_mut().enumerate() {
                    if raw {
                        acc.update_batch(&values[i], &group_ids, masks[i], intern.len())?;
                    } else {
                        acc.merge_batch(&values[i], &group_ids, intern.len())?;
                    }
                }
            }
        } else {
            for (i, acc) in scalar.iter_mut().enumerate() {
                if let Some(mask) = masks[i] {
                    scratch.clear();
                    for value in &values[i] {
                        scratch.push(filter(value, mask)?);
                    }
                    acc.update_batch(&scratch)?;
                    // An all-true filter may be a slice of the original
                    // arrays. Return that lease before the next pull.
                    scratch.clear();
                } else if raw {
                    acc.update_batch(&values[i])?;
                } else {
                    acc.merge_batch(&values[i])?;
                }
            }
        }
        let used = groups.as_ref().map_or(0, |v| v.size())
            + reducers.iter().map(|a| a.size()).sum::<usize>()
            + scalar.iter().map(|a| a.size()).sum::<usize>();
        if used > paid {
            hold.grow(used - paid)?;
            paid = used;
        }
    }
    let arrays = if let Some(mut groups) = groups {
        if raw && groups.is_empty() && op.group_expr().has_grouping_set() {
            // Use the planner's typed nulls to get the same grouping ID
            // (including duplicate set ordinals) as a nonempty batch.
            // No user expression is evaluated on a synthetic data row.
            use datafusion::physical_plan::aggregates::PhysicalGroupBy;
            let by = op.group_expr();
            let nulls = by.null_expr().to_vec();
            if nulls.len() != by.expr().len() {
                return Err(fail("invalid grouping-set nulls"));
            }
            let markers = PhysicalGroupBy::new(nulls.clone(), nulls, by.groups().to_vec(), true);
            let row =
                super::schedule::batch(Arc::new(arrow_schema::Schema::empty()), Vec::new(), 1)?;
            hold.grow(by.groups().len().saturating_mul(64 * n))?;
            for (pattern, columns) in by.groups().iter().zip(evaluate_group_by(&markers, &row)?) {
                if pattern.iter().all(|absent| *absent) {
                    group_ids.clear();
                    groups.intern(&columns, &mut group_ids)?;
                }
            }
            if !groups.is_empty() {
                for (acc, exprs) in reducers.iter_mut().zip(&args) {
                    let empty = exprs
                        .iter()
                        .map(|e| {
                            Ok(arrow_array::new_empty_array(
                                &e.data_type(&op.input().schema())?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    acc.update_batch(&empty, &[], None, groups.len())?;
                }
            }
        }
        if groups.is_empty() {
            return Ok(RecordBatch::new_empty(op.schema()));
        }
        let mut out = groups.emit(EmitTo::All)?;
        for acc in &mut reducers {
            match op.mode().output_mode() {
                AggregateOutputMode::Final => out.push(acc.evaluate(EmitTo::All)?),
                AggregateOutputMode::Partial => out.extend(acc.state(EmitTo::All)?),
            }
        }
        out
    } else {
        finalize_aggregation(&mut scalar, op.mode())?
    };
    Ok(RecordBatch::try_new(op.schema(), arrays)?)
}
