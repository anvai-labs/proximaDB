//! Native streaming reduction. Intern keys once per grouping set and update
//! columnar kernels using dense group IDs. Always keep SQL NULL and the
//! grouping discriminator separate. Global reduction allocates no hash map.

use super::schedule::{State, Stream, fail};
use arrow::compute::filter;
use arrow_array::{Array, BooleanArray, RecordBatch};
use datafusion::error::Result;
use datafusion::logical_expr::{EmitTo, GroupsAccumulator};
use datafusion::physical_expr::GroupsAccumulatorAdapter;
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

pub(super) async fn reduce(
    op: &AggregateExec,
    mut input: Stream,
    state: &Arc<State>,
) -> Result<RecordBatch> {
    let n = op.group_expr().num_group_exprs();
    let raw = matches!(op.mode().input_mode(), AggregateInputMode::Raw);
    let args = aggregate_expressions(op.aggr_expr(), op.mode(), n)?;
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
        let values = evaluate_many(&args, &batch)?;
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
        if let Some(intern) = &mut groups {
            for keys in evaluate_group_by(op.group_expr(), &batch)? {
                state.check()?;
                group_ids.clear();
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
