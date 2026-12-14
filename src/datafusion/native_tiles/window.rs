//! Window kernels receive one entire logical partition, including peers
//! split across reader batches. Order comes from EnsureRequirements.

use super::schedule::{State, Stream, batch, detach, fail};
use arrow::compute::{concat, concat_batches};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::SchemaRef;
use datafusion::common::utils::evaluate_partition_ranges;
use datafusion::error::Result;
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_plan::WindowExpr;
use futures::TryStreamExt;
use std::sync::Arc;

pub(super) async fn window(
    input_schema: &SchemaRef,
    output_schema: SchemaRef,
    mut input: Stream,
    order: &[PhysicalSortExpr],
    functions: &[Arc<dyn WindowExpr>],
    state: &Arc<State>,
) -> Result<RecordBatch> {
    let mut hold = state.permit();
    let mut chunks = vec![];
    while let Some(b) = input.try_next().await? {
        chunks.push(detach(&b, &mut hold)?);
    }
    if chunks.is_empty() {
        return Ok(RecordBatch::new_empty(output_schema));
    }
    let mut output = state.permit();
    for b in &chunks {
        output.grow(b.get_array_memory_size())?;
    }
    let all = concat_batches(input_schema, &chunks)?;
    drop(chunks);
    drop(hold);
    output.grow(
        all.num_rows()
            .saturating_mul(32usize.saturating_mul(functions.len())),
    )?;
    for key in order {
        super::budget::expression(&key.expr, &all, &mut output)?;
    }
    let keys = order
        .iter()
        .map(|k| k.evaluate_to_sort_column(&all))
        .collect::<Result<Vec<_>>>()?;
    let groups = evaluate_partition_ranges(all.num_rows(), &keys)?;
    let mut columns = all.columns().to_vec();
    for fun in functions {
        // Only one function runs at a time. Its inputs and sort keys can
        // expand strings even when it produces a single integer per row.
        let mut work = state.permit();
        for expr in fun.expressions() {
            super::budget::expression(&expr, &all, &mut work)?;
        }
        for key in fun.order_by() {
            super::budget::expression(&key.expr, &all, &mut work)?;
        }
        let mut pieces = Vec::<ArrayRef>::new();
        let variable = super::budget::variable(fun.field()?.data_type());
        for range in &groups {
            state.check()?;
            let view = all.slice(range.start, range.len());
            // Argument expressions have their own scratch reservation.
            // Inspect a partition at a time so a single wide peer does
            // not inflate the estimate for unrelated partitions.
            let reserved = if variable {
                let args = fun.evaluate_args(&view)?;
                let [arg] = args.as_slice() else {
                    return Err(fail("variable-width window requires one value argument"));
                };
                let bytes = super::budget::window_bytes(arg, range.len())?;
                output
                    .grow(bytes)
                    .map_err(|e| e.context("before window evaluation"))?;
                bytes
            } else {
                0
            };
            let values = fun.evaluate(&view)?;
            if values.len() != range.len() {
                return Err(fail("window produced a different row count"));
            }
            if values.data_type().primitive_width().is_none() {
                output.grow(
                    values
                        .get_array_memory_size()
                        .saturating_mul(2)
                        .saturating_sub(reserved),
                )?;
            }
            pieces.push(values);
        }
        let refs = pieces.iter().map(|p| p.as_ref()).collect::<Vec<_>>();
        columns.push(concat(&refs)?);
    }
    batch(output_schema, columns, all.num_rows())
}
