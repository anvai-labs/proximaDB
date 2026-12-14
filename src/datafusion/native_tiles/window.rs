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
    let keys = order
        .iter()
        .map(|k| k.evaluate_to_sort_column(&all))
        .collect::<Result<Vec<_>>>()?;
    let groups = evaluate_partition_ranges(all.num_rows(), &keys)?;
    let mut columns = all.columns().to_vec();
    for fun in functions {
        let mut pieces = Vec::<ArrayRef>::new();
        for range in &groups {
            state.check()?;
            let view = all.slice(range.start, range.len());
            let values = fun.evaluate(&view)?;
            if values.len() != range.len() {
                return Err(fail("window produced a different row count"));
            }
            pieces.push(values);
        }
        let refs = pieces.iter().map(|p| p.as_ref()).collect::<Vec<_>>();
        columns.push(concat(&refs)?);
    }
    batch(output_schema, columns, all.num_rows())
}
