//! One global order over bounded inputs. For a finite fetch each batch can
//! contribute at most k winners. Compact periodically to bound candidate
//! memory independently of the number of batches. Ties use the SQL keys.

use super::schedule::{Permit, State, detach};
use arrow::compute::concat_batches;
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::{
    error::Result, physical_expr::LexOrdering, physical_plan::sorts::sort::sort_batch,
};
use futures::TryStreamExt;
use std::sync::Arc;

pub(super) async fn sorted(
    mut input: futures::stream::BoxStream<'_, Result<RecordBatch>>,
    state: &Arc<State>,
    schema: SchemaRef,
    keys: &LexOrdering,
    fetch: Option<usize>,
) -> Result<RecordBatch> {
    let mut kept = state.permit();
    let mut chunks = Vec::new();
    let mut n = 0usize;
    while let Some(b) = input.try_next().await? {
        state.check()?;
        let mut scratch = state.permit();
        let piece = if fetch.is_some_and(|k| k < b.num_rows()) {
            scratch.grow(b.get_array_memory_size().saturating_mul(2))?;
            let top = ordered(&b, keys, fetch, &mut scratch)?;
            kept.grow(top.get_array_memory_size())?;
            top
        } else {
            detach(&b, &mut kept)?
        };
        n = n.saturating_add(piece.num_rows());
        chunks.push(piece);
        if fetch.is_some_and(|k| n > k.saturating_mul(4).max(8192)) {
            let batch = merge(&schema, &chunks, keys, fetch, state)?;
            chunks.clear();
            kept = state.permit();
            kept.grow(batch.get_array_memory_size())?;
            n = batch.num_rows();
            chunks.push(batch);
        }
    }
    merge(&schema, &chunks, keys, fetch, state)
}

fn merge(
    schema: &SchemaRef,
    chunks: &[RecordBatch],
    keys: &LexOrdering,
    fetch: Option<usize>,
    state: &Arc<State>,
) -> Result<RecordBatch> {
    if chunks.is_empty() {
        return Ok(RecordBatch::new_empty(schema.clone()));
    }
    let mut work = state.permit();
    for b in chunks {
        work.grow(b.get_array_memory_size().saturating_mul(2))?;
    }
    let all = concat_batches(schema, chunks)?;
    state.check()?;
    ordered(&all, keys, fetch, &mut work)
}

fn ordered(
    input: &RecordBatch,
    keys: &LexOrdering,
    fetch: Option<usize>,
    work: &mut Permit,
) -> Result<RecordBatch> {
    for key in keys {
        super::budget::expression(&key.expr, input, work)?;
    }
    sort_batch(input, keys, fetch)
}
