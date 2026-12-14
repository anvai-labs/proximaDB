//! Native join scheduling and output. Matching pairs are consumed in
//! bounded batches so one hot key cannot materialize a Cartesian product.
//! A row counts as matched only after the entire ON filter has passed.

use super::{
    join_index::{END, NativeJoinIndex},
    scan::NativeScanTile,
    schedule::{Permit, Plan, State, batch, detach, fail, pull},
};
use arrow::compute::{concat_batches, take, take_arrays};
use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, UInt32Array, new_null_array};
use arrow_schema::SchemaRef;
use datafusion::{
    common::{JoinSide, JoinType, NullEquality},
    error::Result,
    physical_plan::joins::{HashJoinExec, utils::JoinFilter},
};
use futures::{TryStreamExt, stream::BoxStream};
use std::sync::Arc;

const PAIRS: usize = 8192;

/// A scalar, uncorrelated NOT IN needs just an empty bit and a NULL bit.
/// With tuples or a correlated predicate, UNKNOWN depends on the left
/// row. Never use the scalar truth table for those or for a mark column.
pub(super) fn validate_membership(join: &HashJoinExec) -> Result<()> {
    if join.null_aware
        && (!matches!(join.join_type(), JoinType::LeftAnti | JoinType::RightAnti)
            || join.on().len() != 1
            || join.null_aware_value_keys > 1
            || join.null_equality() == NullEquality::NullEqualsNull
            || join.filter().is_some())
    {
        return Err(fail(
            "null-aware membership requires an uncorrelated scalar anti join",
        ));
    }
    Ok(())
}

pub(super) struct NativeJoinTile<'a> {
    pub left: &'a Plan,
    pub right: &'a Plan,
    pub keys: Option<&'a HashJoinExec>,
}

fn estimate(p: &Plan) -> usize {
    if let Some(scan) = p.downcast_ref::<NativeScanTile>() {
        return scan.input.estimated_rows().unwrap_or(100_000);
    }
    let n = p.children().into_iter().map(estimate).max().unwrap_or(1);
    match p.name() {
        "FilterExec" => n / 3,
        "AggregateExec" => n / 4,
        _ => p.fetch().map_or(n, |k| n.min(k)),
    }
}

fn columns(
    op: &HashJoinExec,
    b: &RecordBatch,
    left: bool,
    work: &mut Permit,
) -> Result<Vec<ArrayRef>> {
    op.on()
        .iter()
        .map(|(l, r)| {
            let key = if left { l } else { r };
            super::budget::expression(key, b, work)?;
            key.evaluate(b)?.into_array(b.num_rows())
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Emit {
    Pairs,
    Misses,
    Hits,
    Mark,
    Nothing,
}

fn outputs(kind: JoinType) -> (Emit, Emit, bool) {
    use Emit::*;
    use JoinType::*;
    match kind {
        Inner => (Pairs, Pairs, true),
        Left => (Misses, Pairs, true),
        Right => (Pairs, Misses, true),
        Full => (Misses, Misses, true),
        LeftSemi => (Hits, Nothing, false),
        LeftAnti => (Misses, Nothing, false),
        RightSemi => (Nothing, Hits, false),
        RightAnti => (Nothing, Misses, false),
        LeftMark => (Mark, Nothing, false),
        RightMark => (Nothing, Mark, false),
    }
}

fn rest(
    emit: Emit,
    outer: bool,
    left: bool,
    seen: &[bool],
    input: &RecordBatch,
    schema: &SchemaRef,
    hold: &mut Permit,
) -> Result<Option<RecordBatch>> {
    if matches!(emit, Emit::Pairs | Emit::Nothing) {
        return Ok(None);
    }
    if matches!(emit, Emit::Mark) {
        hold.grow(seen.len().div_ceil(8).saturating_mul(2))?;
        let mut cols = input.columns().to_vec();
        cols.push(Arc::new(BooleanArray::from_iter(
            seen.iter().copied().map(Some),
        )));
        return batch(schema.clone(), cols, input.num_rows()).map(Some);
    }
    let keep = matches!(emit, Emit::Hits);
    hold.grow(seen.len().saturating_mul(4))?;
    let rows = UInt32Array::from_iter_values(
        seen.iter()
            .enumerate()
            .filter(|(_, seen)| **seen == keep)
            .map(|(i, _)| i as u32),
    );
    if rows.is_empty() {
        return Ok(None);
    }
    super::budget::selection(input, &rows, hold)?;
    let mut cols = take_arrays(input.columns(), &rows, None)?;
    if outer {
        let width = cols.len();
        let (start, end) = if left {
            (width, schema.fields().len())
        } else {
            (0, schema.fields().len() - width)
        };
        hold.grow((end - start).saturating_mul(32).saturating_mul(rows.len()))?;
        let extra = schema.fields()[start..end]
            .iter()
            .map(|f| new_null_array(f.data_type(), rows.len()));
        if left {
            cols.extend(extra);
        } else {
            cols = extra.chain(cols).collect();
        }
    }
    batch(schema.clone(), cols, rows.len()).map(Some)
}

struct Matches<'a> {
    schema: &'a SchemaRef,
    filter: Option<&'a JoinFilter>,
    pairs: bool,
    build_left: bool,
    build: &'a RecordBatch,
    probe: &'a RecordBatch,
    seen_build: &'a mut [bool],
    seen_probe: &'a mut [bool],
}

impl Matches<'_> {
    fn flush(
        &mut self,
        build_ids: &[u32],
        probe_ids: &[u32],
        hold: &mut Permit,
    ) -> Result<Option<RecordBatch>> {
        hold.grow(build_ids.len().saturating_mul(16))?;
        let (mut a, mut b) = (
            UInt32Array::from(build_ids.to_vec()),
            UInt32Array::from(probe_ids.to_vec()),
        );
        let (left, right) = if self.build_left {
            (self.build, self.probe)
        } else {
            (self.probe, self.build)
        };
        if let Some(filter) = self.filter {
            let mut cols = vec![];
            for col in filter.column_indices() {
                let (input, ids) = match col.side {
                    JoinSide::Left => (left, if self.build_left { &a } else { &b }),
                    JoinSide::Right => (right, if self.build_left { &b } else { &a }),
                    JoinSide::None => return Err(fail("join residual has unbound column")),
                };
                hold.grow(super::budget::selected(input.column(col.index), ids))?;
                cols.push(take(input.column(col.index), ids, None)?);
            }
            let f = batch(filter.schema().clone(), cols, a.len())?;
            super::budget::expression(filter.expression(), &f, hold)?;
            let value = filter.expression().evaluate(&f)?.into_array(f.num_rows())?;
            let mask = value
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| fail("join residual needs boolean"))?;
            let keep = |v: &UInt32Array| {
                UInt32Array::from_iter_values(
                    (0..v.len())
                        .filter(|i| mask.is_valid(*i) && mask.value(*i))
                        .map(|i| v.value(i)),
                )
            };
            a = keep(&a);
            b = keep(&b);
        }
        for (&i, &j) in a.values().iter().zip(b.values()) {
            self.seen_build[i as usize] = true;
            self.seen_probe[j as usize] = true;
        }
        if !self.pairs || a.is_empty() {
            return Ok(None);
        }
        let (l, r) = if self.build_left { (&a, &b) } else { (&b, &a) };
        super::budget::selection(left, l, hold)?;
        super::budget::selection(right, r, hold)?;
        let mut out = take_arrays(left.columns(), l, None)?;
        out.extend(take_arrays(right.columns(), r, None)?);
        batch(self.schema.clone(), out, l.len()).map(Some)
    }
}

pub(super) fn run<'a>(
    op: NativeJoinTile<'a>,
    state: Arc<State>,
    schema: SchemaRef,
) -> BoxStream<'a, Result<RecordBatch>> {
    Box::pin(async_stream::try_stream! {
        let kind=op.keys.map_or(JoinType::Inner,|p|*p.join_type());
        let (left_out,right_out,pairs)=outputs(kind);
        // Build the subquery regardless of its estimate. The complete
        // NULL state must be known before emitting the first outer row.
        let membership=op.keys.is_some_and(|k|k.null_aware);
        let build_left=if membership{kind==JoinType::RightAnti}else{estimate(op.left)<estimate(op.right)};
        let (build,probe,build_out,probe_out)=if build_left {
            (op.left,op.right,left_out,right_out)
        }else{(op.right,op.left,right_out,left_out)};
        let mut data=pull(build.clone(),state.clone());
        let mut material=state.permit();
        let mut parts=vec![];
        while let Some(b)=data.try_next().await?{parts.push(detach(&b,&mut material)?);}
        let mut held=state.permit();
        for p in &parts{held.grow(p.get_array_memory_size())?;}
        let table=concat_batches(&build.schema(),&parts)?;
        drop(parts);
        drop(material);
        if table.num_rows()>=END as usize{Err(fail("join build too large"))?;}
        let index=if let Some(keys)=op.keys{
            let mut computed=state.permit();
            let cols=columns(keys,&table,build_left,&mut computed)?;
            if membership{
                state.enter("null_aware_anti");
                if cols[0].logical_null_count()!=0 {
                    // Matching probes are FALSE and misses are UNKNOWN.
                    return;
                }
            }
            let index=NativeJoinIndex::build(&cols,keys.null_equality()==NullEquality::NullEqualsNull,&mut held)?;
            state.enter(index.method());
            Some(index)
        }else{state.enter("cross_join");None};
        let filter=op.keys.and_then(HashJoinExec::filter);
        let exists_only=matches!(build_out,Emit::Nothing) && filter.is_none();
        held.grow(table.num_rows().saturating_add(PAIRS*16))?;
        let mut seen_build=vec![false;table.num_rows()];
        let mut probe_data=pull(probe.clone(),state.clone());
        while let Some(b)=probe_data.try_next().await?{
            state.check()?;
            let mut work=state.permit();
            work.grow(b.num_rows())?;
            let mut seen_probe=vec![false;b.num_rows()];
            let heads=match (&index,op.keys) {
                (Some(idx),Some(keys))=>{
                    let cols=columns(keys,&b,!build_left,&mut work)?;
                    // NULL NOT IN (empty) is TRUE. With any subquery row
                    // it is UNKNOWN and WHERE must discard it.
                    if membership && table.num_rows()!=0
                        && let Some(nulls)=cols[0].logical_nulls() {
                        for i in nulls.iter().enumerate().filter_map(|(i,valid)|(!valid).then_some(i)){
                            seen_probe[i]=true;
                        }
                    }
                    idx.lookup(&cols,&mut work)?
                },
                _=>vec![if table.num_rows()==0{END}else{0};b.num_rows()],
            };
            let mut matches=Matches{schema:&schema,filter,pairs,build_left,build:&table,probe:&b,seen_build:&mut seen_build,seen_probe:&mut seen_probe};
            let mut ai=Vec::with_capacity(PAIRS);
            let mut bi=Vec::with_capacity(PAIRS);
            for (probe_index,mut key) in heads.into_iter().enumerate(){
                while key!=END{
                    ai.push(key);
                    bi.push(probe_index as u32);
                    if ai.len()==PAIRS{
                        state.check()?;
                        state.pairs(ai.len());
                        let mut hold=state.permit();
                        if let Some(result)=matches.flush(&ai,&bi,&mut hold)?{
                            hold.cover(result.get_array_memory_size())?;
                            yield result;
                        }
                        ai.clear();bi.clear();
                    }
                    if exists_only{break;}
                    key=if let Some(ref idx)=index{idx.next[key as usize]}
                        else if key as usize+1<table.num_rows(){key+1}else{END};
                }
            }
            if !ai.is_empty(){
                state.pairs(ai.len());
                let mut hold=state.permit();
                if let Some(result)=matches.flush(&ai,&bi,&mut hold)?{
                    hold.cover(result.get_array_memory_size())?;
                    yield result;
                }
            }
            let mut tail=state.permit();
            if let Some(result)=rest(probe_out,pairs,!build_left,&seen_probe,&b,&schema,&mut tail)?{
                tail.cover(result.get_array_memory_size())?;
                yield result;
            }
        }
        let mut tail=state.permit();
        if let Some(result)=rest(build_out,pairs,build_left,&seen_build,&table,&schema,&mut tail)?{
            tail.cover(result.get_array_memory_size())?;
            yield result;
        }
    })
}
