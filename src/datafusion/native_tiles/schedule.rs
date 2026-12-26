//! Bind only complete physical regions. Keep the stream pull-driven so
//! LIMIT, cancellation and errors release every outstanding source.

pub(super) mod profile;

use super::{Limits, Output, Receipt, scan::NativeScanTile};
use arrow::compute::{filter_record_batch, take};
use arrow_array::{Array, BooleanArray, RecordBatch, RecordBatchOptions, UInt32Array};
use datafusion::error::{DataFusionError as Error, Result};
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, WindowExpr,
    aggregates::AggregateExec,
    coalesce_partitions::CoalescePartitionsExec,
    empty::EmptyExec,
    filter::FilterExec,
    joins::{CrossJoinExec, HashJoinExec},
    limit::{GlobalLimitExec, LocalLimitExec},
    projection::ProjectionExec,
    scalar_subquery::ScalarSubqueryExec,
    sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
    union::UnionExec,
    windows::{BoundedWindowAggExec, WindowAggExec},
};
use futures::{
    TryStreamExt,
    stream::{self, BoxStream},
};
use parking_lot::Mutex;
use proximadb_execution_contracts::ScanFilterBinding;
use std::sync::Arc;

pub(super) type Plan = Arc<dyn ExecutionPlan>;
pub(super) type Stream = BoxStream<'static, Result<RecordBatch>>;

pub(super) fn fail(reason: impl Into<String>) -> Error {
    Error::Execution(reason.into())
}

struct Usage {
    receipt: Receipt,
    reserved: usize,
}
pub(super) struct State {
    attempt: Option<uuid::Uuid>,
    pub limits: Limits,
    usage: Mutex<Usage>,
}

/// A permit follows each blocking region and releases on error or drop.
pub(super) struct Permit {
    state: Arc<State>,
    bytes: usize,
}

impl Permit {
    pub(super) fn cover(&mut self, bytes: usize) -> Result<()> {
        self.grow(bytes.saturating_sub(self.bytes))
    }

    /// ScalarSubqueryResults lives on the plan through statement drop.
    /// Keep the ledger debit even after the producing stream is exhausted.
    fn retain_for_statement(mut self) {
        self.bytes = 0;
    }

    pub fn grow(&mut self, bytes: usize) -> Result<()> {
        self.state.check()?;
        let mut u = self.state.usage.lock();
        let new = u
            .reserved
            .checked_add(bytes)
            .filter(|n| *n <= self.state.limits.max_bytes)
            .ok_or_else(|| Error::ResourcesExhausted("native statement memory budget".into()))?;
        self.bytes += bytes;
        u.reserved = new;
        u.receipt.peak_reserved = u.receipt.peak_reserved.max(new);
        Ok(())
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.state.usage.lock().reserved -= self.bytes;
    }
}

impl State {
    pub fn check(&self) -> Result<()> {
        if (self.limits.cancelled)() {
            return Err(super::NativeFailure::Cancelled.error());
        }
        Ok(())
    }
    pub fn permit(self: &Arc<Self>) -> Permit {
        Permit {
            state: self.clone(),
            bytes: 0,
        }
    }
    pub(super) fn enter(&self, kind: &'static str) {
        self.count_entry(kind);
    }
    fn count_entry(&self, kind: &'static str) -> usize {
        let mut usage = self.usage.lock();
        let count = usage.receipt.operators.entry(kind).or_default();
        *count += 1;
        *count
    }
    pub(super) fn pairs(&self, count: usize) {
        let mut u = self.usage.lock();
        u.receipt.candidate_pairs = u.receipt.candidate_pairs.saturating_add(count);
    }
}

/// Classification is shared by preflight and the actual dispatcher.
enum Tile<'a> {
    Empty,
    Scalar(&'a ScalarSubqueryExec),
    Window(
        &'a Plan,
        &'a [Arc<dyn WindowExpr>],
        Vec<datafusion::physical_expr::PhysicalSortExpr>,
    ),
    Join(super::join::NativeJoinTile<'a>),
    Order(
        &'a Plan,
        &'a datafusion::physical_expr::LexOrdering,
        Option<usize>,
    ),
    Limit(&'a Plan, usize, Option<usize>),
    Union(&'a [Plan]),
    Serial(&'a Plan),
    Aggregate(&'a AggregateExec),
    Read(&'a NativeScanTile),
    Filter(&'a FilterExec),
    Project(&'a ProjectionExec),
}

fn classify(plan: &Plan) -> Result<Tile<'_>> {
    if plan.downcast_ref::<EmptyExec>().is_some() {
        return Ok(Tile::Empty);
    }
    if let Some(p) = plan.downcast_ref::<ScalarSubqueryExec>() {
        return Ok(Tile::Scalar(p));
    }
    if let Some(p) = plan.downcast_ref::<WindowAggExec>() {
        return Ok(Tile::Window(
            p.input(),
            p.window_expr(),
            p.partition_by_sort_keys()?,
        ));
    }
    if let Some(p) = plan.downcast_ref::<BoundedWindowAggExec>() {
        return Ok(Tile::Window(
            p.input(),
            p.window_expr(),
            p.partition_by_sort_keys()?,
        ));
    }
    if let Some(p) = plan.downcast_ref::<HashJoinExec>()
        && !p.contains_projection()
    {
        super::join::validate_membership(p)?;
        return Ok(Tile::Join(super::join::NativeJoinTile {
            left: p.left(),
            right: p.right(),
            keys: Some(p),
        }));
    }
    if let Some(p) = plan.downcast_ref::<CrossJoinExec>() {
        return Ok(Tile::Join(super::join::NativeJoinTile {
            left: p.left(),
            right: p.right(),
            keys: None,
        }));
    }
    if let Some(p) = plan.downcast_ref::<SortExec>() {
        return Ok(Tile::Order(p.input(), p.expr(), p.fetch()));
    }
    if let Some(p) = plan.downcast_ref::<SortPreservingMergeExec>() {
        return Ok(Tile::Order(p.input(), p.expr(), p.fetch()));
    }
    if let Some(p) = plan.downcast_ref::<GlobalLimitExec>() {
        return Ok(Tile::Limit(p.input(), p.skip(), p.fetch()));
    }
    if let Some(p) = plan.downcast_ref::<LocalLimitExec>()
        && p.input().properties().partitioning.partition_count() == 1
    {
        return Ok(Tile::Limit(p.input(), 0, Some(p.fetch())));
    }
    if let Some(p) = plan.downcast_ref::<UnionExec>() {
        return Ok(Tile::Union(p.inputs()));
    }
    if let Some(p) = plan.downcast_ref::<CoalescePartitionsExec>() {
        return Ok(Tile::Serial(p.input()));
    }
    if let Some(p) = plan.downcast_ref::<AggregateExec>() {
        return Ok(Tile::Aggregate(p));
    }
    if let Some(p) = plan.downcast_ref::<NativeScanTile>() {
        return Ok(Tile::Read(p));
    }
    if let Some(p) = plan.downcast_ref::<FilterExec>()
        && p.projection().is_none()
        && plan.fetch().is_none()
    {
        return Ok(Tile::Filter(p));
    }
    if let Some(p) = plan.downcast_ref::<ProjectionExec>() {
        return Ok(Tile::Project(p));
    }
    Err(Error::NotImplemented(format!(
        "native tile for {}",
        plan.name()
    )))
}

pub(super) fn validate(plan: &Plan) -> Result<()> {
    let mut pending = vec![plan];
    while let Some(next) = pending.pop() {
        classify(next)?;
        pending.extend(next.children());
    }
    Ok(())
}

pub(super) fn batch(
    schema: arrow_schema::SchemaRef,
    columns: Vec<arrow_array::ArrayRef>,
    len: usize,
) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(len)),
    )?)
}

/// A stream source can enforce a single outstanding batch. A blocking
/// consumer must copy any input it keeps before requesting another.
pub(super) fn detach(input: &RecordBatch, hold: &mut Permit) -> Result<RecordBatch> {
    let n = u32::try_from(input.num_rows()).map_err(|_| fail("native input too large"))?;
    hold.grow(input.get_array_memory_size())?;
    let indices = UInt32Array::from_iter_values(0..n);
    let columns = input
        .columns()
        .iter()
        .map(|c| take(c, &indices, None))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    batch(input.schema(), columns, input.num_rows())
}

// PostgreSQL groups all NaNs together, regardless of sign or payload.
// Normalize them on ingress so comparison, window and set keys agree.
// Signed zeros retain their sign for arithmetic and projection.
fn canonical_nan(input: RecordBatch, hold: &mut Permit) -> Result<RecordBatch> {
    use arrow_array::{Float32Array, Float64Array};
    let mut columns = None;
    for (i, v) in input.columns().iter().enumerate() {
        macro_rules! canonical {
            ($array:ty,$t:ty,$dt:ty) => {
                if let Some(a) = v.as_any().downcast_ref::<$array>()
                    && a.values().iter().any(|x| x.is_nan())
                {
                    hold.grow(a.get_array_memory_size())?;
                    columns.get_or_insert_with(|| input.columns().to_vec())[i] =
                        Arc::new(a.unary::<_, $dt>(|x| if x.is_nan() { <$t>::NAN } else { x }));
                }
            };
        }
        canonical!(Float32Array, f32, arrow_array::types::Float32Type);
        canonical!(Float64Array, f64, arrow_array::types::Float64Type);
    }
    match columns {
        None => Ok(input),
        Some(cols) => batch(input.schema(), cols, input.num_rows()),
    }
}

pub(super) fn pull(plan: Plan, state: Arc<State>) -> Stream {
    Box::pin(async_stream::try_stream! {
        state.check()?;
        let schema=plan.schema();
        match classify(&plan)? {
            // Constant predicates and LIMIT 0 can remove a whole subtree.
            // Keep the plan schema and let global aggregates finalize it.
            Tile::Empty=>state.enter("empty"),
            Tile::Window(input,functions,order)=>{
                state.enter("window");
                let data=pull(input.clone(),state.clone());
                let output=super::window::window(&input.schema(),schema,data,&order,functions,&state).await?;
                if output.num_rows()!=0{
                    let mut hold=state.permit();
                    hold.grow(output.get_array_memory_size())?;
                    yield output;
                }
            }
            Tile::Scalar(op)=>{
                use datafusion::scalar::ScalarValue;
                state.enter("scalar_subquery");
                for sq in op.subqueries(){
                    let shape=sq.plan.schema();
                    if shape.fields().len()!=1{Err(fail("scalar subquery must return one column"))?;}
                    let mut value=None;
                    let mut slot=state.permit();
                    let mut data=pull(sq.plan.clone(),state.clone());
                    while let Some(b)=data.try_next().await?{
                        if b.num_rows()==0{continue;}
                        if value.is_some()||b.num_rows()>1{Err(super::NativeFailure::Cardinality.error())?;}
                        slot.grow(super::budget::selected(b.column(0),&UInt32Array::from(vec![0])))?;
                        value=Some(ScalarValue::try_from_array(b.column(0),0)?);
                    }
                    let scalar=match value{
                        Some(v)=>v,
                        None=>ScalarValue::try_from(shape.field(0).data_type())?,
                    };
                    slot.cover(scalar.size())?;
                    op.results().set(sq.index,scalar)?;
                    slot.retain_for_statement();
                }
                let mut data=pull(op.input().clone(),state.clone());
                while let Some(b)=data.try_next().await?{yield b;}
            }
            Tile::Join(op)=>{
                let mut joined=super::join::run(op,state.clone(),schema.clone());
                // The template can advertise preserved probe order. Build
                // side selection and deferred outer rows invalidate that
                // assumption. Restore it before a window, limit or client
                // can observe a different order.
                if let Some(keys)=plan.output_ordering(){
                    state.enter("restore_join_order");
                    let b=super::order::sorted(joined,&state,schema,keys,None).await?;
                    if b.num_rows()!=0{
                        let mut hold=state.permit();
                        hold.grow(b.get_array_memory_size())?;
                        yield b;
                    }
                }else{
                    while let Some(b)=joined.try_next().await?{yield b;}
                }
            }
            Tile::Serial(child)=>{
                state.enter("serial");
                let mut data=pull(child.clone(),state.clone());
                while let Some(b)=data.try_next().await?{yield b;}
            }
            Tile::Union(children)=>{
                state.enter("union_all");
                for child in children{
                    let mut data=pull(child.clone(),state.clone());
                    while let Some(b)=data.try_next().await?{
                        yield batch(schema.clone(),b.columns().to_vec(),b.num_rows())?;
                    }
                }
            }
            Tile::Limit(input,mut skip,fetch)=>{
                state.enter("limit");
                let mut remaining=fetch.unwrap_or(usize::MAX);
                let mut data=pull(input.clone(),state.clone());
                while remaining!=0{
                    let Some(b)=data.try_next().await? else {break};
                    if skip>=b.num_rows(){skip-=b.num_rows(); continue;}
                    let len=(b.num_rows()-skip).min(remaining);
                    yield b.slice(skip,len);
                    remaining-=len;
                    skip=0;
                }
            }
            Tile::Order(child,keys,fetch)=>{
                state.enter(if fetch.is_some(){"top_k"}else{"sort"});
                let data=pull(child.clone(),state.clone());
                let sorted=super::order::sorted(data,&state,schema,keys,fetch).await?;
                if sorted.num_rows()!=0{
                    let mut hold=state.permit();
                    hold.grow(sorted.get_array_memory_size())?;
                    yield sorted;
                }
            }
            Tile::Aggregate(op)=>{
                state.enter(if op.group_expr().num_group_exprs()==0{"aggregate"}else{"group"});
                let input=pull(op.input().clone(),state.clone());
                let result=super::reduce::reduce(op,input,&state).await?;
                if result.num_rows()!=0{
                    let mut hold=state.permit();
                    hold.grow(result.get_array_memory_size())?;
                    yield result;
                }
            }
            Tile::Read(op)=>{
                let opening = state.count_entry("scan");
                let execution = state.attempt.map(|attempt_id| super::ScanExecution { attempt_id, opening });
                let source=op.input.scan_scoped(op.request.clone(), execution).map_err(fail)?;
                if source.output_schema()!=op.request.transport{
                    Err(fail("reader returned a different transport schema"))?;
                }
                let binding=source.scan_filter_binding();
                let offered=op.request.pruning.is_some();
                if !offered && binding!=ScanFilterBinding::Unreported {
                    Err(fail("reader reported an unsolicited scan filter"))?;
                }
                let mut data=source.execute(Box::pin(stream::empty())).await.map_err(|e|fail(e.to_string()))?;
                {
                    let mut usage=state.usage.lock();
                    let r=&mut usage.receipt;
                    r.scans+=1;
                    if offered {
                        r.hinted_scans+=1;
                        match binding {
                            ScanFilterBinding::Bound=>r.filter_bindings.bound+=1,
                            ScanFilterBinding::Declined=>r.filter_bindings.declined+=1,
                            ScanFilterBinding::Unreported=>r.filter_bindings.unreported+=1,
                        }
                    }
                    r.fields+=op.request.projection.len();
                }
                loop{
                    state.check()?;
                    let Some(b)=data.try_next().await.map_err(|e|fail(e.to_string()))? else {break};
                    state.check()?;
                    if b.schema()!=op.request.transport{Err(fail("reader batch schema changed"))?;}
                    {
                        let mut usage=state.usage.lock();
                        usage.receipt.rows_read+=b.num_rows();
                        usage.receipt.delivered_arrow_bytes+=b.get_array_memory_size();
                    }
                    if b.num_rows()!=0{
                        if schema.fields().is_empty(){yield batch(schema.clone(),vec![],b.num_rows())?;}
                        else {
                            let mut hold=state.permit();
                            yield canonical_nan(b,&mut hold)?;
                        }
                    }
                }
            }
            Tile::Filter(op)=>{
                state.enter("filter");
                let mut data=pull(op.input().clone(),state.clone());
                while let Some(b)=data.try_next().await?{
                    state.check()?;
                    let mut hold=state.permit();
                    super::budget::expression(op.predicate(),&b,&mut hold)?;
                    let pred=op.predicate().evaluate(&b)?.into_array(b.num_rows())?;
                    let mask=pred.as_any().downcast_ref::<BooleanArray>().ok_or_else(||fail("filter needs boolean"))?;
                    hold.grow(pred.get_array_memory_size())?;
                    if mask.true_count()==0 {continue;}
                    if mask.true_count()==b.num_rows(){yield b;continue;}
                    hold.grow(b.get_array_memory_size())?;
                    let filtered=filter_record_batch(&b,mask)?;
                    if filtered.num_rows()!=0{yield filtered;}
                }
            }
            Tile::Project(op)=>{
                state.enter("project");
                let mut data=pull(op.input().clone(),state.clone());
                while let Some(b)=data.try_next().await?{
                    state.check()?;
                    let mut hold=state.permit();
                    let mut arrays=Vec::with_capacity(op.expr().len());
                    let mut allocated=0usize;
                    for e in op.expr(){
                        super::budget::expression(&e.expr,&b,&mut hold)?;
                        let col=e.expr.evaluate(&b)?.into_array(b.num_rows())?;
                        if e.expr.downcast_ref::<datafusion::physical_expr::expressions::Column>().is_none(){
                            allocated=allocated.saturating_add(col.get_array_memory_size());
                            hold.cover(allocated)?;
                        }
                        arrays.push(col);
                    }
                    yield batch(schema.clone(),arrays,b.num_rows())?;
                }
            }
        }
    })
}

pub(super) async fn run(plan: Plan, limits: Limits, attempt: Option<uuid::Uuid>) -> Result<Output> {
    // One timer per statement, independent of scan and batch counts.
    // Dropping the losing future releases even a stalled input stream.
    let stop = limits.cancelled.clone();
    let watch = async move {
        while !stop() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        Err(super::NativeFailure::Cancelled.error())
    };
    tokio::select! {
        biased;
        result=collect(plan,limits,attempt)=>result,
        cancelled=watch=>cancelled,
    }
}

async fn collect(plan: Plan, limits: Limits, attempt: Option<uuid::Uuid>) -> Result<Output> {
    let state = Arc::new(State {
        attempt,
        limits,
        usage: Mutex::new(Usage {
            receipt: Receipt::default(),
            reserved: 0,
        }),
    });
    let mut data = pull(plan, state.clone());
    let mut hold = state.permit();
    let mut rows = 0usize;
    let mut batches = vec![];
    while let Some(b) = data.try_next().await? {
        rows = rows
            .checked_add(b.num_rows())
            .filter(|n| *n <= state.limits.max_rows)
            .ok_or_else(|| Error::ResourcesExhausted("native output row limit".into()))?;
        batches.push(detach(&b, &mut hold)?);
    }
    state.check()?;
    let receipt = state.usage.lock().receipt.clone();
    Ok(Output { receipt, batches })
}
