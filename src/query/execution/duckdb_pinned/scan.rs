//! A projection-aware scan over one statement's already authorized inventories.
//! DuckDB owns a weak slot only. No batch, URL or source goes into a global map.
use super::Request;
use crate::observability::io_trace;
use crate::query::execution::pinned_source::PinnedBatchStream;
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use duckdb::core::{DataChunkHandle, LogicalTypeHandle, LogicalTypeId};
use duckdb::vtab::{
    BindInfo, InitInfo, TableFunctionInfo, VTab, record_batch_to_duckdb_data_chunk,
    to_duckdb_logical_type_for_field,
};
use futures::{StreamExt, TryStreamExt, stream};
use std::sync::{Arc, Mutex, Weak};

pub(super) type Slot = Arc<Mutex<Weak<Request>>>;
type ScanResult<T> = Result<T, Box<dyn std::error::Error>>;

pub(super) struct Scan;
pub(super) struct Binding {
    request: Weak<Request>,
    index: usize,
}

pub(super) struct Cursor {
    projection: Vec<usize>,
    capacity: usize,
    state: Mutex<Option<Reader>>,
}

struct Reader {
    schema: SchemaRef,
    stream: PinnedBatchStream,
    batch: Option<RecordBatch>,
    offset: usize,
}

impl VTab for Scan {
    type BindData = Binding;
    type InitData = Cursor;

    fn parameters() -> Option<Vec<LogicalTypeHandle>> {
        Some(vec![LogicalTypeId::UBigint.into()])
    }

    fn supports_pushdown() -> bool {
        true
    }

    fn bind(info: &BindInfo) -> ScanResult<Binding> {
        // SAFETY: the only registration of Scan uses register_table_function_with_extra_info
        // with E = Slot. DuckDB owns that clone throughout the bind callback.
        let slot =
            unsafe { info.get_extra_info::<Slot>().as_ref() }.ok_or("missing source slot")?;
        let request = slot
            .lock()
            .map_err(|_| "invalid slot")?
            .upgrade()
            .ok_or("expired request")?;
        let param = info.get_parameter(0);
        if param.is_null() {
            return Err("missing source index".into());
        }
        let index = usize::try_from(param.to_uint64())?;
        let (_, source) = request.sources.get(index).ok_or("unbound source")?;
        for field in source.schema().fields() {
            info.add_result_column(field.name(), to_duckdb_logical_type_for_field(field)?);
        }
        Ok(Binding {
            request: Arc::downgrade(&request),
            index,
        })
    }

    fn init(info: &InitInfo) -> ScanResult<Cursor> {
        // SAFETY: this reads DuckDB's build-time vector capacity. It takes no
        // pointers. A source's batch-size hint is not an upper bound.
        let capacity = unsafe { duckdb::ffi::duckdb_vector_size() } as usize;
        if capacity == 0 {
            return Err("invalid vector capacity".into());
        }
        let projection = info
            .get_column_indices()
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<_, _>>()?;
        Ok(Cursor {
            projection,
            capacity,
            state: Mutex::new(None),
        })
    }

    fn func(info: &TableFunctionInfo<Self>, out: &mut DataChunkHandle) -> ScanResult<()> {
        let binding = info.get_bind_data();
        let request = binding.request.upgrade().ok_or("expired request")?;
        let cursor = info.get_init_data();
        let mut state = cursor.state.lock().map_err(|_| "invalid cursor")?;
        let source = &request.sources[binding.index].1;
        request.check()?;
        if state.is_none() {
            let schema = Arc::new(source.schema().project(&cursor.projection)?);
            // Each split is a whole file. Deletion offsets and field IDs
            // remain local to its pinned reader. Poll at most this many file
            // streams, all on the caller's trace. No spawned producers survive
            // LIMIT, an error or cancellation. SQL ORDER BY remains in DuckDB.
            const MAX_ACTIVE_FILES: usize = 16;
            let projection = cursor.projection.clone();
            let source = source.clone();
            let stream = stream::iter(0..source.split_count())
                .map(move |i| source.scan_splits(i..i + 1, Some(&projection), 8192))
                .try_flatten_unordered(MAX_ACTIVE_FILES)
                .boxed();
            *state = Some(Reader {
                schema,
                stream,
                batch: None,
                offset: 0,
            });
        }
        let reader = state.as_mut().ok_or("missing scan state")?;
        while reader.batch.is_none() {
            let next = async {
                loop {
                    request.check()?;
                    tokio::select! {
                        batch = reader.stream.next() => return Ok::<_,anyhow::Error>(batch.transpose()?),
                        _ = tokio::time::sleep(std::time::Duration::from_millis(20)) => {}
                    }
                }
            };
            let batch = request.runtime.block_on(async {
                match &request.trace {
                    Some(trace) => io_trace::scope_with_handle(trace.clone(), next).await,
                    None => next.await,
                }
            })?;
            let Some(batch) = batch else {
                out.set_len(0);
                return Ok(());
            };
            // The vector writer assumes equal widths and matching physical
            // types. Never pass a malformed source batch across this boundary.
            if batch.num_columns() != out.num_columns()
                || batch.schema().fields() != reader.schema.fields()
            {
                return Err("projected batch does not match binding".into());
            }
            if batch.num_rows() > 0 {
                reader.batch = Some(batch);
                reader.offset = 0;
            }
        }
        let batch = reader.batch.as_ref().ok_or("missing source batch")?;
        let len = cursor.capacity.min(batch.num_rows() - reader.offset);
        let slice = batch.slice(reader.offset, len);
        super::validate_dates(&slice)?;
        record_batch_to_duckdb_data_chunk(&slice, out)?;
        reader.offset += len;
        if reader.offset == batch.num_rows() {
            reader.batch = None;
        }
        Ok(())
    }
}
