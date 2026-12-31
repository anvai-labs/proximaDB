//! A demand-driven source for a native ProximaDB pipeline over one enrolled
//! pgdatalake run. The host owns the assignment, grant and provider route.
//! Only the embedded reader can supply batches. No SQL or credentials are
//! accepted from an untrusted request here.
#![forbid(unsafe_code)]

#[cfg(test)]
mod completion_tests;
#[cfg(test)]
mod inventory;
mod pruning;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use futures::{StreamExt, channel::oneshot, stream};
pub use pgdatalake_core as reader;
use proximadb_execution_contracts::{
    BatchStream, ExecutionError, ExecutionOperator, ScanFilterBinding,
};
use reader::published_reader::{
    IntegerPredicate, ReadCancellation, ReaderAdmission, ReaderIoRuntime, StorageCredentials,
    VisibleReadError,
    catalog_run::CatalogRunBinding,
    run::{
        CompletedRunObservation, RecordedRun, RunAccess, RunEnrollment, RunReadLimits,
        RunReadOptions, RunStream, S3DataValidatorLimits, S3DataValidators,
    },
    s3_run::S3PublishedTable,
    workers::{ReaderCompletion, ReaderWorkers, WorkerReservation},
};
use std::{
    fmt,
    io::Read,
    sync::{Arc, Mutex, OnceLock, mpsc},
    thread,
};

/// Read-only physical evidence for one single-use source. This handle owns
/// neither an Arrow buffer nor a stream permit. Missing is distinct from
/// successful EOF with zero candidates.
#[derive(Clone)]
pub struct ScanCompletion(Arc<OnceLock<CompletedRunObservation>>);

impl ScanCompletion {
    /// Return the counts only after the consumer has pulled successful EOF.
    #[must_use]
    pub fn get(&self) -> Option<CompletedRunObservation> {
        self.0.get().copied()
    }
}

enum Delivery {
    Batch(RecordBatch),
    End(CompletedRunObservation, Option<i64>),
}

const PROJECTION_CHANGED: &str = "published projection changed";

// Defer terminal delivery until the opener and its Reader stream have
// returned. Even an error can wake a consumer that retries immediately.
enum Terminal {
    Incomplete,
    ProjectionChanged,
    Complete(CompletedRunObservation),
}

impl Terminal {
    fn reply(self, success: bool, count: Option<i64>) -> Answer {
        match self {
            Self::ProjectionChanged => Err(ExecutionError::Schema(PROJECTION_CHANGED.into())),
            Self::Complete(observation) if success => Ok(Delivery::End(observation, count)),
            _ => Err(failed()),
        }
    }
}

type Answer = Result<Delivery, ExecutionError>;
type Reply = oneshot::Sender<Answer>;
type Open = Box<dyn FnOnce(&mut NativeRun) -> Result<(), VisibleReadError> + Send>;
// Move the potentially large validator map and opener exactly once.
// Neither is shared with another attempt via a host cache owner.
struct Admission {
    workers: Option<Arc<Mutex<WorkerReservation>>>,
    open: Open,
    evidence: DataEvidence,
}

/// Enrollment policy must survive a retry even when proof recovery fails.
/// The shared reader owns grant ordering, budget checks and identity checks.
#[derive(Default)]
struct DataEvidence {
    required: Option<S3DataValidatorLimits>,
    proof: Option<S3DataValidators>,
}

impl DataEvidence {
    fn configured(&self) -> bool {
        self.required.is_some() || self.proof.is_some()
    }

    fn apply(self, mut options: RunReadOptions) -> RunReadOptions {
        if let Some(limits) = self.required {
            options = options.require_data_validators(limits);
        }
        if let Some(proof) = self.proof {
            options = options.with_data_validators(proof);
        }
        options
    }
}

fn count_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "count",
        DataType::Int64,
        false,
    )]))
}

fn add_rows(total: i64, rows: usize) -> Result<i64, VisibleReadError> {
    i64::try_from(rows)
        .ok()
        .and_then(|n| total.checked_add(n))
        .ok_or_else(|| VisibleReadError::Unsupported("visible row count exceeds Int64".into()))
}

fn failed() -> ExecutionError {
    ExecutionError::Execution("published reader declined or stopped".into())
}

/// Only host-owned retention policies survive a scan. The credential,
/// resolver, access decision and meter all belong to the fresh open.
#[derive(Clone, Default)]
struct PublishedCaches {
    ranges: Option<reader::ReaderCache>,
    inventory: Option<reader::InventoryCache>,
}

/// One physical scan per admitted run. Build a fresh source for a rescan.
/// Each stream has at most one pending pull. The host limits active scans.
pub struct AnvaiReaderScan {
    schema: SchemaRef,
    // None means no offer, Some(empty) means the complete offer was declined.
    pruning: Option<Vec<IntegerPredicate>>,
    caches: PublishedCaches,
    decode_batch_rows: reader::published_reader::DecodeBatchRows,
    window_growth: Option<reader::published_reader::ReadWindowGrowth>,
    reader_admission: Option<ReaderAdmission>,
    io_runtime: Option<ReaderIoRuntime>,
    completion: ScanCompletion,
    outstanding: usize,
    bytes: usize,
    admission: Mutex<Option<Admission>>,
}
impl fmt::Debug for AnvaiReaderScan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnvaiReaderScan").finish_non_exhaustive()
    }
}
impl AnvaiReaderScan {
    /// The trusted host calls NativeRun::local, NativeRun::s3 or NativeRun::catalog on a
    /// blocking worker. Derive the full schema from the verified enrollment,
    /// including field metadata. Empty scans have no batches to cross-check.
    pub fn new(
        schema: SchemaRef,
        max_outstanding_batches: usize,
        max_retained_bytes: usize,
        open: impl FnOnce(&mut NativeRun) -> Result<(), VisibleReadError> + Send + 'static,
    ) -> Result<Self, ExecutionError> {
        if schema.fields().is_empty() || max_outstanding_batches == 0 || max_retained_bytes == 0 {
            return Err(ExecutionError::Schema(
                "require a nonempty projection and positive retention limits".into(),
            ));
        }
        Ok(Self::source(
            schema,
            max_outstanding_batches,
            max_retained_bytes,
            Box::new(open),
        ))
    }

    /// Direct, unfiltered COUNT(*) over one run enrolled with no fields.
    /// One demand drains visible rows and returns one host-owned Int64.
    /// Filtered counts require a projected scan and the exact host residual.
    #[must_use]
    pub fn count_rows(
        open: impl FnOnce(&mut NativeRun) -> Result<(), VisibleReadError> + Send + 'static,
    ) -> Self {
        Self::source(Arc::new(Schema::empty()), 1, 0, Box::new(open))
    }

    // Only count_rows can construct an empty transport projection.
    fn counts_rows(&self) -> bool {
        self.schema.fields().is_empty()
    }

    fn source(schema: SchemaRef, outstanding: usize, bytes: usize, open: Open) -> Self {
        Self {
            schema,
            pruning: None,
            caches: PublishedCaches::default(),
            decode_batch_rows: Default::default(),
            window_growth: None,
            reader_admission: None,
            io_runtime: None,
            completion: ScanCompletion(Arc::default()),
            outstanding,
            bytes,
            admission: Mutex::new(Some(Admission {
                workers: None,
                open,
                evidence: DataEvidence::default(),
            })),
        }
    }

    /// Select a host-owned runtime for recorded storage requests. Keep
    /// synchronous opens, grants and pulls outside an entered runtime.
    #[must_use]
    pub fn with_io_runtime(mut self, host: &ReaderIoRuntime) -> Self {
        self.io_runtime = Some(host.clone());
        self
    }

    /// Atomically reserve one host worker per simultaneously live input.
    /// Call before moving the scans into pipelines. Failure leaves the slice
    /// unchanged. Drop all remaining inputs on abandonment or dispatch failure.
    /// Unused slots are returned when the last undispatched input is dropped.
    pub fn reserve_inputs(
        inputs: &mut [Self],
        workers: &ReaderWorkers,
    ) -> Result<(), ExecutionError> {
        let admissions = inputs
            .iter_mut()
            .map(|input| {
                input
                    .admission
                    .get_mut()
                    .map_err(|_| failed())?
                    .as_mut()
                    .filter(|a| a.workers.is_none())
                    .ok_or_else(failed)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let group = Arc::new(Mutex::new(
            workers
                .try_reserve(admissions.len())
                .map_err(|_| failed())?,
        ));
        for admission in admissions {
            admission.workers = Some(group.clone());
        }
        Ok(())
    }

    /// Set the physical decode target for this admitted source. A server or
    /// session can choose a different value for each newly bound scan.
    #[must_use]
    pub fn with_decode_batch_rows(
        mut self,
        rows: reader::published_reader::DecodeBatchRows,
    ) -> Self {
        self.decode_batch_rows = rows;
        self
    }

    /// Request bounded Parquet read-ahead independently of Arrow batch size.
    /// The embedded reader owns eligibility and the per-projection byte limits.
    #[must_use]
    pub fn with_read_window_growth(
        mut self,
        growth: reader::published_reader::ReadWindowGrowth,
    ) -> Self {
        self.window_growth = Some(growth);
        self
    }

    /// Share a process-local limit across recorded opens. Per-source limits
    /// and the current grant still apply, independently of any cache owner.
    #[must_use]
    pub fn with_reader_admission(mut self, owner: &ReaderAdmission) -> Self {
        self.reader_admission = Some(owner.clone());
        self
    }

    /// Keep a handle to inspect the outcome after moving the source into a pipeline.
    #[must_use]
    pub fn completion(&self) -> ScanCompletion {
        self.completion.clone()
    }

    fn evidence_mut(&mut self) -> Result<&mut DataEvidence, ExecutionError> {
        self.admission
            .get_mut()
            .map_err(|_| failed())?
            .as_mut()
            .map(|a| &mut a.evidence)
            .ok_or_else(failed)
    }

    /// Set from trusted enrollment on every attempt, independently of
    /// whether the proof was recovered. Bound decoding in the host too.
    pub fn require_data_validators(
        mut self,
        limits: S3DataValidatorLimits,
    ) -> Result<Self, ExecutionError> {
        let evidence = self.evidence_mut()?;
        if evidence.required.is_some() {
            return Err(ExecutionError::Schema(
                "duplicate published data validator policy".into(),
            ));
        }
        evidence.required = Some(limits);
        Ok(self)
    }

    /// Restore a persisted map before submitting the scan. The blocking
    /// source has a host deadline and the digest comes from the trusted
    /// winning record. Require the enrolled policy first on every attempt.
    pub fn recover_data_validators(
        mut self,
        trusted_sha256: [u8; 32],
        source: impl Read,
    ) -> Result<Self, ExecutionError> {
        let evidence = self.evidence_mut()?;
        let limits = evidence.required.ok_or_else(failed)?;
        if evidence.proof.is_some() {
            return Err(failed());
        }
        let ceiling = limits.max_sidecar_bytes();
        let read_limit = ceiling.checked_add(1).ok_or_else(failed)?;
        let mut bytes = Vec::new();
        source
            .take(read_limit as u64)
            .read_to_end(&mut bytes)
            .map_err(|_| failed())?;
        let proof = S3DataValidators::recover_sidecar(&bytes, trusted_sha256, limits)
            .map_err(|_| failed())?;
        self.with_data_validators(proof)
    }

    /// Bind the publication's independently authenticated strong validators
    /// to this attempt. Supply the full live data URI set before pruning.
    /// Both catalog paths require conditional data reads, even on bypass.
    /// This option cannot be replaced or applied to directory scans.
    pub fn with_data_validators(mut self, proof: S3DataValidators) -> Result<Self, ExecutionError> {
        let evidence = self.evidence_mut()?;
        if evidence.proof.is_some() {
            return Err(ExecutionError::Schema(
                "duplicate published data validators".into(),
            ));
        }
        evidence.proof = Some(proof);
        Ok(self)
    }

    /// Share validated catalog ranges across attempts within a single
    /// host authorization domain. Directory scans never use this handle.
    #[must_use]
    pub fn with_catalog_cache(mut self, cache: &reader::ReaderCache) -> Self {
        self.caches.ranges = Some(cache.clone());
        self
    }

    /// Reuse an unpruned inventory only after the new reader validates
    /// the pointer, list and each manifest under the current grant.
    /// Local directory scans never use an S3 inventory owner.
    #[must_use]
    pub fn with_inventory_cache(mut self, cache: &reader::InventoryCache) -> Self {
        self.caches.inventory = cache.enabled().then(|| cache.clone());
        self
    }

    /// Bind a trusted scan-level restriction in transport order. The native
    /// plan MUST keep the same exact filter. This source may return extra rows.
    /// Unsupported expressions clear any earlier hints and keep full coverage.
    #[must_use]
    pub fn with_scan_filter(mut self, filter: &proximadb_relational_types::Expr) -> Self {
        self.pruning = Some(pruning::bind(&self.schema, filter).unwrap_or_default());
        self
    }
}

/// A trusted catalog binding for one direct S3 attempt. Create a fresh
/// metered table for each attempt even when reusing a cache owner.
pub struct S3RunBinding<'a> {
    pub table: &'a S3PublishedTable,
    pub enrollment: RunEnrollment<'a>,
}

/// Restricted interface to the blocking reader. The callback cannot inject
/// arbitrary batches. Retained Arrow buffers carry the reader's reservation.
pub struct NativeRun {
    evidence: DataEvidence,
    schema: SchemaRef,
    limits: RunReadLimits,
    pruning: Vec<IntegerPredicate>,
    caches: PublishedCaches,
    decode_batch_rows: reader::published_reader::DecodeBatchRows,
    window_growth: Option<reader::published_reader::ReadWindowGrowth>,
    reader_admission: Option<ReaderAdmission>,
    io_runtime: Option<ReaderIoRuntime>,
    requests: mpsc::Receiver<Reply>,
    reply: Option<Reply>,
    served: bool,
    terminal: Terminal,
    count: Option<i64>,
}

enum ReadSource {
    #[cfg(target_os = "linux")]
    Directory,
    Rest,
    DirectS3,
}

impl NativeRun {
    pub fn limits(&self) -> RunReadLimits {
        RunReadLimits {
            max_outstanding_batches: self.limits.max_outstanding_batches,
            max_retained_bytes: self.limits.max_retained_bytes,
            cancellation: self.limits.cancellation.clone(),
        }
    }

    /// The read-window growth this attempt requests from the embedded reader.
    /// `None` inherits the reader's own default (`Budgeted` at the pinned revision).
    /// Every route applies exactly this value to the reader's options.
    #[must_use]
    pub fn read_window_growth(&self) -> Option<reader::published_reader::ReadWindowGrowth> {
        self.window_growth
    }

    // Consume the attempt before any provider work, including failed opens.
    // Route-specific resolvers only receive options admitted for that route.
    fn begin(&mut self, source: ReadSource) -> Result<RunReadOptions, VisibleReadError> {
        if std::mem::replace(&mut self.served, true) {
            return Err(VisibleReadError::Unsupported(
                "only one published run per source".into(),
            ));
        }
        self.check_demand()?;
        let catalog = match source {
            #[cfg(target_os = "linux")]
            ReadSource::Directory => false,
            ReadSource::Rest | ReadSource::DirectS3 => true,
        };
        // Even an unfiltered scan can lose every row to deletes. Validate
        // the enrolled projection at open, before any successful empty EOF.
        let mut options = self
            .limits()
            .with_integer_pruning(std::mem::take(&mut self.pruning))
            .with_expected_schema(self.schema.clone())
            .with_decode_batch_rows(self.decode_batch_rows);
        if let Some(growth) = self.read_window_growth() {
            options = options.with_read_window_growth(growth);
        }
        if let Some(runtime) = &self.io_runtime {
            options = options.with_io_runtime(runtime);
        }
        if let Some(owner) = &self.reader_admission {
            options = options.with_admission(owner);
        }
        if !catalog {
            if self.evidence.configured() {
                return Err(VisibleReadError::Unsupported(
                    "S3 data validators require an S3 catalog".into(),
                ));
            }
            return Ok(options);
        }
        options = std::mem::take(&mut self.evidence).apply(options);
        if let Some(cache) = &self.caches.ranges {
            options = options.with_reader_cache(cache);
        }
        if let Some(cache) = &self.caches.inventory {
            options = options.with_inventory_cache(cache);
        }
        Ok(options)
    }

    /// Run one direct, host-enrolled REST/S3 input. The host supplies a
    /// metered published table, scoped credentials and a live grant check.
    pub fn catalog(
        &mut self,
        binding: &CatalogRunBinding<'_>,
        assignment: RecordedRun<'_>,
        credentials: StorageCredentials,
        mut grant: impl FnMut() -> Result<RunAccess, VisibleReadError>,
    ) -> Result<(), VisibleReadError> {
        let options = self.begin(ReadSource::Rest)?;
        let opened = binding.open(assignment, credentials, options, |_| grant());
        self.serve(opened, || {})
    }

    /// Direct S3 catalog resolution. Supply the enrolled storage root,
    /// catalog identity and a distinct meter on a table for this open.
    /// The resolver is called only after the assignment and grant checks.
    /// Take the admission meter snapshot in `on_open`, before the first
    /// pull. Admission can include deletes on tables with delete files.
    pub fn s3(
        &mut self,
        binding: S3RunBinding<'_>,
        assignment: RecordedRun<'_>,
        credentials: StorageCredentials,
        grant: impl FnMut() -> Result<RunAccess, VisibleReadError>,
        resolve_metadata: impl FnOnce() -> Result<String, VisibleReadError>,
        on_open: impl FnOnce(),
    ) -> Result<(), VisibleReadError> {
        let options = self.begin(ReadSource::DirectS3)?;
        let opened = binding.table.open(
            &binding.enrollment,
            assignment,
            credentials,
            options,
            grant,
            resolve_metadata,
        );
        self.serve(opened, on_open)
    }

    /// Open a trusted directory only after checking the run and grant.
    #[cfg(target_os = "linux")]
    pub fn local(
        &mut self,
        enrollment: &reader::published_reader::run::RunEnrollment<'_>,
        assignment: RecordedRun<'_>,
        metadata_uri: &str,
        metadata_sha256: &str,
        grant: impl FnMut() -> Result<RunAccess, VisibleReadError>,
        acquire: impl FnOnce() -> Result<
            reader::published_reader::local_run::LocalPublishedTable,
            VisibleReadError,
        >,
    ) -> Result<(), VisibleReadError> {
        let options = self.begin(ReadSource::Directory)?;
        let opened = reader::published_reader::local_run::LocalRunBinding::open_with_table(
            enrollment,
            assignment,
            metadata_uri,
            metadata_sha256,
            options,
            grant,
            acquire,
        );
        self.serve(opened, || {})
    }

    fn wait_for_pull(&self) -> Option<Reply> {
        // Pool shutdown and external token cancellation need not drop the
        // consumer's sender. Bound the idle wait even with no further pulls.
        while !self.limits.cancellation.is_cancelled() {
            match self
                .requests
                .recv_timeout(std::time::Duration::from_millis(25))
            {
                Ok(reply) => return Some(reply),
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
            }
        }
        None
    }

    fn check_demand(&self) -> Result<(), VisibleReadError> {
        if self.reply.as_ref().is_none_or(Reply::is_canceled)
            || self.limits.cancellation.is_cancelled()
        {
            return Err(Self::interrupted());
        }
        Ok(())
    }

    fn interrupted() -> VisibleReadError {
        VisibleReadError::Unavailable("published scan interrupted".into())
    }

    fn deliver(&mut self, batch: RecordBatch) -> Result<(), VisibleReadError> {
        // Taking the sender is the handoff. On cancellation keep it
        // for the terminal reply after the rejected batch and stream drop.
        self.check_demand()?;
        self.reply
            .take()
            .ok_or_else(Self::interrupted)?
            .send(Ok(Delivery::Batch(batch)))
            .map_err(|_| Self::interrupted())
    }

    fn serve(
        &mut self,
        opened: Result<RunStream<'_>, VisibleReadError>,
        on_open: impl FnOnce(),
    ) -> Result<(), VisibleReadError> {
        // The pinned Reader uses BindingChanged for other failures too.
        // Only its exact projection rejection gets the same fixed host
        // diagnostic as the defensive per-batch check below.
        let mut source = opened.inspect_err(|error| {
            if matches!(error, VisibleReadError::BindingChanged(detail) if detail == PROJECTION_CHANGED)
            {
                self.terminal = Terminal::ProjectionChanged;
            }
        })?;
        on_open();
        loop {
            self.check_demand()?;
            // RunStream checks the live grant before and after each pull.
            // Drop the worker reference before send can wake the consumer.
            {
                let Some(retained) = source.next_batch()? else {
                    self.check_demand()?;
                    if let Some(observation) = source.completed_observation() {
                        self.terminal = Terminal::Complete(observation);
                    }
                    return Ok(());
                };
                let batch = retained.record_batch();
                if batch.schema() != self.schema {
                    self.terminal = Terminal::ProjectionChanged;
                    return Err(VisibleReadError::BindingChanged(PROJECTION_CHANGED.into()));
                }
                if let Some(total) = &mut self.count {
                    // No array can carry a zero-column batch's slot. Fold
                    // while the Reader wrapper owns it, then release before
                    // pulling again under the same outstanding demand.
                    *total = add_rows(*total, batch.num_rows())?;
                    continue;
                }
                let batch = batch.clone();
                drop(retained);
                self.deliver(batch)?;
            }
            self.reply = self.wait_for_pull();
        }
    }
}
type Start = Box<dyn FnOnce() -> Result<Option<ReaderCompletion<()>>, ExecutionError> + Send>;
struct Pulls {
    start: Option<Start>,
    // Dropping the handle cancels a live job. Never await finish here:
    // the reply sender may still be inside a synchronous consumer wake.
    worker: Option<ReaderCompletion<()>>,
    completion: ScanCompletion,
    sender: mpsc::SyncSender<Reply>,
    cancel: ReadCancellation,
    pending_eof: Option<CompletedRunObservation>,
}
impl Drop for Pulls {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}
#[async_trait]
impl ExecutionOperator for AnvaiReaderScan {
    fn is_blocking(&self) -> bool {
        self.counts_rows()
    }

    fn estimated_cardinality(&self) -> Option<u64> {
        self.counts_rows().then_some(1)
    }

    fn scan_filter_binding(&self) -> ScanFilterBinding {
        match self.pruning.as_deref() {
            None => ScanFilterBinding::Unreported,
            Some([]) => ScanFilterBinding::Declined,
            Some(_) => ScanFilterBinding::Bound,
        }
    }

    fn output_schema(&self) -> SchemaRef {
        if self.counts_rows() {
            count_schema()
        } else {
            Arc::clone(&self.schema)
        }
    }
    async fn execute(&self, mut input: BatchStream) -> Result<BatchStream, ExecutionError> {
        if self.counts_rows() && self.pruning.is_some() {
            return Err(ExecutionError::Schema(
                "filtered count requires a projected scan".into(),
            ));
        }
        if let Some(value) = input.next().await {
            value?;
            return Err(ExecutionError::Execution("reader must be a source".into()));
        }
        let Admission {
            open,
            evidence,
            workers,
        } = self
            .admission
            .lock()
            .map_err(|_| failed())?
            .take()
            .ok_or_else(failed)?;
        let (sender, requests) = mpsc::sync_channel(1);
        let cancel = ReadCancellation::default();
        let mut run = NativeRun {
            evidence,
            schema: self.schema.clone(),
            count: self.counts_rows().then_some(0),
            pruning: self.pruning.clone().unwrap_or_default(),
            caches: self.caches.clone(),
            requests,
            reply: None,
            served: false,
            decode_batch_rows: self.decode_batch_rows,
            window_growth: self.window_growth,
            reader_admission: self.reader_admission.clone(),
            io_runtime: self.io_runtime.clone(),
            terminal: Terminal::Incomplete,
            limits: RunReadLimits {
                max_outstanding_batches: self.outstanding,
                max_retained_bytes: self.bytes,
                cancellation: cancel.clone(),
            },
        };
        let start: Start = Box::new(move || {
            let token = run.limits.cancellation.clone();
            let job = move || {
                run.reply = run.wait_for_pull();
                if run.reply.is_none() || run.limits.cancellation.is_cancelled() {
                    return;
                }
                // Keep provider errors and routes out of operator diagnostics.
                let result = open(&mut run);
                if let Some(reply) = run.reply.take() {
                    let success = result.is_ok() && !run.limits.cancellation.is_cancelled();
                    let _ = reply.send(run.terminal.reply(success, run.count));
                }
            };
            if let Some(group) = workers {
                return group
                    .lock()
                    .map_err(|_| failed())?
                    .spawn(token, job)
                    .map(Some)
                    .map_err(|_| failed());
            }
            thread::Builder::new()
                .name("anvai-reader".into())
                .spawn(job)
                .map_err(|_| failed())?;
            Ok(None)
        });
        let output = stream::try_unfold(
            Pulls {
                sender,
                cancel,
                completion: self.completion.clone(),
                start: Some(start),
                worker: None,
                pending_eof: None,
            },
            |mut state| async move {
                let delivery = if let Some(observation) = state.pending_eof.take() {
                    Delivery::End(observation, None)
                } else {
                    if let Some(start) = state.start.take() {
                        state.worker = start()?;
                    }
                    let (tx, rx) = oneshot::channel();
                    state.sender.try_send(tx).map_err(|_| failed())?;
                    rx.await.map_err(|_| failed())??
                };
                match delivery {
                    // A projected batch was handed off at send. The worker
                    // can still own a permit until the next pull, so only
                    // a closed source can report a late terminal failure.
                    Delivery::Batch(batch) => Ok(Some((batch, state))),
                    Delivery::End(..) if state.cancel.is_cancelled() => Err(failed()),
                    Delivery::End(observation, Some(count)) => {
                        let batch = RecordBatch::try_new(
                            count_schema(),
                            vec![Arc::new(Int64Array::from(vec![count]))],
                        )
                        .map_err(|_| failed())?;
                        // The worker has closed. Only the next consumer pull
                        // confirms EOF, even if this scalar is abandoned.
                        state.pending_eof = Some(observation);
                        Ok(Some((batch, state)))
                    }
                    Delivery::End(observation, None) => {
                        // Publish on receipt, never in the worker. A dropped
                        // consumer can abandon even a successfully sent reply.
                        state.completion.0.set(observation).map_err(|_| failed())?;
                        Ok(None)
                    }
                }
            },
        );
        Ok(output.fuse().boxed())
    }
}

#[cfg(test)]
mod default_policy_tests {
    use super::*;

    /// This guards the stored field only. The physical proof that `None`
    /// resolves to the reader's default is the ignored loopback test in
    /// `tests/garage.rs`, which `tests/cache_loopback.py` runs locally.
    #[test]
    fn constructor_leaves_the_policy_unset_and_keeps_an_explicit_override() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "score",
            DataType::Int64,
            true,
        )]));
        let scan = AnvaiReaderScan::new(schema, 1, 1024, |_| unreachable!()).unwrap();
        assert_eq!(scan.window_growth, None);
        let scan = scan.with_read_window_growth(reader::published_reader::ReadWindowGrowth::Off);
        assert_eq!(
            scan.window_growth,
            Some(reader::published_reader::ReadWindowGrowth::Off)
        );
    }
}
