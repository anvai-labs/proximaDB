// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! # Native morsel scheduler (TD-OLAP-12, ADR-054 Phase 4.0)
//!
//! Parallelizes a native `Pipeline` by splitting its SOURCE operator into
//! row-group lanes ([`ExecutionOperator::split_parallel`]), decoding the lanes
//! **concurrently** on the Tokio pool, and fanning their output into the (serial)
//! downstream operators. The measured motivation (TD-OLAP-4 shadow): native's
//! ungrouped-aggregate loss vs DataFusion/DuckDB is *purely* single-threaded
//! execution — DataFusion partitions across `target_partitions`, DuckDB is
//! morsel-driven. This fans the dominant cost (parquet decode) across cores.
//!
//! Phase 4.0 scope (this file): parallelize the **source decode**; the downstream
//! operators (filter/project/aggregate) run serially over the merged stream. That
//! closes the decode-bound gap without partial/final aggregation. NUMA pinning is
//! Phase 4.1 (NUMA binding — not built here; will get its own registered gate when it lands). Gated
//! `PROXIMADB_NATIVE_MORSEL` (default OFF); a non-splittable source → serial, so
//! the scheduler is additive and never a correctness dependency.

use async_trait::async_trait;
use futures::{SinkExt, StreamExt, stream};
use proximadb_execution_contracts::{BatchStream, ExecutionError, MorselScheduler, Pipeline};
use tokio::task::JoinSet;

/// Default worker count: `available_parallelism() - 2` (headroom, matching the
/// repo's build-jobs discipline), floored at 1.
fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(1)
}

/// Tokio-task morsel scheduler (Phase 4.0). No dedicated/pinned threads — one
/// Tokio task per lane on the ambient runtime.
#[derive(Debug)]
pub(crate) struct TokioMorselScheduler {
    workers: usize,
}

impl TokioMorselScheduler {
    pub(crate) fn new() -> Self {
        Self {
            workers: default_workers(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_workers(workers: usize) -> Self {
        Self {
            workers: workers.max(1),
        }
    }
}

#[async_trait]
impl MorselScheduler for TokioMorselScheduler {
    async fn schedule(
        &self,
        pipeline: &Pipeline,
        input: BatchStream,
    ) -> Result<BatchStream, ExecutionError> {
        // Ask the source to split into lanes. If it declines (not a parallel source,
        // or `workers <= 1`), fall back to serial `Pipeline::execute` — correct,
        // just single-threaded.
        let lanes = pipeline
            .operators
            .first()
            .and_then(|src| src.split_parallel(self.workers));
        let Some(lanes) = lanes else {
            return pipeline.execute(input).await;
        };

        // Keep data bounded and report open/pull failures through the task result.
        let (tx, rx) = futures::channel::mpsc::channel(self.workers.saturating_mul(2).max(2));
        let mut workers = JoinSet::<Result<(), ExecutionError>>::new();
        for lane in lanes {
            let mut tx = tx.clone();
            workers.spawn(async move {
                let mut source = lane.execute(stream::empty().boxed()).await?;
                while let Some(batch) = source.next().await {
                    if tx.send(batch?).await.is_err() {
                        break;
                    }
                }
                Ok(())
            });
        }
        drop(tx);

        // Dropping this stream or returning an error drops the JoinSet and requests
        // cancellation even for lanes stalled before their next send.
        // EOF requires both a drained channel and successful joins for all lanes.
        let mut stream: BatchStream =
            stream::try_unfold((rx, workers), |(mut rx, mut workers)| async move {
                loop {
                    tokio::select! {
                        biased;
                        Some(result) = workers.join_next() => {
                            result.map_err(|_| ExecutionError::Execution(
                                "morsel worker terminated unexpectedly".into()
                            ))??;
                        }
                        Some(batch) = rx.next() => return Ok(Some((batch, (rx, workers)))),
                        else => return Ok(None),
                    }
                }
            })
            .boxed();
        for op in &pipeline.operators[1..] {
            stream = op.execute(stream).await?;
        }
        Ok(stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use async_trait::async_trait;
    use proximadb_execution_contracts::ExecutionOperator;
    use std::sync::Arc;
    use tokio::sync::Notify;

    /// A test source that emits `parts` disjoint single-value batches and splits
    /// round-robin across lanes — lets us assert union-of-lanes == serial output.
    #[derive(Debug, Clone)]
    struct FakeSource {
        values: Vec<i64>,
        lane: Option<(usize, usize)>,
        schema: Arc<Schema>,
    }
    impl FakeSource {
        fn new(values: Vec<i64>) -> Self {
            Self {
                values,
                lane: None,
                schema: Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)])),
            }
        }
    }
    #[async_trait]
    impl ExecutionOperator for FakeSource {
        fn output_schema(&self) -> arrow_schema::SchemaRef {
            self.schema.clone()
        }
        fn split_parallel(&self, n: usize) -> Option<Vec<Box<dyn ExecutionOperator>>> {
            if n <= 1 {
                return None;
            }
            Some(
                (0..n)
                    .map(|i| {
                        Box::new(FakeSource {
                            values: self.values.clone(),
                            lane: Some((i, n)),
                            schema: self.schema.clone(),
                        }) as Box<dyn ExecutionOperator>
                    })
                    .collect(),
            )
        }
        async fn execute(&self, _input: BatchStream) -> Result<BatchStream, ExecutionError> {
            let (lane_id, n) = self.lane.unwrap_or((0, 1));
            let mine: Vec<i64> = self
                .values
                .iter()
                .copied()
                .enumerate()
                .filter(|(i, _)| i % n == lane_id)
                .map(|(_, v)| v)
                .collect();
            let schema = self.schema.clone();
            let batches: Vec<Result<RecordBatch, ExecutionError>> = mine
                .into_iter()
                .map(move |v| {
                    RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![v]))])
                        .map_err(|e| ExecutionError::Execution(e.to_string()))
                })
                .collect();
            Ok(Box::pin(futures::stream::iter(batches)))
        }
    }

    async fn drain(mut s: BatchStream) -> Vec<i64> {
        let mut out = Vec::new();
        while let Some(b) = s.next().await {
            let b = b.unwrap();
            let a = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            out.extend(a.iter().flatten());
        }
        out.sort_unstable();
        out
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn lanes_union_equals_serial_output() {
        let src = FakeSource::new((0..100).collect());
        let pipeline = Pipeline::new(vec![Box::new(src)]);
        let empty: BatchStream = Box::pin(futures::stream::empty());
        let sched = TokioMorselScheduler::with_workers(4);
        let got = drain(sched.schedule(&pipeline, empty).await.unwrap()).await;
        assert_eq!(
            got,
            (0..100).collect::<Vec<_>>(),
            "union of 4 lanes == full"
        );
    }

    #[tokio::test]
    async fn one_worker_matches_serial_no_split() {
        // workers=1 → source declines to split → serial path, identical output.
        let src = FakeSource::new((0..10).collect());
        let pipeline = Pipeline::new(vec![Box::new(src)]);
        let empty: BatchStream = Box::pin(futures::stream::empty());
        let sched = TokioMorselScheduler::with_workers(1);
        let got = drain(sched.schedule(&pipeline, empty).await.unwrap()).await;
        assert_eq!(got, (0..10).collect::<Vec<_>>());
    }

    #[derive(Clone, Copy, Debug)]
    enum Outcome {
        Park,
        OpenError,
        PullError,
        Panic,
        PanicAfterBatch,
        Empty,
    }

    /// Hold a sibling open for cancellation checks, or finish it before checking EOF.
    #[derive(Clone, Debug)]
    struct ControlledSource {
        outcome: Outcome,
        sibling: Outcome,
        ready: Arc<Notify>,
        stopped: Arc<Notify>,
    }

    #[async_trait]
    impl ExecutionOperator for ControlledSource {
        fn output_schema(&self) -> arrow_schema::SchemaRef {
            Arc::new(Schema::empty())
        }

        fn split_parallel(&self, _: usize) -> Option<Vec<Box<dyn ExecutionOperator>>> {
            Some(vec![
                Box::new(self.clone()),
                Box::new(Self {
                    outcome: self.sibling,
                    ..self.clone()
                }),
            ])
        }

        async fn execute(&self, _: BatchStream) -> Result<BatchStream, ExecutionError> {
            if matches!(
                self.outcome,
                Outcome::OpenError | Outcome::PullError | Outcome::Panic
            ) {
                self.ready.notified().await;
            }
            match self.outcome {
                Outcome::Empty => Ok(stream::empty().boxed()),
                Outcome::PanicAfterBatch => {
                    let release = self.ready.clone();
                    let batch = RecordBatch::new_empty(self.output_schema());
                    Ok(stream::iter([Ok(batch)])
                        .chain(stream::once(async move {
                            release.notified().await;
                            panic!("private panic payload")
                        }))
                        .boxed())
                }
                Outcome::Park => {
                    struct Signal(Arc<Notify>);
                    impl Drop for Signal {
                        fn drop(&mut self) {
                            self.0.notify_one();
                        }
                    }
                    let signal = Signal(self.stopped.clone());
                    let started = self.ready.clone();
                    Ok(stream::once(async move {
                        let _guard = signal;
                        started.notify_one();
                        futures::future::pending().await
                    })
                    .boxed())
                }
                Outcome::OpenError => Err(ExecutionError::Schema("open".into())),
                Outcome::PullError => {
                    Ok(stream::iter([Err(ExecutionError::Schema("pull".into()))]).boxed())
                }
                Outcome::Panic => Ok(stream::once(async { panic!("injected lane panic") }).boxed()),
            }
        }
    }

    async fn controlled(outcome: Outcome, sibling: Outcome) -> (BatchStream, ControlledSource) {
        let source = ControlledSource {
            outcome,
            sibling,
            ready: Arc::default(),
            stopped: Arc::default(),
        };
        let pipeline = Pipeline::new(vec![Box::new(source.clone())]);
        let out = TokioMorselScheduler::with_workers(2)
            .schedule(&pipeline, stream::empty().boxed())
            .await
            .unwrap();
        (out, source)
    }

    async fn within<T>(event: impl Future<Output = T>) -> T {
        tokio::time::timeout(std::time::Duration::from_secs(3), event)
            .await
            .expect("scheduler stalled")
    }

    #[tokio::test]
    async fn dropping_receiver_cancels_a_stalled_pull() {
        let (out, source) = controlled(Outcome::Park, Outcome::Empty).await;
        within(source.ready.notified()).await;
        drop(out);
        within(source.stopped.notified()).await;
    }

    #[tokio::test]
    async fn panic_after_consumed_batch_must_not_look_like_eof() {
        let (mut out, source) = controlled(Outcome::PanicAfterBatch, Outcome::Empty).await;
        within(out.next()).await.unwrap().unwrap();
        source.ready.notify_one();
        let err = within(out.next())
            .await
            .expect("unexpected EOF")
            .unwrap_err();
        assert!(
            matches!(err, ExecutionError::Execution(msg) if !msg.contains("private panic payload"))
        );
        assert!(within(out.next()).await.is_none());
    }

    #[tokio::test]
    async fn lane_failure_is_terminal_and_cancels_stalled_sibling() {
        for outcome in [Outcome::OpenError, Outcome::PullError, Outcome::Panic] {
            let (mut out, source) = controlled(outcome, Outcome::Park).await;
            let err = within(out.next())
                .await
                .expect("unexpected EOF")
                .unwrap_err();
            match outcome {
                Outcome::OpenError => {
                    assert!(matches!(err, ExecutionError::Schema(s) if s == "open"))
                }
                Outcome::PullError => {
                    assert!(matches!(err, ExecutionError::Schema(s) if s == "pull"))
                }
                Outcome::Panic => assert!(matches!(err, ExecutionError::Execution(_))),
                _ => unreachable!(),
            }
            within(source.stopped.notified()).await;
            assert!(within(out.next()).await.is_none());
        }
    }
}
