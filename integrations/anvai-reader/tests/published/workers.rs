//! Host conformance. The graph tracks semantic progress, the pool only capacity.
use super::*;
use ctrlstep_graph::{Graph, NotReady};
use pgdatalake_core::published_reader::{ReaderAdmission, workers::ReaderWorkers};
use proximadb_execution_contracts::ExecutionOperator;
use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_secs(5);

fn available(pool: &ReaderWorkers, count: usize) {
    let deadline = Instant::now() + LIMIT;
    while pool.available() != count {
        assert!(
            Instant::now() < deadline,
            "worker leak or failed registration"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn host(width: usize, test: impl FnOnce(&ReaderWorkers)) {
    thread::scope(|scope| {
        let pool = ReaderWorkers::default();
        // Close even if an assertion unwinds, before scope joins its threads.
        struct Close(ReaderWorkers);
        impl Drop for Close {
            fn drop(&mut self) {
                self.0.close();
            }
        }
        let _close = Close(pool.clone());
        for _ in 0..width {
            let worker = pool.clone();
            scope.spawn(move || worker.serve().unwrap());
        }
        available(&pool, width);
        test(&pool);
    });
}

#[test]
fn reserve_before_grant_or_fail_without_fallback() {
    host(1, |pool| {
        let opened = Arc::new(AtomicBool::new(false));
        let make = || {
            let seen = opened.clone();
            AnvaiReaderScan::count_rows(move |_| {
                seen.store(true, Ordering::SeqCst);
                Ok(())
            })
        };
        let reserve = AnvaiReaderScan::reserve_inputs;
        assert!(reserve(&mut [], pool).is_err());
        let mut sources = [make(), make()];
        assert!(reserve(&mut sources, pool).is_err());
        assert_eq!(pool.available(), 1);
        reserve(&mut sources[..1], pool).unwrap();
        assert_eq!(pool.available(), 0);
        drop(sources);
        assert_eq!(pool.available(), 1);
        let mut input = [make()];
        reserve(&mut input, pool).unwrap();
        pool.close();
        let mut stream = block_on(input[0].execute(stream::empty().boxed())).unwrap();
        assert!(block_on(stream.try_next()).is_err());
        assert!(block_on(stream.next()).is_none());
        assert!(!opened.load(Ordering::SeqCst));
        assert!(input[0].completion().get().is_none());
    });
}

#[test]
#[ignore = "generated Iceberg fixture"]
fn idle_token_releases_worker_without_another_pull() {
    host(1, |pool| {
        let admission = ReaderAdmission::new(1, 1, 1 << 20);
        let (send, recv) = mpsc::channel();
        let (scan, _) = source_after(
            move |t| {
                send.send(t.clone()).unwrap();
                true
            },
            Projection::Enrolled,
            false,
            false,
            1,
            None,
            || {},
        );
        let mut inputs = [scan.with_reader_admission(&admission)];
        AnvaiReaderScan::reserve_inputs(&mut inputs, pool).unwrap();
        let mut stream = block_on(inputs[0].execute(stream::empty().boxed())).unwrap();
        let batch = block_on(stream.try_next()).unwrap().unwrap();
        assert_eq!(pool.available(), 0);
        assert_eq!(admission.active_streams(), 1);
        recv.recv_timeout(LIMIT).unwrap().cancel();
        available(pool, 1);
        assert_eq!(admission.active_streams(), 0);
        assert!(admission.retained_bytes() > 0);
        drop(batch);
        assert_eq!(admission.retained_bytes(), 0);
        assert!(block_on(stream.try_next()).is_err());
        assert!(block_on(stream.next()).is_none());
        assert!(inputs[0].completion().get().is_none());
    });
}

#[test]
#[ignore = "generated Iceberg fixture"]
fn two_live_scans_release_join_only_at_both_consumer_eofs() {
    host(2, |pool| {
        let graph =
            Graph::compile(&[("join", vec!["a", "b"]), ("a", vec![]), ("b", vec![])]).unwrap();
        let mut frontier = graph.into_frontier();
        let make = || source_after(|_| true, Projection::Enrolled, false, false, 1, None, || {});
        let (a, mut expected) = make();
        let (b, _) = make();
        expected.sort();
        let mut inputs = [a, b];
        AnvaiReaderScan::reserve_inputs(&mut inputs, pool).unwrap();
        let mut streams = inputs
            .each_ref()
            .map(|op| block_on(op.execute(stream::empty().boxed())).unwrap());
        let first = streams
            .each_mut()
            .map(|stream| block_on(stream.try_next()).unwrap().unwrap());
        assert_eq!(pool.available(), 0);
        for (i, (mut stream, batch)) in streams.into_iter().zip(first).enumerate() {
            let mut rows = Vec::new();
            let mut next = Some(batch);
            while let Some(batch) = next {
                rows.extend(
                    batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .iter(),
                );
                drop(batch);
                assert!(inputs[i].completion().get().is_none());
                assert_eq!(frontier.succeed(0), Err(NotReady { node: 0 }));
                next = block_on(stream.try_next()).unwrap();
            }
            rows.sort();
            assert_eq!(rows, expected);
            assert!(inputs[i].completion().get().is_some());
            let released = frontier.succeed(i + 1).unwrap();
            if i == 0 {
                assert!(released.is_empty());
            } else {
                assert_eq!(released, [0]);
            }
        }
        available(pool, 2);
    });
}

#[test]
fn already_bound_or_spent_input_cannot_consume_a_second_group() {
    host(2, |pool| {
        let mut inputs = [AnvaiReaderScan::count_rows(|_| Ok(()))];
        AnvaiReaderScan::reserve_inputs(&mut inputs, pool).unwrap();
        assert!(AnvaiReaderScan::reserve_inputs(&mut inputs, pool).is_err());
        assert_eq!(pool.available(), 1);
        let cursor = block_on(inputs[0].execute(stream::empty().boxed())).unwrap();
        assert!(AnvaiReaderScan::reserve_inputs(&mut inputs, pool).is_err());
        drop(cursor);
        assert_eq!(pool.available(), 2);
    });
}

#[test]
fn opener_unwind_is_an_error_and_the_worker_survives() {
    host(1, |pool| {
        for panic in [true, false] {
            let opened = Arc::new(AtomicBool::new(false));
            let mark = opened.clone();
            let mut scans = [AnvaiReaderScan::count_rows(move |_| {
                mark.store(true, Ordering::SeqCst);
                if panic {
                    panic!("worker probe");
                }
                // Returning without serving a read cannot prove an empty table.
                Ok(())
            })];
            AnvaiReaderScan::reserve_inputs(&mut scans, pool).unwrap();
            let mut cursor = block_on(scans[0].execute(stream::empty().boxed())).unwrap();
            assert!(block_on(cursor.try_next()).is_err());
            assert!(block_on(cursor.next()).is_none());
            assert!(scans[0].completion().get().is_none());
            assert!(opened.load(Ordering::SeqCst));
            available(pool, 1);
        }
    });
}
