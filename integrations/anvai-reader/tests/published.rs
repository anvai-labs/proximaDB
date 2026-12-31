#![cfg(target_os = "linux")]
#[path = "published/workers.rs"]
mod workers;
use arrow_array::Int64Array;
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, TryStreamExt, executor::block_on, stream};
use pgdatalake_core::{
    catalog::run_input::{RunRecord, RunRequest},
    published_reader::{
        VisibleReadError,
        local_run::LocalPublishedTable,
        run::{RecordedRun, RunAccess, RunEnrollment},
    },
};
use proximadb_anvai_reader::AnvaiReaderScan;
use proximadb_execution_contracts::Pipeline;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(serde::Deserialize)]
struct Fixture {
    request: String,
    record: String,
    metadata_uri: String,
    metadata_sha256: String,
    table_uuid: uuid::Uuid,
    published_root: String,
    expected: Vec<Option<i64>>,
}
fn native(
    permit: Arc<AtomicBool>,
    wrong_schema: bool,
    changed_generation: bool,
    fail_close: bool,
    slots: usize,
    finished: Option<std::sync::mpsc::Sender<bool>>,
) -> (Pipeline, Vec<Option<i64>>) {
    let (op, expected) = source(
        permit,
        if wrong_schema {
            Projection::Stale
        } else {
            Projection::Enrolled
        },
        changed_generation,
        fail_close,
        slots,
        finished,
    );
    (Pipeline::new(vec![Box::new(op)]), expected)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    Enrolled,
    Batches,
    Count,
    WrongCount,
    Pair,
    Stale,
    Extra,
}
fn source(
    permit: Arc<AtomicBool>,
    projection: Projection,
    changed_generation: bool,
    fail_close: bool,
    slots: usize,
    finished: Option<std::sync::mpsc::Sender<bool>>,
) -> (AnvaiReaderScan, Vec<Option<i64>>) {
    source_after(
        move |_| permit.load(Ordering::Acquire),
        projection,
        changed_generation,
        fail_close,
        slots,
        finished,
        || {},
    )
}

fn source_after(
    mut grant: impl FnMut(&pgdatalake_core::published_reader::ReadCancellation) -> bool + Send + 'static,
    projection: Projection,
    changed_generation: bool,
    fail_close: bool,
    slots: usize,
    finished: Option<std::sync::mpsc::Sender<bool>>,
    before_open: impl FnOnce() + Send + 'static,
) -> (AnvaiReaderScan, Vec<Option<i64>>) {
    let dir = PathBuf::from(std::env::var_os("NATIVE_READER_FIXTURE").unwrap());
    let dir = if projection == Projection::Batches {
        dir.join("batches")
    } else {
        dir
    };
    let assignment = match projection {
        Projection::Count => "count.json",
        Projection::Pair => "pair.json",
        _ => "enrollment.json",
    };
    let cfg: Fixture =
        serde_json::from_slice(&std::fs::read(dir.join(assignment)).unwrap()).unwrap();
    let field = Field::new(
        if projection == Projection::Stale {
            "old_score"
        } else {
            "score"
        },
        DataType::Int64,
        true,
    )
    .with_metadata(std::collections::HashMap::from([(
        "PARQUET:field_id".to_owned(),
        "7".to_owned(),
    )]));
    let mut fields = vec![field];
    if projection == Projection::Extra {
        fields.push(Field::new("extra", DataType::Int64, true).with_metadata(
            std::collections::HashMap::from([("PARQUET:field_id".into(), "11".into())]),
        ));
    }
    if projection == Projection::Pair {
        fields.push(
            Field::new("customer_key", DataType::Utf8, false).with_metadata(
                std::collections::HashMap::from([("PARQUET:field_id".into(), "11".into())]),
            ),
        );
    }
    let expected = cfg.expected;
    let open = move |sink: &mut proximadb_anvai_reader::NativeRun| {
        before_open();
        let cancellation = sink.limits().cancellation;
        let request = RunRequest::decode(cfg.request.as_bytes()).unwrap();
        let record = RunRecord::decode(cfg.record.as_bytes()).unwrap();
        let grants = std::cell::Cell::new(0);
        let opens = std::cell::Cell::new(0);
        let mut read = || {
            sink.local(
                &RunEnrollment {
                    installation: "trial",
                    authority: "warehouse",
                    profile: "linux-local",
                    binding_id: "orders",
                    generation: 1,
                    reference: "main",
                    table_uuid: cfg.table_uuid,
                },
                RecordedRun {
                    request: &request,
                    record: &record,
                    run_id: "job",
                    alias: "orders",
                },
                &cfg.metadata_uri,
                &cfg.metadata_sha256,
                || {
                    grants.set(grants.get() + 1);
                    if grant(&cancellation) {
                        Ok(RunAccess::Direct {
                            generation: if changed_generation { 2 } else { 1 },
                        })
                    } else {
                        Err(VisibleReadError::PermissionDenied("test revoked".into()))
                    }
                },
                || {
                    opens.set(opens.get() + 1);
                    LocalPublishedTable::new(
                        std::fs::File::open(&dir).unwrap(),
                        cfg.published_root.clone(),
                    )
                },
            )
        };
        let result = read();
        if let Some(done) = finished {
            let _ = done.send(result.is_ok());
            let previous = (grants.get(), opens.get());
            assert!(read().is_err());
            assert_eq!(previous, (grants.get(), opens.get()));
            let _ = done.send(true);
        }
        result?;
        if fail_close {
            return Err(VisibleReadError::PermissionDenied("final check".into()));
        }
        Ok(())
    };
    let operator = match projection {
        Projection::Count | Projection::WrongCount => AnvaiReaderScan::count_rows(open),
        _ => AnvaiReaderScan::new(Arc::new(Schema::new(fields)), slots, 1 << 20, open).unwrap(),
    };
    (operator, expected)
}
#[test]
#[ignore = "run python3 tests/fixture.py <pgdatalake-checkout>"]
fn native_pipeline_applies_iceberg_projection_and_deletes() {
    let (pipe, mut expected) = native(
        Arc::new(AtomicBool::new(true)),
        false,
        false,
        false,
        8,
        None,
    );
    let mut rows = vec![];
    block_on(async {
        let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
        while let Some(b) = out.try_next().await.unwrap() {
            rows.extend(
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .iter(),
            );
        }
    });
    rows.sort();
    expected.sort();
    assert!(!rows.is_empty());
    assert_eq!(rows, expected);
    println!("eligible score rows {rows:?}");
}
#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn native_pipeline_checks_live_grant_per_pull_and_discards_on_loss() {
    let flag = Arc::new(AtomicBool::new(true));
    let (pipe, _) = native(flag.clone(), false, false, false, 8, None);
    block_on(async {
        let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
        assert!(out.try_next().await.unwrap().is_some());
        flag.store(false, Ordering::Release);
        assert!(out.try_next().await.is_err());
        assert!(out.next().await.is_none());
    })
}
#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn native_pipeline_rejects_schema_and_generation_changes() {
    use proximadb_execution_contracts::ExecutionError;

    // Also run on the all-deleted generation. No batch can expose stale
    // metadata there, and only the enrolled projection may certify EOF.
    block_on(async {
        for (projection, changed_generation) in [
            (Projection::Enrolled, false),
            (Projection::Stale, false),
            (Projection::Extra, false),
            (Projection::Enrolled, true),
            (Projection::Stale, true),
        ] {
            let (op, expected) = source(
                Arc::new(AtomicBool::new(true)),
                projection,
                changed_generation,
                false,
                1,
                None,
            );
            let completion = op.completion();
            let pipe = Pipeline::new(vec![Box::new(op)]);
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            if changed_generation {
                assert!(matches!(
                    out.try_next().await,
                    Err(ExecutionError::Execution(_))
                ));
            } else if projection != Projection::Enrolled {
                assert!(matches!(
                    out.try_next().await,
                    Err(ExecutionError::Schema(detail)) if detail == "published projection changed"
                ));
            } else {
                let mut rows = 0;
                while let Some(batch) = out.try_next().await.unwrap() {
                    rows += batch.num_rows();
                }
                assert_eq!(rows, expected.len());
                assert!(completion.get().is_some());
                continue;
            }
            assert!(out.next().await.is_none());
            assert!(completion.get().is_none());
        }
    });
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn worker_releases_its_charges_before_waking_the_consumer() {
    use proximadb_execution_contracts::ExecutionError;
    use std::{
        sync::mpsc,
        task::{Context, Wake, Waker},
        time::Duration,
    };

    // Pause the sender inside wake until the consumer accepts or drops
    // its reply and another source has acquired the same capacity.
    struct HoldWake(mpsc::Sender<()>, mpsc::SyncSender<()>);
    impl Wake for HoldWake {
        fn wake(self: Arc<Self>) {
            self.0.send(()).unwrap();
            let _ = self.1.send(());
        }
    }
    for (projection, slots, cancel_queued) in [
        (Projection::Stale, 1, false),
        (Projection::Enrolled, 2, false),
        (Projection::Enrolled, 1, true),
    ] {
        let owner = pgdatalake_core::published_reader::ReaderAdmission::new(slots, 1, 1 << 20);
        let (start, wait) = mpsc::channel();
        let (tokens, token) = mpsc::channel();
        let (op, _) = source_after(
            move |t| {
                tokens.send(t.clone()).unwrap();
                true
            },
            projection,
            false,
            false,
            1,
            None,
            move || wait.recv_timeout(Duration::from_secs(5)).unwrap(),
        );
        let completion = op.completion();
        let pipe = Pipeline::new(vec![Box::new(op.with_reader_admission(&owner))]);
        let mut cursor = block_on(pipe.execute(stream::empty().boxed())).unwrap();
        let (tx, notified) = mpsc::channel();
        let (hold, release) = mpsc::sync_channel(0);
        let waker = Waker::from(Arc::new(HoldWake(tx, hold)));
        assert!(
            cursor
                .as_mut()
                .poll_next(&mut Context::from_waker(&waker))
                .is_pending()
        );
        start.send(()).unwrap();
        notified.recv_timeout(Duration::from_secs(5)).unwrap();
        if cancel_queued {
            token.recv_timeout(Duration::from_secs(5)).unwrap().cancel();
        }
        let result = block_on(cursor.try_next());
        if projection == Projection::Stale {
            assert!(matches!(result, Err(ExecutionError::Schema(_))));
            assert_eq!(owner.active_streams(), 0);
        } else {
            drop(result.unwrap().unwrap());
            assert_eq!(owner.active_streams(), 1);
        }
        if cancel_queued {
            // The batch was handed off before cancellation. The next pull
            // must observe the failure only after the worker releases its permit.
            release.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(block_on(cursor.try_next()).is_err());
            assert_eq!(owner.active_streams(), 0);
        }
        assert!(completion.get().is_none());
        assert_eq!(owner.retained_batches(), 0);
        assert_eq!(owner.retained_bytes(), 0);
        let (next, _) = source(
            Arc::new(AtomicBool::new(true)),
            Projection::Enrolled,
            false,
            false,
            1,
            None,
        );
        let retry = Pipeline::new(vec![Box::new(next.with_reader_admission(&owner))]);
        let mut out = block_on(retry.execute(stream::empty().boxed())).unwrap();
        assert!(block_on(out.try_next()).unwrap().is_some());
        if !cancel_queued {
            release.recv_timeout(Duration::from_secs(5)).unwrap();
        }
    }
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn host_failure_after_last_batch_never_reports_success() {
    let (op, _) = source(
        Arc::new(AtomicBool::new(true)),
        Projection::Enrolled,
        false,
        true,
        8,
        None,
    );
    let completion = op.completion();
    let pipe = Pipeline::new(vec![Box::new(op)]);
    block_on(async {
        let out = pipe.execute(stream::empty().boxed()).await.unwrap();
        assert!(out.try_collect::<Vec<_>>().await.is_err());
        assert!(completion.get().is_none());
    });
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn retained_column_keeps_the_readers_slot_and_release_allows_next_pull() {
    for retain in [true, false] {
        let (pipe, _) = native(
            Arc::new(AtomicBool::new(true)),
            false,
            false,
            false,
            1,
            None,
        );
        block_on(async {
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            let held = out.try_next().await.unwrap().unwrap().column(0).clone();
            if retain {
                assert!(out.try_next().await.is_err());
                assert!(!held.is_empty());
            } else {
                drop(held);
                assert!(out.try_next().await.unwrap().is_some());
            }
        });
    }
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn large_decode_target_respects_byte_admission_and_releases_permits() {
    use pgdatalake_core::published_reader::{DecodeBatchRows, ReaderAdmission};
    let run = |rows, bytes, expected, revoke: bool| {
        let owner = ReaderAdmission::new(1, 1, bytes);
        let grant = Arc::new(AtomicBool::new(true));
        let (op, _) = source(grant.clone(), Projection::Batches, false, false, 1, None);
        let completion = op.completion();
        let op = op
            .with_decode_batch_rows(DecodeBatchRows::new(rows).unwrap())
            .with_reader_admission(&owner);
        let pipe = Pipeline::new(vec![Box::new(op)]);
        let mut cursor = block_on(pipe.execute(stream::empty().boxed())).unwrap();
        let first = block_on(cursor.try_next());
        if let Some(count) = expected {
            let batch = first.unwrap().unwrap();
            assert_eq!(batch.num_rows(), count);
            assert_eq!(owner.retained_batches(), 1);
            drop(batch);
            if revoke {
                grant.store(false, Ordering::Release);
                assert!(block_on(cursor.try_next()).is_err());
            } else {
                assert!(block_on(cursor.try_next()).unwrap().is_none());
            }
        } else {
            assert!(first.is_err());
        }
        drop(cursor);
        assert_eq!(completion.get().is_some(), expected.is_some() && !revoke);
        assert_eq!(owner.active_streams(), 0);
        assert_eq!(owner.retained_batches(), 0);
        assert_eq!(owner.retained_bytes(), 0);
    };
    // The same byte cap admits the default pull and refuses the larger one.
    // A generous cap proves the larger setting reached the physical reader.
    run(1024, 16 * 1024, Some(1024), true);
    run(131_072, 16 * 1024, None, false);
    run(131_072, 1 << 20, Some(8193), false);
    run(4096, 1 << 20, Some(4096), true);
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn large_partial_pull_releases_admission_on_cancel_or_cursor_drop() {
    use pgdatalake_core::published_reader::{DecodeBatchRows, ReadWindowGrowth, ReaderAdmission};
    use std::{sync::mpsc, time::Duration};
    let owner = ReaderAdmission::new(1, 1, 1 << 20);
    for growth in [
        ReadWindowGrowth::Off,
        ReadWindowGrowth::Budgeted,
        ReadWindowGrowth::Bulk,
    ] {
        for cancel in [false, true] {
            let (tokens, token) = mpsc::channel();
            let (finished, done) = mpsc::channel();
            let (op, _) = source_after(
                move |t| {
                    tokens.send(t.clone()).unwrap();
                    true
                },
                Projection::Batches,
                false,
                false,
                1,
                Some(finished),
                || {},
            );
            let completion = op.completion();
            let op = op
                .with_decode_batch_rows(DecodeBatchRows::new(4096).unwrap())
                .with_read_window_growth(growth)
                .with_reader_admission(&owner);
            let pipe = Pipeline::new(vec![Box::new(op)]);
            let mut cursor = block_on(pipe.execute(stream::empty().boxed())).unwrap();
            let batch = block_on(cursor.try_next()).unwrap().unwrap();
            assert_eq!(batch.num_rows(), 4096);
            drop(batch);
            if cancel {
                token.recv_timeout(Duration::from_secs(5)).unwrap().cancel();
                assert!(block_on(cursor.try_next()).is_err());
            }
            drop(cursor);
            assert!(!done.recv_timeout(Duration::from_secs(5)).unwrap());
            assert!(done.recv_timeout(Duration::from_secs(5)).unwrap());
            assert!(completion.get().is_none());
            assert_eq!(owner.active_streams(), 0);
            assert_eq!(owner.retained_batches(), 0);
            assert_eq!(owner.retained_bytes(), 0);
        }
    }
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn competing_pipelines_release_stream_before_retained_slice() {
    let pool = pgdatalake_core::published_reader::ReaderAdmission::new(1, 1, 1 << 20);
    let pipeline = |done| {
        let (op, _) = source(
            Arc::new(AtomicBool::new(true)),
            Projection::Enrolled,
            false,
            false,
            8,
            done,
        );
        let completion = op.completion();
        (
            Pipeline::new(vec![Box::new(op.with_reader_admission(&pool))]),
            completion,
        )
    };
    block_on(async {
        let (tx, rx) = std::sync::mpsc::channel();
        let (first, partial) = pipeline(Some(tx));
        let mut stream1 = first.execute(stream::empty().boxed()).await.unwrap();
        let held = stream1
            .try_next()
            .await
            .unwrap()
            .unwrap()
            .column(0)
            .slice(0, 1);
        assert_eq!(pool.active_streams(), 1);
        assert_eq!(pool.retained_batches(), 1);
        let (busy, rejected) = pipeline(None);
        let mut stream2 = busy.execute(stream::empty().boxed()).await.unwrap();
        assert!(stream2.try_next().await.is_err());
        assert!(rejected.get().is_none());
        drop(stream1);
        assert!(!rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
        assert_eq!(pool.active_streams(), 0);
        assert!(partial.get().is_none());
        assert!(pool.retained_bytes() > 0);
        let (full, pressure) = pipeline(None);
        let mut stream3 = full.execute(stream::empty().boxed()).await.unwrap();
        assert!(stream3.try_next().await.is_err());
        assert!(pressure.get().is_none());
        drop(held);
        assert_eq!(pool.retained_bytes(), 0);
        let (fresh, completed) = pipeline(None);
        let mut retry = fresh.execute(stream::empty().boxed()).await.unwrap();
        let mut rows = 0;
        while let Some(batch) = retry.try_next().await.unwrap() {
            assert!(completed.get().is_none());
            rows += batch.num_rows();
        }
        assert_eq!(rows, 6);
        let observed = completed.get().unwrap();
        assert_eq!(observed.filter, None);
        assert_eq!(observed.scan.groups.considered, 2);
        drop(retry);
        assert_eq!(completed.get(), Some(observed));
        assert_eq!(pool.active_streams(), 0);
        assert_eq!(pool.retained_bytes(), 0);
    });
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn idle_worker_exits_on_cursor_drop() {
    let (tx, rx) = std::sync::mpsc::channel();
    let (pipe, _) = native(
        Arc::new(AtomicBool::new(true)),
        false,
        false,
        false,
        1,
        Some(tx),
    );
    block_on(async {
        let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
        assert!(out.try_next().await.unwrap().is_some());
        drop(out);
    });
    assert!(!rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
    assert!(rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn host_sees_schema_failure_and_cannot_reopen_before_or_after_eof() {
    for wrong in [false, true] {
        let (tx, rx) = std::sync::mpsc::channel();
        let (pipe, _) = native(
            Arc::new(AtomicBool::new(true)),
            wrong,
            false,
            false,
            8,
            Some(tx),
        );
        let result = block_on(async {
            pipe.execute(stream::empty().boxed())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
        });
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap(),
            !wrong
        );
        assert!(rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
        assert_eq!(result.is_err(), wrong);
    }
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn local_pruning_is_a_superset_and_never_masks_denial() {
    use proximadb_data_model::{ProximaType, ProximaValue};
    use proximadb_relational_types::{BinaryOp, ColumnRef, Expr, NoFunctions};
    let column = |name: &str| {
        Box::new(Expr::Column(ColumnRef {
            name: name.into(),
            ordinal: 0,
            ty: ProximaType::Int64,
            nullable: true,
        }))
    };
    let lit = |v| Expr::literal(ProximaValue::Int64(v));
    let gt = |name, v| Expr::BinaryOp {
        op: BinaryOp::Gt,
        left: column(name),
        right: Box::new(lit(v)),
    };
    let membership = Expr::In {
        expr: column("score"),
        list: vec![lit(20), lit(11), lit(12), lit(20)],
        not: false,
    };
    let interval = Expr::Between {
        expr: column("score"),
        low: Box::new(lit(11)),
        high: Box::new(lit(20)),
        not: false,
    };
    let reversed = Expr::BinaryOp {
        op: BinaryOp::LtEq,
        left: Box::new(lit(12)),
        right: column("score"),
    };
    for (allowed, filter, projection, empty) in [
        (true, gt("score", 10), Projection::Enrolled, false),
        (true, gt("score", 20), Projection::Enrolled, false),
        (true, membership, Projection::Enrolled, false),
        (true, interval, Projection::Enrolled, false),
        (true, reversed, Projection::Enrolled, false),
        (true, gt("score", i64::MAX), Projection::Enrolled, true),
        (false, gt("score", i64::MAX), Projection::Enrolled, true),
        (true, gt("score", i64::MAX), Projection::Extra, true),
        (true, gt("old_score", i64::MAX), Projection::Stale, true),
    ] {
        let (op, expected) = source(
            Arc::new(AtomicBool::new(allowed)),
            projection,
            false,
            false,
            8,
            None,
        );
        let completion = op.completion();
        let pipe = Pipeline::new(vec![Box::new(op.with_scan_filter(&filter))]);
        block_on(async {
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            if !allowed || projection != Projection::Enrolled {
                assert!(out.try_next().await.is_err());
                assert!(out.next().await.is_none());
                return;
            }
            let mut candidates = vec![];
            while let Some(batch) = out.try_next().await.unwrap() {
                candidates.extend(
                    batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .iter(),
                );
            }
            let stats = completion.get().unwrap().filter.unwrap();
            assert!(stats.bound);
            assert_eq!(stats.files_considered, 2);
            assert!(stats.files_selected <= stats.files_considered);
            let exact = |rows: &[Option<i64>]| {
                let mut values = rows
                    .iter()
                    .copied()
                    .filter(|v| {
                        let row = vec![v.map_or(ProximaValue::Null, ProximaValue::Int64)];
                        filter.eval(&row, &NoFunctions).unwrap() == ProximaValue::Boolean(true)
                    })
                    .collect::<Vec<_>>();
                values.sort();
                values
            };
            assert_eq!(exact(&candidates), exact(&expected));
            if empty {
                assert!(
                    candidates.is_empty(),
                    "impossible groups should not reach the host"
                );
            }
        });
    }
}

#[test]
#[ignore = "run python3 tests/fixture.py <pgdatalake-checkout>"]
fn s3_proof_cannot_be_replaced_or_silently_ignored_by_a_directory() {
    use pgdatalake_core::published_reader::run::{S3DataValidatorLimits, S3DataValidators};
    use proximadb_execution_contracts::ExecutionOperator;
    let proof = || S3DataValidators {
        installation: "trial".into(),
        authority: "fixture".into(),
        profile: "direct-s3".into(),
        binding_id: "orders".into(),
        generation: 1,
        storage_endpoint: "https://example.invalid".into(),
        signing_region: "test".into(),
        table_uuid: uuid::Uuid::nil(),
        snapshot_id: 1,
        schema_id: 0,
        manifest_list_sha256: "a".repeat(64),
        files: Default::default(),
    };
    let new = || {
        source(
            Arc::new(AtomicBool::new(true)),
            Projection::Enrolled,
            false,
            false,
            1,
            None,
        )
        .0
    };
    let scan = new().with_data_validators(proof()).unwrap();
    assert!(scan.with_data_validators(proof()).is_err());
    let limits = S3DataValidatorLimits {
        max_files: 0,
        max_string_bytes: 4096,
    };
    let (bytes, digest) = proof().encode_sidecar(limits).unwrap();
    let required_scan = || new().require_data_validators(limits).unwrap();
    assert!(new().recover_data_validators(digest, &bytes[..]).is_err());
    let recovered = || {
        required_scan()
            .recover_data_validators(digest, &bytes[..])
            .unwrap()
    };
    assert!(recovered().with_data_validators(proof()).is_err());
    assert!(
        recovered()
            .recover_data_validators(digest, &bytes[..])
            .is_err()
    );
    assert!(
        required_scan()
            .recover_data_validators([0; 32], &bytes[..])
            .is_err()
    );
    let mut oversized = std::io::Cursor::new(vec![0; limits.max_sidecar_bytes() + 64]);
    assert!(
        required_scan()
            .recover_data_validators(digest, &mut oversized)
            .is_err()
    );
    assert_eq!(oversized.position(), limits.max_sidecar_bytes() as u64 + 1);
    struct LateFailure;
    impl std::io::Read for LateFailure {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("private origin detail"))
        }
    }
    let failed = std::io::Read::chain(&bytes[..], LateFailure);
    let error = required_scan()
        .recover_data_validators(digest, failed)
        .unwrap_err();
    assert!(!error.to_string().contains("private origin detail"));
    let required = new().require_data_validators(limits).unwrap();
    assert!(required.require_data_validators(limits).is_err());
    for scan in [
        recovered(),
        new().with_data_validators(proof()).unwrap(),
        new().require_data_validators(limits).unwrap(),
    ] {
        block_on(async {
            let mut out = scan.execute(stream::empty().boxed()).await.unwrap();
            assert!(out.try_next().await.is_err());
            assert!(out.next().await.is_none());
        });
        assert!(scan.require_data_validators(limits).is_err());
    }
    let scan = new();
    drop(block_on(scan.execute(stream::empty().boxed())).unwrap());
    assert!(scan.with_data_validators(proof()).is_err());
}

fn case(id: &str) -> serde_json::Value {
    let dir = PathBuf::from(std::env::var_os("NATIVE_READER_FIXTURE").unwrap());
    let cases: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("cases.json")).unwrap()).unwrap();
    cases[id].clone()
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn visible_count_commits_one_scalar_only_after_successful_close() {
    use pgdatalake_core::published_reader::ReaderAdmission;
    use proximadb_execution_contracts::ExecutionOperator;
    let owner = ReaderAdmission::new(1, 1, 0);
    let expected = case("zero-column-count-after-deletes")["expected"]["row_count"]
        .as_i64()
        .unwrap();
    block_on(async {
        for (projection, grant, fail_close, abandon) in [
            (Projection::WrongCount, true, false, false),
            (Projection::Count, false, false, false),
            (Projection::Count, true, true, false),
            (Projection::Count, true, false, true),
            (Projection::Count, true, false, false),
        ] {
            let (op, _) = source(
                Arc::new(AtomicBool::new(grant)),
                projection,
                false,
                fail_close,
                1,
                None,
            );
            let completion = op.completion();
            let schema = Arc::new(Schema::new(vec![Field::new(
                "count",
                DataType::Int64,
                false,
            )]));
            assert_eq!(op.output_schema(), schema);
            let pipe = Pipeline::new(vec![Box::new(op.with_reader_admission(&owner))]);
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            let first = out.try_next().await;
            assert!(completion.get().is_none());
            assert_eq!(
                (
                    owner.active_streams(),
                    owner.retained_batches(),
                    owner.retained_bytes()
                ),
                (0, 0, 0)
            );
            if projection == Projection::WrongCount || !grant || fail_close {
                assert!(first.is_err());
                assert!(out.next().await.is_none());
                assert!(completion.get().is_none());
                continue;
            }
            let batch = first.unwrap().unwrap();
            assert_eq!(batch.schema(), schema);
            assert_eq!(batch.column(0).as_ref(), &Int64Array::from(vec![expected]));
            if abandon {
                drop(out);
                assert!(completion.get().is_none());
            } else {
                assert!(out.next().await.is_none());
                assert!(completion.get().is_some());
            }
        }
    });
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn exact_residual_precedes_hidden_field_removal() {
    use arrow_array::StringArray;
    use proximadb_data_model::{ProximaType, ProximaValue};
    use proximadb_relational_types::{BinaryOp, ColumnRef, Expr, NoFunctions};
    for (id, projection) in [
        ("residual-after-deletes", Projection::Enrolled),
        ("residual-on-unprojected-field", Projection::Pair),
    ] {
        let case = case(id);
        let residual = &case["residual"];
        let (op, ordinal, name, ty, value) =
            match (residual["op"].as_str(), residual["field_id"].as_i64()) {
                (Some("ge"), Some(7)) => (
                    BinaryOp::GtEq,
                    0,
                    "score",
                    ProximaType::Int64,
                    ProximaValue::Int64(residual["value"].as_i64().unwrap()),
                ),
                (Some("eq"), Some(11)) => (
                    BinaryOp::Eq,
                    1,
                    "customer_key",
                    ProximaType::String,
                    ProximaValue::String(residual["value"].as_str().unwrap().into()),
                ),
                _ => panic!("unqualified residual"),
            };
        let filter = Expr::BinaryOp {
            op,
            left: Box::new(Expr::Column(ColumnRef {
                name: name.into(),
                ordinal,
                ty,
                nullable: ordinal == 0,
            })),
            right: Box::new(Expr::literal(value)),
        };
        let (scan, _) = source(
            Arc::new(AtomicBool::new(true)),
            projection,
            false,
            false,
            1,
            None,
        );
        let pipe = Pipeline::new(vec![Box::new(scan.with_scan_filter(&filter))]);
        let mut rows = vec![];
        block_on(async {
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            while let Some(batch) = out.try_next().await.unwrap() {
                let scores = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                for (i, score) in scores.iter().enumerate() {
                    let mut row = vec![score.map_or(ProximaValue::Null, ProximaValue::Int64)];
                    if projection == Projection::Pair {
                        let keys = batch
                            .column(1)
                            .as_any()
                            .downcast_ref::<StringArray>()
                            .unwrap();
                        row.push(ProximaValue::String(keys.value(i).into()));
                    }
                    if filter.eval(&row, &NoFunctions).unwrap() == ProximaValue::Boolean(true) {
                        rows.push([score]);
                    }
                }
            }
        });
        let mut expected: Vec<[Option<i64>; 1]> =
            serde_json::from_value(case["expected"]["rows_unordered"].clone()).unwrap();
        rows.sort();
        expected.sort();
        assert_eq!(rows, expected, "{id}");
    }
}

#[test]
#[ignore = "run with the generated Iceberg fixture"]
fn interrupted_count_never_exposes_a_partial_or_leaks_a_slot() {
    use pgdatalake_core::published_reader::ReaderAdmission;
    use proximadb_execution_contracts::ExecutionOperator;
    use std::sync::atomic::AtomicUsize;
    let owner = ReaderAdmission::new(1, 1, 0);
    for cancel in [false, true] {
        let observed = Arc::new(AtomicUsize::new(0));
        let pulled = observed.clone();
        let probe = owner.clone();
        let (op, _) = source_after(
            move |token| {
                // The post-pull grant sees a retained zero-column wrapper.
                // Interrupt the second batch, after a nonempty partial sum.
                if probe.retained_batches() == 1 && pulled.fetch_add(1, Ordering::SeqCst) == 1 {
                    if !cancel {
                        return false;
                    }
                    token.cancel();
                }
                true
            },
            Projection::Count,
            false,
            false,
            1,
            None,
            || {},
        );
        let op = op.with_reader_admission(&owner);
        let mut out = block_on(op.execute(stream::empty().boxed())).unwrap();
        assert!(block_on(out.try_next()).is_err());
        assert_eq!(observed.load(Ordering::SeqCst), 2);
        assert!(block_on(out.next()).is_none());
        assert!(op.completion().get().is_none());
        assert_eq!(
            (
                owner.active_streams(),
                owner.retained_batches(),
                owner.retained_bytes()
            ),
            (0, 0, 0)
        );
    }
}
