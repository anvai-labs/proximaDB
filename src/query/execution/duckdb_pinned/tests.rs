use super::*;
use crate::query::execution::pinned_source::PinnedBatchStream;
use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::SchemaRef;
use proximadb_records::ProximaValue;
use std::ops::Range;

struct Fixture(RecordBatch);
impl PinnedBatchSource for Fixture {
    fn schema(&self) -> SchemaRef {
        self.0.schema()
    }
    fn split_count(&self) -> usize {
        1
    }
    fn scan_splits(
        &self,
        s: Range<usize>,
        p: Option<&[usize]>,
        _: usize,
    ) -> anyhow::Result<PinnedBatchStream> {
        anyhow::ensure!(s == (0..1));
        let p = p.unwrap();
        anyhow::ensure!(p.len() <= 1);
        let batch = self.0.project(p)?;
        Ok(Box::pin(futures::stream::iter([
            Ok(batch.slice(0, 0)),
            Ok(batch.clone()),
            Ok(batch),
        ])))
    }
}

fn input(start: i64) -> Sources {
    let a = Int64Array::from_iter_values(start..start + 5001);
    let b = RecordBatch::try_from_iter([
        ("x", Arc::new(a.clone()) as arrow_array::ArrayRef),
        ("y", Arc::new(a) as arrow_array::ArrayRef),
    ])
    .unwrap();
    vec![("t".into(), Arc::new(Fixture(b)))]
}
#[tokio::test]
async fn projected_repeat_scans_do_not_keep_sources() {
    let session = PinnedSession::default();
    for start in [0, 15] {
        let sources = input(start);
        let weak = Arc::downgrade(&sources[0].1);
        let r = session
            .execute(
                "select min(x), (select max(y) from t), count(*) from t",
                "public",
                Default::default(),
                sources,
                Default::default(),
            )
            .await
            .unwrap();
        assert_eq!(
            r.rows[0],
            vec![
                ProximaValue::Int64(start),
                ProximaValue::Int64(start + 5000),
                ProximaValue::Int64(10002)
            ]
        );
        assert!(weak.upgrade().is_none());
    }
}
#[tokio::test]
async fn failure_releases_source_and_limits_apply() {
    let session = PinnedSession::default();
    for sql in [
        "select z from t",
        "select * from read_parquet('/missing')",
        "select x from t",
    ] {
        let sources = input(7);
        let weak = Arc::downgrade(&sources[0].1);
        assert!(
            session
                .execute(
                    sql,
                    "public",
                    Default::default(),
                    sources,
                    ExecutionControls {
                        max_rows: Some(2),
                        ..Default::default()
                    }
                )
                .await
                .is_err()
        );
        assert!(weak.upgrade().is_none());
    }
    let r = session
        .execute(
            "select count(*) from t",
            "public",
            Default::default(),
            input(7),
            Default::default(),
        )
        .await
        .unwrap();
    assert_eq!(r.rows[0], vec![ProximaValue::Int64(10002)]);
}

#[tokio::test]
async fn identity_namespace_and_connection_scope() {
    let session = PinnedSession::default();
    let mut owner = proximadb_runtime::PortIdentity::for_tenant("tenant-a").into_owned();
    owner.subject = Some("sam".into());
    let run = |owner, ns| {
        session.execute(
            "SELECT min(x) FROM t",
            ns,
            owner,
            input(1),
            ExecutionControls::default(),
        )
    };
    let slot = || session.0.lock().unwrap().as_ref().unwrap().slot.clone();
    run(owner.clone(), "public").await.unwrap();
    let first = slot();
    run(owner.clone(), "public").await.unwrap();
    assert!(Arc::ptr_eq(&first, &slot()));
    owner.subject = Some("pat".into());
    run(owner.clone(), "public").await.unwrap();
    let second = slot();
    assert!(!Arc::ptr_eq(&first, &second));
    let mut other = proximadb_runtime::PortIdentity::for_tenant("tenant-b").into_owned();
    other.subject = owner.subject.clone();
    run(other.clone(), "public").await.unwrap();
    let third = slot();
    assert!(!Arc::ptr_eq(&second, &third));
    run(other, "other").await.unwrap();
    assert!(!Arc::ptr_eq(&third, &slot()));
}

#[tokio::test]
async fn null_decimal_date_empty_and_truncate() {
    let session = PinnedSession::default();
    let a = arrow_array::Decimal128Array::from(vec![Some(123), None])
        .with_precision_and_scale(7, 2)
        .unwrap();
    let b = RecordBatch::try_from_iter([("amount", Arc::new(a) as arrow_array::ArrayRef)]).unwrap();
    let c = || {
        vec![(
            "t".into(),
            Arc::new(Fixture(b.clone())) as Arc<dyn PinnedBatchSource>,
        )]
    };
    let sql = "SELECT amount, DATE '2000-01-01' AS d FROM t ORDER BY amount NULLS LAST";
    let r = session
        .execute(
            sql,
            "public",
            Default::default(),
            c(),
            ExecutionControls {
                max_rows: Some(3),
                row_limit_mode: RowLimitMode::Truncate,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r.rows.len(), 3);
    assert_eq!(
        r.rows[0],
        vec![
            ProximaValue::Decimal("1.23".into()),
            ProximaValue::Date(10957)
        ]
    );
    assert_eq!(r.rows[2][0], ProximaValue::Null);
    let r = session
        .execute(
            "SELECT amount FROM t WHERE false",
            "public",
            Default::default(),
            c(),
            Default::default(),
        )
        .await
        .unwrap();
    assert!(r.rows.is_empty());
    assert_eq!(r.schema.columns.len(), 1);
    let amount = &r.schema.columns[0];
    assert_eq!(
        amount.ty,
        proximadb_data_model::ProximaType::Decimal {
            precision: 7,
            scale: 2
        }
    );
    assert!(amount.nullable);
}

#[tokio::test]
async fn reject_bad_identifiers_and_cancel_before_start() {
    let session = PinnedSession::default();
    let mut inputs = input(7);
    inputs[0].0 = "x\"".into();
    assert!(validate(&inputs).is_err());
    let c = ExecutionControls {
        cancellation_flag: Some(Arc::new(AtomicBool::new(true))),
        ..Default::default()
    };
    let result = session
        .execute("SELECT x FROM t", "public", Default::default(), input(7), c)
        .await;
    assert!(result.is_err());
    assert!(session.0.lock().unwrap().is_none());
}

#[tokio::test]
async fn cancellation_drains_pending_scan_before_reuse() {
    struct Blocked(Arc<tokio::sync::Notify>, SchemaRef);
    impl PinnedBatchSource for Blocked {
        fn schema(&self) -> SchemaRef {
            self.1.clone()
        }
        fn split_count(&self) -> usize {
            1
        }
        fn scan_splits(
            &self,
            _: Range<usize>,
            _: Option<&[usize]>,
            _: usize,
        ) -> anyhow::Result<PinnedBatchStream> {
            self.0.notify_one();
            Ok(Box::pin(futures::stream::pending()))
        }
    }
    let session = PinnedSession::default();
    let ready = Arc::new(tokio::sync::Notify::new());
    let flag = Arc::new(AtomicBool::new(false));
    let src = Arc::new(Blocked(ready.clone(), input(1)[0].1.schema()));
    let weak = Arc::downgrade(&src);
    let controls = ExecutionControls {
        cancellation_flag: Some(flag.clone()),
        ..Default::default()
    };
    let work = session.execute(
        "select min(x) from t",
        "public",
        Default::default(),
        vec![("t".into(), src)],
        controls,
    );
    let cancel = async {
        ready.notified().await;
        flag.store(true, Ordering::Release)
    };
    let (out, ()) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(work, cancel)
    })
    .await
    .unwrap();
    assert!(matches!(
        out.err().unwrap().downcast_ref::<ExecutionError>(),
        Some(ExecutionError::Cancelled)
    ));
    assert!(weak.upgrade().is_none());
    session
        .execute(
            "select max(x) from t",
            "public",
            Default::default(),
            input(1),
            Default::default(),
        )
        .await
        .unwrap();
}

#[test]
fn preserve_quoted_case_on_floor_engine() {
    assert!(!eligible_sql("SELECT \"X\" FROM t"));
    assert!(!eligible_sql(
        "WITH \"T\" AS (SELECT 7 AS x) SELECT x FROM t"
    ));
    assert!(eligible_sql("select count(*) from t"));
}

#[tokio::test]
async fn external_access_off_and_unsupported_results_declined() {
    let s = PinnedSession::default();
    let run = |sql| {
        s.execute(
            sql,
            "public",
            Default::default(),
            input(0),
            Default::default(),
        )
    };
    let actual=run("SELECT current_setting('enable_external_access'),current_setting('autoload_known_extensions'),current_setting('lock_configuration') FROM t LIMIT 1").await.unwrap();
    assert_eq!(
        actual.rows[0],
        vec![
            ProximaValue::Boolean(false),
            ProximaValue::Boolean(false),
            ProximaValue::Boolean(true)
        ]
    );
    assert!(
        run("SELECT CAST('18446744073709551615' AS UBIGINT) FROM t LIMIT 1")
            .await
            .is_err()
    );
    assert!(run("SELECT [1,2] FROM t LIMIT 1").await.is_err());
}

#[test]
fn single_blocking_worker_can_serve_source_io() {
    struct FileLike(RecordBatch);
    impl PinnedBatchSource for FileLike {
        fn schema(&self) -> SchemaRef {
            self.0.schema()
        }
        fn split_count(&self) -> usize {
            1
        }
        fn scan_splits(
            &self,
            _: Range<usize>,
            p: Option<&[usize]>,
            _: usize,
        ) -> anyhow::Result<PinnedBatchStream> {
            let b = self.0.project(p.unwrap())?;
            Ok(Box::pin(futures::stream::once(async move {
                Ok(tokio::task::spawn_blocking(move || b).await?)
            })))
        }
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    rt.block_on(async {
        let b = RecordBatch::try_from_iter([(
            "x",
            Arc::new(Int64Array::from(vec![5])) as arrow_array::ArrayRef,
        )])
        .unwrap();
        let s = PinnedSession::default();
        let r = tokio::time::timeout(
            Duration::from_secs(5),
            s.execute(
                "select min(x) from t",
                "public",
                Default::default(),
                vec![("t".into(), Arc::new(FileLike(b)))],
                Default::default(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(r.rows[0], vec![ProximaValue::Int64(5)]);
    });
}

#[tokio::test]
async fn queued_cancellation_does_not_wait_for_an_active_worker() {
    let pool = tokio::sync::Semaphore::new(0);
    let flag = Arc::new(AtomicBool::new(false));
    let controls = ExecutionControls {
        cancellation_flag: Some(flag.clone()),
        ..Default::default()
    };
    let cancel = async {
        tokio::task::yield_now().await;
        flag.store(true, Ordering::Release);
    };
    let (out, ()) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(worker_permit(&pool, &controls), cancel)
    })
    .await
    .unwrap();
    assert!(matches!(
        out.err().unwrap().downcast_ref::<ExecutionError>(),
        Some(ExecutionError::Cancelled)
    ));
}

#[tokio::test]
async fn split_fanout_is_bounded_and_reads_each_file_once() {
    use std::sync::atomic::AtomicUsize;
    #[derive(Default)]
    struct Counters {
        active: AtomicUsize,
        peak: AtomicUsize,
        seen: Mutex<Vec<usize>>,
    }
    struct Parts(Arc<Counters>, SchemaRef);
    impl PinnedBatchSource for Parts {
        fn schema(&self) -> SchemaRef {
            self.1.clone()
        }
        fn split_count(&self) -> usize {
            29
        }
        fn scan_splits(
            &self,
            r: Range<usize>,
            p: Option<&[usize]>,
            _: usize,
        ) -> anyhow::Result<PinnedBatchStream> {
            anyhow::ensure!(r.len() == 1 && p == Some(&[0][..]));
            let stats = self.0.clone();
            Ok(Box::pin(futures::stream::once(async move {
                let active = stats.active.fetch_add(1, Ordering::SeqCst) + 1;
                stats.peak.fetch_max(active, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(10)).await;
                stats.active.fetch_sub(1, Ordering::SeqCst);
                stats.seen.lock().unwrap().push(r.start);
                Ok(RecordBatch::try_from_iter([(
                    "x",
                    Arc::new(Int64Array::from(vec![r.start as i64])) as arrow_array::ArrayRef,
                )])?)
            })))
        }
    }
    let stats = Arc::new(Counters::default());
    let src = Arc::new(Parts(stats.clone(), input(1)[0].1.schema()));
    let result = PinnedSession::default()
        .execute(
            "SELECT x FROM t ORDER BY x",
            "public",
            Default::default(),
            vec![("t".into(), src)],
            Default::default(),
        )
        .await
        .unwrap();
    let mut seen = stats.seen.lock().unwrap().clone();
    seen.sort();
    assert_eq!(seen, (0..29).collect::<Vec<_>>());
    assert_eq!(
        result.rows,
        (0..29)
            .map(|i| vec![ProximaValue::Int64(i)])
            .collect::<Vec<_>>()
    );
    assert!((2..=16).contains(&stats.peak.load(Ordering::SeqCst)));
    assert_eq!(stats.active.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn cancellation_survives_a_lost_interrupt_and_drains_the_worker() {
    // Model an engine clearing its interrupt flag during submission. The
    // first interrupt is lost. Only a subsequent interrupt releases the job.
    let stop = Arc::new(Stop::default());
    let flag = Arc::new(AtomicBool::new(true));
    let controls = ExecutionControls {
        cancellation_flag: Some(flag.clone()),
        ..Default::default()
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    let waiter = tokio::spawn(wait_for_worker(rx, stop.clone(), controls));
    tokio::time::timeout(Duration::from_secs(2), async {
        while !stop.stopped.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
        flag.store(false, Ordering::Release);
        while stop.interrupts.load(Ordering::Acquire) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        !waiter.is_finished(),
        "cancellation must await worker cleanup"
    );
    tx.send(Ok(())).unwrap();
    let error = waiter.await.unwrap().unwrap_err();
    assert!(matches!(
        error.downcast_ref::<ExecutionError>(),
        Some(ExecutionError::Cancelled)
    ));
}

#[tokio::test]
async fn reject_lossy_logical_output_before_arrow_conversion() {
    let session = PinnedSession::default();
    for value in [
        "CAST('340282366920938463463374607431768211455' AS UHUGEINT)",
        "CAST('170141183460469231731687303715884105727' AS HUGEINT)",
        "CAST('00000000-0000-0000-0000-000000000001' AS UUID)",
    ] {
        for clause in ["LIMIT 1", "WHERE false"] {
            let sql = format!("SELECT {value} FROM t {clause}");
            let out = session
                .execute(
                    &sql,
                    "public",
                    Default::default(),
                    input(1),
                    Default::default(),
                )
                .await;
            assert!(out.is_err(), "unexpected success for {sql}");
        }
    }
    for day in ["infinity", "-infinity"] {
        let sql = format!("SELECT DATE '{day}' FROM t LIMIT 1");
        assert!(
            session
                .execute(
                    &sql,
                    "public",
                    Default::default(),
                    input(1),
                    Default::default()
                )
                .await
                .is_err()
        );
    }
}

#[tokio::test]
async fn unquoted_output_alias_is_lowercase() {
    let r = PinnedSession::default()
        .execute(
            "SELECT x AS Renamed FROM t LIMIT 1",
            "public",
            Default::default(),
            input(2),
            Default::default(),
        )
        .await
        .unwrap();
    assert_eq!(r.schema.columns[0].name, "renamed");
}

#[tokio::test]
async fn check_projected_dates_before_expressions() {
    let session = PinnedSession::default();
    for (day, accepted) in [
        (None, true),
        (Some(-719_162), true),
        (Some(2_932_896), true),
        (Some(-719_163), false),
        (Some(2_932_897), false),
        (Some(i32::MAX), false),
    ] {
        let dates = arrow_array::Date32Array::from(vec![day]);
        let batch =
            RecordBatch::try_from_iter([("d", Arc::new(dates) as arrow_array::ArrayRef)]).unwrap();
        let out = session
            .execute(
                "SELECT year(d) FROM t",
                "public",
                Default::default(),
                vec![("t".into(), Arc::new(Fixture(batch)))],
                Default::default(),
            )
            .await;
        assert_eq!(out.is_ok(), accepted, "date {day:?}");
    }
}

#[tokio::test]
async fn reject_nul_in_text_result() {
    let session = PinnedSession::default();
    for (expr, accepted) in [
        ("chr(65)||chr(0)||chr(66)", false),
        ("NULL::VARCHAR", true),
        ("'abc'", true),
    ] {
        let sql = format!("SELECT {expr} FROM t LIMIT 1");
        let out = session
            .execute(
                &sql,
                "public",
                Default::default(),
                input(1),
                Default::default(),
            )
            .await;
        assert_eq!(out.is_ok(), accepted, "{expr}");
    }
}
