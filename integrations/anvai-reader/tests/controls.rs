use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt, executor::block_on, stream};
use pgdatalake_core::published_reader::VisibleReadError;
use proximadb_anvai_reader::AnvaiReaderScan;
use proximadb_execution_contracts::ExecutionOperator;
use std::{
    sync::{Arc, mpsc},
    time::Duration,
};
fn expected() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "score",
        DataType::Int64,
        true,
    )]))
}

#[test]
fn empty_projection_and_unbounded_retention_fail_before_io() {
    for (schema, q, b) in [
        (expected(), 0, 1024),
        (expected(), 1, 0),
        (Arc::new(Schema::empty()), 1, 1024),
    ] {
        assert!(AnvaiReaderScan::new(schema, q, b, |_| unreachable!()).is_err());
    }
}
#[test]
fn no_demand_no_open_and_no_second_attempt() {
    let cache = pgdatalake_core::ReaderCache::new(1 << 20, 0);
    let (tx, rx) = mpsc::channel();
    let op = AnvaiReaderScan::new(expected(), 1, 1024, move |_| {
        tx.send(()).unwrap();
        Ok(())
    })
    .unwrap()
    .with_catalog_cache(&cache)
    .with_inventory_cache(&pgdatalake_core::InventoryCache::new(1 << 20));
    let cursor = block_on(op.execute(stream::empty().boxed())).unwrap();
    drop(cursor);
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
    assert!(block_on(op.execute(stream::empty().boxed())).is_err());
}
#[test]
fn only_source_and_grant_errors_are_terminal_and_redacted() {
    let op = AnvaiReaderScan::new(expected(), 1, 1024, |_| {
        Err(VisibleReadError::PermissionDenied(
            "detail-to-redact".into(),
        ))
    })
    .unwrap();
    block_on(async {
        let prior =
            stream::once(async { Ok(arrow_array::RecordBatch::new_empty(expected())) }).boxed();
        assert!(op.execute(prior).await.is_err());
        let mut cursor = op.execute(stream::empty().boxed()).await.unwrap();
        let err = cursor.try_next().await.unwrap_err().to_string();
        assert!(!err.contains("detail-to-redact"));
        assert!(cursor.next().await.is_none());
    });
}
#[test]
fn drop_interrupts_a_pending_pull() {
    let (tx, rx) = mpsc::channel();
    let (done, join) = mpsc::channel();
    let op = AnvaiReaderScan::new(expected(), 1, 1024, move |host| {
        let token = host.limits().cancellation;
        tx.send(()).unwrap();
        for _ in 0..5000 {
            if token.is_cancelled() {
                done.send(()).unwrap();
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    })
    .unwrap();
    let mut cursor = block_on(op.execute(stream::empty().boxed())).unwrap();
    block_on(async {
        assert!(futures::poll!(cursor.next()).is_pending());
    });
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    drop(cursor);
    join.recv_timeout(Duration::from_secs(6)).unwrap();
}

#[test]
fn scan_predicate_does_not_open_or_authorize_a_run() {
    use proximadb_data_model::{ProximaType, ProximaValue};
    use proximadb_relational_types::{BinaryOp, ColumnRef, Expr};
    let expr = Expr::BinaryOp {
        op: BinaryOp::Gt,
        left: Box::new(Expr::Column(ColumnRef {
            name: "score".into(),
            ordinal: 0,
            ty: ProximaType::Int64,
            nullable: true,
        })),
        right: Box::new(Expr::Literal {
            value: ProximaValue::Int64(20),
            ty: ProximaType::Int64,
        }),
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("score", DataType::Int64, true).with_metadata(std::collections::HashMap::from(
            [("PARQUET:field_id".into(), "7".into())],
        )),
    ]));
    let (tx, rx) = mpsc::channel();
    use proximadb_execution_contracts::ScanFilterBinding::{Bound, Declined, Unreported};

    let op = AnvaiReaderScan::new(schema, 1, 1024, move |_| {
        tx.send(()).unwrap();
        Ok(())
    })
    .unwrap();
    assert_eq!(op.scan_filter_binding(), Unreported);
    let op = op.with_scan_filter(&expr);
    assert_eq!(op.scan_filter_binding(), Bound);
    // Failure to bind the entire new expression must clear the previous hint.
    let unsupported = Expr::BinaryOp {
        op: BinaryOp::And,
        left: Box::new(expr.clone()),
        right: Box::new(Expr::Literal {
            value: ProximaValue::Boolean(true),
            ty: ProximaType::Boolean,
        }),
    };
    let op = op.with_scan_filter(&unsupported);
    assert_eq!(op.scan_filter_binding(), Declined);
    let missing_id = AnvaiReaderScan::new(expected(), 1, 1024, |_| unreachable!())
        .unwrap()
        .with_scan_filter(&expr);
    assert_eq!(missing_id.scan_filter_binding(), Declined);
    let op = op.with_scan_filter(&expr);
    assert_eq!(op.scan_filter_binding(), Bound);
    drop(block_on(op.execute(stream::empty().boxed())).unwrap());
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
}

#[test]
fn count_is_a_single_blocking_result_without_parallel_splits() {
    let op = AnvaiReaderScan::count_rows(|_| unreachable!());
    assert!(op.is_blocking());
    assert_eq!(op.estimated_cardinality(), Some(1));
    assert!(op.split_parallel(4).is_none());
    let projected = AnvaiReaderScan::new(expected(), 1, 1024, |_| unreachable!()).unwrap();
    assert!(!projected.is_blocking());
    assert_eq!(projected.estimated_cardinality(), None);
}

/// The builder and the host run must agree on the growth every route applies
/// to the embedded reader's options. The run observes it from inside the
/// trusted open, before any I/O. The physical effect of each mode is checked
/// against the loopback origin by tests/garage.rs.
#[test]
fn read_window_growth_is_copied_to_the_run_the_host_opens() {
    use pgdatalake_core::published_reader::ReadWindowGrowth;
    use proximadb_anvai_reader::NativeRun;

    fn applied(build: impl FnOnce(AnvaiReaderScan) -> AnvaiReaderScan) -> Option<ReadWindowGrowth> {
        let (tx, rx) = mpsc::channel();
        let op = build(
            AnvaiReaderScan::new(expected(), 1, 1024, move |host: &mut NativeRun| {
                tx.send(host.read_window_growth()).unwrap();
                Err(VisibleReadError::Unsupported(
                    "no published run in this control".into(),
                ))
            })
            .unwrap(),
        );
        let mut cursor = block_on(op.execute(stream::empty().boxed())).unwrap();
        block_on(async {
            assert!(cursor.try_next().await.is_err());
            assert!(cursor.next().await.is_none());
        });
        rx.recv_timeout(Duration::from_secs(5)).unwrap()
    }
    assert_eq!(applied(|op| op), None);
    for growth in [
        ReadWindowGrowth::Off,
        ReadWindowGrowth::On,
        ReadWindowGrowth::Auto,
        ReadWindowGrowth::Budgeted,
        ReadWindowGrowth::Bulk,
    ] {
        assert_eq!(
            applied(|op| op.with_read_window_growth(growth)),
            Some(growth)
        );
    }
}
