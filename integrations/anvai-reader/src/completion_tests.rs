//! Poll once, let the worker send successful EOF, then abandon the
//! unconsumed reply. No timers decide the order of these events.
use super::*;
use arrow_schema::{DataType, Field, Schema};
use futures::executor::block_on;
use std::task::{Context, Wake, Waker};
use std::time::Duration;

fn empty_terminal() -> Terminal {
    Terminal::Complete(CompletedRunObservation {
        filter: None,
        scan: reader::published_reader::ReaderScanObservation {
            groups: Default::default(),
            file_open_queue: Default::default(),
        },
    })
}

struct Notified(mpsc::Sender<()>);

impl Wake for Notified {
    fn wake(self: Arc<Self>) {
        self.0.send(()).unwrap();
    }
}

#[test]
fn queued_eof_is_not_consumer_completion() {
    let (release, ready) = mpsc::channel();
    let schema = Schema::new(vec![Field::new("score", DataType::Int64, true)]);
    let op = AnvaiReaderScan::new(Arc::new(schema), 1, 1024, move |run| {
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        run.terminal = empty_terminal();
        Ok(())
    })
    .unwrap();
    let completion = op.completion();
    let mut cursor = block_on(op.execute(stream::empty().boxed())).unwrap();
    let (notify, sent) = mpsc::channel();
    let waker = Waker::from(Arc::new(Notified(notify)));
    assert!(
        cursor
            .as_mut()
            .poll_next(&mut Context::from_waker(&waker))
            .is_pending()
    );
    release.send(()).unwrap();
    sent.recv_timeout(Duration::from_secs(5)).unwrap();
    drop(cursor);
    assert!(completion.get().is_none());
}

#[test]
fn cancelled_delivery_preserves_terminal_reply_until_close() {
    let schema = Schema::new(vec![Field::new("score", DataType::Int64, true)]);
    let (send, received) = mpsc::channel();
    let op = AnvaiReaderScan::new(Arc::new(schema), 1, 1024, move |run| {
        let batch = RecordBatch::new_empty(run.schema.clone());
        run.limits().cancellation.cancel();
        let result = run.deliver(batch);
        send.send((result.is_err(), run.reply.is_some())).unwrap();
        result
    })
    .unwrap();
    let mut cursor = block_on(op.execute(stream::empty().boxed())).unwrap();
    assert!(block_on(cursor.next()).unwrap().is_err());
    assert_eq!(
        received.recv_timeout(Duration::from_secs(5)).unwrap(),
        (true, true)
    );
    assert!(op.completion().get().is_none());
}

#[test]
fn empty_count_is_one_zero_and_only_the_final_pull_completes() {
    let op = AnvaiReaderScan::count_rows(|run| {
        run.terminal = empty_terminal();
        Ok(())
    });
    let mut cursor = block_on(op.execute(stream::empty().boxed())).unwrap();
    let result = block_on(cursor.next()).unwrap().unwrap();
    assert_eq!(result.schema(), op.output_schema());
    assert_eq!(result.num_rows(), 1);
    assert_eq!(
        result.column(0).as_ref(),
        &arrow_array::Int64Array::from(vec![0])
    );
    assert!(op.completion().get().is_none());
    assert!(block_on(cursor.next()).is_none());
    assert!(op.completion().get().is_some());
}

#[test]
fn count_declines_even_unbound_filters_before_open() {
    use proximadb_data_model::ProximaValue;
    use proximadb_relational_types::Expr;
    let op = AnvaiReaderScan::count_rows(|_| panic!("must not open"))
        .with_scan_filter(&Expr::literal(ProximaValue::Boolean(false)));
    assert!(block_on(op.execute(stream::empty().boxed())).is_err());
    assert!(op.completion().get().is_none());
}

#[test]
fn visible_count_never_wraps() {
    assert_eq!(add_rows(i64::MAX - 1, 1).unwrap(), i64::MAX);
    assert!(add_rows(i64::MAX, 1).is_err());
}

#[test]
fn cancelled_after_count_delivery_cannot_certify_completion() {
    let (send, receive) = mpsc::channel();
    let op = AnvaiReaderScan::count_rows(move |run| {
        send.send(run.limits().cancellation).unwrap();
        run.terminal = empty_terminal();
        Ok(())
    });
    let mut cursor = block_on(op.execute(stream::empty().boxed())).unwrap();
    block_on(cursor.next()).unwrap().unwrap();
    receive.recv().unwrap().cancel();
    assert!(block_on(cursor.next()).unwrap().is_err());
    assert!(op.completion().get().is_none());
}
