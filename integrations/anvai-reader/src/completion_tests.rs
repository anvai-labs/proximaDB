//! Poll once, let the worker send successful EOF, then abandon the
//! unconsumed reply. No timers decide the order of these events.
use super::*;
use arrow_schema::{DataType, Field, Schema};
use futures::executor::block_on;
use std::task::{Context, Wake, Waker};
use std::time::Duration;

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
        run.terminal = Terminal::Complete(CompletedRunObservation {
            filter: None,
            scan: reader::published_reader::ReaderScanObservation {
                groups: Default::default(),
                file_open_queue: Default::default(),
            },
        });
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
