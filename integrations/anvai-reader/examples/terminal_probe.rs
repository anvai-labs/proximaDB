//! Loopback driver for tests/terminal.py. The worker retains the typed
//! failure for this check while the public Pipeline delivers a redacted error.
#![forbid(unsafe_code)]

use arrow_array::Int64Array;
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, executor::block_on, stream};
use pgdatalake_core::{
    catalog::run_input::{RunRecord, RunRequest},
    published_reader::{
        ReaderAdmission, S3RequestMeter, StorageCredentials, VisibleReadError,
        run::{RecordedRun, RunAccess, RunEnrollment},
        s3_run::S3PublishedTable,
    },
    storage::StorageError,
};
use proximadb_anvai_reader::{AnvaiReaderScan, S3RunBinding};
use proximadb_execution_contracts::{BatchStream, ExecutionError, Pipeline};
use std::{
    io::{self, Write},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
};

#[derive(serde::Deserialize)]
struct Input {
    request: String,
    record: String,
    table_uuid: uuid::Uuid,
    root: String,
    port: u16,
    pointer: String,
}

fn command() -> String {
    let mut s = String::new();
    io::stdin().read_line(&mut s).unwrap();
    s.trim().to_owned()
}

fn requests(meter: &S3RequestMeter) -> u64 {
    let x = meter.snapshot();
    [x.whole_get, x.range_get, x.head, x.list, x.other]
        .iter()
        .map(|r| r.attempts())
        .sum()
}

fn deliver(out: &mut BatchStream, owner: &ReaderAdmission) {
    let batch = block_on(out.next()).unwrap().unwrap();
    assert_eq!(owner.retained_batches(), 1);
    let values = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .iter()
        .collect::<Vec<_>>();
    println!("{}", serde_json::to_string(&values).unwrap());
    io::stdout().flush().unwrap();
}

fn main() {
    let input: Input = serde_json::from_str(&command()).unwrap();
    let meter = S3RequestMeter::default();
    let owner = ReaderAdmission::new(1, 1, 1 << 20);
    let grants = Arc::new(AtomicUsize::new(0));
    let worker_meter = meter.clone();
    let worker_grants = grants.clone();
    let (send_token, token) = mpsc::channel();
    let (done, worker) = mpsc::channel();
    let field = Field::new("score", DataType::Int64, false).with_metadata(
        std::collections::HashMap::from([("PARQUET:field_id".into(), "7".into())]),
    );
    let scan = AnvaiReaderScan::new(
        Arc::new(Schema::new(vec![field])),
        1,
        1 << 20,
        move |host| {
            send_token.send(host.limits().cancellation).unwrap();
            let request = RunRequest::decode(input.request.as_bytes()).unwrap();
            let record = RunRecord::decode(input.record.as_bytes()).unwrap();
            let table = S3PublishedTable::new(
                input.root,
                &format!("http://127.0.0.1:{}", input.port),
                "us-west-2".into(),
            )?
            .with_catalog_identity(&["terminal", "orders"])
            .with_request_meter(worker_meter);
            let enrollment = RunEnrollment {
                installation: "trial",
                authority: "smoke",
                profile: "direct-s3",
                binding_id: "sales",
                generation: 1,
                reference: "main",
                table_uuid: input.table_uuid,
            };
            let result = host.s3(
                S3RunBinding {
                    table: &table,
                    enrollment,
                },
                RecordedRun {
                    request: &request,
                    record: &record,
                    run_id: "job",
                    alias: "sales",
                },
                StorageCredentials {
                    access_key_id: "fixture".into(),
                    secret_access_key: "fixture".into(),
                },
                || {
                    worker_grants.fetch_add(1, Ordering::Relaxed);
                    Ok(RunAccess::Direct { generation: 1 })
                },
                || Ok(input.pointer),
                || {},
            );
            done.send(match &result {
                Ok(()) => "eof",
                Err(VisibleReadError::Storage(StorageError::Decode(_))) => "error",
                Err(VisibleReadError::Storage(StorageError::ReadInterrupted)) => "cancelled",
                Err(e) => panic!("{e}"),
            })
            .unwrap();
            result
        },
    )
    .unwrap()
    .with_reader_admission(&owner);
    let complete = scan.completion();
    let pipe = Pipeline::new(vec![Box::new(scan)]);
    let mut out = block_on(pipe.execute(stream::empty().boxed())).unwrap();
    deliver(&mut out, &owner);
    assert!(complete.get().is_none());
    let cancel = token.try_recv().unwrap();
    let mode = command();
    if mode == "eof" {
        deliver(&mut out, &owner);
        assert!(complete.get().is_none());
    }
    // Only the harness that observed the blocked GET can request cancellation.
    let listener = (mode == "cancelled").then(|| {
        std::thread::spawn(move || {
            assert_eq!(command(), "cancel");
            cancel.cancel();
        })
    });
    let response = block_on(out.next());
    // Inspect the consumer result and admission state before synchronizing
    // with any helper. An extra batch must fail immediately, even if the
    // worker is waiting for a third demand.
    if mode == "eof" {
        assert!(response.is_none());
    } else {
        assert!(matches!(
            response,
            Some(Err(ExecutionError::Execution(message))) if message == "published reader declined or stopped"
        ));
    }
    assert_eq!(
        (
            owner.active_streams(),
            owner.retained_batches(),
            owner.retained_bytes()
        ),
        (0, 0, 0)
    );
    let status = worker
        .try_recv()
        .expect("worker must finish before terminal delivery");
    assert_eq!(status, mode);
    assert_eq!(complete.get().is_some(), status == "eof");
    if let Some(thread) = listener {
        thread.join().unwrap();
    }
    // A fused stream must stay closed without a new grant, a request or
    // a transition from failed to completed on the next poll.
    let before = (requests(&meter), grants.load(Ordering::Relaxed));
    assert!(before.0 > 0 && before.1 > 0);
    assert!(block_on(out.next()).is_none());
    assert_eq!(complete.get().is_some(), status == "eof");
    assert_eq!(before, (requests(&meter), grants.load(Ordering::Relaxed)));
    println!(
        "{}",
        serde_json::json!({
            "terminal_status": status,
            "complete": complete.get().is_some(),
            "consumer_after_terminal": "fused",
            "requests_started_after_terminal": requests(&meter) - before.0,
            "grant_checks_after_terminal": grants.load(Ordering::Relaxed) - before.1,
        })
    );
}
