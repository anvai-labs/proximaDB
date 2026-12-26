//! The fake host exercises the same trusted binding and completion hooks as
//! the qualification server, including on the native CI unit-test lane.
use super::{BoundInput, Limits, Receipt, Source};
use crate::query::execution::ExecutionControls;
use crate::query::execution::native_published::{BindingError, PublishedHost, inspect};
use proximadb_catalog::{
    CatalogColumn, CatalogPhysicalFormat, CatalogStorageLayout, CatalogTableSchema,
};
use proximadb_data_model::ProximaType;
use proximadb_runtime::{OwnedPortIdentity, PortIdentity};
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

#[derive(Default)]
struct Host {
    input: Arc<Source>,
    cancelled: AtomicBool,
    complete: AtomicUsize,
    log: Option<TestJournal>,
}

impl PublishedHost for Host {
    fn attempt_log(&self) -> Option<&dyn NativeAttemptLog> {
        self.log.as_ref().map(|log| log as _)
    }

    fn bind(
        &self,
        who: &OwnedPortIdentity,
        _: &str,
        table: &CatalogTableSchema,
    ) -> Result<Arc<dyn BoundInput>, BindingError> {
        if who.tenant_id.as_deref() != Some("authorized") {
            return Err(BindingError::Denied);
        }
        if table.name != "t" {
            return Err(BindingError::Stale);
        }
        Ok(self.input.clone())
    }

    fn limits(&self, _: &OwnedPortIdentity) -> Limits {
        let cancelled = self.cancelled.load(Ordering::SeqCst);
        Limits {
            cancelled: Arc::new(move || cancelled),
            ..Limits::default()
        }
    }

    fn completed(&self, _: &OwnedPortIdentity, _: [u8; 32], receipt: &Receipt) {
        assert_eq!(receipt.scans, 1);
        self.complete.fetch_add(1, Ordering::SeqCst);
    }
}

fn enrolled() -> CatalogTableSchema {
    let mut table = CatalogTableSchema::new("t");
    for (i, name) in ["unused", "k", "amount"].into_iter().enumerate() {
        table
            .columns
            .push(CatalogColumn::new(i as i32 + 1, name, ProximaType::Int64));
    }
    table
        .storage_layouts
        .push(CatalogStorageLayout::external_authoritative(
            "private_layout",
            CatalogPhysicalFormat::Iceberg,
            "s3://private/object",
        ));
    table
}

#[tokio::test]
async fn inspection_binds_each_time_and_analyze_completes_once() {
    let host = Arc::new(Host::default());
    let submit = |tenant: &str, table, analyze, controls| {
        inspect(
            host.clone(),
            "SELECT k FROM t WHERE k = 2",
            HashMap::from([("t".into(), table)]),
            PortIdentity::for_tenant(tenant).into_owned(),
            controls,
            Instant::now(),
            analyze,
        )
    };
    let preview = submit(
        "authorized",
        enrolled(),
        false,
        ExecutionControls::default(),
    )
    .await
    .unwrap();
    let preview = serde_json::to_value(preview).unwrap();
    assert_eq!(preview["mode"], "plan");
    assert!(preview.get("actual").is_none());
    assert!(!preview.to_string().contains("private"));
    for analyze in [false, true] {
        let denied = submit("other", enrolled(), analyze, ExecutionControls::default()).await;
        assert!(denied.err().unwrap().starts_with("42501:"));
        let mut stale = enrolled();
        stale.name = "old".into();
        assert!(
            submit("authorized", stale, analyze, ExecutionControls::default())
                .await
                .err()
                .unwrap()
                .starts_with("55000:")
        );
        let mut changed = enrolled();
        changed.columns[1].nullable = false;
        assert!(
            submit("authorized", changed, analyze, ExecutionControls::default())
                .await
                .is_err()
        );
        host.cancelled.store(true, Ordering::SeqCst);
        assert!(
            submit(
                "authorized",
                enrolled(),
                analyze,
                ExecutionControls::default()
            )
            .await
            .err()
            .unwrap()
            .starts_with("57014:")
        );
        host.cancelled.store(false, Ordering::SeqCst);
    }
    assert_eq!(host.input.opens.load(Ordering::SeqCst), 0);
    assert_eq!(host.complete.load(Ordering::SeqCst), 0);
    let profile = submit("authorized", enrolled(), true, ExecutionControls::default())
        .await
        .unwrap();
    let profile = serde_json::to_value(profile).unwrap();
    assert_eq!(profile["mode"], "analyze");
    assert_eq!(profile["plan"], preview["plan"]);
    assert_eq!(profile["actual"]["rows"], 2);
    assert_eq!(host.input.opens.load(Ordering::SeqCst), 1);
    assert_eq!(host.complete.load(Ordering::SeqCst), 1);
    let capped = ExecutionControls {
        max_rows: Some(1),
        ..ExecutionControls::default()
    };
    assert!(
        submit("authorized", enrolled(), true, capped)
            .await
            .is_err()
    );
    assert_eq!(host.complete.load(Ordering::SeqCst), 1);
}

use crate::query::execution::native_published::{
    AttemptFailure, AttemptStage, AttemptWriteError, NativeAttemptEvent, NativeAttemptLog,
};
use std::sync::Mutex;
use uuid::Uuid;

#[derive(Default)]
struct TestJournal {
    records: Mutex<Vec<(Uuid, NativeAttemptEvent)>>,
    released: Mutex<Vec<Uuid>>,
    reject: AtomicUsize,
    pause_terminal: Option<tokio::sync::Notify>,
    cancel_on_conversion: Option<Arc<AtomicBool>>,
}

#[async_trait::async_trait]
impl NativeAttemptLog for TestJournal {
    fn release(&self, id: Uuid) {
        self.released.lock().unwrap().push(id);
    }

    async fn record(
        &self,
        _: &OwnedPortIdentity,
        id: Uuid,
        event: NativeAttemptEvent,
    ) -> Result<(), AttemptWriteError> {
        if let Some(started) = &self.pause_terminal
            && matches!(event, NativeAttemptEvent::Converted { .. })
        {
            started.notify_one();
            std::future::pending::<()>().await;
        }
        let mut records = self.records.lock().unwrap();
        if self.reject.load(Ordering::SeqCst) == records.len() + 1 {
            return Err(AttemptWriteError);
        }
        if matches!(event, NativeAttemptEvent::Converted { .. })
            && let Some(flag) = &self.cancel_on_conversion
        {
            flag.store(true, Ordering::SeqCst);
        }
        records.push((id, event));
        Ok(())
    }
}

#[tokio::test]
async fn journal_failure_never_admits_or_completes_an_unrecorded_read() {
    let host = Arc::new(Host {
        log: Some(TestJournal::default()),
        ..Default::default()
    });
    let log = host.log.as_ref().unwrap();
    let submit = |analyze| {
        inspect(
            host.clone(),
            "SELECT k FROM t WHERE k = 2",
            HashMap::from([("t".into(), enrolled())]),
            PortIdentity::for_tenant("authorized").into_owned(),
            ExecutionControls::default(),
            Instant::now(),
            analyze,
        )
    };
    log.reject.store(1, Ordering::SeqCst);
    submit(false).await.unwrap();
    assert!(submit(true).await.err().unwrap().starts_with("58030: "));
    assert_eq!(host.input.opens.load(Ordering::SeqCst), 0);
    log.reject.store(2, Ordering::SeqCst);
    assert!(submit(true).await.err().unwrap().starts_with("58030: "));
    assert_eq!(host.input.opens.load(Ordering::SeqCst), 1);
    assert_eq!(host.complete.load(Ordering::SeqCst), 0);
    log.reject.store(0, Ordering::SeqCst);
    submit(true).await.unwrap();
    assert_eq!(host.complete.load(Ordering::SeqCst), 1);
    let records = log.records.lock().unwrap();
    assert_eq!(records.len(), 3);
    assert_eq!(*log.released.lock().unwrap(), [records[0].0, records[1].0]);
    assert_ne!(records[0].0, records[1].0);
    assert_eq!(records[1].0, records[2].0);
    assert!(matches!(
        records[2].1,
        NativeAttemptEvent::Converted {
            rows: 2,
            scans: 1,
            filter_bindings: crate::datafusion::native_tiles::FilterBindingCounts {
                bound: 0,
                declined: 0,
                unreported: 1,
            },
            ..
        }
    ));
}

#[tokio::test]
async fn attempts_reconcile_binding_cancellation_planning_and_budget_failures() {
    use crate::query::execution::native_published::execute;
    let host = Arc::new(Host {
        log: Some(TestJournal::default()),
        ..Default::default()
    });
    for (tenant, sql, controls, stage, reason) in [
        (
            "other",
            "SELECT k FROM t",
            ExecutionControls::default(),
            AttemptStage::Binding,
            AttemptFailure::Denied,
        ),
        (
            "authorized",
            "SELECT k FROM t",
            ExecutionControls {
                cancellation_flag: Some(Arc::new(AtomicBool::new(true))),
                ..Default::default()
            },
            AttemptStage::Binding,
            AttemptFailure::Cancelled,
        ),
        (
            "authorized",
            "SELECT missing_column FROM t",
            ExecutionControls::default(),
            AttemptStage::Planning,
            AttemptFailure::Other,
        ),
        (
            "authorized",
            "SELECT k FROM t",
            ExecutionControls {
                max_rows: Some(1),
                ..Default::default()
            },
            AttemptStage::Execution,
            AttemptFailure::Budget,
        ),
    ] {
        let result = execute(
            host.clone(),
            sql,
            HashMap::from([("t".into(), enrolled())]),
            PortIdentity::for_tenant(tenant).into_owned(),
            controls,
            Instant::now(),
        )
        .await;
        assert!(result.is_err());
        let records = host.log.as_ref().unwrap().records.lock().unwrap();
        let pair = &records[records.len() - 2..];
        assert_eq!(pair[0].0, pair[1].0);
        assert!(matches!(pair[0].1, NativeAttemptEvent::Started { .. }));
        assert!(
            matches!(pair[1].1, NativeAttemptEvent::Failed {stage:s,reason:r,..} if stage==s && reason==r),
            "{:?}",
            pair[1]
        );
    }
    assert_eq!(host.complete.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn cancellation_during_journal_commit_withholds_success_after_conversion() {
    let flag = Arc::new(AtomicBool::new(false));
    let host = Arc::new(Host {
        log: Some(TestJournal {
            cancel_on_conversion: Some(flag.clone()),
            ..Default::default()
        }),
        ..Default::default()
    });
    let result = inspect(
        host.clone(),
        "SELECT k FROM t WHERE k = 2",
        HashMap::from([("t".into(), enrolled())]),
        PortIdentity::for_tenant("authorized").into_owned(),
        ExecutionControls {
            cancellation_flag: Some(flag),
            ..Default::default()
        },
        Instant::now(),
        true,
    )
    .await;
    assert!(result.err().unwrap().starts_with("57014: "));
    assert_eq!(host.complete.load(Ordering::SeqCst), 0);
    let log = host.log.as_ref().unwrap();
    let records = log.records.lock().unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(*log.released.lock().unwrap(), [records[0].0]);
    assert_eq!(
        *host.input.scopes.lock().unwrap(),
        [Some((records[0].0, 1))]
    );
    assert!(matches!(
        records[1].1,
        NativeAttemptEvent::Converted { rows: 2, .. }
    ));
}

#[tokio::test]
async fn dropping_a_pending_terminal_releases_the_attempt_without_a_success_callback() {
    let host = Arc::new(Host {
        log: Some(TestJournal {
            pause_terminal: Some(tokio::sync::Notify::new()),
            ..Default::default()
        }),
        ..Default::default()
    });
    let log = host.log.as_ref().unwrap();
    tokio::select! {
        _ = log.pause_terminal.as_ref().unwrap().notified() => {}
        _ = inspect(
            host.clone(), "SELECT k FROM t WHERE k = 2",
            HashMap::from([("t".into(), enrolled())]),
            PortIdentity::for_tenant("authorized").into_owned(),
            ExecutionControls::default(), Instant::now(), true,
        ) => panic!("terminal unexpectedly completed"),
        _ = tokio::time::sleep(std::time::Duration::from_secs(10)) => panic!("terminal never reached"),
    }
    let records = log.records.lock().unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(*log.released.lock().unwrap(), [records[0].0]);
    assert_eq!(host.complete.load(Ordering::SeqCst), 0);
}
