// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A write of logs, metrics or spans that has answered success is in the log on disk.
//! Dropping a service here is a crash: nothing is written on the way out.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;

use super::{ObservabilityService, ObservabilityStorage};
use crate::proto::proximadb_v1::{
    LogEntry, MetricSample, ObservabilityNamespaceConfig, SqlValue, TraceData, sql_value::Value,
};
use crate::storage::persistence::write_ahead_log::wal_operations::{
    ObservabilityOperation, UnifiedWALOperation, UnifiedWALReader, UnifiedWALWriter,
    wal_segment_name,
};

async fn open(folder: &Path) -> Result<ObservabilityService> {
    let storage = ObservabilityStorage::new_with_wal(&folder.to_string_lossy()).await?;
    ObservabilityService::new(Arc::new(storage)).await
}

/// A writer on a fresh folder's log of logs and metrics; the folder lives as long as the writer.
async fn log_writer() -> Result<(tempfile::TempDir, UnifiedWALWriter)> {
    let folder = tempfile::tempdir()?;
    let wal = super::storage::observability_wal_dir(&folder.path().to_string_lossy());
    let writer = UnifiedWALWriter::new(wal).await?;
    Ok((folder, writer))
}

fn namespace(name: &str) -> ObservabilityNamespaceConfig {
    ObservabilityNamespaceConfig {
        name: name.to_string(),
        ..Default::default()
    }
}

fn log(message: &str) -> LogEntry {
    LogEntry {
        timestamp_ns: 1_000,
        message: message.to_string(),
        ..Default::default()
    }
}

/// Three rows of each kind that belong to one request.
async fn write(service: &ObservabilityService, name: &str) -> Result<()> {
    let field = SqlValue {
        value: Some(Value::StringValue("field".to_string())),
    };
    let with_fields = LogEntry {
        fields: HashMap::from([("key".to_string(), field)]),
        ..log(name)
    };
    let logs = vec![log(name), with_fields, log(name)];
    service.ingest_logs("ns", logs, None).await?;
    let metric = MetricSample {
        name: name.to_string(),
        value: 1.5,
        ..Default::default()
    };
    let metrics = (0..3).map(|timestamp_ns| MetricSample {
        timestamp_ns,
        ..metric.clone()
    });
    service.ingest_metrics("ns", metrics.collect()).await?;
    let spans = (0..3).map(|span| TraceData {
        trace_id: name.to_string(),
        span_id: span.to_string(),
        ..Default::default()
    });
    service.ingest_traces("ns", spans.collect()).await?;
    Ok(())
}

/// The number of logs, samples and spans with this name.
async fn count(service: &ObservabilityService, name: &str) -> Result<[usize; 3]> {
    let storage = service.storage();
    let logs = storage.query_logs("ns", 0, i64::MAX, 100).await?;
    let metrics = storage.query_metrics("ns", name, 0, i64::MAX).await?;
    let spans = storage.query_trace("ns", name).await?;
    let logs = logs.iter().filter(|log| log.message == name).count();
    Ok([logs, metrics.len(), spans.len()])
}

#[tokio::test]
async fn what_was_written_is_there_after_a_crash() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let service = open(folder.path()).await?;
    service.create_namespace(namespace("ns")).await?;
    service.create_namespace(namespace("dropped")).await?;
    write(&service, "first").await?;
    service.delete_namespace("dropped").await?;
    drop(service);

    // The namespace is still that of the first run: it takes more, and a second namespace
    // of its name would hide what is in it.
    let service = open(folder.path()).await?;
    assert_eq!(count(&service, "first").await?, [3, 3, 3]);
    write(&service, "second").await?;
    assert!(service.create_namespace(namespace("ns")).await.is_err());
    service.create_namespace(namespace("dropped")).await?;
    drop(service);

    let service = open(folder.path()).await?;
    assert_eq!(count(&service, "first").await?, [3, 3, 3]);
    assert_eq!(count(&service, "second").await?, [3, 3, 3]);
    Ok(())
}

/// The log cannot be written while its folder has another name.
#[tokio::test]
async fn a_write_that_the_log_did_not_take_is_an_error_and_is_not_read() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let service = open(folder.path()).await?;
    service.create_namespace(namespace("ns")).await?;
    write(&service, "before").await?;

    let wal = folder.path().join(super::storage::OBSERVABILITY_WAL_DIR);
    let away = folder.path().join("away");
    std::fs::rename(&wal, &away)?;
    let logs = service.ingest_logs("ns", vec![log("lost")], None).await;
    assert!(logs.is_err(), "logs: {logs:?}");
    let metric = MetricSample {
        name: "lost".to_string(),
        ..Default::default()
    };
    let metrics = service.ingest_metrics("ns", vec![metric]).await;
    assert!(metrics.is_err(), "metrics: {metrics:?}");
    let span = TraceData {
        trace_id: "lost".to_string(),
        ..Default::default()
    };
    let spans = service.ingest_traces("ns", vec![span]).await;
    assert!(spans.is_err(), "spans: {spans:?}");
    assert!(service.create_namespace(namespace("lost")).await.is_err());
    assert!(service.delete_namespace("ns").await.is_err());
    assert_eq!(count(&service, "lost").await?, [0, 0, 0]);

    std::fs::rename(&away, &wal)?;
    write(&service, "after").await?;
    drop(service);
    let service = open(folder.path()).await?;
    for (name, rows) in [("before", 3), ("lost", 0), ("after", 3)] {
        assert_eq!(count(&service, name).await?, [rows; 3], "{name}");
    }
    assert!(service.create_namespace(namespace("lost")).await.is_ok());
    Ok(())
}

/// The replay stops at an entry it cannot apply. A write to a namespace that the log never
/// created is not left out without a word: the open fails and names the namespace.
#[tokio::test]
async fn an_entry_of_the_log_that_cannot_be_applied_stops_the_open() -> Result<()> {
    let (folder, mut writer) = log_writer().await?;
    let orphan = UnifiedWALOperation::ObservabilityOp(ObservabilityOperation::WriteLog {
        namespace: "nobody".to_string(),
        log: log("a write whose namespace the log never made"),
    });
    writer.append_durable(orphan).await?;
    drop(writer);

    let error = match open(folder.path()).await {
        Ok(_) => panic!("the store opened without the write of the log"),
        Err(error) => format!("{error:#}"),
    };
    assert!(error.contains("nobody"), "{error}");
    Ok(())
}

/// A write that sits behind its own namespace's delete in the log was never answered: the
/// caller got "not found". The open goes on without it, and the log line names the namespace.
/// The other entries of the log are applied.
#[tokio::test]
async fn a_write_behind_its_namespace_s_delete_does_not_stop_the_open() -> Result<()> {
    let (folder, mut writer) = log_writer().await?;
    let made = |name: &str| ObservabilityOperation::CreateNamespace {
        namespace: name.to_string(),
        config_json: serde_json::to_string(&namespace(name)).expect("the namespace's settings"),
    };
    let put = |name: &str, message: &str| ObservabilityOperation::WriteLog {
        namespace: name.to_string(),
        log: log(message),
    };
    let gone = |name: &str| ObservabilityOperation::DeleteNamespace {
        namespace: name.to_string(),
    };
    for operation in [
        made("app"),
        made("other"),
        put("app", "before the delete"),
        put("other", "another namespace"),
        gone("app"),
        put("app", "behind the delete"),
        ObservabilityOperation::WriteMetric {
            namespace: "app".to_string(),
            metric: MetricSample {
                name: "behind the delete".to_string(),
                ..Default::default()
            },
        },
        put("other", "after the delete"),
    ] {
        writer
            .append_durable(UnifiedWALOperation::ObservabilityOp(operation))
            .await?;
    }
    drop(writer);

    let service = open(folder.path()).await?;
    async fn messages(service: &ObservabilityService, name: &str) -> Result<Vec<String>> {
        let logs = service.storage().query_logs(name, 0, i64::MAX, 100).await?;
        Ok(logs.into_iter().map(|log| log.message).collect())
    }
    assert_eq!(
        messages(&service, "other").await?,
        ["another namespace", "after the delete"]
    );
    // The namespace the log deleted is gone. Created again, it holds nothing.
    assert!(
        service
            .storage()
            .query_logs("app", 0, i64::MAX, 100)
            .await
            .is_err()
    );
    service.create_namespace(namespace("app")).await?;
    assert!(messages(&service, "app").await?.is_empty());
    assert_eq!(
        service
            .storage()
            .query_metrics("app", "behind the delete", 0, i64::MAX)
            .await?
            .len(),
        0
    );
    Ok(())
}

/// A write that was answered is applied at the next start. Once its namespace is deleted, a
/// write to it is not answered, and the namespace is gone at the next start.
#[tokio::test]
async fn an_answered_write_is_there_after_a_restart_and_a_deleted_namespace_stays_gone()
-> Result<()> {
    let folder = tempfile::tempdir()?;
    let service = open(folder.path()).await?;
    service.create_namespace(namespace("ns")).await?;
    service
        .ingest_logs("ns", vec![log("answered")], None)
        .await?;
    drop(service);

    let service = open(folder.path()).await?;
    let logs = service.storage().query_logs("ns", 0, i64::MAX, 100).await?;
    let messages: Vec<String> = logs.into_iter().map(|log| log.message).collect();
    assert_eq!(messages, ["answered"]);
    service.delete_namespace("ns").await?;
    let late = service.ingest_logs("ns", vec![log("late")], None).await;
    assert!(late.is_err(), "a write to a deleted namespace was answered");
    drop(service);

    let service = open(folder.path()).await?;
    let late = service
        .ingest_logs("ns", vec![log("late again")], None)
        .await;
    assert!(late.is_err(), "the deleted namespace came back by itself");
    Ok(())
}

/// Writers that keep writing while their namespace is deleted. A delete holds the namespaces
/// for writing from before its own log write, and a write holds them for reading across its
/// own: no write to the namespace is in the log behind its delete, so none is answered after
/// it. Every write that was answered is there after a restart, seen on a namespace that stays.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_write_is_logged_behind_its_namespace_s_delete() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let service = Arc::new(open(folder.path()).await?);
    service.create_namespace(namespace("ns")).await?;
    service.create_namespace(namespace("keep")).await?;
    let answered = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut writers = Vec::new();
    for writer in 0..8 {
        let service = Arc::clone(&service);
        let answered = Arc::clone(&answered);
        writers.push(tokio::spawn(async move {
            for at in 0..64 {
                let message = format!("writer {writer}, write {at}");
                if service
                    .ingest_logs("ns", vec![log(&message)], None)
                    .await
                    .is_err()
                {
                    break;
                }
                // The same write to a namespace that stays: it shows what a restart keeps.
                service
                    .ingest_logs("keep", vec![log(&message)], None)
                    .await
                    .expect("a write to the namespace that stays");
                answered.lock().expect("the list").push(message);
            }
        }));
    }
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    service.delete_namespace("ns").await?;
    for writer in writers {
        writer.await.expect("a writer");
    }
    let answered: Vec<String> = answered.lock().expect("the list").clone();
    assert!(!answered.is_empty(), "no write was answered");

    let wal = super::storage::observability_wal_dir(&folder.path().to_string_lossy());
    let entries = UnifiedWALReader::new(wal).await?.read_all().await?;
    let mut delete_at = None;
    let mut behind = 0;
    for (at, entry) in entries.iter().enumerate() {
        let UnifiedWALOperation::ObservabilityOp(op) = &entry.operation else {
            continue;
        };
        if matches!(
            op,
            ObservabilityOperation::DeleteNamespace { namespace } if namespace == "ns"
        ) {
            delete_at = Some(at);
        } else if op.written_namespace() == Some("ns") && delete_at.is_some() {
            behind += 1;
        }
    }
    assert!(delete_at.is_some(), "the delete is in the log");
    assert_eq!(behind, 0, "a write to the namespace is behind its delete");

    drop(service);
    let service = open(folder.path()).await?;
    assert!(
        service
            .storage()
            .query_logs("ns", 0, i64::MAX, 10)
            .await
            .is_err(),
        "the deleted namespace came back"
    );
    let logs = service
        .storage()
        .query_logs("keep", 0, i64::MAX, 10_000)
        .await?;
    let mut stored: Vec<String> = logs.into_iter().map(|log| log.message).collect();
    let mut answered = answered;
    stored.sort();
    answered.sort();
    assert_eq!(stored, answered);
    Ok(())
}

/// A server before 2026-12-29 wrote a batch again in a new segment after a failed flush, so a
/// log can hold an entry twice. It is read once.
#[tokio::test]
async fn an_entry_that_is_in_two_segments_is_read_once() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let path = folder.path().to_string_lossy().into_owned();
    let mut writer = UnifiedWALWriter::new(path.clone()).await?;
    for name in ["one", "two"] {
        let made = ObservabilityOperation::CreateNamespace {
            namespace: name.to_string(),
            config_json: serde_json::to_string(&namespace(name))?,
        };
        writer
            .append_durable(UnifiedWALOperation::ObservabilityOp(made))
            .await?;
    }
    drop(writer);
    let first = format!("{path}/{}", wal_segment_name(0));
    let again = format!("{path}/{}", wal_segment_name(1));
    std::fs::copy(&first, &again)?;

    let entries = UnifiedWALReader::new(path).await?.read_all().await?;
    let sequences: Vec<_> = entries.iter().map(|entry| entry.sequence_number).collect();
    assert_eq!(sequences, [0, 1]);
    Ok(())
}
