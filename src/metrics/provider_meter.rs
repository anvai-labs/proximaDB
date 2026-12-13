// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! ADR-100 PR-1: the root's provider-meter sink.
//!
//! The storage crate's metered HTTP connector reports each physical provider
//! request here. Ownership comes from the task-local per-query trace
//! (`io_trace::current_handle`); only a trace opened by
//! `instrument_with_stable_tenant` (which emits to billing at its end) can own
//! an entry. Where an entry lands:
//!
//! - an owner whose trace is still open: the trace's provider ledger, drained by
//!   the billing observer into `proximadb_object_store_provider_*_total`;
//! - an owner whose trace already emitted: straight into the same family, the
//!   trace's tenant with reason `late` (counted once: the ledger refuses it);
//! - no owner: `_operator` with reason `unscoped`; a credential request:
//!   `_operator` with reason `auth`.
//!
//! One ledger: the trace and the process-level path increment the same family.

use std::sync::Arc;

use futures::future::BoxFuture;
use proximadb_object_store::provider_meter::{
    CapturedOwner, LATE_REASON, MeterAttribution, ProviderMeterSink, ProviderRequestEntry,
};

use crate::metrics::consumption_metrics::{
    provider_owner_labels, record_provider_bytes, record_provider_requests,
};
use crate::observability::io_trace::{self, IoTrace};

/// See the module docs. Installed once at startup (`database.rs`).
#[derive(Debug, Default)]
pub struct IoTraceProviderMeterSink;

fn record_direct(labels: (&str, &str), entry: &ProviderRequestEntry) {
    let provider = entry.provider.as_str();
    record_provider_requests(
        labels,
        provider,
        entry.kind.as_str(),
        entry.status.as_str(),
        entry.requests,
    );
    record_provider_bytes(labels, provider, "out", entry.tier, entry.bytes_out);
    record_provider_bytes(labels, provider, "in", "", entry.bytes_in);
}

impl ProviderMeterSink for IoTraceProviderMeterSink {
    fn capture(&self) -> Option<CapturedOwner> {
        io_trace::current_handle()
            .filter(|trace| trace.is_billing_scope())
            .map(CapturedOwner::new)
    }

    fn record(&self, attribution: &MeterAttribution, entry: &ProviderRequestEntry) {
        match attribution {
            MeterAttribution::Operator(reason) => {
                record_direct(provider_owner_labels(None, "", reason.as_str()), entry);
            }
            MeterAttribution::Owner(owner) => match owner.downcast::<IoTrace>() {
                Some(trace) => {
                    let recorded = trace.record_provider_request(
                        entry.provider.as_str(),
                        entry.kind.as_str(),
                        entry.status.as_str(),
                        entry.requests,
                        entry.bytes_out,
                        entry.bytes_in,
                        entry.tier,
                    );
                    if recorded.is_err() {
                        let tenant = trace.tenant();
                        record_direct(
                            provider_owner_labels(tenant.as_deref(), LATE_REASON, LATE_REASON),
                            entry,
                        );
                    }
                }
                None => record_direct(provider_owner_labels(None, "", "unscoped"), entry),
            },
        }
    }

    fn scope<'a>(&self, owner: CapturedOwner, fut: BoxFuture<'a, ()>) -> BoxFuture<'a, ()> {
        match owner.downcast::<IoTrace>() {
            Some(trace) => Box::pin(io_trace::scope_with_handle(trace, fut)),
            None => fut,
        }
    }
}

/// Install the sink for every metered store (stores resolve it at use time).
pub fn install_provider_meter_sink() {
    proximadb_object_store::install_provider_meter_sink(Arc::new(IoTraceProviderMeterSink));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::consumption_metrics::{
        OBJECT_STORE_PROVIDER_REQUESTS_TOTAL, install_billing_observer,
    };
    use object_store::path::Path;
    use object_store::{ObjectStore, ObjectStoreExt, PutPayload, WriteMultipart};
    use proximadb_object_store::fake_provider::FakeProvider;
    use proximadb_object_store::{ProviderStoreOptions, provider_store};

    fn s3(fake: &FakeProvider, strict: Option<bool>) -> Arc<dyn ObjectStore> {
        let mut opts = ProviderStoreOptions::new()
            .with_config("aws_endpoint", "http://fake-s3.local:9000")
            .with_config("aws_access_key_id", "k")
            .with_config("aws_secret_access_key", "s")
            .with_config("aws_region", "us-east-1")
            .with_config("aws_virtual_hosted_style_request", "false")
            .with_config("allow_http", "true")
            .with_connector(Arc::new(fake.clone()))
            .with_sink(Arc::new(IoTraceProviderMeterSink));
        if let Some(strict) = strict {
            opts = opts.with_strict(strict);
        }
        provider_store("s3://bucket", opts).expect("store").0
    }

    fn count(tenant: &str, reason: &str, kind: &str, status: &str) -> u64 {
        OBJECT_STORE_PROVIDER_REQUESTS_TOTAL
            .with_label_values(&[tenant, reason, "s3", kind, status])
            .get() as u64
    }

    fn tenant_labels_in_family() -> Vec<String> {
        prometheus::default_registry()
            .gather()
            .into_iter()
            .filter(|f| f.name() == "proximadb_object_store_provider_requests_total")
            .flat_map(|f| f.get_metric().to_vec())
            .filter_map(|m| {
                m.get_label()
                    .iter()
                    .find(|l| l.name() == "tenant_id")
                    .map(|l| l.value().to_string())
            })
            .collect()
    }

    #[tokio::test]
    async fn instrumented_requests_are_billed_to_the_tenant_in_the_provider_family() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(false));
        io_trace::instrument_with_stable_tenant(
            Some("adr100-owner".to_string()),
            None,
            "test",
            async {
                store
                    .put(&Path::from("a"), PutPayload::from_static(b"abc"))
                    .await
                    .expect("put");
                store.get(&Path::from("a")).await.expect("get");
                store.head(&Path::from("a")).await.expect("head");
            },
        )
        .await;
        assert_eq!(count("adr100-owner", "", "put", "2xx"), 1);
        assert_eq!(count("adr100-owner", "", "get", "2xx"), 1);
        assert_eq!(count("adr100-owner", "", "head", "2xx"), 1);
        assert_eq!(fake.received().len(), 3);
        let labels = tenant_labels_in_family();
        assert!(
            labels.iter().all(|t| !t.is_empty() && t != "default"),
            "{labels:?}"
        );
    }

    /// ADR-100 D3 (PR-2): an operator owner scope (`instrument_operator`) is
    /// the FIRST user of the trace's operator-reason field: its entries emit
    /// `_operator` with the named reason, not `unscoped`, and they are owned
    /// (they pass strict mode).
    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn an_operator_scope_emits_its_reason_not_unscoped() {
        install_billing_observer();
        let before = count("_operator", "unscoped", "put", "2xx");
        let owned = count("_operator", "wal_manifest_log", "put", "2xx");
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        io_trace::instrument_operator("wal_manifest_log", "bg:wal_manifest", async {
            store
                .put(&Path::from("m"), PutPayload::from_static(b"x"))
                .await
                .expect("operator-scoped put");
        })
        .await;
        assert_eq!(
            count("_operator", "wal_manifest_log", "put", "2xx"),
            owned + 1
        );
        assert_eq!(count("_operator", "unscoped", "put", "2xx"), before);
    }

    /// ADR-100 D3 (PR-2): `with_collection_scope` is the background-work owner
    /// scope (flush, compaction, GC use it). A tenant scopes to the tenant; a
    /// collection with no resolvable owner is `_operator/ownerless_collection`.
    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn with_collection_scope_owns_entries_for_tenant_and_ownerless_collections() {
        install_billing_observer();
        let before = count("_operator", "unscoped", "put", "2xx");
        let owned = count("_operator", "ownerless_collection", "put", "2xx");
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        io_trace::with_collection_scope(Some("adr100-flush"), "bg:flush", async {
            store
                .put(&Path::from("f1"), PutPayload::from_static(b"x"))
                .await
                .expect("owned flush put");
        })
        .await;
        assert_eq!(count("adr100-flush", "", "put", "2xx"), 1);
        assert_eq!(count("_operator", "unscoped", "put", "2xx"), before);

        io_trace::with_collection_scope(None, "bg:flush", async {
            store
                .put(&Path::from("f2"), PutPayload::from_static(b"x"))
                .await
                .expect("ownerless flush put");
        })
        .await;
        assert_eq!(
            count("_operator", "ownerless_collection", "put", "2xx"),
            owned + 1
        );
        assert_eq!(count("_operator", "unscoped", "put", "2xx"), before);

        // An EMPTY tenant string is not an owner either.
        io_trace::with_collection_scope(Some(""), "bg:flush", async {
            store
                .put(&Path::from("f3"), PutPayload::from_static(b"x"))
                .await
                .expect("empty-tenant flush put");
        })
        .await;
        assert_eq!(
            count("_operator", "ownerless_collection", "put", "2xx"),
            owned + 2
        );
    }

    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn an_unscoped_or_bare_scope_request_is_operator_unscoped() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(false));
        let before = count("_operator", "unscoped", "put", "2xx");
        store
            .put(&Path::from("a"), PutPayload::from_static(b"x"))
            .await
            .expect("unscoped put");
        // A bare `scope()` never emits to billing, so it owns nothing.
        io_trace::scope(store.put(&Path::from("b"), PutPayload::from_static(b"x")))
            .await
            .expect("bare-scope put");
        assert_eq!(count("_operator", "unscoped", "put", "2xx"), before + 2);
        let labels = tenant_labels_in_family();
        assert!(
            labels.iter().all(|t| !t.is_empty() && t != "default"),
            "{labels:?}"
        );
    }

    #[tokio::test]
    async fn a_late_entry_is_counted_once_under_its_tenant() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(false));
        let handle = io_trace::instrument_with_stable_tenant(
            Some("adr100-late".to_string()),
            None,
            "test",
            async {
                store
                    .put(&Path::from("a"), PutPayload::from_static(b"abc"))
                    .await
                    .expect("put");
                io_trace::current_handle()
            },
        )
        .await
        .expect("trace handle");
        // The owning `instrument` returned and emitted; a request issued
        // through the captured handle now is late.
        io_trace::scope_with_handle(handle, store.get(&Path::from("a")))
            .await
            .expect("late get");
        assert_eq!(count("adr100-late", "", "put", "2xx"), 1);
        assert_eq!(count("adr100-late", "late", "get", "2xx"), 1);
        assert_eq!(
            count("adr100-late", "", "get", "2xx"),
            0,
            "not counted twice"
        );
        assert_eq!(
            count("adr100-late", "late", "put", "2xx"),
            0,
            "an on-time entry is not also counted late"
        );
        assert_eq!(fake.received().len(), 2);
    }

    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn background_provider_scopes_leave_legacy_billing_unchanged() {
        use crate::metrics::consumption_metrics::{
            OBJECT_STORE_REQUESTS_TOTAL, TASK_EXECUTION_TIME_MS,
        };

        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        let requests = |id: &str| OBJECT_STORE_REQUESTS_TOTAL.with_label_values(&[id]).get();
        let compute = |id: &str| {
            TASK_EXECUTION_TIME_MS
                .with_label_values(&[id, "adr100-shadow"])
                .get()
        };
        let tenant = "adr100-background";
        let caller = "adr100-caller";
        let wal = || count("_operator", "wal_manifest_log", "head", "4xx");
        let prev = wal();
        let default_before = compute("default");
        let head = || async {
            // The filesystem still records the logical request during shadow.
            io_trace::record_head();
            io_trace::record_compute_ms("adr100-shadow", 2);
            assert!(matches!(
                store.head(&Path::from("missing")).await,
                Err(object_store::Error::NotFound { .. })
            ));
        };
        io_trace::instrument_operator("wal_manifest_log", "bg:wal_manifest", head()).await;
        io_trace::with_collection_scope(Some(tenant), "bg:flush", head()).await;
        assert_eq!(wal(), prev + 1);
        assert_eq!(count(tenant, "", "head", "4xx"), 1);
        assert_eq!(compute("default"), default_before);
        assert_eq!(requests(tenant), 0.0);
        assert_eq!(compute(tenant), 0.0);

        // Before the new scopes, inline work inside a foreground query accrued
        // to that query. Its legacy meters must keep that attribution.
        io_trace::instrument(Some(caller.to_string()), "query", async {
            head().await;
            io_trace::with_collection_scope(Some(tenant), "bg:flush", async {
                head().await;
                io_trace::instrument_operator("wal_manifest_log", "bg:wal_manifest", head()).await;
            })
            .await;
        })
        .await;
        assert_eq!(count(caller, "", "head", "4xx"), 1);
        assert_eq!(count(tenant, "", "head", "4xx"), 2);
        assert_eq!(wal(), prev + 2);
        assert_eq!(requests(caller), 3.0);
        assert_eq!(compute(caller), 6.0);
        assert_eq!(requests(tenant), 0.0);
        assert_eq!(fake.received().len(), 5);
    }

    #[tokio::test]
    async fn nested_provider_ownership_preserves_the_query_cancellation_boundary() {
        use crate::metrics::consumption_metrics::{
            OBJECT_STORE_REQUESTS_TOTAL, TASK_EXECUTION_TIME_MS,
        };

        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        let legacy = |id: &str| OBJECT_STORE_REQUESTS_TOTAL.with_label_values(&[id]).get();
        let compute = |id: &str| {
            TASK_EXECUTION_TIME_MS
                .with_label_values(&[id, "adr100-cancel"])
                .get()
        };
        let head = || async {
            io_trace::record_head();
            io_trace::record_compute_ms("adr100-cancel", 3);
            assert!(matches!(
                store.head(&Path::from("missing")).await,
                Err(object_store::Error::NotFound { .. })
            ));
        };

        // Abandon the child after a completed HEAD. The parent query still
        // finishes, so that logical HEAD remains visible on its bill.
        io_trace::instrument(Some("adr100-complete".into()), "query", async {
            let (done, received) = tokio::sync::oneshot::channel();
            let work = io_trace::with_collection_scope(Some("adr100-child"), "bg:flush", async {
                head().await;
                done.send(()).unwrap();
                std::future::pending::<()>().await;
            });
            tokio::select! {
                _ = work => unreachable!(),
                signal = received => signal.unwrap(),
            }
        })
        .await;

        // Conversely a completed child must not post a legacy charge when
        // the enclosing query is abandoned before it can emit.
        let (done, received) = tokio::sync::oneshot::channel();
        let query = io_trace::instrument(Some("adr100-abandoned".into()), "query", async {
            io_trace::with_collection_scope(Some("adr100-child"), "bg:flush", head()).await;
            done.send(()).unwrap();
            std::future::pending::<()>().await;
        });
        tokio::select! {
            _ = query => unreachable!(),
            signal = received => signal.unwrap(),
        }
        assert_eq!(count("adr100-child", "", "head", "4xx"), 2);
        assert_eq!(legacy("adr100-child"), 0.0);
        assert_eq!(
            (compute("adr100-complete"), compute("adr100-abandoned")),
            (3.0, 0.0)
        );
        assert_eq!(
            (legacy("adr100-complete"), legacy("adr100-abandoned")),
            (1.0, 0.0)
        );
    }

    #[tokio::test]
    async fn cancelled_scope_bills_completed_requests_and_closes_captured_handles() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        let (signal, started) = tokio::sync::oneshot::channel();
        let worker = store.clone();
        let task = tokio::spawn(io_trace::with_collection_scope(
            Some("adr100-cancel"),
            "bg:flush",
            async move {
                worker
                    .put(&Path::from("partial"), PutPayload::from_static(b"x"))
                    .await
                    .unwrap();
                signal.send(io_trace::current_handle().unwrap()).unwrap();
                std::future::pending::<()>().await;
            },
        ));
        let trace = started.await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!(count("adr100-cancel", "", "put", "2xx"), 1);
        io_trace::scope_with_handle(trace, store.get(&Path::from("partial")))
            .await
            .unwrap();
        assert_eq!(count("adr100-cancel", "late", "get", "2xx"), 1);
        assert_eq!(fake.received().len(), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn multipart_parts_spawned_inside_object_store_keep_the_tenant() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(false));
        io_trace::instrument_with_stable_tenant(
            Some("adr100-multipart".to_string()),
            None,
            "test",
            async {
                let upload = store
                    .put_multipart(&Path::from("big"))
                    .await
                    .expect("create");
                let mut writer = WriteMultipart::new_with_chunk_size(upload, 1024);
                writer.write(&[1u8; 3000]);
                writer.finish().await.expect("complete");
            },
        )
        .await;
        assert_eq!(count("adr100-multipart", "", "multipart_create", "2xx"), 1);
        assert_eq!(count("adr100-multipart", "", "multipart_part", "2xx"), 3);
        assert_eq!(
            count("adr100-multipart", "", "multipart_complete", "2xx"),
            1
        );
    }
}
