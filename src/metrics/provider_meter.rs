// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! ADR-100 PR-1: the root's provider-meter sink.
//!
//! The storage crate's metered HTTP connector reports each physical provider
//! request here. Ownership comes from the task-local per-query trace
//! (`io_trace::current_handle`); only a trace that both emits to billing at its
//! end AND has an owner by THE rule (`io_trace::normalize_owner`: a tenant, or a
//! named operator reason) can own an entry. A billing scope without an owner
//! owns nothing, exactly like a bare `scope()` — strict mode refuses its
//! requests instead of being bypassed (PR-2 review F6). Where an entry lands:
//!
//! - an owner whose trace is still open: the trace's provider ledger, drained by
//!   the billing observer into `proximadb_object_store_provider_*_total`;
//! - an owner whose trace already emitted: straight into the same family (the
//!   ledger refuses it, so it is counted once) — a tenant's trace with its
//!   tenant and reason `late`, an operator scope with its named reason;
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
    provider_scope_labels, record_provider_bytes, record_provider_requests,
};
use crate::observability::io_trace::{self, IoTrace, OwnerRef};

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

/// A late entry (a request through a captured handle after its trace emitted):
/// a tenant's trace keeps its tenant with reason `late` (D3: a late request is
/// counted once, under its tenant, marked late). An operator-line trace keeps
/// its named reason instead: lateness is a tenant-line concern (a tenant's
/// request arriving after its scope emitted), while on the operator line the
/// reason is what the operator-share alert groups by, and `_operator/late`
/// would merge the manifest log, an unattributed collection and a default
/// tenant into one unactionable bucket. Never a tenant, never `default`.
fn late_labels(trace: &IoTrace) -> (String, String) {
    let tenant = trace.tenant();
    let operator = || proximadb_object_store::provider_meter::OPERATOR_TENANT.to_string();
    match io_trace::normalize_owner(tenant.as_deref(), trace.operator_reason()) {
        Some(OwnerRef::Tenant(tenant)) => (tenant.to_string(), LATE_REASON.to_string()),
        Some(OwnerRef::Operator(reason)) => (operator(), reason.to_string()),
        // Unreachable for a captured owner (the sink never captures a trace
        // that owns nothing); kept total rather than panicking.
        None => (operator(), LATE_REASON.to_string()),
    }
}

impl ProviderMeterSink for IoTraceProviderMeterSink {
    fn capture(&self) -> Option<CapturedOwner> {
        io_trace::current_handle()
            .filter(|trace| trace.is_billing_scope() && trace.provider_owner().is_some())
            .map(CapturedOwner::new)
    }

    fn record(&self, attribution: &MeterAttribution, entry: &ProviderRequestEntry) {
        match attribution {
            MeterAttribution::Operator(reason) => {
                record_direct(provider_scope_labels(None, Some(reason.as_str())), entry);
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
                        let (tenant, reason) = late_labels(&trace);
                        record_direct((&tenant, &reason), entry);
                    }
                }
                None => record_direct(provider_scope_labels(None, None), entry),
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

    fn s3(fake: &FakeProvider, strict: Option<bool>) -> Arc<dyn ObjectStore> {
        crate::testing::fake_provider_store("bucket", fake, strict)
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

    /// ADR-100 D2 (PR-2 review F6): the shapes that are not a tenant own
    /// nothing. Whitespace, the reserved `_operator` segment and an empty id
    /// are not owners: a request scope carrying one is `_operator/unscoped`
    /// and strict mode refuses it like any other unscoped call, instead of an
    /// ownerless billing scope bypassing the gate. A background scope carrying
    /// one is `_operator/ownerless_collection`, never a tenant label. An
    /// operator scope with a blank reason owns nothing either.
    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn shapes_that_are_not_a_tenant_own_nothing() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(false));
        let unscoped = || count("_operator", "unscoped", "put", "2xx");
        let ownerless = || count("_operator", "ownerless_collection", "put", "2xx");
        let blank_reason = || count("_operator", "", "put", "2xx");
        let (before, ownerless_before, blank_before) = (unscoped(), ownerless(), blank_reason());
        let put = |store: Arc<dyn ObjectStore>| {
            let store = store.clone();
            async move {
                store
                    .put(&Path::from("w"), PutPayload::from_static(b"x"))
                    .await
            }
        };
        for tenant in ["   ", "_operator", ""] {
            io_trace::instrument(Some(tenant.to_string()), "req", put(store.clone()))
                .await
                .expect("put");
            io_trace::with_collection_scope(Some(tenant), "bg:flush", put(store.clone()))
                .await
                .expect("put");
        }
        assert_eq!(unscoped(), before + 3, "request scopes without an owner");
        assert_eq!(ownerless(), ownerless_before + 3);
        assert_eq!(
            count("   ", "", "put", "2xx"),
            0,
            "whitespace is not a tenant"
        );
        assert_eq!(
            count("_operator", "", "put", "2xx"),
            blank_before,
            "no blank reason"
        );

        io_trace::instrument_operator("   ", "bg:blank", put(store.clone()))
            .await
            .expect("put");
        assert_eq!(
            unscoped(),
            before + 4,
            "a blank operator reason is unscoped"
        );

        // Strict mode: none of these shapes may own a request.
        let strict = s3(&fake, Some(true));
        async fn refused<F>(fut: F)
        where
            F: std::future::Future<Output = object_store::Result<object_store::PutResult>>,
        {
            let err = fut
                .await
                .expect_err("strict mode refuses an unowned request");
            assert!(err.to_string().contains("no owning billing scope"), "{err}");
        }
        for tenant in ["   ", "_operator", ""] {
            let store = strict.clone();
            refused(io_trace::instrument(
                Some(tenant.to_string()),
                "req",
                put(store),
            ))
            .await;
        }
        // The shape `sst/warming.rs` used for the shared replay: a billing
        // scope with no tenant at all.
        refused(io_trace::instrument(
            None,
            "warm.replay",
            put(strict.clone()),
        ))
        .await;
        refused(io_trace::instrument_operator(
            "  ",
            "bg:blank",
            put(strict.clone()),
        ))
        .await;
        assert_eq!(
            fake.received().len(),
            7,
            "only the owned requests reached the provider"
        );
    }

    /// ADR-100 D2 (PR-2 review F6): `default` is never a tenant label in the
    /// provider family. A default-tenant trace — every request on a
    /// single-tenant server — lands on the operator line with a named reason,
    /// and it still owns its requests (strict mode passes). Surrounding
    /// whitespace is trimmed, as the ownership rule trims tenant ids.
    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn a_default_tenant_trace_goes_to_the_operator_line() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        let put = || {
            let store = store.clone();
            async move {
                store
                    .put(&Path::from("d"), PutPayload::from_static(b"x"))
                    .await
                    .expect("a default-tenant trace owns its request");
            }
        };
        let operator = || count("_operator", "default_tenant", "put", "2xx");
        let before = operator();
        io_trace::instrument(Some("default".to_string()), "req", put()).await;
        io_trace::instrument(Some(" default ".to_string()), "req", put()).await;
        io_trace::with_collection_scope(Some("default"), "bg:flush", put()).await;
        io_trace::with_collection_scope(Some("default"), "bg:flush", async {
            // The stamped tenant is unchanged: engine-side consumers that key
            // by `current_tenant()` still see `default`.
            assert_eq!(io_trace::current_tenant().as_deref(), Some("default"));
        })
        .await;
        assert_eq!(count("default", "", "put", "2xx"), 0);
        assert_eq!(count(" default ", "", "put", "2xx"), 0);
        assert_eq!(operator(), before + 3);
        assert_eq!(fake.received().len(), 3);
    }

    /// ADR-100 D2: the owner rule and the connector name the operator line by
    /// the same reserved segment. The observability crate and the object-store
    /// crate are siblings and share no crate that could own the constant, so
    /// each holds one; this holds the two equal.
    #[test]
    fn the_operator_line_is_the_same_segment_in_both_crates() {
        assert_eq!(
            io_trace::OPERATOR_LINE,
            proximadb_object_store::provider_meter::OPERATOR_TENANT
        );
    }

    /// ADR-100 D3 (PR-2 review F6): an operator reason is trimmed; the scope
    /// emits exactly that reason, never a blank one.
    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn an_operator_reason_is_trimmed() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        let named = || count("_operator", "wal_manifest_log", "put", "2xx");
        let before = named();
        io_trace::instrument_operator("  wal_manifest_log  ", "bg:wal_manifest", async {
            store
                .put(&Path::from("m"), PutPayload::from_static(b"x"))
                .await
                .expect("operator-scoped put");
        })
        .await;
        assert_eq!(named(), before + 1);
        assert_eq!(count("_operator", "  wal_manifest_log  ", "put", "2xx"), 0);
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

    /// ADR-100 D3: a late entry keeps its owner. A tenant's late request is
    /// `<tenant>/late` (`a_late_entry_is_counted_once_under_its_tenant`); an
    /// operator scope's late request keeps its NAMED reason, instead of being
    /// merged into one `_operator/late` bucket with every other operator scope.
    #[tokio::test]
    #[serial_test::serial(adr100_operator_line)]
    async fn a_late_entry_keeps_the_operator_scopes_reason() {
        install_billing_observer();
        let fake = FakeProvider::new();
        let store = s3(&fake, Some(true));
        let named = |kind: &str| count("_operator", "wal_manifest_log", kind, "2xx");
        let late = |kind: &str| count("_operator", "late", kind, "2xx");
        let (puts, gets, late_gets) = (named("put"), named("get"), late("get"));
        let handle = io_trace::instrument_operator("wal_manifest_log", "bg:wal_manifest", async {
            store
                .put(&Path::from("late-op"), PutPayload::from_static(b"x"))
                .await
                .expect("operator-scoped put");
            io_trace::current_handle()
        })
        .await
        .expect("trace handle");
        io_trace::scope_with_handle(handle, store.get(&Path::from("late-op")))
            .await
            .expect("late get");
        assert_eq!(named("put"), puts + 1);
        assert_eq!(named("get"), gets + 1, "the late request keeps its reason");
        assert_eq!(late("get"), late_gets, "not merged into `_operator/late`");
        assert_eq!(fake.received().len(), 2);
    }

    /// ADR-100: `strict-metering` is TEST-ONLY. The feature is what lets a lane
    /// switch strict mode on (a dependency is built without `cfg(test)`), so it
    /// must never reach a release or server build: it is defined once, is in no
    /// `default` list, is implied by no other feature, and the server crate and
    /// the server build recipe never name it.
    #[test]
    fn strict_metering_is_a_test_only_feature() {
        const FEATURE: &str = "strict-metering";
        fn features_section(manifest: &str) -> &str {
            let start = manifest.find("\n[features]").expect("a [features] section");
            let rest = &manifest[start + 1..];
            let end = rest[1..]
                .find("\n[")
                .map(|offset| offset + 1)
                .unwrap_or(rest.len());
            &rest[..end]
        }
        let definition = format!("{FEATURE} = [");
        for manifest in [
            include_str!("../../Cargo.toml"),
            include_str!("../../crates/storage/proximadb-object-store/Cargo.toml"),
        ] {
            let features = features_section(manifest);
            let mentions: Vec<&str> = features
                .lines()
                .filter(|line| !line.trim_start().starts_with('#'))
                .filter(|line| line.contains(FEATURE))
                .collect();
            assert_eq!(mentions.len(), 1, "{FEATURE} is defined once: {mentions:?}");
            assert!(
                mentions[0].trim_start().starts_with(&definition),
                "{FEATURE} must be defined as a feature: {mentions:?}"
            );
            for line in features
                .lines()
                .filter(|line| line.trim_start().starts_with("default"))
            {
                assert!(
                    !line.contains(FEATURE),
                    "{FEATURE} must never be a default feature: {line}"
                );
            }
        }
        for text in [
            include_str!("../../apps/proximadb-server/Cargo.toml"),
            include_str!("../../Makefile"),
        ] {
            assert!(
                !text.contains(FEATURE),
                "the server build must never enable {FEATURE}"
            );
        }
        // And the read itself is compiled in only for a test build or the
        // feature: the gate's source pins both cfg lines exactly once.
        let gate =
            include_str!("../../crates/storage/proximadb-object-store/src/provider_meter.rs");
        assert_eq!(
            gate.matches("#[cfg(any(test, feature = \"strict-metering\"))]")
                .count(),
            2,
            "the env read and its flag parser are gated on cfg(test) OR the feature"
        );
        assert_eq!(
            gate.matches("#[cfg(not(any(test, feature = \"strict-metering\")))]")
                .count(),
            1,
            "every other build never reads the gate"
        );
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
