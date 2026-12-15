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
}

impl PublishedHost for Host {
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
