//! ADR-100 D3: strict mode for the provider-request meter, switched on by a
//! LANE, end to end.
//!
//! A dependency is built without `cfg(test)`, so the object-store crate compiles
//! its gate read out for every root-crate test and every server: only a build
//! with that crate's test-only feature `strict-metering` (forwarded by the root
//! feature of the same name) reads `PROXIMADB_METER_STRICT_UNSCOPED`. This file
//! is compiled only with the feature and run only by the CI step that sets the
//! variable: it proves the mechanism a lane relies on, on a store built exactly
//! as the leaf builders build one.

#![cfg(feature = "strict-metering")]

use std::sync::Arc;

use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt as _, PutPayload};
use proximadb::metrics::provider_meter::install_provider_meter_sink;
use proximadb::observability::io_trace;
use proximadb_object_store::ProviderStoreOptions;
use proximadb_object_store::fake_provider::FakeProvider;

fn store_as_the_leaves_build_one(fake: &FakeProvider) -> Arc<dyn ObjectStore> {
    install_provider_meter_sink();
    // `ProviderStoreOptions` with the leaf builders' configuration and NO strict
    // override: strict mode, if on, comes from the lane's environment.
    proximadb_object_store::provider_store(
        "s3://strict-lane",
        ProviderStoreOptions::new()
            .with_config("aws_endpoint", "http://fake-s3.local:9000")
            .with_config("aws_access_key_id", "k")
            .with_config("aws_secret_access_key", "s")
            .with_config("aws_region", "us-east-1")
            .with_config("aws_virtual_hosted_style_request", "false")
            .with_config("allow_http", "true")
            .with_connector(Arc::new(fake.clone())),
    )
    .expect("metered store")
    .0
}

/// A provider request with no owner fails and is not sent; the same request
/// under an owner scope passes. If the lane's variable did not reach the
/// dependency, the first request would succeed and land on `_operator/unscoped`.
#[tokio::test]
async fn strict_mode_reaches_a_store_built_as_the_server_builds_it() {
    assert!(
        std::env::var("PROXIMADB_METER_STRICT_UNSCOPED").is_ok(),
        "this test is meaningful only with the gate set (see the CI step)"
    );
    let fake = FakeProvider::new();
    let store = store_as_the_leaves_build_one(&fake);
    assert!(
        !io_trace::current_handle().is_some_and(|trace| trace.provider_owner().is_some()),
        "no owner in scope"
    );

    let error = store
        .put(&Path::from("unscoped"), PutPayload::from_static(b"x"))
        .await
        .expect_err("strict mode refuses an unscoped request");
    assert!(
        error.to_string().contains("no owning billing scope"),
        "{error}"
    );
    assert!(fake.received().is_empty(), "refused before dispatch");

    io_trace::with_collection_scope(
        Some("strict-lane-owner"),
        "bg:flush",
        store.put(&Path::from("owned"), PutPayload::from_static(b"x")),
    )
    .await
    .expect("an owned request passes strict mode");
    assert_eq!(fake.received().len(), 1);
}
