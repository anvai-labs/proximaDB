//! A client-argument error from the native-search port names the collection as
//! the caller did (TD-SECSCAN-1 §5).
//!
//! `VectorOpsPort::unified_search_native` is what pgwire's vector search and
//! the DataFusion filtered-ANN scan (`vector_search(...)`) call. For a request
//! that acts in a tenant it resolves the caller's name to the collection's
//! object id before it searches (TD-COLLNAME-1), so the search labels a
//! wrong-dimension query vector with that id, and the port must put the
//! caller's name back. It used to try with `label_client_collection`, which
//! never overwrites a label: a silent no-op (TD-LANECOV-1). This is the check
//! at the port; `pgwire_crossmodal_join_e2e` checks the same over the wire.

use proximadb::query::unified::ast::{DistanceMetric, VectorSearchExpr, VectorSearchParams};
use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};
use proximadb_runtime::{PortIdentity, VectorOpsPort};

const DIM: usize = 4;

#[test]
fn wrong_dimension_through_the_native_search_port_names_the_collection_as_the_caller_did() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let db = EmbeddedProximaDB::new(EmbeddedConfig::for_low_memory(
        temp_dir.path().to_string_lossy().to_string(),
    ))
    .expect("create db");
    let name = format!("port_label_{}", uuid::Uuid::new_v4().simple());
    db.create_collection(&name, DIM as u32, Some("sst"))
        .expect("create collection");
    // The internal lookup: the embedded library's own (a request without a
    // tenant context is refused by the request-scoped one).
    let object_id = db
        .runtime()
        .block_on(
            db.shared_services()
                .collection_service
                .collection_internal(&name),
        )
        .expect("catalog lookup")
        .expect("catalog collection")
        .id;
    assert_ne!(
        object_id, name,
        "the catalog assigns an object id distinct from the name"
    );

    let search = |query_vector: Vec<f32>| VectorSearchExpr {
        collection: name.clone(),
        vector_column: None,
        query_vector,
        top_k: 5,
        threshold: None,
        metric: DistanceMetric::Cosine,
        filter: None,
        params: VectorSearchParams::default(),
    };
    let port = db.shared_services().vector_operations_service.clone();
    // A request acting in the default tenant, as pgwire and the unified
    // executor do: this is the identity under which the port resolves the name.
    let identity = PortIdentity::for_tenant(proximadb_tenant::DEFAULT_TENANT);

    // Well-formed: the port finds the collection by the caller's name.
    let mut well_formed = vec![0.0f32; DIM];
    well_formed[0] = 1.0;
    let found = db.runtime().block_on(VectorOpsPort::unified_search_native(
        &*port,
        &search(well_formed.clone()),
        identity,
    ));
    assert!(
        found.is_ok(),
        "a {DIM}-dimension vector reaches the collection through the port: {found:?}"
    );

    // One component short: rejected, and the message names the collection as
    // the caller did.
    let mut short = well_formed;
    short.pop();
    let error = db
        .runtime()
        .block_on(VectorOpsPort::unified_search_native(
            &*port,
            &search(short),
            identity,
        ))
        .expect_err("a wrong-dimension vector must be rejected");
    let message = proximadb::services::operations::vectors::client_argument_message(&error)
        .unwrap_or_else(|| format!("{error:#}"));
    assert!(
        message.contains("dimension"),
        "the error names the cause: {message}"
    );
    assert!(
        message.contains(&format!("'{name}'")),
        "the error must name the collection as the caller did ('{name}'): {message}"
    );
    assert!(
        !message.contains(&format!("'{object_id}'")),
        "the error must not name the internal object id '{object_id}': {message}"
    );
}
