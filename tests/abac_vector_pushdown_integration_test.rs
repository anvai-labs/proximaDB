// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! FA-2 (abac-policy): proves vector-path ABAC enforcement FIRES end-to-end on
//! the real search kernel.
//!
//! A `VectorOperationsService` is built with a durable ABAC enforcer (the
//! composition wiring that `SharedServices` applies in production); an admitted
//! `Client` `ReadContext` — resolved from the subject via `resolve_read_context`
//! — is threaded into `unified_search_native_with_tenant_context`, the SAME seam
//! the fusion vector leg uses. The subject's security predicate (`dept=eng`) is
//! pushed DOWN into the ANN search, so an `eng` record is returned while an `hr`
//! record (though nearest to the query) is excluded. A `System` context leaves
//! the search untouched (normal search still works; enforcement is conditional
//! on a `Client` context).
//!
//! Default-OFF: this file compiles only under `--features abac-policy`.

#![cfg(all(test, feature = "abac-policy"))]

#[path = "common/integration_test_helpers.rs"]
mod harness;

use harness::UnifiedTestEnvironment;
use proximadb::core::search::{ComparisonOperator, FilterExpression};
use proximadb::security::rls::AbacEnforcer;
use proximadb_abac::{
    InMemoryAttributeAuthority, InMemoryPolicyEpochs, InMemoryPredicateObjectStore, ReadContext,
    SystemReadReason,
};
use proximadb_catalog::fc_metamodel::{AttrValue, Effect, PolicyBinding, Scope, SubjectId, Target};
use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, EmbeddingValues, ProximaRecord, ProximaTreeNode};
use serde_json::json;
use std::sync::Arc;

const COLLECTION: &str = "abac_vector_pushdown";
const DIM: u32 = 4;
const TENANT: u64 = 7;
const NAMESPACE: u16 = 3;
const TABLE: u32 = 200;
const OID_ENG: &str = "abac/record/eng";
const OID_HR: &str = "abac/record/hr";

/// Build an enforcer that admits `alice` (dept=eng) with a `dept=eng` row
/// predicate (mirrors the `abac_adapter` unit-test fixture). `with_bindings`
/// installs the held binding set that `resolve_read_context` consults.
fn enforcer_for_alice() -> Arc<AbacEnforcer> {
    let mut authority = InMemoryAttributeAuthority::new();
    authority.upsert(
        proximadb_abac::AttributeBinding::new("alice", TENANT)
            .with_attr("dept", AttrValue::Str("eng".into())),
    );
    let mut store = InMemoryPredicateObjectStore::new();
    store.register(
        42,
        FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("eng"),
        },
    );
    let bindings = vec![PolicyBinding {
        object_id: 1,
        tenant_stable_id: TENANT,
        scope: Scope::Table(TABLE),
        effect: Effect::Permit,
        predicate_ref: Some(42),
        field_mask: None,
    }];
    Arc::new(
        AbacEnforcer::new(
            Arc::new(authority),
            Arc::new(store),
            Arc::new(InMemoryPolicyEpochs::new()),
        )
        .with_bindings(bindings),
    )
}

fn record(oid: &str, dept: &str, vector: Vec<f32>) -> ProximaRecord {
    let mut rec = ProximaRecord {
        oid: oid.to_string(),
        record_version: 1,
        embeddings: vec![EmbeddingCell::new_fp32("test", "dense_vector", DIM, vector)],
        ..Default::default()
    };
    rec.props.insert(
        "dept".to_string(),
        ProximaTreeNode::Value(ProximaValue::String(dept.to_string())),
    );
    rec
}

/// An admitted subject sees only `dept=eng` records — the `hr` record, though
/// nearest to the query, is filtered out by the pushed-down security predicate.
#[tokio::test]
async fn admitted_subject_sees_only_accessible_records() {
    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let enforcer = enforcer_for_alice();
    let (svc, collections) = env
        .vector_operations_service_with_abac(enforcer.clone())
        .await
        .expect("vector service with abac");
    UnifiedTestEnvironment::create_vector_collection(&collections, COLLECTION, DIM)
        .await
        .expect("create collection");

    // Both records sit nearest the query; without ABAC both would be returned.
    svc.insert_vectors_direct(
        COLLECTION,
        Arc::new(vec![
            record(OID_ENG, "eng", vec![1.0, 0.0, 0.0, 0.0]),
            record(OID_HR, "hr", vec![0.99, 0.01, 0.0, 0.0]),
        ]),
    )
    .await
    .expect("insert records");

    // Resolve alice → admitted Client ReadContext (the fusion vector-leg seam).
    let ctx = enforcer
        .resolve_read_context(
            &SubjectId("alice".into()),
            TENANT,
            Target {
                namespace: NAMESPACE,
                table: TABLE,
                column: None,
            },
        )
        .expect("alice is admitted");
    let read_ctx = ReadContext::Client(ctx);

    let results = svc
        .unified_search_native_with_tenant_context(
            COLLECTION,
            vec![1.0, 0.0, 0.0, 0.0],
            10,
            None,
            None,
            None,
            &read_ctx,
        )
        .await
        .expect("search");

    let ids: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
    assert!(
        ids.contains(&OID_ENG),
        "alice (dept=eng) must see the eng record; got {ids:?}"
    );
    assert!(
        !ids.contains(&OID_HR),
        "the hr record must be filtered out by the security predicate; got {ids:?}"
    );
}

/// A `System` context (trusted-internal / unwired) leaves the search untouched —
/// both records are returned. Proves enforcement is conditional on a `Client`
/// context and that normal search is unaffected by the wired enforcer.
#[tokio::test]
async fn system_context_does_not_filter() {
    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let enforcer = enforcer_for_alice();
    let (svc, collections) = env
        .vector_operations_service_with_abac(enforcer)
        .await
        .expect("vector service with abac");
    UnifiedTestEnvironment::create_vector_collection(&collections, COLLECTION, DIM)
        .await
        .expect("create collection");

    svc.insert_vectors_direct(
        COLLECTION,
        Arc::new(vec![
            record(OID_ENG, "eng", vec![1.0, 0.0, 0.0, 0.0]),
            record(OID_HR, "hr", vec![0.99, 0.01, 0.0, 0.0]),
        ]),
    )
    .await
    .expect("insert records");

    let read_ctx = ReadContext::system(SystemReadReason::Statistics, "abac_system_test");
    let results = svc
        .unified_search_native_with_tenant_context(
            COLLECTION,
            vec![1.0, 0.0, 0.0, 0.0],
            10,
            None,
            None,
            None,
            &read_ctx,
        )
        .await
        .expect("search");

    let ids: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
    assert!(
        ids.contains(&OID_ENG) && ids.contains(&OID_HR),
        "a System context must not filter — both records expected; got {ids:?}"
    );
}

/// FA-2 PR-D3: the centralized vector resolver (`resolve_vector_read_context`)
/// resolves the collection and builds the `Target` the enforcer matches. An
/// admitted subject ⇒ `Some(Ok(ctx))`; an unbound subject ⇒ `Some(Err(_))`
/// (deny — the caller fail-closes). Uses a namespace-scoped binding (matches the
/// resolver's `Target.namespace = 0`) so the assertion is independent of the
/// collection's generated object id.
#[tokio::test]
async fn resolver_denies_rather_than_degrading_to_unfiltered_when_it_cannot_resolve() {
    // REGRESSION: `resolve_vector_read_context` used to `?` out to `None` when
    // the collection would not load. `records_read_context` maps `None` to
    // `ReadContext::system` — an UNFILTERED read — so a failure to authorize
    // silently became unrestricted access to every row.
    //
    // A failure to resolve is a DENIAL, not an absence of policy. This asserts
    // the distinction that the `Option<Result<..>>` shape makes so easy to get
    // backwards: `Some(Err(..))` (deny), never `None` (ABAC off ⇒ unfiltered).
    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let enforcer = Arc::new(
        AbacEnforcer::new(
            Arc::new(InMemoryAttributeAuthority::default()),
            Arc::new(InMemoryPredicateObjectStore::default()),
            Arc::new(InMemoryPolicyEpochs::new()),
        )
        .with_bindings(vec![]),
    );
    let (svc, _collections) = env
        .vector_operations_service_with_abac(enforcer)
        .await
        .expect("vector service with abac");

    // A collection that does not exist cannot be resolved.
    let outcome = svc
        .resolve_vector_read_context(&SubjectId("alice".into()), TENANT, "no-such-collection")
        .await;

    match outcome {
        Some(Err(_)) => {} // correct: an explicit denial
        None => panic!(
            "resolver returned None for an unresolvable collection — that maps to \
             ReadContext::system (UNFILTERED). A failure to authorize must DENY."
        ),
        Some(Ok(_)) => panic!("an unresolvable collection must not be admitted"),
    }
}

#[tokio::test]
async fn resolve_vector_read_context_admits_and_denies() {
    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let mut authority = InMemoryAttributeAuthority::new();
    authority.upsert(
        proximadb_abac::AttributeBinding::new("alice", TENANT)
            .with_attr("dept", AttrValue::Str("eng".into())),
    );
    let bindings = vec![PolicyBinding {
        object_id: 1,
        tenant_stable_id: TENANT,
        scope: Scope::Namespace(0),
        effect: Effect::Permit,
        predicate_ref: None,
        field_mask: None,
    }];
    let enforcer = Arc::new(
        AbacEnforcer::new(
            Arc::new(authority),
            Arc::new(InMemoryPredicateObjectStore::new()),
            Arc::new(InMemoryPolicyEpochs::new()),
        )
        .with_bindings(bindings),
    );
    let (svc, collections) = env
        .vector_operations_service_with_abac(enforcer)
        .await
        .expect("vector service with abac");
    UnifiedTestEnvironment::create_vector_collection(&collections, COLLECTION, DIM)
        .await
        .expect("create collection");

    // alice (binding present) ⇒ admitted: the resolver found the collection and
    // built a Target the enforcer matched.
    let admitted = svc
        .resolve_vector_read_context(&SubjectId("alice".into()), TENANT, COLLECTION)
        .await;
    assert!(
        matches!(admitted, Some(Ok(_))),
        "alice must be admitted (Some(Ok))"
    );

    // mallory (no attribute binding) ⇒ denied — caller must fail-closed.
    let denied = svc
        .resolve_vector_read_context(&SubjectId("mallory".into()), TENANT, COLLECTION)
        .await;
    assert!(
        matches!(denied, Some(Err(_))),
        "mallory (unbound) must be denied (Some(Err))"
    );
}

fn enforcer_with_namespace_predicate(predicate: FilterExpression) -> Arc<AbacEnforcer> {
    let mut authority = InMemoryAttributeAuthority::new();
    authority.upsert(proximadb_abac::AttributeBinding::new("alice", TENANT));
    let mut store = InMemoryPredicateObjectStore::new();
    store.register(99, predicate);
    let enforcer = AbacEnforcer::new(
        Arc::new(authority),
        Arc::new(store),
        Arc::new(InMemoryPolicyEpochs::new()),
    );
    Arc::new(enforcer.with_bindings(vec![PolicyBinding {
        object_id: 1,
        tenant_stable_id: TENANT,
        scope: Scope::Namespace(0),
        effect: Effect::Permit,
        predicate_ref: Some(99),
        field_mask: None,
    }]))
}

/// TD-SHAPE-1 S5: a collection with an HNSW `index_config` and >= 1000 hidden
/// vectors (so the optimizer emits `ExecutionStep::IndexLookup`) must NEVER
/// leak hidden rows via `IndexLookup` or the `intermediate_results` fallback
/// when an `IsNull` / `NotExists` ABAC policy legitimately matches 0 rows.
#[tokio::test]
async fn isnull_and_not_exists_abac_on_hnsw_collection_does_not_leak_via_index_lookup() {
    use proximadb::proto::proximadb_v1::{
        CollectionConfig, DistanceMetric, IndexConfig, IndexingAlgorithm, StorageEngine,
    };

    for (idx, (label, op)) in [
        ("is_null", ComparisonOperator::IsNull),
        ("not_exists", ComparisonOperator::NotExists),
    ]
    .into_iter()
    .enumerate()
    {
        let env = UnifiedTestEnvironment::new().await.expect("test env");
        let enforcer = enforcer_with_namespace_predicate(FilterExpression::Comparison {
            field: "secret".to_string(),
            operator: op,
            value: serde_json::Value::Null,
        });
        let (svc, collections) = env
            .vector_operations_service_with_abac(enforcer.clone())
            .await
            .expect("vector service with abac");
        // Advance the local catalog's numeric collection IDs past the IDs used
        // by sibling tests so `GlobalPartitionedMemTable` slots stay disjoint
        // even when tests share one process under `cargo test -- --test-threads=1`.
        for pad in 0..(2 + idx) {
            UnifiedTestEnvironment::create_vector_collection(
                &collections,
                &format!("s5_hnsw_pad_{label}_{pad}"),
                DIM,
            )
            .await
            .expect("pad collection");
        }
        let coll = format!("abac_hnsw_index_lookup_{label}");
        let cfg = CollectionConfig {
            name: coll.clone(),
            dimension: DIM,
            distance_metric: Some(DistanceMetric::Cosine as i32),
            storage_engine: Some(StorageEngine::Sst as i32),
            index_configs: vec![IndexConfig {
                index_name: "hnsw_default".to_string(),
                algorithm: IndexingAlgorithm::Hnsw as i32,
                enabled: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        };
        collections
            .create_collection(&cfg)
            .await
            .expect("create HNSW collection");
        // Seed catalog vector_count >= 1000 BEFORE first lookup so the query
        // optimizer's `select_index_strategy` emits `ExecutionStep::IndexLookup`.
        collections
            .update_stats(&coll, 1005, 1005 * 64)
            .await
            .expect("update HNSW stats");

        // 1,005 hidden rows (>= optimizer's 1,000-vector IndexLookup threshold),
        // every one carrying a non-null `secret` attribute so both IsNull and
        // NotExists legitimately match 0 rows. `insert_vectors_direct` indexes
        // every row into AXIS because `index_configs` contains HNSW.
        let batch: Vec<ProximaRecord> = (0..1005usize)
            .map(|i| {
                let mut rec = ProximaRecord {
                    oid: format!("classified-{i:04}"),
                    record_version: 1,
                    embeddings: vec![EmbeddingCell::new_fp32(
                        "test",
                        "dense_vector",
                        DIM,
                        vec![1.0, (i as f32) * 1e-4, 0.0, 0.0],
                    )],
                    ..Default::default()
                };
                rec.props.insert(
                    "secret".to_string(),
                    ProximaTreeNode::Value(ProximaValue::String("classified".to_string())),
                );
                rec
            })
            .collect();
        svc.insert_vectors_direct(&coll, Arc::new(batch))
            .await
            .expect("insert 1005 hidden records");

        // Non-vacuous check: System read returns 10 hits from the HNSW collection.
        let sys_ctx = ReadContext::system(SystemReadReason::Statistics, "abac_hnsw_index_lookup");
        let sys_hits = svc
            .unified_search_native_with_tenant_context(
                &coll,
                vec![1.0, 0.0, 0.0, 0.0],
                10,
                None,
                None,
                None,
                &sys_ctx,
            )
            .await
            .expect("system search");
        assert_eq!(
            sys_hits.len(),
            10,
            "[{label}] system search must return 10 hits from populated HNSW collection"
        );

        let alice_ctx = svc
            .resolve_vector_read_context(&SubjectId("alice".into()), TENANT, &coll)
            .await
            .expect("enforcer wired")
            .expect("alice admitted with row predicate");
        let read_ctx = ReadContext::Client(alice_ctx);
        let alice_hits = svc
            .unified_search_native_with_tenant_context(
                &coll,
                vec![1.0, 0.0, 0.0, 0.0],
                10,
                None,
                None,
                None,
                &read_ctx,
            )
            .await
            .expect("alice search");
        assert!(
            alice_hits.is_empty(),
            "[{label}] ABAC {label} policy must return 0 rows and never leak via IndexLookup / intermediate_results; got {} rows",
            alice_hits.len()
        );
    }
}

/// TD-SHAPE-1 S5: dot-path nested ABAC policy (`meta.dept = 'eng'`) resolves
/// nested `ProximaValue::Map` and `ProximaValue::Json` attributes identically
/// on both `get_record_with_tenant_context` and vector search.
#[tokio::test]
async fn dot_path_nested_abac_predicate_enforced_on_get_record_and_search() {
    use proximadb::services::operations::vectors::RichRecordGetRequest;
    use proximadb_runtime::PortIdentity;
    use std::collections::HashMap;

    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let enforcer = enforcer_with_namespace_predicate(FilterExpression::Comparison {
        field: "meta.dept".to_string(),
        operator: ComparisonOperator::Equals,
        value: json!("eng"),
    });
    let (svc, collections) = env
        .vector_operations_service_with_abac(enforcer)
        .await
        .expect("vector service with abac");
    // Advance numeric collection ID to 2 so `GlobalPartitionedMemTable` does
    // not collide with sibling tests sharing ID 1 in single-process runs.
    UnifiedTestEnvironment::create_vector_collection(&collections, "s5_dot_path_pad", DIM)
        .await
        .expect("pad collection");
    let coll = "abac_dot_path_nested";
    UnifiedTestEnvironment::create_vector_collection(&collections, coll, DIM)
        .await
        .expect("create collection");

    let make_nested_object = |oid: &str, dept: &str| {
        let mut rec = ProximaRecord {
            oid: oid.to_string(),
            record_version: 1,
            embeddings: vec![EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                DIM,
                vec![1.0, 0.0, 0.0, 0.0],
            )],
            ..Default::default()
        };
        let mut inner = HashMap::new();
        inner.insert(
            "dept".to_string(),
            ProximaTreeNode::Value(ProximaValue::String(dept.to_string())),
        );
        rec.props
            .insert("meta".to_string(), ProximaTreeNode::Object(inner));
        rec
    };

    let mut json_eng = ProximaRecord {
        oid: "nested-json-eng".to_string(),
        record_version: 1,
        embeddings: vec![EmbeddingCell::new_fp32(
            "test",
            "dense_vector",
            DIM,
            vec![0.99, 0.01, 0.0, 0.0],
        )],
        ..Default::default()
    };
    json_eng.props.insert(
        "meta".to_string(),
        ProximaTreeNode::Value(ProximaValue::Json(json!({ "dept": "eng" }))),
    );

    let missing_meta = ProximaRecord {
        oid: "missing-meta".to_string(),
        record_version: 1,
        embeddings: vec![EmbeddingCell::new_fp32(
            "test",
            "dense_vector",
            DIM,
            vec![0.98, 0.02, 0.0, 0.0],
        )],
        ..Default::default()
    };

    svc.insert_vectors_direct(
        coll,
        Arc::new(vec![
            make_nested_object("nested-map-eng", "eng"),
            json_eng,
            make_nested_object("nested-map-hr", "hr"),
            missing_meta,
        ]),
    )
    .await
    .expect("insert nested records");

    let alice_id = PortIdentity {
        tenant_id: Some("default"),
        subject: Some("alice"),
        tenant_stable_id: Some(TENANT),
        auth_class: proximadb_tenant::AuthClass::Authenticated,
    };
    let get = |rid: &str| {
        svc.get_record_with_tenant_context(
            RichRecordGetRequest {
                collection_id: coll.to_string(),
                record_id: rid.to_string(),
                include_vector: false,
                include_props: true,
            },
            None,
            alice_id,
        )
    };

    assert!(
        get("nested-map-eng").await.expect("get").is_some(),
        "dot-path policy must admit nested Map matching meta.dept=eng"
    );
    assert!(
        get("nested-json-eng").await.expect("get").is_some(),
        "dot-path policy must admit nested Json matching meta.dept=eng"
    );
    assert!(
        get("nested-map-hr").await.expect("get").is_none(),
        "dot-path policy must conceal nested Map with meta.dept=hr"
    );
    assert!(
        get("missing-meta").await.expect("get").is_none(),
        "dot-path policy must conceal record missing meta"
    );

    // Also verify `include_props: false`: ABAC must still load & evaluate
    // nested properties before honoring the caller's projection request.
    let get_no_props = |rid: &str| {
        svc.get_record_with_tenant_context(
            RichRecordGetRequest {
                collection_id: coll.to_string(),
                record_id: rid.to_string(),
                include_vector: false,
                include_props: false,
            },
            None,
            alice_id,
        )
    };
    let admitted_map = get_no_props("nested-map-eng")
        .await
        .expect("get no_props")
        .expect("dot-path policy must admit nested Map even when include_props=false");
    assert!(
        admitted_map.props.is_empty(),
        "include_props=false must not leak properties back in response"
    );
    let admitted_json = get_no_props("nested-json-eng")
        .await
        .expect("get no_props")
        .expect("dot-path policy must admit nested Json even when include_props=false");
    assert!(admitted_json.props.is_empty());
    assert!(
        get_no_props("nested-map-hr")
            .await
            .expect("get no_props")
            .is_none(),
        "dot-path policy must still conceal nested Map with meta.dept=hr when include_props=false"
    );
    assert!(
        get_no_props("missing-meta")
            .await
            .expect("get no_props")
            .is_none(),
        "dot-path policy must still conceal missing meta when include_props=false"
    );

    let alice_ctx = svc
        .resolve_vector_read_context(&SubjectId("alice".into()), TENANT, coll)
        .await
        .expect("enforcer wired")
        .expect("alice admitted");
    let read_ctx = ReadContext::Client(alice_ctx);
    let mut ids: Vec<String> = svc
        .unified_search_native_with_tenant_context(
            coll,
            vec![1.0, 0.0, 0.0, 0.0],
            10,
            None,
            None,
            None,
            &read_ctx,
        )
        .await
        .expect("search")
        .into_iter()
        .map(|r| r.id)
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["nested-json-eng", "nested-map-eng"]);
}

/// A policy reads properties, `tenant_id` among them, on every engine and wherever the
/// rows are.
#[tokio::test]
async fn a_policy_on_tenant_id_reads_the_property_and_not_the_owner() {
    use proximadb::proto::proximadb_v1::{CollectionConfig, StorageEngine};
    use proximadb_runtime::CollectionPort;

    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let enforcer = enforcer_with_namespace_predicate(FilterExpression::Comparison {
        field: "tenant_id".to_string(),
        operator: ComparisonOperator::Equals,
        value: json!("default"),
    });
    let (svc, collections) = env
        .vector_operations_service_with_abac(enforcer)
        .await
        .expect("vector service with abac");
    let mut wrong = Vec::new();
    for engine in [
        StorageEngine::Sst,
        StorageEngine::Nova,
        StorageEngine::Helix,
    ] {
        // The rows that do not name the tenant are the nearest to the query.
        let mut rows = Vec::new();
        for n in 0..3 {
            let mut named = record(&format!("named{n}"), "eng", vec![0.0, 1.0, 0.0, 0.0]);
            named.props.insert(
                "tenant_id".to_string(),
                ProximaTreeNode::Value(ProximaValue::String("default".to_string())),
            );
            rows.push(named);
            rows.push(record(
                &format!("unnamed{n}"),
                "eng",
                vec![1.0, 0.0, 0.0, 0.0],
            ));
        }

        let subject = SubjectId("alice".into());
        for place in ["unflushed", "segment"] {
            let name = format!("abac_tenant_{}_{place}", engine as i32);
            let id = CollectionPort::create_collection(
                &*collections,
                CollectionConfig {
                    name: name.clone(),
                    dimension: DIM,
                    storage_engine: Some(engine as i32),
                    ..Default::default()
                },
                Some("default"),
            )
            .await
            .expect("create collection")
            .id;
            svc.insert_vectors_direct(&name, Arc::new(rows.clone()))
                .await
                .expect("insert");
            if place == "segment" {
                svc.force_flush_collection(&id).await.expect("flush");
            }
            // Control: with no policy in force both rows are there.
            let all = svc
                .unified_search_native_with_tenant_context(
                    &name,
                    vec![1.0, 0.0, 0.0, 0.0],
                    10,
                    None,
                    None,
                    None,
                    &ReadContext::system(SystemReadReason::Statistics, "tenant_policy"),
                )
                .await
                .expect("system search");
            assert_eq!(all.len(), 6, "{engine:?} {place}: the rows are not there");
            let context = svc
                .resolve_vector_read_context(&subject, TENANT, &name)
                .await
                .expect("enforcer wired")
                .expect("alice admitted");
            let mut ids: Vec<String> = svc
                .unified_search_native_with_tenant_context(
                    &name,
                    vec![1.0, 0.0, 0.0, 0.0],
                    3,
                    None,
                    None,
                    None,
                    &ReadContext::Client(context),
                )
                .await
                .expect("search")
                .into_iter()
                .map(|hit| hit.id)
                .collect();
            ids.sort();
            if ids != ["named0", "named1", "named2"] {
                wrong.push(format!("{engine:?} {place}: {ids:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A caller's condition reads the owner where a row has no `tenant_id`, also beside a policy
/// that names `tenant_id`, and answers the same before and after a flush.
#[tokio::test]
async fn a_caller_s_tenant_filter_beside_a_policy_that_names_it_reads_the_owner() {
    use proximadb::proto::proximadb_v1::{CollectionConfig, StorageEngine};
    use proximadb_runtime::CollectionPort;

    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let is = |field: &str, value: &str| FilterExpression::Comparison {
        field: field.to_string(),
        operator: ComparisonOperator::Equals,
        value: json!(value),
    };
    let enforcer = enforcer_with_namespace_predicate(FilterExpression::Or(vec![
        is("dept", "eng"),
        is("tenant_id", "x"),
    ]));
    let (svc, collections) = env
        .vector_operations_service_with_abac(enforcer)
        .await
        .expect("vector service with abac");
    // Three `unnamed` rows are admitted and have no property. Nearer to the query are rows
    // the caller's condition refuses (`other`, admitted, names another tenant) and rows the
    // policy refuses (`hidden`).
    let mut rows = Vec::new();
    for n in 0..3 {
        rows.push(record(
            &format!("unnamed{n}"),
            "eng",
            vec![0.0, 1.0, 0.0, 0.0],
        ));
        let mut other = record(&format!("other{n}"), "hr", vec![1.0, 0.0, 0.0, 0.0]);
        other.props.insert(
            "tenant_id".to_string(),
            ProximaTreeNode::Value(ProximaValue::String("x".to_string())),
        );
        rows.push(other);
        rows.push(record(
            &format!("hidden{n}"),
            "hr",
            vec![1.0, 0.0, 0.0, 0.0],
        ));
    }
    let subject = SubjectId("alice".into());
    let mut wrong = Vec::new();
    for engine in [
        StorageEngine::Sst,
        StorageEngine::Nova,
        StorageEngine::Helix,
    ] {
        let name = format!("abac_two_rules_{}", engine as i32);
        let id = CollectionPort::create_collection(
            &*collections,
            CollectionConfig {
                name: name.clone(),
                dimension: DIM,
                storage_engine: Some(engine as i32),
                ..Default::default()
            },
            Some("default"),
        )
        .await
        .expect("create collection")
        .id;
        svc.insert_vectors_direct(&name, Arc::new(rows.clone()))
            .await
            .expect("insert");
        for place in ["unflushed", "segment"] {
            if place == "segment" {
                svc.force_flush_collection(&id).await.expect("flush");
            }
            let context = svc
                .resolve_vector_read_context(&subject, TENANT, &name)
                .await
                .expect("enforcer wired")
                .expect("alice admitted");
            let mut ids: Vec<String> = svc
                .unified_search_native_with_tenant_context(
                    &name,
                    vec![1.0, 0.0, 0.0, 0.0],
                    3,
                    Some(is("tenant_id", "default")),
                    None,
                    None,
                    &ReadContext::Client(context),
                )
                .await
                .expect("search")
                .into_iter()
                .map(|hit| hit.id)
                .collect();
            ids.sort();
            if ids != ["unnamed0", "unnamed1", "unnamed2"] {
                wrong.push(format!("{engine:?} {place}: {ids:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A row policy on its own reads properties only, on a name the record itself has too: a null
/// test admits the rows without the property, the same before and after a flush.
#[tokio::test]
async fn a_null_test_policy_reads_properties_before_and_after_a_flush() {
    use proximadb::proto::proximadb_v1::{CollectionConfig, StorageEngine};
    use proximadb_runtime::CollectionPort;

    let env = UnifiedTestEnvironment::new().await.expect("test env");
    let subject = SubjectId("alice".into());
    let mut wrong = Vec::new();
    for field in ["tenant_id", "id"] {
        let enforcer = enforcer_with_namespace_predicate(FilterExpression::Comparison {
            field: field.to_string(),
            operator: ComparisonOperator::IsNull,
            value: json!(null),
        });
        let (svc, collections) = env
            .vector_operations_service_with_abac(enforcer)
            .await
            .expect("vector service with abac");
        // The rows that hold the property are the nearest to the query.
        let mut rows = Vec::new();
        for n in 0..3 {
            let mut held = record(&format!("held{n}"), "eng", vec![1.0, 0.0, 0.0, 0.0]);
            held.props.insert(
                field.to_string(),
                ProximaTreeNode::Value(ProximaValue::String("x".to_string())),
            );
            rows.push(held);
            rows.push(record(
                &format!("without{n}"),
                "eng",
                vec![0.0, 1.0, 0.0, 0.0],
            ));
        }
        for engine in [
            StorageEngine::Sst,
            StorageEngine::Nova,
            StorageEngine::Helix,
        ] {
            let name = format!("abac_null_{field}_{}", engine as i32);
            let id = CollectionPort::create_collection(
                &*collections,
                CollectionConfig {
                    name: name.clone(),
                    dimension: DIM,
                    storage_engine: Some(engine as i32),
                    ..Default::default()
                },
                Some("default"),
            )
            .await
            .expect("create collection")
            .id;
            svc.insert_vectors_direct(&name, Arc::new(rows.clone()))
                .await
                .expect("insert");
            for place in ["unflushed", "segment"] {
                if place == "segment" {
                    svc.force_flush_collection(&id).await.expect("flush");
                }
                let context = svc
                    .resolve_vector_read_context(&subject, TENANT, &name)
                    .await
                    .expect("enforcer wired")
                    .expect("alice admitted");
                let mut ids: Vec<String> = svc
                    .unified_search_native_with_tenant_context(
                        &name,
                        vec![1.0, 0.0, 0.0, 0.0],
                        3,
                        None,
                        None,
                        None,
                        &ReadContext::Client(context),
                    )
                    .await
                    .expect("search")
                    .into_iter()
                    .map(|hit| hit.id)
                    .collect();
                ids.sort();
                if ids != ["without0", "without1", "without2"] {
                    wrong.push(format!("{field} {engine:?} {place}: {ids:?}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
