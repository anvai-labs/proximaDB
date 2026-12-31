use super::*;
use crate::storage::persistence::write_ahead_log::manifest_contract_tests::FlushDoor;
use crate::storage::persistence::write_ahead_log::unified_wal_listing_tests::a_later_writer_that_must_wait;
// The convergence tests call `RecordRoutePort` methods (collection_exists / ensure_collection)
// directly on the mock, so the trait must be in scope (the impls use the fully-qualified path).
use crate::proto::proximadb_v1::{
    DocFilterCondition, DocFilterOperator, DocIndexType, DocumentCollectionConfig, DocumentFilter,
    DocumentUpdate, IndexDefinition, SqlObject, SqlValue, UpdateOperation, sql_value,
};
use crate::storage::persistence::write_ahead_log::wal_operations::{
    OBJECT_STORE_SEGMENT_BYTES, UnifiedWALWriter,
};
use crate::storage::traits::{
    CompactionParameters, CompactionResult, FlushParameters, FlushResult, StorageFormatStrategy,
    UnifiedStorageFormat,
};
use async_trait::async_trait;
use proximadb_runtime::RecordRoutePort;
use std::collections::HashMap;
use std::sync::Arc;

// =========================================================================
// Mock storage engine for document service tests
// =========================================================================

struct MockStorageEngine;

#[async_trait]
impl UnifiedStorageFormat for MockStorageEngine {
    fn engine_name(&self) -> &'static str {
        "MockEngine"
    }

    fn engine_version(&self) -> &'static str {
        "1.0.0"
    }

    fn strategy(&self) -> StorageFormatStrategy {
        StorageFormatStrategy::Sst
    }

    async fn do_flush(&self, _params: &FlushParameters) -> Result<FlushResult> {
        Ok(FlushResult {
            success: true,
            collections_affected: Vec::new(),
            entries_flushed: Some(0),
            bytes_written: Some(0),
            files_created: Some(0),
            file_paths: Vec::new(),
            duration_ms: Some(0),
            completed_at: chrono::Utc::now(),
            engine_metrics: HashMap::new(),
            compaction_triggered: false,
            compaction_error: None,
            flushed_batch_ids: Vec::new(),
        })
    }

    async fn do_compact(&self, _params: &CompactionParameters) -> Result<CompactionResult> {
        Ok(CompactionResult {
            success: true,
            collections_affected: Vec::new(),
            entries_processed: Some(0),
            entries_removed: Some(0),
            bytes_read: Some(0),
            bytes_written: Some(0),
            input_files: Some(0),
            output_files: Some(0),
            duration_ms: Some(0),
            completed_at: chrono::Utc::now(),
            engine_metrics: HashMap::new(),
        })
    }

    async fn collect_engine_metrics(&self) -> Result<HashMap<String, serde_json::Value>> {
        Ok(HashMap::new())
    }

    async fn vector_by_id(
        &self,
        _collection_id: &str,
        _base_path: &str,
        _vector_id: &str,
    ) -> Result<Option<proximadb_records::ProximaRecord>> {
        Ok(None)
    }

    async fn search_vectors_unified(
        &self,
        _ctx: &crate::storage::traits::StorageQueryContext,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        Ok(Vec::new())
    }
}

/// In-memory `RecordStore` + `RecordScan` (= `RecordStorage`) double for
/// canonical-document-store unit tests.
#[cfg(feature = "canonical-document-store")]
#[derive(Default)]
struct InMemoryRecordStore {
    records: dashmap::DashMap<String, proximadb_records::ProximaRecord>,
}

#[cfg(feature = "canonical-document-store")]
#[async_trait]
impl proximadb_records::RecordStore for InMemoryRecordStore {
    async fn upsert_record(
        &self,
        record: proximadb_records::ProximaRecord,
    ) -> proximadb_records::RecordStoreResult<proximadb_records::ProximaRecord> {
        self.records.insert(record.oid.clone(), record.clone());
        Ok(record)
    }

    async fn get_record(
        &self,
        key: &proximadb_records::RecordKey,
    ) -> proximadb_records::RecordStoreResult<Option<proximadb_records::ProximaRecord>> {
        Ok(self
            .records
            .get(&key.oid)
            .map(|entry| entry.value().clone()))
    }

    async fn delete_record(
        &self,
        key: &proximadb_records::RecordKey,
    ) -> proximadb_records::RecordStoreResult<bool> {
        Ok(self.records.remove(&key.oid).is_some())
    }
}

#[cfg(feature = "canonical-document-store")]
#[async_trait]
impl proximadb_records::RecordScan for InMemoryRecordStore {
    async fn scan_records(
        &self,
        limit: usize,
    ) -> proximadb_records::RecordStoreResult<Vec<proximadb_records::ProximaRecord>> {
        Ok(self
            .records
            .iter()
            .take(limit)
            .map(|entry| entry.value().clone())
            .collect())
    }

    async fn scan_records_with_options(
        &self,
        options: proximadb_records::RecordScanOptions,
    ) -> proximadb_records::RecordStoreResult<Vec<proximadb_records::ProximaRecord>> {
        let limit = options.limit.unwrap_or(usize::MAX);
        Ok(self
            .records
            .iter()
            .filter_map(|entry| {
                let record = entry.value();
                options.matches_record(record).then(|| record.clone())
            })
            .take(limit)
            .collect())
    }
}

// =========================================================================
// Helpers
// =========================================================================

/// Create a DocumentService backed by the mock storage engine (no WAL)
fn create_test_service() -> DocumentService {
    let engine: Arc<dyn UnifiedStorageFormat> = Arc::new(MockStorageEngine);
    DocumentService::new(engine)
}

/// Build an SqlObject from key-value pairs (string values)
fn make_document(fields: Vec<(&str, SqlValue)>) -> SqlObject {
    SqlObject {
        fields: fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    }
}

/// Convenience: create a string SqlValue
fn sql_string(s: &str) -> SqlValue {
    SqlValue {
        value: Some(sql_value::Value::StringValue(s.to_string())),
    }
}

/// Convenience: create an i64 SqlValue
fn sql_int(n: i64) -> SqlValue {
    SqlValue {
        value: Some(sql_value::Value::Int64Value(n)),
    }
}

/// Convenience: create a numeric (f64) SqlValue
#[allow(dead_code)]
fn sql_number(n: f64) -> SqlValue {
    SqlValue {
        value: Some(sql_value::Value::NumberValue(n)),
    }
}

/// Create a default collection config for testing
fn test_collection_config() -> DocumentCollectionConfig {
    DocumentCollectionConfig {
        name: "test_collection".to_string(),
        ..Default::default()
    }
}

/// Set up a service with a pre-created collection, ready for document operations
async fn service_with_collection(collection_name: &str) -> DocumentService {
    let svc = create_test_service();
    svc.create_collection(
        collection_name,
        DocumentCollectionConfig {
            name: collection_name.to_string(),
            ..Default::default()
        },
    )
    .await
    .expect("collection creation should succeed");
    svc
}

// =========================================================================
// What a query of a collection is answered by
// =========================================================================

/// A query is answered for a collection of this service, and for one the canonical route serves
/// (a vector collection read as documents: its records are not this service's collections). For no
/// other name. pgwire routes a statement by it (TD-PGDOC-1).
#[tokio::test]
async fn a_query_is_answered_for_a_collection_of_the_service_or_of_the_route() {
    let svc = service_with_collection("notes").await;
    assert!(svc.serves("notes").await, "a collection of this service");
    assert!(
        !svc.serves("nosuch").await,
        "no collection, and no route is wired"
    );

    let route = Arc::new(MockRecordRoute::default());
    route
        .non_canonical
        .lock()
        .expect("mock route lock")
        .insert("plain_document".to_string());
    svc.set_record_route(route.clone());
    assert!(
        svc.serves("vector_collection").await,
        "a collection the route serves, which is not a collection of this service"
    );
    assert!(
        svc.serves("notes").await,
        "a collection of this service is answered with a route wired too"
    );
    assert!(
        !svc.serves("plain_document").await,
        "neither of this service nor of the route"
    );

    // A collection the route does not serve is answered by this service alone: deleted, by neither.
    route
        .non_canonical
        .lock()
        .expect("mock route lock")
        .insert("notes".to_string());
    assert!(
        svc.serves("notes").await,
        "still a collection of this service"
    );
    svc.delete_collection("notes").await.expect("deleted");
    assert!(
        !svc.serves("notes").await,
        "deleted, and not one the route serves"
    );
}

// =========================================================================
// ADR-009 canonical-vector route (document store convergence)
// =========================================================================

/// In-memory stand-in for the shared record/vector store: proves a document routed onto
/// the canonical-vector path lands in — and is served from — the SAME store the REST v2
/// record surface uses (cross-surface visibility), without a full network server. Keyed
/// by (clean collection, raw-id oid).
#[derive(Default)]
struct MockRecordRoute {
    store: std::sync::Mutex<HashMap<String, HashMap<String, proximadb_records::ProximaRecord>>>,
    /// Collections the mock should report as NON-canonical (so `canonical_route` sends them
    /// to the legacy path). Empty ⇒ every collection is treated as an existing canonical
    /// collection — the common case for the convergence tests.
    non_canonical: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Per-collection promote keys captured from `ensure_collection` (P-Shred follow-up):
    /// lets a test assert the document facade forwarded the declared index fields.
    promoted: std::sync::Mutex<HashMap<String, Vec<String>>>,
    /// Per-collection request tenant captured from `ensure_collection`, rendered
    /// with `Debug` (TD-METERDIR-1 step 14): lets a test assert which tenant a
    /// document collection was created for.
    provision_tenants: std::sync::Mutex<HashMap<String, String>>,
    /// The count of records each scan asked for, in order: a test can say that the
    /// store asked for every record, not only for more than it holds.
    scan_limits: std::sync::Mutex<Vec<usize>>,
}

#[async_trait::async_trait]
impl proximadb_runtime::RecordRoutePort for MockRecordRoute {
    async fn insert_records(
        &self,
        collection_id: &str,
        records: Vec<proximadb_records::ProximaRecord>,
        _tenant: Option<&str>,
    ) -> anyhow::Result<usize> {
        let mut store = self.store.lock().expect("mock route lock");
        let coll = store.entry(collection_id.to_string()).or_default();
        let n = records.len();
        for r in records {
            coll.insert(r.oid.clone(), r);
        }
        Ok(n)
    }

    async fn get_record(
        &self,
        collection_id: &str,
        record_id: &str,
        _tenant: Option<&str>,
    ) -> anyhow::Result<Option<proximadb_records::ProximaRecord>> {
        let store = self.store.lock().expect("mock route lock");
        Ok(store
            .get(collection_id)
            .and_then(|c| c.get(record_id).cloned()))
    }

    async fn scan_records(
        &self,
        collection_id: &str,
        limit: usize,
        _tenant: Option<&str>,
    ) -> anyhow::Result<Vec<proximadb_records::ProximaRecord>> {
        self.scan_limits
            .lock()
            .expect("mock route lock")
            .push(limit);
        let store = self.store.lock().expect("mock route lock");
        let mut records: Vec<_> = store
            .get(collection_id)
            .map(|c| c.values().cloned().collect())
            .unwrap_or_default();
        // One order from one store, so that a page and an offset mean the same rows in every run.
        records.sort_by(|left, right| left.oid.cmp(&right.oid));
        records.truncate(limit);
        Ok(records)
    }

    async fn delete_records(
        &self,
        collection_id: &str,
        record_ids: Vec<String>,
        _tenant: Option<&str>,
    ) -> anyhow::Result<usize> {
        let mut store = self.store.lock().expect("mock route lock");
        let mut n = 0;
        if let Some(coll) = store.get_mut(collection_id) {
            for id in record_ids {
                if coll.remove(&id).is_some() {
                    n += 1;
                }
            }
        }
        Ok(n)
    }

    async fn collection_exists(&self, collection_id: &str, _tenant: Option<&str>) -> bool {
        // Every collection is canonical unless a test explicitly marks it non-canonical.
        !self
            .non_canonical
            .lock()
            .expect("mock route lock")
            .contains(collection_id)
    }

    async fn ensure_collection(
        &self,
        collection_id: &str,
        _dimension: u32,
        request_tenant: proximadb_tenant::RequestTenant<'_>,
        promote_keys: &[String],
    ) -> anyhow::Result<()> {
        // Provisioning makes a (possibly previously non-canonical) collection canonical —
        // idempotent (removing an absent entry is a no-op). Record the seeded promote keys so
        // tests can assert the document facade forwarded the declared index fields.
        self.provision_tenants
            .lock()
            .expect("mock route lock")
            .insert(collection_id.to_string(), format!("{request_tenant:?}"));
        self.non_canonical
            .lock()
            .expect("mock route lock")
            .remove(collection_id);
        self.promoted
            .lock()
            .expect("mock route lock")
            .insert(collection_id.to_string(), promote_keys.to_vec());
        Ok(())
    }
}

/// Scope the process-global `PROXIMADB_DOC_CANONICAL_VECTOR` gate to one collection for
/// the duration of a test; removes it on drop. A unique collection name keeps the gate
/// scoped even if the env leaks across a shared-process `cargo test` (nextest — the
/// mandated runner — isolates per process, so the set/remove is single-threaded there).
struct GateGuard;
impl GateGuard {
    fn on(collection: &str) -> Self {
        // SAFETY (edition 2024): under nextest each test owns its process, so this env
        // mutation is single-threaded; the value is a fixed collection name (allowlist mode).
        unsafe { std::env::set_var("PROXIMADB_DOC_CANONICAL_VECTOR", collection) };
        Self
    }
    /// Force the global kill-switch OFF (the gate is DEFAULT-ON, so a test that wants the
    /// legacy path must explicitly force OFF).
    fn off() -> Self {
        unsafe { std::env::set_var("PROXIMADB_DOC_CANONICAL_VECTOR", "off") };
        Self
    }
}
impl Drop for GateGuard {
    fn drop(&mut self) {
        unsafe { std::env::remove_var("PROXIMADB_DOC_CANONICAL_VECTOR") };
    }
}

fn doc_record(id: &str, collection: &str, title: &str) -> DocumentRecord {
    DocumentRecord::from_tree(
        id.to_string(),
        crate::storage::document::canonical_adapter::sql_object_to_proxima_tree(&make_document(
            vec![("title", sql_string(title))],
        )),
        collection.to_string(),
        None,
        None,
    )
}

#[tokio::test]
async fn canonical_route_insert_is_visible_via_shared_store_and_not_legacy_map() {
    let _gate = GateGuard::on("conv_docs");
    let svc = service_with_collection("conv_docs").await;
    let route = Arc::new(MockRecordRoute::default());
    svc.set_record_route(route.clone());

    // Insert via the DocumentService (the gRPC surface's entry point).
    svc.insert_document_record("conv_docs", doc_record("d1", "conv_docs", "Alpha"))
        .await
        .expect("canonical insert");

    // It landed in the SHARED store with a raw-id OID + document label — NOT the legacy map.
    {
        let store = route.store.lock().expect("lock");
        let coll = store
            .get("conv_docs")
            .expect("collection present in shared store");
        let stored = coll.get("d1").expect("raw-id OID key");
        assert_eq!(
            stored.oid, "d1",
            "OID is the raw doc id, no document/ prefix"
        );
        assert!(
            stored
                .labels
                .contains(proximadb_document::DOCUMENT_RECORD_LABEL),
            "record carries the document facade label"
        );
    }
    assert!(
        !svc.documents
            .get("conv_docs")
            .is_some_and(|d| d.contains_key("d1")),
        "canonical write must NOT populate the legacy in-memory map"
    );

    // Read-back via the DocumentService reads THROUGH the shared store (cross-surface).
    let got = svc
        .get_document("conv_docs", "d1", None)
        .await
        .expect("get")
        .expect("present");
    assert_eq!(got.id, "d1");
    assert_eq!(
        got.props.get("title"),
        Some(&ProximaTreeNode::Value(ProximaValue::String(
            "Alpha".to_string()
        )))
    );

    // Query sees it too, sourced from the shared store.
    let queried = svc
        .query_documents("conv_docs", DocumentQueryParams::default())
        .await
        .expect("query");
    assert_eq!(queried.documents.len(), 1);

    // Delete tombstones in the shared store.
    assert!(
        svc.delete_document("conv_docs", "d1")
            .await
            .expect("delete")
    );
    assert!(
        svc.get_document("conv_docs", "d1", None)
            .await
            .expect("get2")
            .is_none()
    );
}

#[tokio::test]
async fn kill_switch_forces_legacy_path_and_ignores_route() {
    // The gate is DEFAULT-ON, so force the global kill-switch OFF to exercise the legacy path.
    let _gate = GateGuard::off();
    let svc = service_with_collection("legacy_docs").await;
    let route = Arc::new(MockRecordRoute::default());
    svc.set_record_route(route.clone());

    svc.insert_document_record("legacy_docs", doc_record("d1", "legacy_docs", "Beta"))
        .await
        .expect("legacy insert");

    // The shared store was NOT touched; the legacy map serves the doc.
    assert!(
        route.store.lock().expect("lock").is_empty(),
        "kill-switch OFF must not route to the shared store"
    );
    let got = svc
        .get_document("legacy_docs", "d1", None)
        .await
        .expect("get")
        .expect("present");
    assert_eq!(got.id, "d1");
}

#[tokio::test]
async fn default_on_but_non_canonical_collection_stays_legacy() {
    // Gate DEFAULT-ON (no guard), route wired — but the collection is NOT a canonical vector
    // collection, so the mixed-write-safe capability check must keep it on the legacy path
    // (a pure-document collection must not hard-fail the canonical write under default-ON).
    let svc = service_with_collection("plain_docs").await;
    let route = Arc::new(MockRecordRoute::default());
    route
        .non_canonical
        .lock()
        .expect("lock")
        .insert("plain_docs".to_string());
    svc.set_record_route(route.clone());

    svc.insert_document_record("plain_docs", doc_record("d1", "plain_docs", "Delta"))
        .await
        .expect("legacy insert for non-canonical collection");

    assert!(
        route.store.lock().expect("lock").is_empty(),
        "a non-canonical collection must stay on the legacy path even with the gate ON"
    );
    let got = svc
        .get_document("plain_docs", "d1", None)
        .await
        .expect("get")
        .expect("present");
    assert_eq!(got.id, "d1");
}

// =========================================================================
// P-Provision (ADR-055): document-collection create provisions the canonical collection
// =========================================================================

#[tokio::test]
async fn create_collection_provisions_canonical_collection() {
    // With a route wired, creating a document collection provisions the canonical (record/
    // vector) collection, so a pure-document collection converges on the shared store.
    let svc = create_test_service();
    let route = Arc::new(MockRecordRoute::default());
    // Start NON-canonical (legacy) so provisioning is observable as a flip.
    route
        .non_canonical
        .lock()
        .expect("lock")
        .insert("provdocs".to_string());
    svc.set_record_route(route.clone());

    assert!(
        !route.collection_exists("provdocs", None).await,
        "precondition: collection starts non-canonical (legacy)"
    );

    svc.create_collection(
        "provdocs",
        DocumentCollectionConfig {
            name: "provdocs".to_string(),
            ..Default::default()
        },
    )
    .await
    .expect("create document collection");

    assert!(
        route.collection_exists("provdocs", None).await,
        "create_collection must provision the canonical collection (P-Provision)"
    );

    // A subsequent document write now routes CANONICAL (shared store), not the legacy map.
    svc.insert_document_record("provdocs", doc_record("d1", "provdocs", "Zeta"))
        .await
        .expect("canonical insert after provisioning");
    assert!(
        route
            .store
            .lock()
            .expect("lock")
            .get("provdocs")
            .is_some_and(|c| c.contains_key("d1")),
        "insert routes canonical after provisioning (lands in the shared store)"
    );
    assert!(
        !svc.documents
            .get("provdocs")
            .is_some_and(|d| d.contains_key("d1")),
        "canonical write must NOT populate the legacy in-memory map"
    );
}

#[tokio::test]
async fn create_collection_forwards_top_level_index_keys_as_promote_keys() {
    // P-Shred follow-up (ADR-055): the document facade extracts the TOP-LEVEL scalar key from
    // each declared index path and forwards it to `ensure_collection` as a promote key (which
    // the catalog then seeds as a props-auto-promotion column). Nested/array paths are skipped.
    let svc = create_test_service();
    let route = Arc::new(MockRecordRoute::default());
    svc.set_record_route(route.clone());

    svc.create_collection(
        "idxdocs",
        DocumentCollectionConfig {
            name: "idxdocs".to_string(),
            indexes: vec![
                IndexDefinition {
                    path: "$.status".to_string(),
                    index_type: DocIndexType::Btree as i32,
                    ..Default::default()
                },
                IndexDefinition {
                    path: "priority".to_string(),
                    index_type: DocIndexType::Btree as i32,
                    ..Default::default()
                },
                IndexDefinition {
                    path: "$.user.email".to_string(), // nested ⇒ skipped for promotion
                    index_type: DocIndexType::Btree as i32,
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    )
    .await
    .expect("create document collection");

    let promoted = route.promoted.lock().expect("lock");
    let keys = promoted.get("idxdocs").expect("promote keys captured");
    assert!(
        keys.contains(&"status".to_string()),
        "top-level $.status promoted"
    );
    assert!(keys.contains(&"priority".to_string()), "bare key promoted");
    assert!(
        !keys
            .iter()
            .any(|k| k.contains("email") || k.contains("user")),
        "nested $.user.email is skipped (would shred nothing useful)"
    );
}

#[tokio::test]
async fn ensure_collection_is_idempotent() {
    let route = MockRecordRoute::default();
    route
        .non_canonical
        .lock()
        .expect("lock")
        .insert("c".to_string());
    route
        .ensure_collection("c", 0, proximadb_tenant::RequestTenant::Default, &[])
        .await
        .expect("first ensure");
    route
        .ensure_collection("c", 0, proximadb_tenant::RequestTenant::Default, &[])
        .await
        .expect("second ensure is idempotent");
    assert!(route.collection_exists("c", None).await);
}

/// TD-METERDIR-1 step 14: the canonical collection a document collection
/// provisions is created for the tenant of its scoped key. A named tenant is
/// handed over as named, so it is recorded as the owner; a bare key is the
/// default tenant's and is handed over as that, never as a tenant nothing
/// learned (which a multi-tenant server refuses).
#[tokio::test]
async fn create_collection_provisions_for_the_scoped_keys_tenant() {
    let svc = create_test_service();
    let route = Arc::new(MockRecordRoute::default());
    svc.set_record_route(route.clone());

    for scoped in ["acme/ledgers", "notes"] {
        svc.create_collection(
            scoped,
            DocumentCollectionConfig {
                name: scoped.to_string(),
                ..Default::default()
            },
        )
        .await
        .expect("create document collection");
    }

    let provisioned = route.provision_tenants.lock().expect("lock");
    assert_eq!(
        provisioned.get("ledgers").map(String::as_str),
        Some("Named(\"acme\")"),
        "a named tenant's collection is provisioned for that tenant"
    );
    assert_eq!(
        provisioned.get("notes").map(String::as_str),
        Some("Default"),
        "a bare key is the default tenant's collection"
    );
}

#[tokio::test]
async fn create_collection_without_route_stays_legacy_no_panic() {
    // No route wired ⇒ create provisions nothing and does not panic (pure legacy path).
    let svc = create_test_service();
    svc.create_collection(
        "legacyonly",
        DocumentCollectionConfig {
            name: "legacyonly".to_string(),
            ..Default::default()
        },
    )
    .await
    .expect("create without route");
    assert!(
        svc.get_collection("legacyonly")
            .await
            .expect("get")
            .is_some(),
        "collection created on the legacy path when no route is wired"
    );
}

/// Set up a canonical-record-backed service with a pre-created collection.
#[cfg(feature = "canonical-document-store")]
async fn canonical_service_with_collection(collection_name: &str) -> DocumentService {
    use proximadb_records::RecordStorage;

    let storage_engine: Arc<dyn UnifiedStorageFormat> = Arc::new(MockStorageEngine);
    let record_store: Arc<dyn RecordStorage> = Arc::new(InMemoryRecordStore::default());
    let svc = DocumentService::with_canonical_record_store(storage_engine, record_store);

    svc.create_collection(
        collection_name,
        DocumentCollectionConfig {
            name: collection_name.to_string(),
            ..Default::default()
        },
    )
    .await
    .expect("collection creation should succeed");
    svc
}

#[allow(dead_code)]
fn assert_same_document_shape(left: &DocumentRecord, right: &DocumentRecord) {
    assert_eq!(left.id, right.id);
    assert_eq!(left.collection_id, right.collection_id);
    assert_eq!(left.version, right.version);
    assert_eq!(left.schema_id, right.schema_id);
    assert_eq!(left.document_type, right.document_type);
    assert_eq!(left.props, right.props);
}

/// Read a top-level field from a record's canonical props as a legacy
/// `SqlValue` (test convenience after TD-106 Slice 7e removed `document`).
fn field(rec: &DocumentRecord, key: &str) -> SqlValue {
    proxima_tree_to_sql_object(&rec.props)
        .fields
        .get(key)
        .cloned()
        .unwrap_or_else(|| panic!("{key} field"))
}

// =========================================================================
// Document CRUD lifecycle tests
// =========================================================================

#[tokio::test]
async fn test_insert_and_get_document() {
    let svc = service_with_collection("books").await;

    let doc = make_document(vec![
        ("title", sql_string("Rust Programming")),
        ("year", sql_int(2024)),
    ]);

    let inserted = svc
        .insert_document("books", Some("book-1"), doc)
        .await
        .expect("insert should succeed");

    assert_eq!(inserted.id, "book-1");
    assert_eq!(inserted.version, 1);
    assert_eq!(inserted.collection_id, "books");

    // Retrieve and verify
    let fetched = svc
        .get_document("books", "book-1", None)
        .await
        .expect("get should succeed")
        .expect("document should exist");

    assert_eq!(fetched.id, "book-1");
    assert_eq!(fetched.version, 1);

    // Verify field contents
    let title_val = field(&fetched, "title");
    assert_eq!(
        title_val.value,
        Some(sql_value::Value::StringValue(
            "Rust Programming".to_string()
        ))
    );

    let year_val = field(&fetched, "year");
    assert_eq!(year_val.value, Some(sql_value::Value::Int64Value(2024)));
}

#[tokio::test]
async fn test_update_document() {
    let svc = service_with_collection("users").await;

    let doc = make_document(vec![
        ("name", sql_string("Alice")),
        ("email", sql_string("alice@example.com")),
    ]);
    svc.insert_document("users", Some("user-1"), doc)
        .await
        .expect("insert should succeed");

    // Update the email field
    let updates = vec![DocumentUpdate {
        operation: UpdateOperation::Set as i32,
        path: "email".to_string(),
        value: Some(sql_string("alice@newdomain.com")),
    }];

    let updated = svc
        .update_document("users", "user-1", updates, None)
        .await
        .expect("update should succeed");

    assert_eq!(updated.version, 2, "version should be incremented");

    // Verify the update persisted
    let fetched = svc
        .get_document("users", "user-1", None)
        .await
        .expect("get should succeed")
        .expect("document should exist");

    let email = field(&fetched, "email");
    assert_eq!(
        email.value,
        Some(sql_value::Value::StringValue(
            "alice@newdomain.com".to_string()
        ))
    );

    // Original field should still be present
    let name = field(&fetched, "name");
    assert_eq!(
        name.value,
        Some(sql_value::Value::StringValue("Alice".to_string()))
    );

    // TD-106 Slice 7: the update mutates the canonical props tree directly.
    match fetched.props.get("email") {
        Some(proximadb_records::ProximaTreeNode::Value(
            proximadb_data_model::ProximaValue::String(s),
        )) => assert_eq!(
            s, "alice@newdomain.com",
            "props must carry the updated value"
        ),
        other => panic!("expected updated email in props, got {other:?}"),
    }
}

#[tokio::test]
async fn test_delete_document() {
    let svc = service_with_collection("items").await;

    let doc = make_document(vec![("product", sql_string("Widget"))]);
    svc.insert_document("items", Some("item-1"), doc)
        .await
        .expect("insert should succeed");

    // Confirm it exists
    let before = svc
        .get_document("items", "item-1", None)
        .await
        .expect("get should succeed");
    assert!(before.is_some(), "document should exist before delete");

    // Delete
    let deleted = svc
        .delete_document("items", "item-1")
        .await
        .expect("delete should succeed");
    assert!(deleted, "delete should return true for existing doc");

    // Confirm it is gone
    let after = svc
        .get_document("items", "item-1", None)
        .await
        .expect("get should succeed");
    assert!(after.is_none(), "document should be gone after delete");
}

#[tokio::test]
async fn test_insert_duplicate_id() {
    let svc = service_with_collection("dup").await;

    let doc1 = make_document(vec![("val", sql_string("first"))]);
    svc.insert_document("dup", Some("same-id"), doc1)
        .await
        .expect("first insert should succeed");

    // Inserting with the same ID acts as an upsert in the in-memory store
    // because insert_document unconditionally inserts into the HashMap.
    let doc2 = make_document(vec![("val", sql_string("second"))]);
    svc.insert_document("dup", Some("same-id"), doc2)
        .await
        .expect("second insert (upsert) should succeed");

    let fetched = svc
        .get_document("dup", "same-id", None)
        .await
        .expect("get should succeed")
        .expect("document should exist");

    // The second insert should have overwritten the first
    let val = field(&fetched, "val");
    assert_eq!(
        val.value,
        Some(sql_value::Value::StringValue("second".to_string())),
        "second insert should overwrite the first"
    );
}

#[tokio::test]
async fn test_get_nonexistent_document() {
    let svc = service_with_collection("empty_coll").await;

    let result = svc
        .get_document("empty_coll", "does-not-exist", None)
        .await
        .expect("get should not error");

    assert!(result.is_none(), "nonexistent ID should return None");
}

#[tokio::test]
async fn test_insert_batch_documents() {
    let svc = service_with_collection("batch").await;

    let batch: Vec<(Option<String>, SqlObject)> = (0..5)
        .map(|i| {
            (
                Some(format!("doc-{}", i)),
                make_document(vec![("index", sql_int(i))]),
            )
        })
        .collect();

    let result = svc
        .insert_documents("batch", batch)
        .await
        .expect("batch insert should succeed");

    assert_eq!(result.ingested, 5);
    assert_eq!(result.failed, 0);
    assert!(result.errors.is_empty());

    // Verify each document is retrievable
    for i in 0..5 {
        let doc = svc
            .get_document("batch", &format!("doc-{}", i), None)
            .await
            .expect("get should succeed")
            .expect("document should exist");
        let idx_val = field(&doc, "index");
        assert_eq!(idx_val.value, Some(sql_value::Value::Int64Value(i)));
    }
}

// =========================================================================
// Query tests
// =========================================================================

#[tokio::test]
async fn test_query_with_filter() {
    let svc = service_with_collection("products").await;

    // Insert 3 documents with different categories
    svc.insert_document(
        "products",
        Some("p1"),
        make_document(vec![
            ("name", sql_string("Laptop")),
            ("category", sql_string("electronics")),
        ]),
    )
    .await
    .expect("insert p1");

    svc.insert_document(
        "products",
        Some("p2"),
        make_document(vec![
            ("name", sql_string("Shirt")),
            ("category", sql_string("clothing")),
        ]),
    )
    .await
    .expect("insert p2");

    svc.insert_document(
        "products",
        Some("p3"),
        make_document(vec![
            ("name", sql_string("Phone")),
            ("category", sql_string("electronics")),
        ]),
    )
    .await
    .expect("insert p3");

    // Query with filter: category == "electronics"
    let filter = DocumentFilter {
        conditions: vec![DocFilterCondition {
            path: "category".to_string(),
            operator: DocFilterOperator::Eq as i32,
            value: Some(sql_string("electronics")),
            values: Vec::new(),
        }],
        ..Default::default()
    };

    let result = svc
        .query_documents(
            "products",
            DocumentQueryParams {
                filter: Some(filter),
                limit: 100,
                include_count: true,
                ..Default::default()
            },
        )
        .await
        .expect("query should succeed");

    assert_eq!(
        result.documents.len(),
        2,
        "should return only electronics items"
    );
    assert_eq!(result.total_count, Some(2));

    // Verify all returned docs are in the electronics category
    for doc in &result.documents {
        let cat = field(doc, "category");
        assert_eq!(
            cat.value,
            Some(sql_value::Value::StringValue("electronics".to_string()))
        );
    }
}

#[tokio::test]
async fn test_query_with_pagination() {
    let svc = service_with_collection("paginated").await;

    // Insert 10 documents
    for i in 0..10 {
        svc.insert_document(
            "paginated",
            Some(&format!("item-{:02}", i)),
            make_document(vec![("seq", sql_int(i))]),
        )
        .await
        .expect("insert should succeed");
    }

    // Query with limit=3, offset=2
    let result = svc
        .query_documents(
            "paginated",
            DocumentQueryParams {
                limit: 3,
                offset: 2,
                include_count: true,
                ..Default::default()
            },
        )
        .await
        .expect("query should succeed");

    assert_eq!(
        result.documents.len(),
        3,
        "should return exactly 3 documents"
    );
    assert_eq!(
        result.total_count,
        Some(10),
        "total count should be 10 (before pagination)"
    );
}

#[tokio::test]
async fn test_query_all_documents() {
    let svc = service_with_collection("all_docs").await;

    // Insert 4 documents
    for i in 0..4 {
        svc.insert_document(
            "all_docs",
            Some(&format!("d{}", i)),
            make_document(vec![("n", sql_int(i))]),
        )
        .await
        .expect("insert should succeed");
    }

    // Query with no filter (limit=0 means "all")
    let result = svc
        .query_documents(
            "all_docs",
            DocumentQueryParams {
                include_count: true,
                ..Default::default()
            },
        )
        .await
        .expect("query should succeed");

    assert_eq!(result.documents.len(), 4, "should return all 4 documents");
    assert_eq!(result.total_count, Some(4));
}

#[cfg(feature = "canonical-document-store")]
#[tokio::test]
async fn test_canonical_document_service_parity_with_legacy_path() {
    let legacy = service_with_collection("parity").await;
    let canonical = canonical_service_with_collection("parity").await;

    let doc = make_document(vec![
        ("title", sql_string("Record Spine")),
        ("category", sql_string("architecture")),
        ("revision", sql_int(1)),
    ]);

    let legacy_inserted = legacy
        .insert_document("parity", Some("doc-1"), doc.clone())
        .await
        .expect("legacy insert");
    let canonical_inserted = canonical
        .insert_document("parity", Some("doc-1"), doc)
        .await
        .expect("canonical insert");
    assert_same_document_shape(&legacy_inserted, &canonical_inserted);

    let legacy_fetched = legacy
        .get_document("parity", "doc-1", None)
        .await
        .expect("legacy get")
        .expect("legacy document");
    let canonical_fetched = canonical
        .get_document("parity", "doc-1", None)
        .await
        .expect("canonical get")
        .expect("canonical document");
    assert_same_document_shape(&legacy_fetched, &canonical_fetched);

    let updates = vec![DocumentUpdate {
        operation: UpdateOperation::Set as i32,
        path: "revision".to_string(),
        value: Some(sql_int(2)),
    }];
    let legacy_updated = legacy
        .update_document("parity", "doc-1", updates.clone(), None)
        .await
        .expect("legacy update");
    let canonical_updated = canonical
        .update_document("parity", "doc-1", updates, None)
        .await
        .expect("canonical update");
    assert_same_document_shape(&legacy_updated, &canonical_updated);

    legacy
        .insert_document(
            "parity",
            Some("doc-2"),
            make_document(vec![
                ("title", sql_string("Projection")),
                ("category", sql_string("architecture")),
                ("revision", sql_int(1)),
            ]),
        )
        .await
        .expect("legacy insert second");
    canonical
        .insert_document(
            "parity",
            Some("doc-2"),
            make_document(vec![
                ("title", sql_string("Projection")),
                ("category", sql_string("architecture")),
                ("revision", sql_int(1)),
            ]),
        )
        .await
        .expect("canonical insert second");

    let filter = DocumentFilter {
        conditions: vec![DocFilterCondition {
            path: "category".to_string(),
            operator: DocFilterOperator::Eq as i32,
            value: Some(sql_string("architecture")),
            values: Vec::new(),
        }],
        ..Default::default()
    };
    let query_params = DocumentQueryParams {
        filter: Some(filter),
        include_count: true,
        limit: 100,
        ..Default::default()
    };
    let legacy_query = legacy
        .query_documents("parity", query_params.clone())
        .await
        .expect("legacy query");
    let canonical_query = canonical
        .query_documents("parity", query_params)
        .await
        .expect("canonical query");
    assert_eq!(legacy_query.total_count, canonical_query.total_count);

    let mut legacy_ids: Vec<_> = legacy_query
        .documents
        .iter()
        .map(|document| document.id.as_str())
        .collect();
    let mut canonical_ids: Vec<_> = canonical_query
        .documents
        .iter()
        .map(|document| document.id.as_str())
        .collect();
    legacy_ids.sort_unstable();
    canonical_ids.sort_unstable();
    assert_eq!(legacy_ids, canonical_ids);

    assert!(legacy.delete_document("parity", "doc-1").await.unwrap());
    assert!(canonical.delete_document("parity", "doc-1").await.unwrap());
    assert!(
        legacy
            .get_document("parity", "doc-1", None)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        canonical
            .get_document("parity", "doc-1", None)
            .await
            .unwrap()
            .is_none()
    );
}

#[cfg(feature = "canonical-document-store")]
#[tokio::test]
async fn test_canonical_document_query_uses_record_oid_projection_keys() {
    use proximadb_records::RecordStorage;

    let storage_engine: Arc<dyn UnifiedStorageFormat> = Arc::new(MockStorageEngine);
    let record_store: Arc<dyn RecordStorage> = Arc::new(InMemoryRecordStore::default());
    let svc = DocumentService::with_canonical_record_store(storage_engine, record_store);

    svc.create_collection(
        "indexed",
        DocumentCollectionConfig {
            name: "indexed".to_string(),
            indexes: vec![IndexDefinition {
                path: "category".to_string(),
                index_type: DocIndexType::Btree as i32,
                unique: false,
                sparse: false,
                name: Some("category_idx".to_string()),
            }],
            ..Default::default()
        },
    )
    .await
    .expect("collection creation should succeed");

    svc.insert_document(
        "indexed",
        Some("doc-1"),
        make_document(vec![
            ("title", sql_string("Canonical Index")),
            ("category", sql_string("architecture")),
        ]),
    )
    .await
    .expect("insert should succeed");

    let query_params = DocumentQueryParams {
        filter: Some(DocumentFilter {
            conditions: vec![DocFilterCondition {
                path: "category".to_string(),
                operator: DocFilterOperator::Eq as i32,
                value: Some(sql_string("architecture")),
                values: Vec::new(),
            }],
            ..Default::default()
        }),
        include_count: true,
        ..Default::default()
    };

    let query_result = svc
        .query_documents("indexed", query_params.clone())
        .await
        .expect("indexed canonical query should succeed");
    assert_eq!(query_result.total_count, Some(1));
    assert_eq!(query_result.documents[0].id, "doc-1");

    assert!(
        svc.delete_document("indexed", "doc-1")
            .await
            .expect("delete should succeed")
    );

    let query_after_delete = svc
        .query_documents("indexed", query_params)
        .await
        .expect("indexed canonical query after delete should succeed");
    assert_eq!(query_after_delete.total_count, Some(0));
    assert!(query_after_delete.documents.is_empty());
}

#[cfg(feature = "canonical-document-store")]
#[tokio::test]
async fn test_canonical_document_wal_recovery_replays_into_record_store() {
    use proximadb_records::RecordStorage;

    let temp_dir = tempfile::tempdir().expect("temp wal dir");
    let wal_base_path = temp_dir.path().to_str().expect("utf-8 temp path");
    let collection_id = "wal_docs_upsert";
    let document_id = "doc-upsert";

    let first_storage_engine: Arc<dyn UnifiedStorageFormat> = Arc::new(MockStorageEngine);
    let first_record_store: Arc<dyn RecordStorage> = Arc::new(InMemoryRecordStore::default());
    let first = DocumentService::with_canonical_record_store_and_wal(
        first_storage_engine,
        first_record_store,
        wal_base_path,
    )
    .await
    .expect("canonical wal service");

    first
        .create_collection(
            collection_id,
            DocumentCollectionConfig {
                name: collection_id.to_string(),
                ..Default::default()
            },
        )
        .await
        .expect("create collection");
    first
        .insert_document(
            collection_id,
            Some(document_id),
            make_document(vec![("title", sql_string("Recovered"))]),
        )
        .await
        .expect("insert");
    let wal_dir = format!("{}/document_wal", wal_base_path);
    let wal_files = std::fs::read_dir(&wal_dir)
        .expect("list document wal dir")
        .map(|entry| {
            let entry = entry.expect("wal dir entry");
            let len = entry.metadata().expect("wal entry metadata").len();
            format!("{}:{}", entry.file_name().to_string_lossy(), len)
        })
        .collect::<Vec<_>>();
    let durable_entries =
        crate::storage::persistence::write_ahead_log::wal_operations::UnifiedWALReader::new(
            wal_dir,
        )
        .await
        .expect("open wal reader")
        .read_all()
        .await
        .expect("read flushed wal");
    assert!(
        durable_entries.iter().any(|entry| matches!(
            &entry.operation,
            UnifiedWALOperation::DocumentOp(
                DocumentOperation::UpsertCanonicalDocumentRecord {
                    collection_id: wal_collection,
                    ..
                }
            ) if wal_collection == collection_id
        )),
        "flushed WAL should contain canonical document upsert; files {:?}; got {:?}",
        wal_files,
        durable_entries
            .iter()
            .map(|entry| &entry.operation)
            .collect::<Vec<_>>()
    );
    drop(first);

    let restarted_storage_engine: Arc<dyn UnifiedStorageFormat> = Arc::new(MockStorageEngine);
    let restarted_record_store: Arc<dyn RecordStorage> = Arc::new(InMemoryRecordStore::default());
    let restarted_record_probe = restarted_record_store.clone();
    let restarted = DocumentService::with_canonical_record_store_and_wal(
        restarted_storage_engine,
        restarted_record_store,
        wal_base_path,
    )
    .await
    .expect("restart from wal");

    let recovered_scan = restarted_record_probe
        .scan_records(10)
        .await
        .expect("scan recovered records");
    assert_eq!(
        recovered_scan.len(),
        1,
        "canonical WAL recovery should replay one record; got {:?}",
        recovered_scan
            .iter()
            .map(|record| record.oid.as_str())
            .collect::<Vec<_>>()
    );

    let recovered_key = DocumentRecordKey::new(collection_id, document_id);
    let recovered_record = restarted_record_probe
        .get_record(&RecordKey::new(recovered_key.canonical_oid()))
        .await
        .expect("get recovered canonical record")
        .unwrap_or_else(|| {
            panic!(
                "canonical record recovered at {}; scanned {:?}",
                recovered_key.canonical_oid(),
                recovered_scan
                    .iter()
                    .map(|record| record.oid.as_str())
                    .collect::<Vec<_>>()
            )
        });
    assert_eq!(recovered_record.oid, recovered_key.canonical_oid());

    let recovered = restarted
        .get_document(collection_id, document_id, None)
        .await
        .expect("get recovered")
        .expect("document recovered through canonical store");
    assert_eq!(
        field(&recovered, "title").value,
        Some(sql_value::Value::StringValue("Recovered".to_string()))
    );
}

#[cfg(feature = "canonical-document-store")]
#[tokio::test]
async fn test_canonical_document_wal_recovery_replays_deletes_into_record_store() {
    use proximadb_records::RecordStorage;

    let temp_dir = tempfile::tempdir().expect("temp wal dir");
    let wal_base_path = temp_dir.path().to_str().expect("utf-8 temp path");
    let collection_id = "wal_docs_delete";
    let document_id = "doc-delete";

    let first_storage_engine: Arc<dyn UnifiedStorageFormat> = Arc::new(MockStorageEngine);
    let first_record_store: Arc<dyn RecordStorage> = Arc::new(InMemoryRecordStore::default());
    let first = DocumentService::with_canonical_record_store_and_wal(
        first_storage_engine,
        first_record_store,
        wal_base_path,
    )
    .await
    .expect("canonical wal service");

    first
        .create_collection(
            collection_id,
            DocumentCollectionConfig {
                name: collection_id.to_string(),
                ..Default::default()
            },
        )
        .await
        .expect("create collection");
    first
        .insert_document(
            collection_id,
            Some(document_id),
            make_document(vec![("title", sql_string("Deleted"))]),
        )
        .await
        .expect("insert");
    assert!(
        first
            .delete_document(collection_id, document_id)
            .await
            .expect("delete")
    );
    drop(first);

    let restarted_storage_engine: Arc<dyn UnifiedStorageFormat> = Arc::new(MockStorageEngine);
    let restarted_record_store: Arc<dyn RecordStorage> = Arc::new(InMemoryRecordStore::default());
    let restarted_record_probe = restarted_record_store.clone();
    let restarted = DocumentService::with_canonical_record_store_and_wal(
        restarted_storage_engine,
        restarted_record_store,
        wal_base_path,
    )
    .await
    .expect("restart from wal");

    let recovered_records = restarted_record_probe
        .scan_records(10)
        .await
        .expect("scan recovered records");
    assert!(
        recovered_records.is_empty(),
        "delete replay should remove canonical records"
    );

    assert!(
        restarted
            .get_document(collection_id, document_id, None)
            .await
            .expect("get after delete replay")
            .is_none()
    );
}

#[tokio::test]
async fn test_query_empty_collection() {
    let svc = service_with_collection("empty").await;

    let result = svc
        .query_documents(
            "empty",
            DocumentQueryParams {
                include_count: true,
                ..Default::default()
            },
        )
        .await
        .expect("query on empty collection should succeed");

    assert!(result.documents.is_empty(), "should return no documents");
    assert_eq!(result.total_count, Some(0));
}

#[tokio::test]
async fn document_query_service_searches_via_contract() {
    use proximadb_document_query::{
        DocumentQueryService, DocumentSearchRequest, DocumentSortOrder, SortDirection,
    };

    let svc = service_with_collection("contract_docs").await;

    for i in 0..3 {
        svc.insert_document(
            "contract_docs",
            Some(&format!("doc-{i}")),
            make_document(vec![("seq", sql_int(i))]),
        )
        .await
        .expect("insert should succeed");
    }

    let result = DocumentQueryService::document_search(
        &svc,
        DocumentSearchRequest {
            collection_id: "contract_docs".to_string(),
            filter: None,
            limit: 2,
            offset: 1,
            projection: None,
            sort: Some(DocumentSortOrder {
                field: "seq".to_string(),
                direction: SortDirection::Ascending,
            }),
        },
    )
    .await
    .expect("contract search should succeed");

    assert_eq!(result.total_count, 3);
    assert_eq!(result.results.len(), 2);
    assert_eq!(result.results[0].id, "doc-1");
    assert_eq!(result.results[1].id, "doc-2");
}

#[tokio::test]
async fn document_query_service_gets_document_via_contract() {
    use proximadb_document_query::DocumentQueryService;

    let svc = service_with_collection("contract_get").await;
    svc.insert_document(
        "contract_get",
        Some("doc-1"),
        make_document(vec![("title", sql_string("Contract"))]),
    )
    .await
    .expect("insert should succeed");

    let result =
        DocumentQueryService::get_document(&svc, "contract_get".to_string(), "doc-1".to_string())
            .await
            .expect("contract get should succeed")
            .expect("document should exist");

    assert_eq!(result.id, "doc-1");
    assert_eq!(result.version, 1);
}

// =========================================================================
// Collection management tests
// =========================================================================

#[tokio::test]
async fn test_create_and_list_collections() {
    let svc = create_test_service();

    // No collections initially
    let before = svc.list_collections().await.expect("list should succeed");
    assert!(before.is_empty(), "should start with no collections");

    // Create two collections
    svc.create_collection("alpha", test_collection_config())
        .await
        .expect("create alpha should succeed");
    svc.create_collection(
        "beta",
        DocumentCollectionConfig {
            name: "beta".to_string(),
            ..Default::default()
        },
    )
    .await
    .expect("create beta should succeed");

    let after = svc.list_collections().await.expect("list should succeed");
    assert_eq!(after.len(), 2, "should have 2 collections");

    let names: Vec<&str> = after.iter().map(|c| c.name.as_str()).collect();
    assert!(names.contains(&"alpha"));
    assert!(names.contains(&"beta"));

    // Verify get_collection returns metadata
    let alpha = svc
        .get_collection("alpha")
        .await
        .expect("get should succeed")
        .expect("alpha should exist");
    assert_eq!(alpha.name, "alpha");
    assert_eq!(alpha.document_count, 0);
}

#[tokio::test]
async fn test_delete_collection() {
    let svc = create_test_service();

    svc.create_collection("ephemeral", test_collection_config())
        .await
        .expect("create should succeed");

    // Insert a document so we can verify data is also removed
    svc.insert_document(
        "ephemeral",
        Some("d1"),
        make_document(vec![("x", sql_int(1))]),
    )
    .await
    .expect("insert should succeed");

    // Delete the collection
    let deleted = svc
        .delete_collection("ephemeral")
        .await
        .expect("delete should succeed");
    assert!(deleted, "delete should return true for existing collection");

    // Verify it is gone
    let after = svc
        .get_collection("ephemeral")
        .await
        .expect("get should succeed");
    assert!(after.is_none(), "collection should be gone after delete");

    // Listing should not include it
    let list = svc.list_collections().await.expect("list should succeed");
    assert!(list.is_empty(), "no collections should remain");

    // Deleting again should return false
    let again = svc
        .delete_collection("ephemeral")
        .await
        .expect("delete should succeed");
    assert!(!again, "deleting non-existent collection returns false");
}

#[test]
fn scoped_document_collection_default_bare_named_scoped_invalid_rejected() {
    assert_eq!(
        scoped_document_collection("default", "docs").unwrap(),
        "docs",
        "default tenant stays bare (matches bare-created collections)"
    );
    assert_eq!(
        scoped_document_collection("acme", "docs").unwrap(),
        "acme/docs",
        "named tenant is path-scoped"
    );
    assert!(
        scoped_document_collection("../evil", "docs").is_err(),
        "path traversal rejected"
    );
    assert!(
        scoped_document_collection("_system", "docs").is_err(),
        "reserved-prefix tenant rejected"
    );
}

/// Named-tenant document isolation with NO explicit provisioning (TD-DOC-TENANT-1): the first
/// write to each scoped collection auto-provisions it, and two tenants using the SAME clean
/// logical collection + doc id are isolated by their distinct `{tenant}/{collection}` keys.
#[tokio::test]
async fn scoped_document_collections_isolate_by_tenant_with_auto_provision() {
    let svc = create_test_service();
    let acme = scoped_document_collection("acme", "shared").unwrap();
    let globex = scoped_document_collection("globex", "shared").unwrap();

    // Same clean logical collection ("shared") AND same doc id ("d1"), different tenants.
    svc.insert_document(
        &acme,
        Some("d1"),
        make_document(vec![("owner", sql_string("acme"))]),
    )
    .await
    .expect("acme insert auto-provisions acme/shared");
    svc.insert_document(
        &globex,
        Some("d1"),
        make_document(vec![("owner", sql_string("globex"))]),
    )
    .await
    .expect("globex insert auto-provisions globex/shared");

    let a = svc
        .get_document(&acme, "d1", None)
        .await
        .expect("get acme")
        .expect("acme doc exists");
    let g = svc
        .get_document(&globex, "d1", None)
        .await
        .expect("get globex")
        .expect("globex doc exists");

    // Each tenant's doc lives under its own scoped collection — no cross-tenant bleed despite
    // identical clean collection name + doc id.
    assert_eq!(a.collection_id, "acme/shared");
    assert_eq!(g.collection_id, "globex/shared");
    assert_ne!(
        tree_get(&a.props, "owner"),
        tree_get(&g.props, "owner"),
        "same clean collection + doc id isolate by tenant"
    );
}

/// An acknowledged document write survives a restart with no explicit flush.
///
/// The server builds this service with `new_with_wal` (the legacy
/// `document_wal`), and a collection created through the document surface
/// stays on that path. Its writer buffered every append in memory until a
/// segment rolled, and nothing flushed it at shutdown, so a restart found a
/// zero-byte log and lost the collection and its documents. The restart here
/// drops the service without calling `flush_wal`, as a crash would.
#[tokio::test]
#[allow(deprecated)] // the server's own constructor, until TD-DOC-RETIRE-1 P2
async fn an_acknowledged_document_write_survives_a_restart_without_a_flush() {
    let temp_dir = tempfile::tempdir().expect("temp wal dir");
    let wal_base_path = temp_dir.path().to_str().expect("utf-8 temp path");
    let engine = || -> Arc<dyn UnifiedStorageFormat> { Arc::new(MockStorageEngine) };

    let first = DocumentService::new_with_wal(engine(), wal_base_path)
        .await
        .expect("document service");
    first
        .create_collection(
            "smoke_docs",
            DocumentCollectionConfig {
                name: "smoke_docs".to_string(),
                ..Default::default()
            },
        )
        .await
        .expect("create collection");
    for (id, title) in [("d1", "first"), ("d2", "second")] {
        first
            .insert_document(
                "smoke_docs",
                Some(id),
                make_document(vec![("title", sql_string(title))]),
            )
            .await
            .expect("insert");
    }
    assert!(
        first
            .delete_document("smoke_docs", "d2")
            .await
            .expect("delete"),
        "d2 is deleted before the restart"
    );
    drop(first);

    let restarted = DocumentService::new_with_wal(engine(), wal_base_path)
        .await
        .expect("restart from wal");
    assert!(
        restarted
            .get_collection("smoke_docs")
            .await
            .expect("get collection")
            .is_some(),
        "the collection created before the restart is lost"
    );
    let d1 = restarted
        .get_document("smoke_docs", "d1", None)
        .await
        .expect("get d1");
    assert_eq!(
        d1.map(|record| record.id),
        Some("d1".to_string()),
        "the document inserted before the restart is lost"
    );
    assert!(
        restarted
            .get_document("smoke_docs", "d2", None)
            .await
            .expect("get d2")
            .is_none(),
        "the document deleted before the restart came back"
    );
}

/// A filesystem factory whose `s3` scheme is an in-memory object store.
async fn object_store_factory() -> (
    Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    Arc<crate::storage::persistence::filesystem::test_object_store::TestObjectStore>,
) {
    let store = crate::storage::persistence::filesystem::test_object_store::TestObjectStore::new();
    let mut factory = crate::storage::persistence::filesystem::FilesystemFactory::create(
        crate::storage::persistence::filesystem::FilesystemConfig::default(),
    )
    .await
    .expect("filesystem factory");
    factory.register_test_backend("s3", store.clone());
    (Arc::new(factory), store)
}

fn sized_collection_op(name: &str, bytes: usize) -> UnifiedWALOperation {
    UnifiedWALOperation::DocumentOp(DocumentOperation::CreateCollection {
        collection_id: name.to_string(),
        config_json: "x".repeat(bytes),
    })
}

/// The stored WAL segments under `wal_path`, with their sizes.
fn stored_segments(
    store: &crate::storage::persistence::filesystem::test_object_store::TestObjectStore,
    wal_path: &str,
) -> Vec<(String, usize)> {
    let mut paths: Vec<String> = store
        .requests()
        .into_iter()
        .filter(|request| request.path.contains("wal_"))
        .map(|request| request.path)
        .collect();
    paths.sort();
    paths.dedup();
    paths
        .into_iter()
        .filter_map(|path| store.object(&path).map(|bytes| (path, bytes.len())))
        .filter(|(path, _)| path.contains(wal_path.trim_start_matches("s3://")))
        .collect()
}

/// On an object store every durable document write uploads the whole current
/// segment, so the document WAL there rolls at
/// `OBJECT_STORE_SEGMENT_BYTES`, not the 64 MiB graph default.
#[tokio::test]
async fn the_object_store_document_wal_rolls_at_its_small_segment_size() {
    let (factory, store) = object_store_factory().await;
    let wal_path = "s3://bucket/metadata/document_wal";
    let mut writer = UnifiedWALWriter::new_with_filesystem(wal_path.to_string(), factory.clone())
        .await
        .expect("writer");
    let cap = OBJECT_STORE_SEGMENT_BYTES;
    assert_eq!(writer.max_segment_size(), cap);

    let frames = 40;
    for index in 0..frames {
        writer
            .append_durable(sized_collection_op(&format!("c{index}"), 64 * 1024))
            .await
            .expect("durable append");
    }
    let segments = stored_segments(&store, wal_path);
    assert!(
        segments.len() >= 3,
        "40 frames of 64 KiB span several 1 MiB segments; got {segments:?}"
    );
    for (path, size) in &segments {
        assert!(
            *size <= cap,
            "segment {path} holds {size} bytes, over the {cap}-byte cap"
        );
    }
    let uploaded: u64 = store
        .requests()
        .iter()
        .filter(|request| request.path.contains("wal_"))
        .map(|request| request.bytes)
        .sum();
    eprintln!(
        "{frames} durable 64 KiB writes: {} segments, {uploaded} bytes uploaded",
        segments.len()
    );

    let recovered = crate::storage::persistence::write_ahead_log::wal_operations::UnifiedWALReader::new_with_filesystem(
        wal_path.to_string(),
        factory,
    )
    .read_all()
    .await
    .expect("read back");
    assert_eq!(
        recovered.len(),
        frames,
        "every frame recovers across the segments"
    );
}

/// A durable write whose upload fails is not persisted by a later one: the
/// caller was told it failed. (The frame used to stay in the segment image,
/// and the next successful upload stored it.)
#[tokio::test]
async fn a_failed_object_store_document_write_is_not_persisted_later() {
    let (factory, store) = object_store_factory().await;
    let wal_path = "s3://bucket/metadata/document_wal";
    let mut writer = UnifiedWALWriter::new_with_filesystem(wal_path.to_string(), factory.clone())
        .await
        .expect("writer");
    writer
        .append_durable(sized_collection_op("kept_before", 16))
        .await
        .expect("first write");
    store.fail_next_write();
    assert!(
        writer
            .append_durable(sized_collection_op("failed", 16))
            .await
            .is_err(),
        "the injected upload failure is reported"
    );
    writer
        .append_durable(sized_collection_op("kept_after", 16))
        .await
        .expect("a later write");

    let recovered = crate::storage::persistence::write_ahead_log::wal_operations::UnifiedWALReader::new_with_filesystem(
        wal_path.to_string(),
        factory,
    )
    .read_all()
    .await
    .expect("read back");
    let names: Vec<String> = recovered
        .into_iter()
        .filter_map(|entry| match entry.operation {
            UnifiedWALOperation::DocumentOp(DocumentOperation::CreateCollection {
                collection_id,
                ..
            }) => Some(collection_id),
            _ => None,
        })
        .collect();
    assert_eq!(
        names,
        vec!["kept_before".to_string(), "kept_after".to_string()]
    );
}

/// The same on a local log: a document write whose append fails is not
/// persisted by the next write, and the next write is not appended after a
/// possibly torn frame (it starts a new segment).
#[cfg(unix)]
#[tokio::test]
#[allow(deprecated)] // the server's own constructor, until TD-DOC-RETIRE-1 P2
async fn a_failed_local_document_write_is_not_persisted_later() {
    use std::os::unix::fs::PermissionsExt;
    let temp_dir = tempfile::tempdir().expect("temp wal dir");
    let wal_base_path = temp_dir.path().to_str().expect("utf-8 temp path");
    let engine = || -> Arc<dyn UnifiedStorageFormat> { Arc::new(MockStorageEngine) };
    let wal_dir = temp_dir.path().join("document_wal");
    let segments = || -> Vec<std::path::PathBuf> {
        let mut paths: Vec<_> = std::fs::read_dir(&wal_dir)
            .expect("wal dir")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.to_string_lossy().ends_with(".log"))
            .collect();
        paths.sort();
        paths
    };

    let first = DocumentService::new_with_wal(engine(), wal_base_path)
        .await
        .expect("document service");
    first
        .create_collection(
            "docs",
            DocumentCollectionConfig {
                name: "docs".to_string(),
                ..Default::default()
            },
        )
        .await
        .expect("create collection");
    first
        .insert_document(
            "docs",
            Some("d1"),
            make_document(vec![("t", sql_string("a"))]),
        )
        .await
        .expect("insert d1");

    let segment = segments().pop().expect("a segment");
    std::fs::set_permissions(&segment, std::fs::Permissions::from_mode(0o444))
        .expect("make the segment read-only");
    let failed = first
        .insert_document(
            "docs",
            Some("lost"),
            make_document(vec![("t", sql_string("x"))]),
        )
        .await;
    std::fs::set_permissions(&segment, std::fs::Permissions::from_mode(0o644))
        .expect("make the segment writable again");
    assert!(failed.is_err(), "the failed append is reported");
    // A failed append can leave part of its frame behind (here: a size header
    // promising 16 bytes, then 3). Nothing may be appended after it.
    {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&segment)
            .expect("open the segment");
        file.write_all(&[16, 0, 0, 0, 1, 2, 3])
            .expect("leave a torn frame");
    }
    first
        .insert_document(
            "docs",
            Some("d2"),
            make_document(vec![("t", sql_string("b"))]),
        )
        .await
        .expect("insert d2");
    drop(first);

    let restarted = DocumentService::new_with_wal(engine(), wal_base_path)
        .await
        .expect("restart from wal");
    for id in ["d1", "d2"] {
        assert!(
            restarted
                .get_document("docs", id, None)
                .await
                .expect("get")
                .is_some(),
            "{id} was acknowledged and must survive"
        );
    }
    assert!(
        restarted
            .get_document("docs", "lost", None)
            .await
            .expect("get")
            .is_none(),
        "a write reported as failed came back after the restart"
    );
}

// =========================================================================
// A document query and an aggregate over the canonical record route (TD-DOC-CONV-2)
// =========================================================================

/// Put `documents` documents and `vectors` other records of `collection` on the route, as the
/// service stamps them at a write.
async fn records_on_the_route(
    route: &Arc<MockRecordRoute>,
    collection: &str,
    documents: usize,
    vectors: usize,
) {
    let mut records = Vec::with_capacity(documents + vectors);
    for i in 0..documents {
        let record = doc_record(&format!("d{i:06}"), collection, "note");
        records.push(DocumentService::canonical_document_record(
            &record, collection, None,
        ));
    }
    for i in 0..vectors {
        // A record of the collection that is no document: the scan counts it, the answer does not.
        let record = doc_record(&format!("v{i}"), collection, "vector");
        let mut record = DocumentService::canonical_document_record(&record, collection, None);
        record.labels = Default::default();
        records.push(record);
    }
    route
        .insert_records(collection, records, None)
        .await
        .expect("the records are written to the route");
}

/// A service whose `collection` is on the record route, with `documents` documents and
/// `vectors` other records in it. The gate guard comes back with it: it must live as long as
/// the test.
async fn service_on_the_route(
    collection: &str,
    documents: usize,
    vectors: usize,
) -> (GateGuard, DocumentService, Arc<MockRecordRoute>) {
    let gate = GateGuard::on(collection);
    let svc = service_with_collection(collection).await;
    let route = Arc::new(MockRecordRoute::default());
    svc.set_record_route(route.clone());
    records_on_the_route(&route, collection, documents, vectors).await;
    (gate, svc, route)
}

/// The ids the query returns for one page, in the order of the store.
async fn queried_ids(
    svc: &DocumentService,
    collection: &str,
    limit: u32,
    offset: u32,
) -> Vec<String> {
    let page = DocumentQueryParams {
        limit,
        offset,
        ..Default::default()
    };
    svc.query_documents(collection, page)
        .await
        .expect("the query")
        .documents
        .into_iter()
        .map(|document| document.id)
        .collect()
}

/// How many documents a query for every document returns, and what it says the total is.
async fn every_document(svc: &DocumentService, collection: &str) -> (usize, Option<u64>) {
    let every = DocumentQueryParams {
        limit: 200_000,
        include_count: true,
        ..Default::default()
    };
    let answer = svc
        .query_documents(collection, every)
        .await
        .expect("the query");
    (answer.documents.len(), answer.total_count)
}

/// TD-DOC-CONV-2: the document query over the canonical record route asked the route for at
/// most 100,000 records, so a larger collection answered with rows missing behind a success.
/// Measured on 2026-12-28 with 100,001 documents: 99,999 came back on the store's own route and
/// on the federated route, before the limit was lifted. The query reads the whole collection
/// now; TD-DOC-CONV-2 says what that costs and what remains.
#[tokio::test]
async fn a_document_query_over_the_record_route_reads_the_whole_collection() {
    let (_gate, svc, _route) = service_on_the_route("cap_route", 100_001, 1).await;
    assert_eq!(
        every_document(&svc, "cap_route").await,
        (100_001, Some(100_001)),
        "every document, and the count of every document"
    );

    let every = DocumentQueryParams {
        limit: 200_000,
        ..Default::default()
    };
    let answer = svc
        .query_documents("cap_route", every)
        .await
        .expect("the query");
    let mut ids: Vec<String> = answer.documents.into_iter().map(|d| d.id).collect();
    ids.sort_unstable();
    assert_eq!(ids.first().map(String::as_str), Some("d000000"));
    assert_eq!(
        ids.last().map(String::as_str),
        Some("d100000"),
        "the last document written"
    );
    assert!(
        ids.iter().all(|id| !id.starts_with('v')),
        "a record that is no document"
    );
    assert_eq!(
        queried_ids(&svc, "cap_route", 5, 100_000).await,
        vec!["d100000"],
        "the row behind an offset at the limit"
    );
    assert!(
        queried_ids(&svc, "cap_route", 10, 100_001).await.is_empty(),
        "the query past the end"
    );
}

/// The aggregate path reads through the same call as the query, so it counts every document too;
/// and both ask the route for every record, not for a number that is merely large.
#[tokio::test]
async fn an_aggregate_over_the_record_route_counts_the_whole_collection() {
    use crate::proto::proximadb_v1::{
        Aggregation, AggregationStage, AggregationType, GroupStage, aggregation_stage,
    };

    let (_gate, svc, route) = service_on_the_route("cap_route", 100_001, 1).await;
    route.scan_limits.lock().expect("mock route lock").clear();

    let count = AggregationStage {
        stage: Some(aggregation_stage::Stage::Group(GroupStage {
            key: "title".to_string(),
            aggregations: vec![Aggregation {
                output_field: "count".to_string(),
                r#type: AggregationType::Count as i32,
                input_path: "*".to_string(),
            }],
        })),
    };
    let answer = svc
        .aggregate_documents("cap_route", None, vec![count])
        .await
        .expect("the aggregate");
    assert_eq!(answer.results.len(), 1, "one group");
    let counted = answer.results[0].fields.get("count");
    assert!(
        matches!(
            counted,
            Some(SqlValue {
                value: Some(sql_value::Value::Int64Value(100_001))
            })
        ),
        "the aggregate counts every document: {counted:?}"
    );

    assert_eq!(
        every_document(&svc, "cap_route").await,
        (100_001, Some(100_001)),
        "and the query returns every document"
    );
    assert_eq!(
        *route.scan_limits.lock().expect("mock route lock"),
        vec![usize::MAX; 2],
        "the aggregate and the query each ask the route for every record"
    );
}

/// The controls of the two tests above: a collection under the old limit and one exactly at it
/// are answered whole.
#[tokio::test]
async fn a_document_query_over_the_record_route_under_the_limit_is_whole() {
    for (documents, name) in [
        (9_999_usize, "cap_route_small"),
        (99_999, "cap_route_at_limit"),
    ] {
        let (_gate, svc, _route) = service_on_the_route(name, documents, 1).await;
        assert_eq!(
            every_document(&svc, name).await,
            (documents, Some(documents as u64)),
            "{name}"
        );
    }
}

/// The document log is one for all tenants. A tenant's caller that goes away while it flushes
/// for both takes only its own answer with it: the other tenant's insert succeeds, and both
/// documents are there to read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_caller_that_goes_away_fails_no_write_of_another_tenant() -> Result<()> {
    const WAIT: std::time::Duration = std::time::Duration::from_secs(60);
    const TENANTS: [&str; 2] = ["tenant-a/notes", "tenant-b/notes"];
    for dropped in 0..2 {
        let folder = tempfile::tempdir()?;
        let (service, writer, door) = a_service_behind_a_door(folder.path()).await?;
        for name in TENANTS.iter().chain(&["tenant-c/notes"]) {
            service.ensure_or_create_collection(name).await?;
        }
        let insert = |name: &'static str| {
            let service = Arc::clone(&service);
            tokio::spawn(async move {
                service
                    .insert_document(name, Some("d"), Default::default())
                    .await
                    .map(|record| record.id)
            })
        };
        let queued = |count: usize| {
            let writer = writer.clone();
            async move {
                tokio::time::timeout(WAIT, async {
                    while writer.calls_in_flight() < count {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("a writer did not queue");
            }
        };

        // A third tenant's flush waits at the door; the two queue behind it.
        door.shut();
        let opener = insert("tenant-c/notes");
        tokio::time::timeout(WAIT, door.held())
            .await
            .expect("no flush");
        door.shut();
        let mut callers = Vec::new();
        for (at, name) in TENANTS.into_iter().enumerate() {
            callers.push(insert(name));
            queued(at + 2).await;
        }
        door.open();
        opener.await??;
        tokio::time::timeout(WAIT, door.held())
            .await
            .expect("no shared flush");

        let gone = callers.remove(dropped);
        let stays = callers.remove(0);
        gone.abort();
        assert!(gone.await.is_err(), "the caller was not stopped");
        door.open();

        tokio::time::timeout(WAIT, stays)
            .await
            .expect("the other tenant's insert did not end")?
            .map_err(|e| {
                anyhow::anyhow!("{} dropped: the other tenant got {e:#}", TENANTS[dropped])
            })?;
        for name in TENANTS {
            tokio::time::timeout(WAIT, async {
                while service
                    .get_document(name, "d", None)
                    .await
                    .ok()
                    .flatten()
                    .is_none()
                {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{name}: the document is in the log and not in the store"));
        }
    }
    Ok(())
}

/// A document service whose log is behind a door, its writer and the door.
async fn a_service_behind_a_door(
    folder: &std::path::Path,
) -> Result<(Arc<DocumentService>, SharedWalWriter, Arc<FlushDoor>)> {
    let wal = format!("file://{}/documents", folder.display());
    let (filesystem, door) = FlushDoor::over_disk(&wal).await?;
    let writer = SharedWalWriter::new_with_filesystem(wal.clone(), filesystem).await?;
    let service = Arc::new(DocumentService::from_parts(
        Arc::new(MockStorageEngine),
        None,
        Some(writer.clone()),
        wal,
        None,
    ));
    Ok((service, writer, door))
}

/// A later writer of the document log is answered only when the insert before it has changed
/// the store: the change is held open at the map of collections, the last thing an insert
/// changes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_writer_waits_until_the_insert_before_it_is_in_memory() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let (service, writer, door) = a_service_behind_a_door(folder.path()).await?;
    service.ensure_or_create_collection("notes").await?;
    door.shut();
    let insert = tokio::spawn({
        let service = Arc::clone(&service);
        async move {
            service
                .insert_document("notes", Some("d"), Default::default())
                .await
        }
    });
    door.held().await;
    let change_held_open = service.collections.write().await;
    door.open();
    let later = a_later_writer_that_must_wait(&writer, &door, 3).await;
    drop(change_held_open);
    later.await??;
    insert.await??;
    Ok(())
}
