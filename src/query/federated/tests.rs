use crate::core::search::results::OptimizedSearchRecord;
use crate::graph::engines::GraphEngine;
use crate::graph::{Edge, EdgeId, Node, NodeId};
use crate::graph::{PropertyValue, property_value};
use crate::proto::proximadb_v1::{
    DocumentCollectionConfig, DocumentFilter, DocumentUpdate, LogEntry, LogFilter,
    MetricAggregation, MetricSample, ObservabilityNamespaceConfig, RetentionConfig, Severity,
    SqlArray, SqlObject, SqlValue, TraceData, sql_value,
};
use crate::query::federated::{FederatedQueryContext, FederatedQueryResultCache};
use crate::storage::MultiModelStorageFacade;
use crate::storage::multimodel::stores::{
    DocumentStore, DocumentStoreConfig, GraphStore, GraphStoreConfig, ObservabilityStore,
    ObservabilityStoreConfig, VectorStore, VectorStoreConfig,
};
use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
use crate::storage::traits::{
    CompactionParameters, DataPointValue, DocumentCollectionInfo, DocumentRecord,
    DocumentStorageOperations, FlushParameters, IngestResult, LogQueryResult,
    MetricAggregationParams, MetricAggregationResult, NamespaceInfo,
    ObservabilityStorageOperations, TimeSeriesData, UnifiedStorageFormat,
};
use anyhow::Result;
use arrow::array::{Float32Array, Float64Array, Int64Array, StringArray};
use async_trait::async_trait;
use proximadb_kernel::error::ProximaDBError;
use proximadb_runtime::InvalidQueryInput;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

struct MockVectorEngine {
    _filesystem_factory: FilesystemFactory,
    results: Vec<OptimizedSearchRecord>,
    query_vectors: Mutex<Vec<Vec<f32>>>,
    storage_urls: Mutex<Vec<String>>,
    /// The collection each search ran against (the one the query's scope
    /// resolved).
    collection_ids: Mutex<Vec<String>>,
}

impl MockVectorEngine {
    async fn new(results: Vec<OptimizedSearchRecord>) -> Self {
        let filesystem_factory = FilesystemFactory::create(FilesystemConfig::default())
            .await
            .expect("mock vector engine should create filesystem factory");
        Self {
            _filesystem_factory: filesystem_factory,
            results,
            query_vectors: Mutex::new(Vec::new()),
            storage_urls: Mutex::new(Vec::new()),
            collection_ids: Mutex::new(Vec::new()),
        }
    }

    fn recorded_queries(&self) -> Vec<Vec<f32>> {
        self.query_vectors
            .lock()
            .expect("mock vector engine query tracking lock should not be poisoned")
            .clone()
    }

    fn recorded_storage_urls(&self) -> Vec<String> {
        self.storage_urls
            .lock()
            .expect("mock vector engine storage tracking lock should not be poisoned")
            .clone()
    }

    fn recorded_collection_ids(&self) -> Vec<String> {
        self.collection_ids
            .lock()
            .expect("mock vector engine collection tracking lock should not be poisoned")
            .clone()
    }

    fn clear_recorded(&self) {
        self.storage_urls
            .lock()
            .expect("mock vector engine storage tracking lock should not be poisoned")
            .clear();
        self.collection_ids
            .lock()
            .expect("mock vector engine collection tracking lock should not be poisoned")
            .clear();
    }
}

#[async_trait]
impl UnifiedStorageFormat for MockVectorEngine {
    fn engine_name(&self) -> &'static str {
        "mock-vector"
    }

    fn engine_version(&self) -> &'static str {
        "0"
    }

    fn strategy(&self) -> crate::storage::traits::StorageFormatStrategy {
        crate::storage::traits::StorageFormatStrategy::Sst
    }

    async fn do_flush(
        &self,
        _params: &FlushParameters,
    ) -> Result<crate::storage::traits::FlushResult> {
        Ok(Default::default())
    }

    async fn do_compact(
        &self,
        _params: &CompactionParameters,
    ) -> Result<crate::storage::traits::CompactionResult> {
        Ok(Default::default())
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
        ctx: &crate::storage::traits::StorageQueryContext,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        if let Some(vector) = ctx.query_vector() {
            self.query_vectors
                .lock()
                .expect("mock vector engine query tracking lock should not be poisoned")
                .push(vector.to_vec());
        }
        if let Some(storage_url) = ctx.storage_url() {
            self.storage_urls
                .lock()
                .expect("mock vector engine storage tracking lock should not be poisoned")
                .push(storage_url.to_string());
        }
        self.collection_ids
            .lock()
            .expect("mock vector engine collection tracking lock should not be poisoned")
            .push(ctx.collection.id.clone());
        Ok(self.results.clone())
    }
}

struct MockGraphEngine {
    nodes: Vec<Arc<Node>>,
}

impl MockGraphEngine {
    fn new(nodes: Vec<Node>) -> Self {
        Self {
            nodes: nodes.into_iter().map(Arc::new).collect(),
        }
    }

    fn unsupported_graph_operation() -> ProximaDBError {
        ProximaDBError::NotImplemented("mock graph mutation not implemented".to_string())
    }
}

#[async_trait]
impl GraphEngine for MockGraphEngine {
    async fn insert_node(&self, _node: Node) -> std::result::Result<Arc<Node>, ProximaDBError> {
        Err(Self::unsupported_graph_operation())
    }

    fn get_node(&self, id: &NodeId) -> std::result::Result<Option<Arc<Node>>, ProximaDBError> {
        Ok(self.nodes.iter().find(|node| node.id == *id).cloned())
    }

    async fn update_node(&self, _node: Node) -> std::result::Result<Arc<Node>, ProximaDBError> {
        Err(Self::unsupported_graph_operation())
    }

    async fn delete_node(
        &self,
        _id: &NodeId,
    ) -> std::result::Result<Option<Arc<Node>>, ProximaDBError> {
        Err(Self::unsupported_graph_operation())
    }

    async fn insert_edge(&self, _edge: Edge) -> std::result::Result<Arc<Edge>, ProximaDBError> {
        Err(Self::unsupported_graph_operation())
    }

    fn get_edge(&self, _id: &EdgeId) -> std::result::Result<Option<Arc<Edge>>, ProximaDBError> {
        Ok(None)
    }

    async fn update_edge(&self, _edge: Edge) -> std::result::Result<Arc<Edge>, ProximaDBError> {
        Err(Self::unsupported_graph_operation())
    }

    async fn delete_edge(
        &self,
        _id: &EdgeId,
    ) -> std::result::Result<Option<Arc<Edge>>, ProximaDBError> {
        Err(Self::unsupported_graph_operation())
    }

    fn get_outgoing_edges(
        &self,
        _node_id: &NodeId,
        _edge_type: Option<&str>,
    ) -> std::result::Result<Vec<Arc<Edge>>, ProximaDBError> {
        Ok(Vec::new())
    }

    fn get_incoming_edges(
        &self,
        _node_id: &NodeId,
        _edge_type: Option<&str>,
    ) -> std::result::Result<Vec<Arc<Edge>>, ProximaDBError> {
        Ok(Vec::new())
    }

    fn get_neighbors(
        &self,
        _node_id: &NodeId,
        _edge_type: Option<&str>,
    ) -> std::result::Result<Vec<Arc<Node>>, ProximaDBError> {
        Ok(Vec::new())
    }

    fn get_nodes_by_label(
        &self,
        label: &str,
    ) -> std::result::Result<Vec<Arc<Node>>, ProximaDBError> {
        Ok(self
            .nodes
            .iter()
            .filter(|node| node.labels.iter().any(|node_label| node_label == label))
            .cloned()
            .collect())
    }

    fn node_count(&self) -> std::result::Result<usize, ProximaDBError> {
        Ok(self.nodes.len())
    }

    fn edge_count(&self) -> std::result::Result<usize, ProximaDBError> {
        Ok(0)
    }

    fn get_all_nodes(&self) -> std::result::Result<Vec<Arc<Node>>, ProximaDBError> {
        Ok(self.nodes.clone())
    }
}

struct MockDocumentService {
    collections: HashMap<String, Vec<DocumentRecord>>,
    /// The `(limit, offset)` of every read, in order: a test states what the source asked for.
    reads: Mutex<Vec<(usize, usize)>>,
}

impl MockDocumentService {
    fn new(collections: HashMap<String, Vec<DocumentRecord>>) -> Self {
        Self {
            collections,
            reads: Mutex::new(Vec::new()),
        }
    }

    fn matches_filter(document: &DocumentRecord, filter: &DocumentFilter) -> bool {
        filter.conditions.iter().all(|condition| {
            let operator =
                crate::proto::proximadb_v1::DocFilterOperator::try_from(condition.operator)
                    .unwrap_or(crate::proto::proximadb_v1::DocFilterOperator::Unspecified);
            let path = condition.path.strip_prefix("$.").unwrap_or(&condition.path);
            let actual = document.document.fields.get(path);
            match operator {
                crate::proto::proximadb_v1::DocFilterOperator::Eq => {
                    Self::sql_values_equal(actual, condition.value.as_ref())
                }
                crate::proto::proximadb_v1::DocFilterOperator::Ne => {
                    !Self::sql_values_equal(actual, condition.value.as_ref())
                }
                crate::proto::proximadb_v1::DocFilterOperator::Gt => {
                    Self::compare_sql_values(actual, condition.value.as_ref(), |left, right| {
                        left > right
                    })
                }
                crate::proto::proximadb_v1::DocFilterOperator::Gte => {
                    Self::compare_sql_values(actual, condition.value.as_ref(), |left, right| {
                        left >= right
                    })
                }
                crate::proto::proximadb_v1::DocFilterOperator::Lt => {
                    Self::compare_sql_values(actual, condition.value.as_ref(), |left, right| {
                        left < right
                    })
                }
                crate::proto::proximadb_v1::DocFilterOperator::Lte => {
                    Self::compare_sql_values(actual, condition.value.as_ref(), |left, right| {
                        left <= right
                    })
                }
                crate::proto::proximadb_v1::DocFilterOperator::Contains => {
                    let actual = actual.and_then(Self::sql_value_string);
                    let expected = condition.value.as_ref().and_then(Self::sql_value_string);
                    actual
                        .zip(expected)
                        .is_some_and(|(left, right)| left.contains(&right))
                }
                _ => false,
            }
        })
    }

    fn sql_values_equal(left: Option<&SqlValue>, right: Option<&SqlValue>) -> bool {
        match (
            left.and_then(Self::sql_value_string),
            right.and_then(Self::sql_value_string),
        ) {
            (Some(left), Some(right)) => left == right,
            _ => match (
                left.and_then(Self::sql_value_number),
                right.and_then(Self::sql_value_number),
            ) {
                (Some(left), Some(right)) => (left - right).abs() < f64::EPSILON,
                _ => false,
            },
        }
    }

    fn compare_sql_values<F>(
        left: Option<&SqlValue>,
        right: Option<&SqlValue>,
        predicate: F,
    ) -> bool
    where
        F: FnOnce(f64, f64) -> bool,
    {
        left.and_then(Self::sql_value_number)
            .zip(right.and_then(Self::sql_value_number))
            .is_some_and(|(left, right)| predicate(left, right))
    }

    fn sql_value_string(value: &SqlValue) -> Option<String> {
        match value.value.as_ref()? {
            sql_value::Value::StringValue(value) => Some(value.clone()),
            sql_value::Value::BoolValue(value) => Some(value.to_string()),
            sql_value::Value::Int64Value(value) => Some(value.to_string()),
            sql_value::Value::NumberValue(value) => Some(value.to_string()),
            _ => None,
        }
    }

    fn sql_value_number(value: &SqlValue) -> Option<f64> {
        match value.value.as_ref()? {
            sql_value::Value::Int64Value(value) => Some(*value as f64),
            sql_value::Value::NumberValue(value) => Some(*value),
            sql_value::Value::StringValue(value) => value.parse().ok(),
            _ => None,
        }
    }
}

#[async_trait]
impl DocumentStorageOperations for MockDocumentService {
    async fn insert_document(
        &self,
        _collection: &str,
        _id: &str,
        _document: SqlObject,
        _indexed_paths: Vec<String>,
    ) -> Result<DocumentRecord> {
        Err(anyhow::anyhow!("mock insert not implemented"))
    }

    async fn get_document(&self, collection: &str, id: &str) -> Result<Option<DocumentRecord>> {
        Ok(self
            .collections
            .get(collection)
            .and_then(|documents| documents.iter().find(|document| document.id == id))
            .cloned())
    }

    async fn query_documents(
        &self,
        collection: &str,
        filter: Option<DocumentFilter>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<DocumentRecord>> {
        self.reads
            .lock()
            .expect("the reads of the document mock")
            .push((limit, offset));
        let mut documents = self
            .collections
            .get(collection)
            .cloned()
            .unwrap_or_default();

        if let Some(filter) = filter.as_ref() {
            documents.retain(|document| Self::matches_filter(document, filter));
        }

        Ok(documents.into_iter().skip(offset).take(limit).collect())
    }

    async fn update_document(
        &self,
        _collection: &str,
        _id: &str,
        _updates: Vec<DocumentUpdate>,
    ) -> Result<DocumentRecord> {
        Err(anyhow::anyhow!("mock update not implemented"))
    }

    async fn delete_document(&self, _collection: &str, _id: &str) -> Result<bool> {
        Err(anyhow::anyhow!("mock delete not implemented"))
    }

    async fn create_document_collection(&self, config: DocumentCollectionConfig) -> Result<String> {
        Ok(config.name)
    }

    async fn list_document_collections(&self) -> Result<Vec<DocumentCollectionInfo>> {
        Ok(self
            .collections
            .iter()
            .map(|(name, documents)| DocumentCollectionInfo {
                name: name.clone(),
                document_count: documents.len() as u64,
                storage_size_bytes: 0,
                indexes: vec![],
            })
            .collect())
    }
}

struct MockObservabilityService {
    logs: HashMap<String, Vec<LogEntry>>,
    metrics: HashMap<String, MetricAggregationResult>,
    traces: HashMap<String, Vec<TraceData>>,
    metric_params: Mutex<Vec<(String, MetricAggregationParams)>>,
}

impl MockObservabilityService {
    fn new(
        logs: HashMap<String, Vec<LogEntry>>,
        metrics: HashMap<String, MetricAggregationResult>,
    ) -> Self {
        Self {
            logs,
            metrics,
            traces: HashMap::new(),
            metric_params: Mutex::new(Vec::new()),
        }
    }

    fn with_traces(mut self, traces: HashMap<String, Vec<TraceData>>) -> Self {
        self.traces = traces;
        self
    }

    fn recorded_metric_params(&self) -> Vec<(String, MetricAggregationParams)> {
        self.metric_params
            .lock()
            .expect("metric params lock should not be poisoned")
            .clone()
    }
}

#[async_trait]
impl ObservabilityStorageOperations for MockObservabilityService {
    async fn ingest_logs(&self, _namespace: &str, logs: Vec<LogEntry>) -> Result<IngestResult> {
        Ok(IngestResult {
            ingested: logs.len() as u64,
            failed: 0,
            errors: vec![],
            processing_time_ms: 0,
        })
    }

    async fn ingest_metrics(
        &self,
        _namespace: &str,
        metrics: Vec<MetricSample>,
    ) -> Result<IngestResult> {
        Ok(IngestResult {
            ingested: metrics.len() as u64,
            failed: 0,
            errors: vec![],
            processing_time_ms: 0,
        })
    }

    async fn ingest_traces(
        &self,
        _namespace: &str,
        traces: Vec<TraceData>,
    ) -> Result<IngestResult> {
        Ok(IngestResult {
            ingested: traces.len() as u64,
            failed: 0,
            errors: vec![],
            processing_time_ms: 0,
        })
    }

    async fn query_logs(
        &self,
        namespace: &str,
        _start_time_ns: i64,
        _end_time_ns: i64,
        _filter: Option<LogFilter>,
        limit: u32,
    ) -> Result<LogQueryResult> {
        let logs = self
            .logs
            .get(namespace)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .take(limit as usize)
            .collect::<Vec<_>>();
        Ok(LogQueryResult {
            total_matched: logs.len() as u64,
            logs,
            next_cursor: None,
            query_time_ms: 0,
        })
    }

    async fn aggregate_metrics(
        &self,
        namespace: &str,
        params: MetricAggregationParams,
    ) -> Result<MetricAggregationResult> {
        self.metric_params
            .lock()
            .expect("metric params lock should not be poisoned")
            .push((namespace.to_string(), params));
        Ok(self
            .metrics
            .get(namespace)
            .cloned()
            .unwrap_or(MetricAggregationResult {
                series: vec![],
                query_time_ms: 0,
            }))
    }

    async fn query_traces(
        &self,
        namespace: &str,
        _start_time_ns: i64,
        _end_time_ns: i64,
        _trace_id: Option<String>,
        _service: Option<String>,
        limit: u32,
    ) -> Result<Vec<TraceData>> {
        Ok(self
            .traces
            .get(namespace)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .take(limit as usize)
            .collect())
    }

    async fn create_namespace(&self, config: ObservabilityNamespaceConfig) -> Result<String> {
        Ok(config.name)
    }

    async fn list_namespaces(&self) -> Result<Vec<NamespaceInfo>> {
        Ok(self
            .logs
            .iter()
            .map(|(name, logs)| NamespaceInfo {
                name: name.clone(),
                log_count: logs.len() as u64,
                metric_count: 0,
                trace_count: 0,
                retention_config: Some(RetentionConfig {
                    hot_retention_hours: 24,
                    warm_retention_days: 7,
                    cold_retention_days: 30,
                    archive_retention_days: 0,
                }),
            })
            .collect())
    }
}

fn string_value(value: &str) -> SqlValue {
    SqlValue {
        value: Some(sql_value::Value::StringValue(value.to_string())),
    }
}

fn int_value(value: i64) -> SqlValue {
    SqlValue {
        value: Some(sql_value::Value::Int64Value(value)),
    }
}

fn array_value(values: &[f64]) -> SqlValue {
    SqlValue {
        value: Some(sql_value::Value::ArrayValue(SqlArray {
            values: values
                .iter()
                .map(|value| SqlValue {
                    value: Some(sql_value::Value::NumberValue(*value)),
                })
                .collect(),
        })),
    }
}

fn object_value(fields: Vec<(&str, SqlValue)>) -> SqlValue {
    SqlValue {
        value: Some(sql_value::Value::ObjectValue(SqlObject {
            fields: fields
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
        })),
    }
}

fn sql_object(fields: &[(&str, &str)]) -> SqlObject {
    SqlObject {
        fields: fields
            .iter()
            .map(|(key, value)| ((*key).to_string(), string_value(value)))
            .collect(),
    }
}

/// `first` and `second` each keep a row of `source`, and no row meets both: every
/// condition of the outer `WHERE` counts, in any order. One that is not read is refused.
async fn assert_where_is_applied(
    ctx: &FederatedQueryContext,
    source: &str,
    first: &str,
    second: &str,
) {
    let run = async |condition: String| {
        let sql = format!("SELECT * FROM {source} WHERE {condition}");
        crate::query::request_scope::with_internal_scope("test", ctx.execute_uncached(&sql)).await
    };
    let all = run(format!("{first} AND {first}")).await;
    assert_eq!(all.expect(first).row_count(), 1, "{source}: {first}");
    for both in [
        format!("{first} AND {second}"),
        format!("{second} AND {first}"),
    ] {
        assert_eq!(
            run(both.clone()).await.expect(&both).row_count(),
            0,
            "{source}: {both}"
        );
    }
    for refused in [
        format!("{first} OR {second}"),
        format!("({first})"),
        format!("NOT s.{first}"),
    ] {
        let error = run(refused.clone()).await.expect_err(&refused);
        assert!(
            error.is::<InvalidQueryInput>(),
            "{source}: {refused}: {error}"
        );
    }
}

/// A federated query outside any request scope fails closed instead of
/// running unscoped; an explicitly internal scope runs it.
#[tokio::test]
async fn federated_query_without_a_request_scope_fails_closed() {
    let ctx = FederatedQueryContext::new(Arc::new(MultiModelStorageFacade::new()));
    let denied = ctx.execute("SELECT 1").await;
    assert!(
        denied
            .as_ref()
            .err()
            .is_some_and(|e| e.to_string().contains("no request scope")),
        "no scope must fail closed"
    );
    let internal =
        crate::query::request_scope::with_internal_scope("test", ctx.execute("SELECT 1")).await;
    assert!(
        internal
            .as_ref()
            .err()
            .is_none_or(|e| !e.to_string().contains("no request scope")),
        "an internal scope is not denied"
    );
}

#[test]
fn test_federated_context_creation() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let ctx = FederatedQueryContext::new(storage);
    assert!(!ctx.parser.supported_extensions().is_empty());
}

#[test]
fn test_federated_context_with_cache() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let cache = Arc::new(FederatedQueryResultCache::with_defaults());
    let ctx = FederatedQueryContext::with_cache(storage, cache);

    assert!(ctx.cache.is_some());
    assert!(ctx.invalidator.is_some());
    assert!(ctx.get_cache().is_some());
    assert!(ctx.get_invalidator().is_some());
}

#[tokio::test]
async fn test_vector_search_uses_collection_service_storage_assignment() {
    use crate::catalog::CatalogManager;
    use crate::core::config::{StorageConfig, StorageLocation};
    use crate::proto::proximadb_v1::{CollectionConfig, StorageEngine};
    use crate::services::collection::manager::CollectionService;
    use tempfile::TempDir;

    let temp_dir = TempDir::new().expect("temp dir should be created");
    let base_url = format!("file://{}", temp_dir.path().display());
    let metadata_url = format!("{}/metadata", base_url);

    let catalog_manager = Arc::new(CatalogManager::new());
    catalog_manager
        .create_native_catalog("default", &metadata_url)
        .await
        .expect("xCatalog should be created");

    let mut storage_config = StorageConfig::default();
    storage_config.storage_locations = vec![StorageLocation {
        url: base_url.clone(),
        weight: 1,
        tags: vec!["local".to_string()],
        io_budget: None,
    }];
    storage_config.metadata_url = metadata_url;

    let collection_service = Arc::new(
        CollectionService::new(storage_config)
            .await
            .expect("collection service should be created")
            .with_catalog_manager(catalog_manager.clone()),
    );

    let create_result = collection_service
        .create_collection(&CollectionConfig {
            name: "productsaa".to_string(),
            dimension: 2,
            storage_engine: Some(StorageEngine::Sst as i32),
            ..Default::default()
        })
        .await
        .expect("collection creation should succeed");

    assert!(create_result.success, "collection creation should succeed");

    let collection = create_result
        .collection
        .expect("created collection should be returned");
    let expected_storage = collection
        .storage_assignment
        .as_ref()
        .map(|assignment| assignment.base_location.clone())
        .expect("created collection should have storage assignment");

    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![OptimizedSearchRecord::new("doc-1".to_string(), 0.99)]).await,
    );
    let vector_store = Arc::new(VectorStore::with_engine(vector_engine.clone()));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage).with_collection_port(
        collection_service.clone() as Arc<dyn proximadb_runtime::CollectionPort>
    );

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT id, score FROM VECTOR_SEARCH('productsaa', '[0.1, 0.2]', 1)"),
    )
    .await
    .expect("vector search should execute");

    assert_eq!(result.row_count(), 1);
    assert_eq!(
        vector_engine.recorded_storage_urls(),
        vec![expected_storage],
        "federated vector search should reuse the collection storage assignment",
    );
}

/// TD-COLLNAME-1 PR-2: a federated vector search resolves its collection
/// within the tenant the query runs as, never system-wide. Three tenants hold
/// `x`: a query for each tenant runs against its own collection's storage
/// assignment, none is refused as an ambiguous name, and an internal query
/// runs against the default tenant's `x`.
#[tokio::test]
async fn two_tenants_hold_one_name_and_each_federated_search_runs_its_own() {
    use crate::proto::proximadb_v1::{CollectionConfig, StorageEngine};
    use crate::services::collection::same_name_fixture_tests as same_name_fixture;

    // One x per tenant. What a search runs against is the collection its
    // scope resolved: the mock engine records that collection.
    let fixture = same_name_fixture::held_by_three_tenants("x", |_: &str| CollectionConfig {
        dimension: 2,
        storage_engine: Some(StorageEngine::Sst as i32),
        ..Default::default()
    })
    .await
    .expect("three tenants hold x");

    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![OptimizedSearchRecord::new("doc-1".to_string(), 0.99)]).await,
    );
    let vector_store = Arc::new(VectorStore::with_engine(vector_engine.clone()));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx =
        FederatedQueryContext::new(storage).with_collection_port(
            fixture.service.clone() as Arc<dyn proximadb_runtime::CollectionPort>
        );
    let sql = "SELECT id, score FROM VECTOR_SEARCH('x', '[0.1, 0.2]', 1)";

    let mut seen = Vec::new();
    for tenant in ["acme", "globex"] {
        let result =
            crate::query::request_scope::with_request_tenant(tenant, ctx.execute_uncached(sql))
                .await
                .unwrap_or_else(|error| panic!("{tenant} searches x: {error}"));
        assert_eq!(result.row_count(), 1, "{tenant}'s search returns its row");
        seen.extend(vector_engine.recorded_collection_ids());
        vector_engine.clear_recorded();
    }
    // An internal query runs against the default tenant's x.
    let internal =
        crate::query::request_scope::with_internal_scope("test", ctx.execute_uncached(sql))
            .await
            .unwrap_or_else(|error| panic!("an internal search of x: {error}"));
    assert_eq!(internal.row_count(), 1);
    seen.extend(vector_engine.recorded_collection_ids());

    assert_eq!(
        seen,
        vec![
            fixture.id("acme"),
            fixture.id("globex"),
            fixture.id("default")
        ],
        "each search runs against the collection its scope resolved"
    );
}

#[tokio::test]
async fn test_vector_search_uses_normalized_similarity_for_score_column() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord {
                id: "doc-1".to_string(),
                vector_id: Some("doc-1".to_string()),
                score: 2.0,
                similarity: Some(1.0),
                vector: None,
                metadata: HashMap::new(),
                debug_info: None,
                version: None,
                timestamp: None,
                updated_at: None,
                expires_at: None,
                source: None,
                expanded_context: Vec::new(),
                semantic_similarity: None,
                quantization_info: None,
                engine_stats: None,
                index_path: None,
                ..Default::default()
            },
            OptimizedSearchRecord {
                id: "doc-2".to_string(),
                vector_id: Some("doc-2".to_string()),
                score: 1.0,
                similarity: Some(0.8535534),
                vector: None,
                metadata: HashMap::new(),
                debug_info: None,
                version: None,
                timestamp: None,
                updated_at: None,
                expires_at: None,
                source: None,
                expanded_context: Vec::new(),
                semantic_similarity: None,
                quantization_info: None,
                engine_stats: None,
                index_path: None,
                ..Default::default()
            },
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT id, score FROM VECTOR_SEARCH('products', '[0.1]', 2)"),
    )
    .await
    .expect("vector search should execute");

    let batch = result
        .batches
        .first()
        .expect("result should contain a batch");
    let scores = batch
        .column(1)
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("score column should be Float32");

    assert!((scores.value(0) - 1.0).abs() < f32::EPSILON);
    assert!((scores.value(1) - 0.8535534).abs() < 1e-6);
}

#[test]
fn test_federated_context_enable_cache() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let mut ctx = FederatedQueryContext::new(storage);

    assert!(ctx.cache.is_none());

    let cache = Arc::new(FederatedQueryResultCache::with_defaults());
    ctx.enable_cache(cache);

    assert!(ctx.cache.is_some());
    assert!(ctx.invalidator.is_some());
}

#[test]
fn test_cache_stats() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let cache = Arc::new(FederatedQueryResultCache::with_defaults());
    let ctx = FederatedQueryContext::with_cache(storage, cache);

    let stats = ctx.cache_stats();
    assert!(stats.is_some());

    let stats = stats.unwrap();
    assert_eq!(stats.entries, 0);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 0);
}

#[test]
fn test_invalidate_collection() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let cache = Arc::new(FederatedQueryResultCache::with_defaults());
    let ctx = FederatedQueryContext::with_cache(storage, cache);

    // With no cached entries, invalidation returns 0
    let invalidated = ctx.invalidate_collection("products");
    assert_eq!(invalidated, 0);
}

#[test]
fn test_context_without_cache_stats() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let ctx = FederatedQueryContext::new(storage);

    assert!(ctx.cache_stats().is_none());
}

#[test]
fn test_context_without_cache_invalidation() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let ctx = FederatedQueryContext::new(storage);

    // Without cache, invalidation is a no-op
    let invalidated = ctx.invalidate_collection("products");
    assert_eq!(invalidated, 0);
}

#[tokio::test]
async fn test_plain_sql_requires_non_federated_backend() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let ctx = FederatedQueryContext::new(storage);

    let error = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM users"),
    )
    .await
    .expect_err("plain SQL should not execute through federated context");

    assert!(
        error
            .to_string()
            .contains("Standard relational SQL execution is not configured")
    );
}

#[tokio::test]
async fn test_vector_search_requires_configured_store() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let ctx = FederatedQueryContext::new(storage);

    let error = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM VECTOR_SEARCH('products', '[0.1, 0.2]', 2)"),
    )
    .await
    .expect_err("vector search should fail without a configured vector store");

    assert!(error.to_string().contains("Vector store is not configured"));
}

#[tokio::test]
async fn test_multi_source_join_executes_on_function_backed_sources() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord::new("doc-1".to_string(), 0.99),
            OptimizedSearchRecord::new("doc-2".to_string(), 0.87),
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));

    let document_service = Arc::new(MockDocumentService::new(HashMap::from([(
        "docs".to_string(),
        vec![
            DocumentRecord {
                id: "doc-1".to_string(),
                document: sql_object(&[("status", "active"), ("title", "Alpha")]),
                version: 1,
                created_at_ns: 1,
                updated_at_ns: 1,
            },
            DocumentRecord {
                id: "doc-2".to_string(),
                document: sql_object(&[("status", "active"), ("title", "Beta")]),
                version: 1,
                created_at_ns: 2,
                updated_at_ns: 2,
            },
            DocumentRecord {
                id: "doc-3".to_string(),
                document: sql_object(&[("status", "inactive"), ("title", "Gamma")]),
                version: 1,
                created_at_ns: 3,
                updated_at_ns: 3,
            },
        ],
    )]))) as Arc<dyn DocumentStorageOperations>;
    let document_store =
        Arc::new(DocumentStore::new(DocumentStoreConfig::default()).with_service(document_service));

    let storage = Arc::new(
        MultiModelStorageFacade::new()
            .with_vector_store(vector_store)
            .with_document_store(document_store),
    );
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM VECTOR_SEARCH('products', '[0.1]', 1) v JOIN DOCUMENT_QUERY('docs', 'status = \"active\"') d ON v.id = d.id",
            ))
            .await
            .expect("cross-source join should execute for function-backed sources");

    assert_eq!(result.row_count(), 2);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(field_names, vec!["id", "score", "right_id", "document"]);
}

#[tokio::test]
async fn test_vector_search_supports_projection_filter_and_limit() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord::new("doc-1".to_string(), 0.99),
            OptimizedSearchRecord::new("doc-2".to_string(), 0.87),
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    assert_where_is_applied(
        &ctx,
        "VECTOR_SEARCH('products', '[0.1]', 2)",
        "score > 0.9",
        "id = 'doc-2'",
    )
    .await;
    for (pattern, rows) in [("doc-_", 2), ("d%-2", 1), ("%c-1%", 1), ("doc_", 0)] {
        let sql = format!(
            "SELECT * FROM VECTOR_SEARCH('products', '[0.1]', 2) WHERE id LIKE '{pattern}'"
        );
        let run = ctx.execute_uncached(&sql);
        let found = crate::query::request_scope::with_internal_scope("test", run).await;
        assert_eq!(found.unwrap().row_count(), rows, "{pattern}");
    }

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached(
            "SELECT id FROM VECTOR_SEARCH('products', '[0.1]', 2) WHERE id = 'doc-2' LIMIT 1",
        ),
    )
    .await
    .expect("projection/filter/limit should execute for vector search");

    assert_eq!(result.row_count(), 1);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(field_names, vec!["id"]);
    let batch = result
        .batches
        .first()
        .expect("result should contain a batch");
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("projected id column should be Utf8");
    assert_eq!(ids.value(0), "doc-2");
}

#[tokio::test]
async fn test_vector_search_supports_order_by_and_limit() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord::new("doc-2".to_string(), 0.12),
            OptimizedSearchRecord::new("doc-1".to_string(), 0.91),
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT id, score FROM VECTOR_SEARCH('products', '[0.1]', 2) ORDER BY score DESC LIMIT 1",
            ))
            .await
            .expect("order by should execute for vector search");

    assert_eq!(result.row_count(), 1);
    let batch = result
        .batches
        .first()
        .expect("result should contain a batch");
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("id column should be Utf8");
    let scores = batch
        .column(1)
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("score column should be Float32");
    assert_eq!(ids.value(0), "doc-1");
    assert!((scores.value(0) - 0.91).abs() < f32::EPSILON);
}

#[tokio::test]
async fn test_vector_search_supports_global_aggregates() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord::new("doc-1".to_string(), 0.91),
            OptimizedSearchRecord::new("doc-2".to_string(), 0.12),
            OptimizedSearchRecord::new("doc-3".to_string(), 0.47),
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT COUNT(*) AS total, MAX(score) AS best_score, AVG(score) AS avg_score FROM VECTOR_SEARCH('products', '[0.1]', 3) WHERE score > 0.2",
            ))
            .await
            .expect("global aggregates should execute for vector search");

    assert_eq!(result.row_count(), 1);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(field_names, vec!["total", "best_score", "avg_score"]);

    let batch = result
        .batches
        .first()
        .expect("result should contain a batch");
    let totals = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("count column should be Int64");
    let best_scores = batch
        .column(1)
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("max column should be Float32");
    let avg_scores = batch
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("avg column should be Float64");

    assert_eq!(totals.value(0), 2);
    assert!((best_scores.value(0) - 0.91).abs() < f32::EPSILON);
    assert!((avg_scores.value(0) - 0.69).abs() < 1e-6);
}

#[tokio::test]
async fn test_group_by_executes_for_vector_search() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord::new("doc-1".to_string(), 0.91),
            OptimizedSearchRecord::new("doc-1".to_string(), 0.87),
            OptimizedSearchRecord::new("doc-2".to_string(), 0.12),
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT id AS doc_id, COUNT(*) AS matches FROM VECTOR_SEARCH('products', '[0.1]', 3) GROUP BY id ORDER BY matches DESC LIMIT 1",
            ))
            .await
            .expect("group by should execute for grouped federated aggregates");

    assert_eq!(result.row_count(), 1);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(field_names, vec!["doc_id", "matches"]);

    let batch = result
        .batches
        .first()
        .expect("result should contain a batch");
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("grouped id column should be Utf8");
    let counts = batch
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("grouped count column should be Int64");

    assert_eq!(ids.value(0), "doc-1");
    assert_eq!(counts.value(0), 2);
}

#[tokio::test]
async fn test_select_distinct_executes_for_vector_search() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord::new("doc-1".to_string(), 0.91),
            OptimizedSearchRecord::new("doc-1".to_string(), 0.87),
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT DISTINCT id FROM VECTOR_SEARCH('products', '[0.1]', 2)"),
    )
    .await
    .expect("distinct should execute for simple federated projections");

    assert_eq!(result.row_count(), 1);
    let batch = result
        .batches
        .first()
        .expect("result should contain a batch");
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("distinct id column should be Utf8");
    assert_eq!(ids.value(0), "doc-1");
}

#[tokio::test]
async fn test_projection_alias_executes_for_vector_search() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![OptimizedSearchRecord::new("doc-1".to_string(), 0.91)]).await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached(
            "SELECT id AS doc_id, score AS similarity FROM VECTOR_SEARCH('products', '[0.1]', 1)",
        ),
    )
    .await
    .expect("projection aliases should execute for simple federated projections");

    assert_eq!(result.row_count(), 1);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(field_names, vec!["doc_id", "similarity"]);
}

#[tokio::test]
async fn test_order_by_projection_alias_executes() {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![
            OptimizedSearchRecord::new("doc-2".to_string(), 0.12),
            OptimizedSearchRecord::new("doc-1".to_string(), 0.91),
        ])
        .await,
    ) as Arc<dyn UnifiedStorageFormat>;
    let vector_store =
        Arc::new(VectorStore::new(VectorStoreConfig::default()).with_sst_engine(vector_engine));
    let storage = Arc::new(MultiModelStorageFacade::new().with_vector_store(vector_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT id AS doc_id, score AS similarity FROM VECTOR_SEARCH('products', '[0.1]', 2) ORDER BY similarity DESC LIMIT 1",
            ))
            .await
            .expect("order by projection alias should execute");

    assert_eq!(result.row_count(), 1);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(field_names, vec!["doc_id", "similarity"]);

    let batch = result
        .batches
        .first()
        .expect("result should contain a batch");
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("alias id column should be Utf8");
    assert_eq!(ids.value(0), "doc-1");
}

/// One embedding document record: a single `embedding` array field,
/// `version` 1, wall timestamps = `ts` (what these tests key on).
fn embedding_doc(id: &str, embedding: &[f64], ts: i64) -> DocumentRecord {
    DocumentRecord {
        id: id.to_string(),
        document: SqlObject {
            fields: HashMap::from([("embedding".to_string(), array_value(embedding))]),
        },
        version: 1,
        created_at_ns: ts,
        updated_at_ns: ts,
    }
}

/// One embedding graph node: a single `Left`/`Right`-style label, an
/// `embedding` property vector, no typed embedding, timestamps = `ts`.
fn embedding_node(id: &str, label: &str, embedding: &[f32], ts: i64) -> Node {
    Node {
        id: id.to_string(),
        labels: vec![label.to_string()],
        properties: HashMap::from([(
            "embedding".to_string(),
            PropertyValue {
                value: Some(property_value::Value::VectorValue(embedding.to_vec())),
            },
        )]),
        embedding: None,
        created_at_ms: ts,
        updated_at_ms: ts,
    }
}

/// Lateral-join document fixture: the single-hit vector mock (0.91 on
/// "doc-1") wired with a document store exposing `collections`. Returns the
/// context and the vector engine handle (tests assert on recorded queries).
async fn document_lateral_ctx(
    collections: Vec<(&'static str, Vec<DocumentRecord>)>,
) -> (FederatedQueryContext, Arc<MockVectorEngine>) {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![OptimizedSearchRecord::new("doc-1".to_string(), 0.91)]).await,
    );
    let vector_store = Arc::new(
        VectorStore::new(VectorStoreConfig::default())
            .with_sst_engine(vector_engine.clone() as Arc<dyn UnifiedStorageFormat>),
    );
    let document_service = Arc::new(MockDocumentService::new(
        collections
            .into_iter()
            .map(|(name, records)| (name.to_string(), records))
            .collect::<HashMap<_, _>>(),
    )) as Arc<dyn DocumentStorageOperations>;
    let document_store =
        Arc::new(DocumentStore::new(DocumentStoreConfig::default()).with_service(document_service));
    let storage = Arc::new(
        MultiModelStorageFacade::new()
            .with_vector_store(vector_store)
            .with_document_store(document_store),
    );
    (FederatedQueryContext::new(storage), vector_engine)
}

/// Lateral-join graph fixture: the document twin — the same vector mock
/// wired with a graph store holding `nodes` (tests partition them by
/// label via GRAPH_QUERY).
async fn graph_lateral_ctx(nodes: Vec<Node>) -> (FederatedQueryContext, Arc<MockVectorEngine>) {
    let vector_engine = Arc::new(
        MockVectorEngine::new(vec![OptimizedSearchRecord::new("doc-1".to_string(), 0.91)]).await,
    );
    let vector_store = Arc::new(
        VectorStore::new(VectorStoreConfig::default())
            .with_sst_engine(vector_engine.clone() as Arc<dyn UnifiedStorageFormat>),
    );
    let graph_store = Arc::new(
        GraphStore::new(GraphStoreConfig::default())
            .with_engine(Arc::new(MockGraphEngine::new(nodes)) as Arc<dyn GraphEngine>),
    );
    let storage = Arc::new(
        MultiModelStorageFacade::new()
            .with_vector_store(vector_store)
            .with_graph_store(graph_store),
    );
    (FederatedQueryContext::new(storage), vector_engine)
}

#[tokio::test]
async fn test_lateral_join_executes_for_function_backed_correlated_vector_search() {
    let (ctx, vector_engine) = document_lateral_ctx(vec![(
        "profiles",
        vec![
            embedding_doc("profile-1", &[0.1, 0.2], 1),
            embedding_doc("profile-2", &[0.3, 0.4], 2),
        ],
    )])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('profiles') p JOIN LATERAL VECTOR_SEARCH('products', p.document.embedding, 1) v ON true",
            ))
            .await
            .expect("function-backed lateral join should execute");

    assert_eq!(result.row_count(), 2);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    // TD-032: "embedding" column now appears as a native Arrow FixedSizeList<Float32>
    // column instead of being embedded inside the "document" JSON string
    assert_eq!(
        field_names,
        vec!["id", "document", "embedding", "right_id", "score"]
    );
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );

    let joined = async |columns: &str, condition: &str| {
        let sql = format!(
            "SELECT {columns} FROM DOCUMENT_QUERY('profiles') p JOIN LATERAL VECTOR_SEARCH('products', \
             p.document.embedding, 1) v ON true WHERE {condition}"
        );
        crate::query::request_scope::with_internal_scope("test", ctx.execute_uncached(&sql)).await
    };
    // Both sources have an `id`, and the joined row does not know whose is meant.
    let error = joined("*", "v.id = 'x'").await.unwrap_err();
    assert!(error.is::<InvalidQueryInput>() && error.to_string().contains("ambiguous"));
    for columns in ["*", "document", "score"] {
        let found = joined(columns, "v.score > -1").await.unwrap();
        assert!(found.row_count() > 0, "{columns}");
    }
    assert_eq!(joined("*", "v.score > 99").await.unwrap().row_count(), 0);
}

#[tokio::test]
async fn test_lateral_join_executes_for_nested_document_vector_path() {
    let (ctx, vector_engine) = document_lateral_ctx(vec![(
        "profiles",
        vec![
            DocumentRecord {
                id: "profile-1".to_string(),
                document: SqlObject {
                    fields: HashMap::from([(
                        "profile".to_string(),
                        object_value(vec![("embedding", array_value(&[0.1, 0.2]))]),
                    )]),
                },
                version: 1,
                created_at_ns: 1,
                updated_at_ns: 1,
            },
            DocumentRecord {
                id: "profile-2".to_string(),
                document: SqlObject {
                    fields: HashMap::from([(
                        "profile".to_string(),
                        object_value(vec![("embedding", array_value(&[0.3, 0.4]))]),
                    )]),
                },
                version: 1,
                created_at_ns: 2,
                updated_at_ns: 2,
            },
        ],
    )])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('profiles') p JOIN LATERAL VECTOR_SEARCH('products', p.document.profile.embedding, 1) v ON true",
            ))
            .await
            .expect("nested function-backed lateral join should execute");

    assert_eq!(result.row_count(), 2);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(
        field_names,
        vec![
            "id",
            "document",
            "document.profile.embedding",
            "right_id",
            "score"
        ]
    );
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_executes_for_graph_vector_property_path() {
    let (ctx, vector_engine) = graph_lateral_ctx(vec![
        embedding_node("node-1", "Entity", &[0.9, 0.1], 1),
        embedding_node("node-2", "Entity", &[0.2, 0.8], 2),
    ])
    .await;
    assert_where_is_applied(
        &ctx,
        "GRAPH_QUERY('MATCH (n:Entity) RETURN n')",
        "node_id = 'node-1'",
        "node_id = 'node-2'",
    )
    .await;
    // A part of the column `properties` is not the column `id` of the node.
    let inside = "SELECT * FROM GRAPH_QUERY('MATCH (n:Entity) RETURN n') WHERE properties.id = 'x'";
    let inside =
        crate::query::request_scope::with_internal_scope("test", ctx.execute_uncached(inside));
    assert!(inside.await.unwrap_err().is::<InvalidQueryInput>());

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM GRAPH_QUERY('MATCH (n:Entity) RETURN n') g JOIN LATERAL VECTOR_SEARCH('products', g.properties.embedding, 1) v ON true",
            ))
            .await
            .expect("graph-backed correlated vector search should execute");

    assert_eq!(result.row_count(), 2);
    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(
        field_names,
        vec!["node_id", "label", "properties", "embedding", "id", "score"]
    );
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.9, 0.1], vec![0.2, 0.8]]
    );
}

#[tokio::test]
async fn test_lateral_join_skips_document_rows_without_correlated_vector() {
    let (ctx, vector_engine) = document_lateral_ctx(vec![(
        "profiles",
        vec![
            embedding_doc("profile-1", &[0.1, 0.2], 1),
            DocumentRecord {
                id: "profile-2".to_string(),
                document: sql_object(&[("title", "No embedding")]),
                version: 1,
                created_at_ns: 2,
                updated_at_ns: 2,
            },
        ],
    )])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('profiles') p JOIN LATERAL VECTOR_SEARCH('products', p.document.embedding, 1) v ON true",
            ))
            .await
            .expect("lateral join should skip rows without a correlated vector");

    assert_eq!(result.row_count(), 1);
    assert_eq!(vector_engine.recorded_queries(), vec![vec![0.1, 0.2]]);
}

#[tokio::test]
async fn test_lateral_join_skips_graph_rows_without_correlated_vector_property() {
    let (ctx, vector_engine) = graph_lateral_ctx(vec![
        embedding_node("node-1", "Entity", &[0.9, 0.1], 1),
        Node {
            id: "node-2".to_string(),
            labels: vec!["Entity".to_string()],
            properties: HashMap::from([(
                "title".to_string(),
                PropertyValue {
                    value: Some(property_value::Value::StringValue(
                        "No embedding".to_string(),
                    )),
                },
            )]),
            embedding: None,
            created_at_ms: 2,
            updated_at_ms: 2,
        },
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM GRAPH_QUERY('MATCH (n:Entity) RETURN n') g JOIN LATERAL VECTOR_SEARCH('products', g.properties.embedding, 1) v ON true",
            ))
            .await
            .expect("lateral join should skip graph rows without a correlated vector property");

    assert_eq!(result.row_count(), 1);
    assert_eq!(vector_engine.recorded_queries(), vec![vec![0.9, 0.1]]);
}

#[tokio::test]
async fn test_lateral_join_rejects_malformed_document_correlated_vector() {
    let (ctx, _vector_engine) = document_lateral_ctx(vec![(
        "profiles",
        vec![DocumentRecord {
            id: "profile-1".to_string(),
            document: sql_object(&[("embedding", "not-a-vector")]),
            version: 1,
            created_at_ns: 1,
            updated_at_ns: 1,
        }],
    )])
    .await;

    let error = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('profiles') p JOIN LATERAL VECTOR_SEARCH('products', p.document.embedding, 1) v ON true",
            ))
            .await
            .expect_err("malformed correlated vectors should still fail");

    let error_text = error.to_string();
    assert!(error_text.contains("Failed to resolve lateral join correlations"));
    assert!(error_text.contains("did not contain a vector literal"));
}

#[tokio::test]
async fn test_lateral_join_uses_right_document_alias_in_multi_document_outer_join() {
    let (ctx, vector_engine) = document_lateral_ctx(vec![
        (
            "left_profiles",
            vec![embedding_doc("left-1", &[9.0, 8.0], 1)],
        ),
        (
            "right_profiles",
            vec![
                DocumentRecord {
                    id: "right-1".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.1, 0.2]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 2,
                    updated_at_ns: 2,
                },
                DocumentRecord {
                    id: "right-2".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.3, 0.4]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 3,
                    updated_at_ns: 3,
                },
            ],
        ),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('left_profiles') p, DOCUMENT_QUERY('right_profiles') q JOIN LATERAL VECTOR_SEARCH('products', q.document.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-document lateral join should execute");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_treats_document_aliases_case_insensitively() {
    let (ctx, vector_engine) = document_lateral_ctx(vec![
        (
            "left_profiles",
            vec![embedding_doc("left-1", &[9.0, 8.0], 1)],
        ),
        (
            "right_profiles",
            vec![
                DocumentRecord {
                    id: "right-1".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.1, 0.2]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 2,
                    updated_at_ns: 2,
                },
                DocumentRecord {
                    id: "right-2".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.3, 0.4]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 3,
                    updated_at_ns: 3,
                },
            ],
        ),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('left_profiles') p, DOCUMENT_QUERY('right_profiles') q JOIN LATERAL VECTOR_SEARCH('products', Q.document.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-document lateral join should treat aliases case-insensitively");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_supports_quoted_document_aliases() {
    let (ctx, vector_engine) = document_lateral_ctx(vec![
        (
            "left_profiles",
            vec![embedding_doc("left-1", &[9.0, 8.0], 1)],
        ),
        (
            "right_profiles",
            vec![
                DocumentRecord {
                    id: "right-1".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.1, 0.2]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 2,
                    updated_at_ns: 2,
                },
                DocumentRecord {
                    id: "right-2".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.3, 0.4]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 3,
                    updated_at_ns: 3,
                },
            ],
        ),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('left_profiles') \"LeftAlias\", DOCUMENT_QUERY('right_profiles') \"RightAlias\" JOIN LATERAL VECTOR_SEARCH('products', \"RightAlias\".document.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-document lateral join should support quoted aliases");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_supports_quoted_document_aliases_with_dots() {
    let (ctx, vector_engine) = document_lateral_ctx(vec![
        (
            "left_profiles",
            vec![embedding_doc("left-1", &[9.0, 8.0], 1)],
        ),
        (
            "right_profiles",
            vec![
                DocumentRecord {
                    id: "right-1".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.1, 0.2]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 2,
                    updated_at_ns: 2,
                },
                DocumentRecord {
                    id: "right-2".to_string(),
                    document: SqlObject {
                        fields: HashMap::from([(
                            "embedding".to_string(),
                            array_value(&[0.3, 0.4]),
                        )]),
                    },
                    version: 1,
                    created_at_ns: 3,
                    updated_at_ns: 3,
                },
            ],
        ),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('left_profiles') \"Left.Alias\", DOCUMENT_QUERY('right_profiles') \"Right.Alias\" JOIN LATERAL VECTOR_SEARCH('products', \"Right.Alias\".document.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-document lateral join should support quoted dotted aliases");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_rejects_mismatched_quoted_document_alias_case() {
    let (ctx, _vector_engine) = document_lateral_ctx(vec![
        (
            "left_profiles",
            vec![embedding_doc("left-1", &[9.0, 8.0], 1)],
        ),
        (
            "right_profiles",
            vec![embedding_doc("right-1", &[0.1, 0.2], 2)],
        ),
    ])
    .await;

    let error = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('left_profiles') \"LeftAlias\", DOCUMENT_QUERY('right_profiles') \"RightAlias\" JOIN LATERAL VECTOR_SEARCH('products', \"RIGHTALIAS\".document.embedding, 1) v ON true",
            ))
            .await
            .expect_err("quoted document alias case mismatch should not silently bind another source");

    let error_text = error.to_string();
    assert!(error_text.contains("did not match any outer source alias"));
    assert!(error_text.contains("\"RIGHTALIAS\".document.embedding"));
}

#[tokio::test]
async fn test_lateral_join_uses_right_graph_alias_in_multi_graph_outer_join() {
    let (ctx, vector_engine) = graph_lateral_ctx(vec![
        embedding_node("left-1", "Left", &[9.0, 8.0], 1),
        embedding_node("right-1", "Right", &[0.1, 0.2], 2),
        embedding_node("right-2", "Right", &[0.3, 0.4], 3),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM GRAPH_QUERY('MATCH (n:Left) RETURN n') p, GRAPH_QUERY('MATCH (n:Right) RETURN n') q JOIN LATERAL VECTOR_SEARCH('products', q.properties.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-graph lateral join should execute");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_supports_quoted_graph_aliases() {
    let (ctx, vector_engine) = graph_lateral_ctx(vec![
        embedding_node("left-1", "Left", &[9.0, 8.0], 1),
        embedding_node("right-1", "Right", &[0.1, 0.2], 2),
        embedding_node("right-2", "Right", &[0.3, 0.4], 3),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM GRAPH_QUERY('MATCH (n:Left) RETURN n') \"LeftAlias\", GRAPH_QUERY('MATCH (n:Right) RETURN n') \"RightAlias\" JOIN LATERAL VECTOR_SEARCH('products', \"RightAlias\".properties.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-graph lateral join should support quoted aliases");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_supports_quoted_graph_aliases_with_dots() {
    let (ctx, vector_engine) = graph_lateral_ctx(vec![
        embedding_node("left-1", "Left", &[9.0, 8.0], 1),
        embedding_node("right-1", "Right", &[0.1, 0.2], 2),
        embedding_node("right-2", "Right", &[0.3, 0.4], 3),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM GRAPH_QUERY('MATCH (n:Left) RETURN n') \"Left.Alias\", GRAPH_QUERY('MATCH (n:Right) RETURN n') \"Right.Alias\" JOIN LATERAL VECTOR_SEARCH('products', \"Right.Alias\".properties.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-graph lateral join should support quoted dotted aliases");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_lateral_join_rejects_mismatched_quoted_graph_alias_case() {
    let (ctx, _vector_engine) = graph_lateral_ctx(vec![
        embedding_node("left-1", "Left", &[9.0, 8.0], 1),
        embedding_node("right-1", "Right", &[0.1, 0.2], 2),
    ])
    .await;

    let error = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM GRAPH_QUERY('MATCH (n:Left) RETURN n') \"LeftAlias\", GRAPH_QUERY('MATCH (n:Right) RETURN n') \"RightAlias\" JOIN LATERAL VECTOR_SEARCH('products', \"RIGHTALIAS\".properties.embedding, 1) v ON true",
            ))
            .await
            .expect_err("quoted graph alias case mismatch should not silently bind another source");

    let error_text = error.to_string();
    assert!(error_text.contains("did not match any outer source alias"));
    assert!(error_text.contains("\"RIGHTALIAS\".properties.embedding"));
}

#[tokio::test]
async fn test_lateral_join_treats_graph_aliases_case_insensitively() {
    let (ctx, vector_engine) = graph_lateral_ctx(vec![
        embedding_node("left-1", "Left", &[9.0, 8.0], 1),
        embedding_node("right-1", "Right", &[0.1, 0.2], 2),
        embedding_node("right-2", "Right", &[0.3, 0.4], 3),
    ])
    .await;

    let result = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM GRAPH_QUERY('MATCH (n:Left) RETURN n') p, GRAPH_QUERY('MATCH (n:Right) RETURN n') q JOIN LATERAL VECTOR_SEARCH('products', Q.properties.embedding, 1) v ON true",
            ))
            .await
            .expect("multi-graph lateral join should treat aliases case-insensitively");

    assert_eq!(result.row_count(), 2);
    assert_eq!(
        vector_engine.recorded_queries(),
        vec![vec![0.1, 0.2], vec![0.3, 0.4]]
    );
}

#[tokio::test]
async fn test_document_query_root_hides_internal_native_vector_columns() {
    let document_service = Arc::new(MockDocumentService::new(HashMap::from([(
        "profiles".to_string(),
        vec![DocumentRecord {
            id: "profile-1".to_string(),
            document: SqlObject {
                fields: HashMap::from([("embedding".to_string(), array_value(&[0.1, 0.2]))]),
            },
            version: 1,
            created_at_ns: 1,
            updated_at_ns: 1,
        }],
    )]))) as Arc<dyn DocumentStorageOperations>;
    let document_store =
        Arc::new(DocumentStore::new(DocumentStoreConfig::default()).with_service(document_service));

    let storage = Arc::new(MultiModelStorageFacade::new().with_document_store(document_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM DOCUMENT_QUERY('profiles')"),
    )
    .await
    .expect("plain document query should execute");

    let field_names: Vec<String> = result
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(field_names, vec!["id", "document"]);
}

#[tokio::test]
async fn test_document_query_filter_supports_comparison_and_and_clauses() {
    let document_service = Arc::new(MockDocumentService::new(HashMap::from([(
        "orders".to_string(),
        vec![
            DocumentRecord {
                id: "order-1".to_string(),
                document: SqlObject {
                    fields: HashMap::from([
                        ("status".to_string(), string_value("pending")),
                        ("price".to_string(), int_value(125)),
                    ]),
                },
                version: 1,
                created_at_ns: 1,
                updated_at_ns: 1,
            },
            DocumentRecord {
                id: "order-2".to_string(),
                document: SqlObject {
                    fields: HashMap::from([
                        ("status".to_string(), string_value("pending")),
                        ("price".to_string(), int_value(25)),
                    ]),
                },
                version: 1,
                created_at_ns: 1,
                updated_at_ns: 1,
            },
            DocumentRecord {
                id: "order-3".to_string(),
                document: SqlObject {
                    fields: HashMap::from([
                        ("status".to_string(), string_value("shipped")),
                        ("price".to_string(), int_value(225)),
                    ]),
                },
                version: 1,
                created_at_ns: 1,
                updated_at_ns: 1,
            },
        ],
    )]))) as Arc<dyn DocumentStorageOperations>;
    let document_store =
        Arc::new(DocumentStore::new(DocumentStoreConfig::default()).with_service(document_service));

    let storage = Arc::new(MultiModelStorageFacade::new().with_document_store(document_store));
    let ctx = FederatedQueryContext::new(storage);

    assert_where_is_applied(
        &ctx,
        "DOCUMENT_QUERY('orders')",
        "id = 'order-1'",
        "price = 25",
    )
    .await;

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached(
            "SELECT id FROM DOCUMENT_QUERY('orders', 'status = \"pending\" AND price >= 100')",
        ),
    )
    .await
    .expect("document comparison filters should execute");

    assert_eq!(result.row_count(), 1);
    let ids = result.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("id column should be utf8");
    assert_eq!(ids.value(0), "order-1");
}

#[tokio::test]
async fn test_document_query_filter_keywords_are_case_insensitive() {
    let document_service = Arc::new(MockDocumentService::new(HashMap::from([(
        "orders".to_string(),
        vec![
            DocumentRecord {
                id: "order-1".to_string(),
                document: SqlObject {
                    fields: HashMap::from([
                        ("status".to_string(), string_value("pending")),
                        ("price".to_string(), int_value(125)),
                    ]),
                },
                version: 1,
                created_at_ns: 1,
                updated_at_ns: 1,
            },
            DocumentRecord {
                id: "order-2".to_string(),
                document: SqlObject {
                    fields: HashMap::from([
                        ("status".to_string(), string_value("closed")),
                        ("price".to_string(), int_value(125)),
                    ]),
                },
                version: 1,
                created_at_ns: 1,
                updated_at_ns: 1,
            },
        ],
    )]))) as Arc<dyn DocumentStorageOperations>;
    let document_store =
        Arc::new(DocumentStore::new(DocumentStoreConfig::default()).with_service(document_service));

    let storage = Arc::new(MultiModelStorageFacade::new().with_document_store(document_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached(
            "SELECT id FROM DOCUMENT_QUERY('orders', 'status contains \"pend\" and price >= 100')",
        ),
    )
    .await
    .expect("document filter keywords should be case-insensitive");

    assert_eq!(result.row_count(), 1);
    let ids = result.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("id column should be utf8");
    assert_eq!(ids.value(0), "order-1");
}

#[tokio::test]
async fn test_document_query_filter_rejects_unsupported_or_clause() {
    let document_service = Arc::new(MockDocumentService::new(HashMap::from([(
        "orders".to_string(),
        vec![DocumentRecord {
            id: "order-1".to_string(),
            document: SqlObject {
                fields: HashMap::from([("status".to_string(), string_value("pending"))]),
            },
            version: 1,
            created_at_ns: 1,
            updated_at_ns: 1,
        }],
    )]))) as Arc<dyn DocumentStorageOperations>;
    let document_store =
        Arc::new(DocumentStore::new(DocumentStoreConfig::default()).with_service(document_service));

    let storage = Arc::new(MultiModelStorageFacade::new().with_document_store(document_store));
    let ctx = FederatedQueryContext::new(storage);

    let error = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('orders', 'status = \"pending\" OR status = \"shipped\"')",
            ))
            .await
            .expect_err("unsupported OR filters should fail explicitly");

    assert!(error.to_string().contains("Unsupported filter clause"));
}

#[tokio::test]
async fn test_document_query_filter_rejects_lowercase_or_clause() {
    let document_service = Arc::new(MockDocumentService::new(HashMap::from([(
        "orders".to_string(),
        vec![DocumentRecord {
            id: "order-1".to_string(),
            document: SqlObject {
                fields: HashMap::from([("status".to_string(), string_value("pending"))]),
            },
            version: 1,
            created_at_ns: 1,
            updated_at_ns: 1,
        }],
    )]))) as Arc<dyn DocumentStorageOperations>;
    let document_store =
        Arc::new(DocumentStore::new(DocumentStoreConfig::default()).with_service(document_service));

    let storage = Arc::new(MultiModelStorageFacade::new().with_document_store(document_store));
    let ctx = FederatedQueryContext::new(storage);

    let error = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM DOCUMENT_QUERY('orders', 'status = \"pending\" or status = \"shipped\"')",
            ))
            .await
            .expect_err("lowercase OR filters should fail explicitly");

    assert!(
        error
            .to_string()
            .contains("OR filters are not yet supported")
    );
}

/// `LOGS`, `METRICS` and `TRACES` read the namespace the tenant's own writes are
/// stored under; another tenant's storage key reads as missing.
#[tokio::test]
async fn observability_functions_read_the_request_tenants_namespace() {
    let entry = |message: &str| {
        vec![LogEntry {
            timestamp_ns: 42,
            severity: Severity::Info as i32,
            message: message.to_string(),
            fields: HashMap::new(),
            source: None,
            service: None,
        }]
    };
    let service = Arc::new(MockObservabilityService::new(
        HashMap::from([
            ("acme/production".to_string(), entry("acme-line")),
            ("globex/production".to_string(), entry("globex-line")),
            ("default/production".to_string(), entry("default-line")),
            ("production".to_string(), entry("unowned-line")),
        ]),
        HashMap::new(),
    ));
    let store = ObservabilityStore::new(ObservabilityStoreConfig::default())
        .with_service(service.clone() as Arc<dyn ObservabilityStorageOperations>);
    let storage =
        Arc::new(MultiModelStorageFacade::new().with_observability_store(Arc::new(store)));
    let ctx = FederatedQueryContext::new(storage);
    let run = |tenant: &'static str, sql: &'static str| {
        crate::query::request_scope::with_request_tenant(tenant, ctx.execute_uncached(sql))
    };

    for (tenant, own) in [
        ("acme", "acme-line"),
        ("globex", "globex-line"),
        ("default", "default-line"),
    ] {
        let result = run(tenant, "SELECT * FROM LOGS('production')")
            .await
            .unwrap_or_else(|error| panic!("{tenant} reads its logs: {error}"));
        assert_eq!(result.row_count(), 1);
        let messages = result.batches[0]
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("message column should be utf8");
        assert_eq!(messages.value(0), own);

        run(tenant, "SELECT * FROM METRICS('production')")
            .await
            .unwrap_or_else(|error| panic!("{tenant} reads its metrics: {error}"));

        for foreign in [
            "SELECT * FROM LOGS('acme/production')",
            "SELECT * FROM METRICS('acme/production')",
            "SELECT * FROM TRACES('acme/production')",
        ] {
            let error = run(tenant, foreign)
                .await
                .expect_err("a storage key is not a namespace name");
            assert!(
                proximadb_search_types::client_argument::collection_not_found(&error).is_some(),
                "{error:#}"
            );
        }
    }
    let read: Vec<String> = service
        .recorded_metric_params()
        .into_iter()
        .map(|(namespace, _)| namespace)
        .collect();
    assert_eq!(
        read,
        ["acme/production", "globex/production", "default/production"]
    );
}

#[tokio::test]
async fn test_observability_logs_query_executes_against_store() {
    let observability_service = Arc::new(MockObservabilityService::new(
        HashMap::from([(
            "production".to_string(),
            vec![LogEntry {
                timestamp_ns: 42,
                severity: Severity::Error as i32,
                message: "disk full".to_string(),
                fields: HashMap::new(),
                source: Some("node-1".to_string()),
                service: Some("storage".to_string()),
            }],
        )]),
        HashMap::new(),
    )) as Arc<dyn ObservabilityStorageOperations>;
    let observability_store = Arc::new(
        ObservabilityStore::new(ObservabilityStoreConfig::default())
            .with_service(observability_service),
    );

    let storage =
        Arc::new(MultiModelStorageFacade::new().with_observability_store(observability_store));
    let ctx = FederatedQueryContext::new(storage);

    assert_where_is_applied(
        &ctx,
        "LOGS('production')",
        "timestamp >= 42",
        "level = 'INFO'",
    )
    .await;

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM LOGS('production')"),
    )
    .await
    .expect("logs query should execute against the observability store");

    assert_eq!(result.row_count(), 1);
    let timestamp = result.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("timestamp column should be int64");
    let level = result.batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("level column should be utf8");
    let message = result.batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("message column should be utf8");

    assert_eq!(timestamp.value(0), 42);
    assert_eq!(level.value(0), "ERROR");
    assert_eq!(message.value(0), "disk full");
}

#[tokio::test]
async fn test_observability_metrics_query_executes_against_store() {
    let observability_service = Arc::new(MockObservabilityService::new(
        HashMap::new(),
        HashMap::from([(
            "production".to_string(),
            MetricAggregationResult {
                series: vec![TimeSeriesData {
                    labels: HashMap::from([("__name__".to_string(), "cpu_usage".to_string())]),
                    points: vec![DataPointValue {
                        timestamp_ns: 99,
                        value: 0.75,
                    }],
                }],
                query_time_ms: 0,
            },
        )]),
    ));
    let recorded_service = observability_service.clone();
    let observability_store = Arc::new(
        ObservabilityStore::new(ObservabilityStoreConfig::default())
            .with_service(observability_service as Arc<dyn ObservabilityStorageOperations>),
    );

    let storage =
        Arc::new(MultiModelStorageFacade::new().with_observability_store(observability_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM METRICS('production')"),
    )
    .await
    .expect("metrics query should execute against the observability store");

    assert_eq!(result.row_count(), 1);
    let timestamp = result.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("timestamp column should be int64");
    let metric_name = result.batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("metric_name column should be utf8");
    let value = result.batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("value column should be float32");

    assert_eq!(timestamp.value(0), 99);
    assert_eq!(metric_name.value(0), "cpu_usage");
    assert!((value.value(0) - 0.75).abs() < f32::EPSILON);

    let recorded_params = recorded_service.recorded_metric_params();
    assert_eq!(recorded_params.len(), 1);
    assert_eq!(recorded_params[0].0, "production");
    assert_eq!(recorded_params[0].1.metric_name, "*");
    assert_eq!(recorded_params[0].1.aggregation, MetricAggregation::Avg);
    assert_eq!(recorded_params[0].1.step_seconds, 60);
}

#[tokio::test]
async fn test_observability_metrics_query_applies_sql_filter() {
    let observability_service = Arc::new(MockObservabilityService::new(
        HashMap::new(),
        HashMap::from([(
            "production".to_string(),
            MetricAggregationResult {
                series: vec![
                    TimeSeriesData {
                        labels: HashMap::from([("__name__".to_string(), "cpu_usage".to_string())]),
                        points: vec![DataPointValue {
                            timestamp_ns: 100,
                            value: 0.75,
                        }],
                    },
                    TimeSeriesData {
                        labels: HashMap::from([(
                            "__name__".to_string(),
                            "memory_usage".to_string(),
                        )]),
                        points: vec![DataPointValue {
                            timestamp_ns: 101,
                            value: 0.55,
                        }],
                    },
                ],
                query_time_ms: 0,
            },
        )]),
    )) as Arc<dyn ObservabilityStorageOperations>;
    let observability_store = Arc::new(
        ObservabilityStore::new(ObservabilityStoreConfig::default())
            .with_service(observability_service),
    );

    let storage =
        Arc::new(MultiModelStorageFacade::new().with_observability_store(observability_store));
    let ctx = FederatedQueryContext::new(storage);

    assert_where_is_applied(
        &ctx,
        "METRICS('production')",
        "metric_name = 'cpu_usage'",
        "timestamp > 100",
    )
    .await;

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM METRICS('production') WHERE metric_name = 'cpu_usage'"),
    )
    .await
    .expect("metrics query should apply SQL filters after store execution");

    assert_eq!(result.row_count(), 1);
    let metric_name = result.batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("metric_name column should be utf8");
    assert_eq!(metric_name.value(0), "cpu_usage");
}

#[tokio::test]
async fn test_observability_traces_query_executes_against_store() {
    let observability_service = Arc::new(
        MockObservabilityService::new(HashMap::new(), HashMap::new()).with_traces(HashMap::from([
            (
                "production".to_string(),
                vec![TraceData {
                    trace_id: "trace-1".to_string(),
                    span_id: "span-1".to_string(),
                    parent_span_id: None,
                    name: "flush_segment".to_string(),
                    kind: 0,
                    start_time_ns: 1_000,
                    end_time_ns: 1_750,
                    status: None,
                    attributes: HashMap::new(),
                    events: vec![],
                    links: vec![],
                }],
            ),
        ])),
    ) as Arc<dyn ObservabilityStorageOperations>;
    let observability_store = Arc::new(
        ObservabilityStore::new(ObservabilityStoreConfig::default())
            .with_service(observability_service),
    );

    let storage =
        Arc::new(MultiModelStorageFacade::new().with_observability_store(observability_store));
    let ctx = FederatedQueryContext::new(storage);

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM TRACES('production')"),
    )
    .await
    .expect("traces query should execute against the observability store");

    assert_eq!(result.row_count(), 1);
    let trace_id = result.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("trace_id column should be utf8");
    let span_id = result.batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("span_id column should be utf8");
    let operation = result.batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("operation column should be utf8");
    let duration = result.batches[0]
        .column(3)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("duration_ns column should be int64");

    assert_eq!(trace_id.value(0), "trace-1");
    assert_eq!(span_id.value(0), "span-1");
    assert_eq!(operation.value(0), "flush_segment");
    assert_eq!(duration.value(0), 750);
}

#[tokio::test]
async fn test_observability_traces_query_applies_duration_filter() {
    let observability_service = Arc::new(
        MockObservabilityService::new(HashMap::new(), HashMap::new()).with_traces(HashMap::from([
            (
                "production".to_string(),
                vec![
                    TraceData {
                        trace_id: "trace-fast".to_string(),
                        span_id: "span-fast".to_string(),
                        parent_span_id: None,
                        name: "fast_path".to_string(),
                        kind: 0,
                        start_time_ns: 1_000,
                        end_time_ns: 1_100,
                        status: None,
                        attributes: HashMap::new(),
                        events: vec![],
                        links: vec![],
                    },
                    TraceData {
                        trace_id: "trace-slow".to_string(),
                        span_id: "span-slow".to_string(),
                        parent_span_id: None,
                        name: "slow_path".to_string(),
                        kind: 0,
                        start_time_ns: 2_000,
                        end_time_ns: 3_500,
                        status: None,
                        attributes: HashMap::new(),
                        events: vec![],
                        links: vec![],
                    },
                ],
            ),
        ])),
    ) as Arc<dyn ObservabilityStorageOperations>;
    let observability_store = Arc::new(
        ObservabilityStore::new(ObservabilityStoreConfig::default())
            .with_service(observability_service),
    );

    let storage =
        Arc::new(MultiModelStorageFacade::new().with_observability_store(observability_store));
    let ctx = FederatedQueryContext::new(storage);

    assert_where_is_applied(
        &ctx,
        "TRACES('production')",
        "duration_ns >= 1000",
        "operation = 'fast_path'",
    )
    .await;

    let result = crate::query::request_scope::with_internal_scope(
        "test",
        ctx.execute_uncached("SELECT * FROM TRACES('production') WHERE duration_ns >= 1000"),
    )
    .await
    .expect("trace query should apply SQL duration filters after store execution");

    assert_eq!(result.row_count(), 1);
    let trace_id = result.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("trace_id column should be utf8");
    let duration = result.batches[0]
        .column(3)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("duration_ns column should be int64");
    assert_eq!(trace_id.value(0), "trace-slow");
    assert_eq!(duration.value(0), 1_500);
}

#[tokio::test]
async fn test_lateral_join_still_requires_relational_scan_backend_for_tables() {
    let storage = Arc::new(MultiModelStorageFacade::new());
    let ctx = FederatedQueryContext::new(storage);

    let error = crate::query::request_scope::with_internal_scope("test", ctx
            .execute_uncached(
                "SELECT * FROM users u JOIN LATERAL VECTOR_SEARCH('products', u.embedding, 1) v ON true",
            ))
            .await
            .expect_err("generic relational outer scans should still fail explicitly");

    let msg = error.to_string();
    assert!(
        msg.contains("Scan execution is not") && msg.contains("users"),
        "Expected scan error for 'users' but got: {}",
        msg
    );
}

#[test]
fn parse_legacy_federated_query_gate_matches_kill_switch_contract() {
    use crate::query::federated::parse_legacy_federated_query_gate;

    assert!(parse_legacy_federated_query_gate(None));
    for enabled in ["1", "true", "TRUE", "on", "ON", "yes", "custom"] {
        assert!(
            parse_legacy_federated_query_gate(Some(enabled)),
            "{enabled:?} should keep legacy federated query enabled"
        );
    }
    for disabled in ["0", "false", "FALSE", "off", "OFF", "no", "NO", "  off  "] {
        assert!(
            !parse_legacy_federated_query_gate(Some(disabled)),
            "{disabled:?} should disable legacy federated query"
        );
    }
}

#[test]
fn check_legacy_federated_query_enabled_with_fails_closed_with_invalid_query_input() {
    use crate::query::federated::{
        LEGACY_FEDERATED_QUERY_ENV, check_legacy_federated_query_enabled_with,
    };

    assert!(check_legacy_federated_query_enabled_with(true).is_ok());

    let err = check_legacy_federated_query_enabled_with(false)
        .expect_err("disabled gate must fail closed");
    assert!(
        err.downcast_ref::<proximadb_runtime::InvalidQueryInput>()
            .is_some(),
        "rejection must carry InvalidQueryInput for HTTP 400 mapping: {err:#}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains(LEGACY_FEDERATED_QUERY_ENV) && msg.contains("/api/v2/sql"),
        "rejection message must name gate and canonical SQL endpoint: {msg}"
    );
}

#[tokio::test]
async fn federated_query_context_rejects_execution_when_legacy_gate_disabled() {
    use crate::query::federated::{LEGACY_FEDERATED_QUERY_ENV, with_legacy_gate_override_for_test};

    let (mut ctx, _engine) = document_lateral_ctx(Vec::new()).await;
    ctx.enable_cache(Arc::new(FederatedQueryResultCache::with_defaults()));
    let sql = "SELECT * FROM VECTOR_SEARCH('products', '[0.1, 0.2]', 1)";

    // Warm the cache while the gate is ON, then verify toggling OFF still rejects
    // (gate check must run before cache lookup so cached entries cannot bypass it).
    let warm = with_legacy_gate_override_for_test(
        true,
        crate::query::request_scope::with_internal_scope("test", ctx.execute(sql)),
    )
    .await;
    assert!(
        warm.is_ok(),
        "enabled gate must serve and populate cache: {warm:?}"
    );
    assert!(
        ctx.cache_stats().is_some_and(|s| s.entries > 0),
        "cache must contain the warmed entry before toggling the gate off"
    );

    for (label, result) in [
        (
            "execute",
            with_legacy_gate_override_for_test(
                false,
                crate::query::request_scope::with_internal_scope("test", ctx.execute(sql)),
            )
            .await,
        ),
        (
            "execute_uncached",
            with_legacy_gate_override_for_test(
                false,
                crate::query::request_scope::with_internal_scope("test", ctx.execute_uncached(sql)),
            )
            .await,
        ),
    ] {
        let err = result.expect_err(&format!("{label} must fail closed when gate is disabled"));
        assert!(
            err.downcast_ref::<proximadb_runtime::InvalidQueryInput>()
                .is_some(),
            "{label}: expected InvalidQueryInput, got: {err:#}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(LEGACY_FEDERATED_QUERY_ENV) && msg.contains("/api/v2/sql"),
            "{label}: unexpected message: {msg}"
        );
    }
}
/// `count` documents `d00000…`; the last one is `doc-1`, which the fixture's vector search finds.
fn numbered_documents(count: usize) -> Vec<DocumentRecord> {
    (0..count)
        .map(|i| DocumentRecord {
            id: if i + 1 == count {
                "doc-1".to_string()
            } else {
                format!("d{i:05}")
            },
            document: SqlObject {
                fields: HashMap::from([("n".to_string(), int_value(i as i64))]),
            },
            version: 1,
            created_at_ns: i as i64,
            updated_at_ns: i as i64,
        })
        .collect()
}

/// The `id` of every row, in the order the executor returns them.
fn ids_of(result: &crate::query::federated::ExecutionResult) -> Vec<String> {
    result
        .batches
        .iter()
        .flat_map(|batch| {
            let column = batch.column(batch.schema().index_of("id").expect("an id column"));
            let column = arrow::compute::cast(column.as_ref(), &arrow::datatypes::DataType::Utf8)
                .expect("ids as text");
            column
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("ids are text")
                .iter()
                .map(|id| id.expect("an id").to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// A document source was read for one page of 10,000 rows and never for the rest: 10,001
/// documents answered 10,000, and `COUNT(*)` said 10,000, both with a success.
#[tokio::test]
async fn a_document_source_is_read_to_the_end_of_what_the_statement_needs() {
    for count in [10_001, 9_999] {
        let (ctx, _) = document_lateral_ctx(vec![("cap", numbered_documents(count))]).await;
        let ctx = &ctx;
        let query = |sql: String| async move {
            crate::query::request_scope::with_internal_scope("test", ctx.execute_uncached(&sql))
                .await
                .unwrap_or_else(|error| panic!("{count} documents, {sql}: {error:#}"))
        };
        let source = "DOCUMENT_QUERY('cap')";
        let mut expected: Vec<String> = (0..count - 1).map(|i| format!("d{i:05}")).collect();
        expected.push("doc-1".to_string());
        let last = || expected[count - 1].clone();

        let mut all = ids_of(&query(format!("SELECT id FROM {source}")).await);
        all.sort_unstable();
        assert_eq!(all, expected, "{count} documents: every id once");

        let counted = query(format!("SELECT COUNT(*) AS n FROM {source}")).await;
        let n = counted.batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("a count")
            .value(0);
        assert_eq!(n, count as i64, "{count} documents: COUNT(*)");

        assert_eq!(
            query(format!("SELECT id FROM {source} LIMIT 5"))
                .await
                .row_count(),
            5,
            "{count}: LIMIT under one page"
        );
        let mut over = ids_of(&query(format!("SELECT id FROM {source} LIMIT 20000")).await);
        over.sort_unstable();
        assert_eq!(over, expected, "{count}: LIMIT over every row");
        assert_eq!(
            ids_of(&query(format!("SELECT id FROM {source} LIMIT 20000 OFFSET 9998")).await),
            expected[9998..],
            "{count}: the rows behind OFFSET 9998"
        );

        assert_eq!(
            ids_of(&query(format!("SELECT id FROM {source} ORDER BY id")).await),
            expected,
            "{count}: ORDER BY"
        );
        assert_eq!(
            ids_of(&query(format!("SELECT id FROM {source} ORDER BY id LIMIT 2")).await),
            expected[..2],
            "{count}: ORDER BY with LIMIT"
        );

        assert_eq!(
            ids_of(&query(format!("SELECT id FROM {source} WHERE id = '{}'", last())).await),
            vec![last()],
            "{count}: the last row behind a filter"
        );
        assert_eq!(
            query("SELECT id FROM DOCUMENT_QUERY('cap', 'n >= 9000')".to_string())
                .await
                .row_count(),
            count - 9000,
            "{count}: the source's own filter"
        );
        assert_eq!(
            ids_of(
                &query(
                    "SELECT * FROM VECTOR_SEARCH('products', '[0.1]', 5) v JOIN DOCUMENT_QUERY('cap') d ON v.id = d.id"
                        .to_string()
                )
                .await
            ),
            vec![last()],
            "{count}: the last row behind a join"
        );
    }
}

/// What the source asks the store for, as `(rows, reads)`: a read is "every row" or "these rows".
async fn document_reads(
    ctx: &FederatedQueryContext,
    service: &MockDocumentService,
    sql: &str,
) -> (usize, Vec<(&'static str, usize)>) {
    service.reads.lock().expect("the mock's reads").clear();
    let rows = crate::query::request_scope::with_internal_scope("test", ctx.execute_uncached(sql))
        .await
        .unwrap_or_else(|error| panic!("{sql}: {error:#}"))
        .row_count();
    let reads = service
        .reads
        .lock()
        .expect("the mock's reads")
        .iter()
        .map(|(limit, offset)| {
            (
                if *limit >= 30 {
                    "every row"
                } else {
                    "these rows"
                },
                *offset,
            )
        })
        .collect::<Vec<_>>();
    (rows, reads)
}

/// What the source asks the store for: as many rows as the statement can use, in one read; every
/// row when an operator between the source and the LIMIT may need more.
#[tokio::test]
async fn a_document_source_asks_the_store_for_what_the_statement_can_use() {
    let service = Arc::new(MockDocumentService::new(HashMap::from([(
        "cap".to_string(),
        numbered_documents(30),
    )])));
    let document_store = Arc::new(
        DocumentStore::new(DocumentStoreConfig::default())
            .with_service(service.clone() as Arc<dyn DocumentStorageOperations>),
    );
    let ctx = FederatedQueryContext::new(Arc::new(
        MultiModelStorageFacade::new().with_document_store(document_store),
    ));
    let source = "DOCUMENT_QUERY('cap')";
    for (sql, rows, reads) in [
        (
            format!("SELECT id FROM {source}"),
            30,
            vec![("every row", 0)],
        ),
        (
            format!("SELECT id FROM {source} LIMIT 10"),
            10,
            vec![("these rows", 0)],
        ),
        (
            format!("SELECT id FROM {source} LIMIT 10 OFFSET 5"),
            10,
            vec![("these rows", 0)],
        ),
        (format!("SELECT id FROM {source} LIMIT 0"), 0, vec![]),
        (
            format!("SELECT id FROM {source} ORDER BY id LIMIT 3"),
            3,
            vec![("every row", 0)],
        ),
        (
            format!("SELECT id FROM {source} WHERE id = 'doc-1' LIMIT 1"),
            1,
            vec![("every row", 0)],
        ),
        (
            "SELECT id FROM DOCUMENT_QUERY('cap', 'n >= 28') LIMIT 1".to_string(),
            1,
            vec![("these rows", 0)],
        ),
        // A limit past the store's largest count is every row, not a small number after narrowing.
        (
            format!("SELECT id FROM {source} LIMIT 4294967297"),
            30,
            vec![("every row", 0)],
        ),
        (
            format!("SELECT id FROM {source} LIMIT 4294967290 OFFSET 10"),
            20,
            vec![("every row", 0)],
        ),
    ] {
        assert_eq!(
            document_reads(&ctx, &service, &sql).await,
            (rows, reads),
            "{sql}"
        );
    }
    document_reads(
        &ctx,
        &service,
        &format!("SELECT id FROM {source} LIMIT 4294967297"),
    )
    .await;
    assert_eq!(
        *service.reads.lock().expect("the mock's reads"),
        vec![(u32::MAX as usize, 0)],
        "a limit past the store's count asks for the store's largest count"
    );
    // The count asked for is the limit and the offset together.
    for (sql, asked) in [
        (format!("SELECT id FROM {source} LIMIT 10"), vec![(10, 0)]),
        (
            format!("SELECT id FROM {source} LIMIT 10 OFFSET 5"),
            vec![(15, 0)],
        ),
    ] {
        document_reads(&ctx, &service, &sql).await;
        assert_eq!(
            *service.reads.lock().expect("the mock's reads"),
            asked,
            "{sql}"
        );
    }
}

/// TD-FEDCAP-1: a log source reads 1,000 rows of the last hour and no more, and the store's call
/// has no offset and no cursor. Red on 2026-12-28 with 1,001 rows: 1,000 came back. The row is in
/// TD-OBSSTORE-2; until it is fixed the test is run only with `--run-ignored`.
#[tokio::test]
#[ignore = "TD-FEDCAP-1: the log source reads one page of 1,000 rows (TD-OBSSTORE-2)"]
async fn a_log_source_is_read_to_the_end_of_what_the_statement_needs() {
    let logs: Vec<LogEntry> = (0..1_001)
        .map(|i| LogEntry {
            timestamp_ns: i,
            severity: Severity::Info as i32,
            message: format!("line {i}"),
            fields: HashMap::new(),
            source: None,
            service: None,
        })
        .collect();
    let service = Arc::new(MockObservabilityService::new(
        HashMap::from([("default/production".to_string(), logs)]),
        HashMap::new(),
    ));
    let store = ObservabilityStore::new(ObservabilityStoreConfig::default())
        .with_service(service as Arc<dyn ObservabilityStorageOperations>);
    let ctx = FederatedQueryContext::new(Arc::new(
        MultiModelStorageFacade::new().with_observability_store(Arc::new(store)),
    ));
    let result = crate::query::request_scope::with_request_tenant(
        "default",
        ctx.execute_uncached("SELECT * FROM LOGS('production')"),
    )
    .await
    .unwrap_or_else(|error| panic!("the logs of the tenant: {error:#}"));
    assert_eq!(result.row_count(), 1_001, "every row of the namespace");
}
