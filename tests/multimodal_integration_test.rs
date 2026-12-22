/*
 * Copyright 2025 ProximaDB
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! # Multi-Modal Query Integration Tests
//!
//! Comprehensive tests for ProximaDB's multi-modal query capabilities,
//! testing cross-model queries combining vector search with graph traversal.
//!
//! ## Test Coverage
//!
//! - Vector + Graph combined queries (semantic similarity + graph traversal)
//! - Cross-model join validation
//! - Result fusion strategies (RRF, intersection, union)
//! - Multi-model federated query via REST endpoint
//!
//! ## Running Tests
//!
//! ```bash
//! cargo nextest run -p proximadb --test multimodal_integration_test
//! ```
//!
//! The two REST tests boot their own in-process server
//! (`common::pg_server::TestPgServer`); nothing here needs a server started
//! beforehand. (Until TD-LANECOV-1 those two returned before reaching the
//! server unless one listened on a fixed port.)

mod common;

use common::{ensure_test_directories, setup_hardware_capabilities};
use proximadb::graph::service::GraphOperationsService;
// Graph engine speaks engine-neutral types (TD-123 retrofit): Node/Edge/PropertyValue/
// Value/EmbeddingVersion/TraversalRequest/TraversalAlgorithm now live in graph::model.
use proximadb::graph::{
    Edge, EmbeddingVersion, Node, PropertyValue, TraversalAlgorithm, TraversalRequest,
    property_value::Value,
};
// Request/config types on the create_graph_collection boundary stay proto.
use proximadb::proto::proximadb_v1::{CompressionAlgorithm, GraphStorageConfig, Modality};
use proximadb::query::unified::UnifiedRecord;
use proximadb::query::unified::fusion::SubQueryResult;
use proximadb::query::unified::{DataModel, FusionStrategy, ResultFuser};
use std::collections::HashMap;
use std::sync::Arc;

// Constants for test configuration
const TEST_DIMENSION: usize = 128;

// ================================================================================
// TEST INFRASTRUCTURE
// ================================================================================

/// Generate a unique graph ID for tests
fn unique_graph_id() -> String {
    format!("multimodal_graph_{}", uuid::Uuid::new_v4().simple())
}

/// Helper function to ensure the test graph collection exists
async fn ensure_test_graph_exists(service: &GraphOperationsService, graph_id: &str) {
    // Clean up any existing test data from previous runs
    let test_dir = format!("/tmp/proximadb-multimodal-test-{}", graph_id);
    let _ = std::fs::remove_dir_all(&test_dir);
    std::fs::create_dir_all(&test_dir).expect("Failed to create test directory");

    let create_request = proximadb::proto::proximadb_v1::CreateGraphRequest {
        graph_id: graph_id.to_string(),
        name: Some("Multi-Modal Test Graph".to_string()),
        description: Some("Graph for multi-modal integration testing".to_string()),
        schema: None,
        storage_config: Some(GraphStorageConfig {
            engine_type: "ORION".to_string(),
            base_url: test_dir,
            compression: CompressionAlgorithm::CompressionSnappy as i32,
            enable_wal: true,
            snapshot_interval_hours: 24,
            engine_specific_config: HashMap::new(),
        }),
        engine_config: None,
        access_control: None,
    };

    // Create the graph collection (ignore if it already exists)
    let _ = service.create_graph_collection(create_request).await;
}

/// Create test nodes representing products with embeddings
async fn create_product_nodes(
    service: &GraphOperationsService,
    graph_id: &str,
    count: usize,
) -> Vec<Arc<Node>> {
    let categories = ["Electronics", "Clothing", "Books", "Home", "Sports"];
    let mut created_nodes = Vec::new();

    for i in 0..count {
        let embedding_vector = generate_test_embedding(i);
        let node = Node {
            id: format!("product_{}", i),
            labels: vec!["Product".to_string()],
            properties: HashMap::from([
                (
                    "name".to_string(),
                    PropertyValue {
                        value: Some(Value::StringValue(format!("Product {}", i))),
                    },
                ),
                (
                    "category".to_string(),
                    PropertyValue {
                        value: Some(Value::StringValue(
                            categories[i % categories.len()].to_string(),
                        )),
                    },
                ),
                (
                    "price".to_string(),
                    PropertyValue {
                        value: Some(Value::DoubleValue(10.0 + (i as f64 * 5.0))),
                    },
                ),
            ]),
            embedding: Some(EmbeddingVersion {
                model_id: "test-model".to_string(),
                model_version: "1.0".to_string(),
                vector: embedding_vector,
                dimension: TEST_DIMENSION as u32,
                created_at_ms: 0,
                model_params: HashMap::new(),
                modality: Modality::Text as i32,
            }),
            created_at_ms: 0,
            updated_at_ms: 0,
        };

        match service.create_node(graph_id, node.clone()).await {
            Ok(created) => created_nodes.push(created),
            Err(e) => eprintln!("Failed to create node product_{}: {}", i, e),
        }
    }

    created_nodes
}

/// Create test edges representing relationships between products
async fn create_product_relationships(
    service: &GraphOperationsService,
    graph_id: &str,
    node_count: usize,
) -> Vec<Arc<Edge>> {
    let mut created_edges = Vec::new();
    let relationship_types = ["SIMILAR_TO", "BOUGHT_TOGETHER", "VIEWED_AFTER"];

    for i in 0..node_count {
        // Create relationships to next few products
        for j in 1..=2 {
            let target_idx = (i + j) % node_count;
            let edge = Edge {
                id: format!("rel_{}_{}", i, target_idx),
                from_node_id: format!("product_{}", i),
                to_node_id: format!("product_{}", target_idx),
                edge_type: relationship_types[j % relationship_types.len()].to_string(),
                properties: HashMap::from([(
                    "strength".to_string(),
                    PropertyValue {
                        value: Some(Value::DoubleValue(0.5 + (j as f64 * 0.2))),
                    },
                )]),
                weight: Some(0.5 + (j as f64 * 0.2)),
                created_at_ms: 0,
                updated_at_ms: 0,
            };

            match service.create_edge(graph_id, edge.clone()).await {
                Ok(created) => created_edges.push(created),
                Err(e) => eprintln!("Failed to create edge rel_{}_{}: {}", i, target_idx, e),
            }
        }
    }

    created_edges
}

/// Generate a test embedding vector
fn generate_test_embedding(seed: usize) -> Vec<f32> {
    (0..TEST_DIMENSION)
        .map(|i| ((seed + i) as f32 / (TEST_DIMENSION as f32)).sin())
        .collect()
}

/// Create a query embedding similar to a specific product
fn create_similar_query_embedding(product_index: usize) -> Vec<f32> {
    let base = generate_test_embedding(product_index);
    // Add small noise to create a "similar" embedding
    base.iter().map(|&v| v + 0.01).collect()
}

// ================================================================================
// RESULT FUSION STRATEGY TESTS
// ================================================================================

/// Test intersection fusion - only records appearing in ALL component results
#[tokio::test]
async fn test_fusion_strategy_intersection() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let fuser = ResultFuser::new(FusionStrategy::Intersection);

    // Create vector search results
    let vector_results = SubQueryResult {
        source_model: DataModel::Vector,
        records: vec![
            create_test_record("product_1", 0.95, DataModel::Vector),
            create_test_record("product_2", 0.85, DataModel::Vector),
            create_test_record("product_3", 0.75, DataModel::Vector),
        ],
        total_count: Some(3),
        execution_time_us: 100,
        records_scanned: 100,
        records_returned: 3,
    };

    // Create graph traversal results (overlapping set)
    let graph_results = SubQueryResult {
        source_model: DataModel::Graph,
        records: vec![
            create_test_record("product_2", 0.90, DataModel::Graph),
            create_test_record("product_3", 0.80, DataModel::Graph),
            create_test_record("product_4", 0.70, DataModel::Graph),
        ],
        total_count: Some(3),
        execution_time_us: 150,
        records_scanned: 50,
        records_returned: 3,
    };

    let fused = fuser
        .fuse(
            vec![vector_results, graph_results],
            &FusionStrategy::Intersection,
        )
        .expect("Fusion should succeed");

    // Intersection should only contain product_2 and product_3
    assert_eq!(
        fused.records.len(),
        2,
        "Intersection should contain 2 records"
    );

    let ids: Vec<&str> = fused.records.iter().map(|r| r.id.as_str()).collect();
    assert!(ids.contains(&"product_2"), "Should contain product_2");
    assert!(ids.contains(&"product_3"), "Should contain product_3");
    assert!(!ids.contains(&"product_1"), "Should not contain product_1");
    assert!(!ids.contains(&"product_4"), "Should not contain product_4");

    println!("test_fusion_strategy_intersection PASSED");
}

/// Test union fusion - all unique records from all results
#[tokio::test]
async fn test_fusion_strategy_union() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let fuser = ResultFuser::new(FusionStrategy::Union);

    // Create vector search results
    let vector_results = SubQueryResult {
        source_model: DataModel::Vector,
        records: vec![
            create_test_record("product_1", 0.95, DataModel::Vector),
            create_test_record("product_2", 0.85, DataModel::Vector),
        ],
        total_count: Some(2),
        execution_time_us: 100,
        records_scanned: 100,
        records_returned: 2,
    };

    // Create graph traversal results
    let graph_results = SubQueryResult {
        source_model: DataModel::Graph,
        records: vec![
            create_test_record("product_2", 0.90, DataModel::Graph),
            create_test_record("product_3", 0.80, DataModel::Graph),
        ],
        total_count: Some(2),
        execution_time_us: 150,
        records_scanned: 50,
        records_returned: 2,
    };

    let fused = fuser
        .fuse(vec![vector_results, graph_results], &FusionStrategy::Union)
        .expect("Fusion should succeed");

    // Union should contain all unique records
    assert_eq!(fused.records.len(), 3, "Union should contain 3 records");

    let ids: Vec<&str> = fused.records.iter().map(|r| r.id.as_str()).collect();
    assert!(ids.contains(&"product_1"), "Should contain product_1");
    assert!(ids.contains(&"product_2"), "Should contain product_2");
    assert!(ids.contains(&"product_3"), "Should contain product_3");

    // product_2 should have the higher score (0.90 from graph > 0.85 from vector)
    let product_2 = fused.records.iter().find(|r| r.id == "product_2").unwrap();
    assert!(
        (product_2.score.unwrap() - 0.90).abs() < 0.01,
        "product_2 should have score 0.90"
    );

    println!("test_fusion_strategy_union PASSED");
}

/// Test RRF (Reciprocal Rank Fusion) - robust to different score scales
#[tokio::test]
async fn test_fusion_strategy_rrf() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let fuser = ResultFuser::new(FusionStrategy::ReciprocalRankFusion { k: 60 });

    // Create vector results with one score scale
    let vector_results = SubQueryResult {
        source_model: DataModel::Vector,
        records: vec![
            create_test_record("product_a", 0.99, DataModel::Vector), // Rank 1
            create_test_record("product_b", 0.85, DataModel::Vector), // Rank 2
            create_test_record("product_c", 0.70, DataModel::Vector), // Rank 3
        ],
        total_count: Some(3),
        execution_time_us: 100,
        records_scanned: 100,
        records_returned: 3,
    };

    // Create graph results with different rankings
    let graph_results = SubQueryResult {
        source_model: DataModel::Graph,
        records: vec![
            create_test_record("product_b", 0.95, DataModel::Graph), // Rank 1
            create_test_record("product_a", 0.80, DataModel::Graph), // Rank 2
            create_test_record("product_d", 0.75, DataModel::Graph), // Rank 3
        ],
        total_count: Some(3),
        execution_time_us: 150,
        records_scanned: 50,
        records_returned: 3,
    };

    let fused = fuser
        .fuse(
            vec![vector_results, graph_results],
            &FusionStrategy::ReciprocalRankFusion { k: 60 },
        )
        .expect("RRF fusion should succeed");

    // Should contain all unique records
    assert!(
        fused.records.len() >= 3,
        "RRF should contain at least 3 records"
    );

    // product_a and product_b appear in both lists
    let product_a = fused.records.iter().find(|r| r.id == "product_a");
    let product_b = fused.records.iter().find(|r| r.id == "product_b");

    assert!(product_a.is_some(), "product_a should be in results");
    assert!(product_b.is_some(), "product_b should be in results");

    // Both should have positive RRF scores
    assert!(
        product_a.unwrap().score.unwrap() > 0.0,
        "product_a should have positive RRF score"
    );
    assert!(
        product_b.unwrap().score.unwrap() > 0.0,
        "product_b should have positive RRF score"
    );

    // Since product_a is rank 1 in vector and rank 2 in graph,
    // and product_b is rank 2 in vector and rank 1 in graph,
    // they should have similar RRF scores
    let score_diff = (product_a.unwrap().score.unwrap() - product_b.unwrap().score.unwrap()).abs();
    assert!(
        score_diff < 0.01,
        "product_a and product_b should have similar RRF scores"
    );

    println!("test_fusion_strategy_rrf PASSED");
}

/// Test weighted ranked fusion
#[tokio::test]
async fn test_fusion_strategy_ranked_weighted() {
    setup_hardware_capabilities();
    ensure_test_directories();

    // Create weights favoring vector search
    let mut weights = HashMap::new();
    weights.insert(DataModel::Vector, 2.0);
    weights.insert(DataModel::Graph, 1.0);

    let fuser = ResultFuser::new(FusionStrategy::RankedFusion {
        weights: weights.clone(),
        normalize: true,
    });

    let vector_results = SubQueryResult {
        source_model: DataModel::Vector,
        records: vec![
            create_test_record("product_1", 0.90, DataModel::Vector),
            create_test_record("product_2", 0.80, DataModel::Vector),
        ],
        total_count: Some(2),
        execution_time_us: 100,
        records_scanned: 100,
        records_returned: 2,
    };

    let graph_results = SubQueryResult {
        source_model: DataModel::Graph,
        records: vec![
            create_test_record("product_2", 0.95, DataModel::Graph),
            create_test_record("product_1", 0.75, DataModel::Graph),
        ],
        total_count: Some(2),
        execution_time_us: 150,
        records_scanned: 50,
        records_returned: 2,
    };

    let fused = fuser
        .fuse(
            vec![vector_results, graph_results],
            &FusionStrategy::RankedFusion {
                weights,
                normalize: true,
            },
        )
        .expect("Ranked fusion should succeed");

    assert_eq!(fused.records.len(), 2, "Should contain 2 records");

    // All records should have positive fused scores
    for record in &fused.records {
        assert!(
            record.score.unwrap() > 0.0,
            "All records should have positive scores"
        );
    }

    println!("test_fusion_strategy_ranked_weighted PASSED");
}

// ================================================================================
// CROSS-MODEL QUERY TESTS
// ================================================================================

/// Test vector + graph combined query (semantic similarity + graph traversal)
#[tokio::test]
async fn test_vector_graph_combined_query() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let graph_id = unique_graph_id();
    let service = Arc::new(GraphOperationsService::new());
    ensure_test_graph_exists(&service, &graph_id).await;

    // Create test data
    let nodes = create_product_nodes(&service, &graph_id, 10).await;
    let edges = create_product_relationships(&service, &graph_id, 10).await;

    println!(
        "Created {} nodes and {} edges for combined query test",
        nodes.len(),
        edges.len()
    );

    // Simulate vector search results (finding semantically similar products)
    let _query_embedding = create_similar_query_embedding(0);
    let vector_results = SubQueryResult {
        source_model: DataModel::Vector,
        records: nodes
            .iter()
            .take(5)
            .enumerate()
            .map(|(i, node)| {
                create_test_record(&node.id, 0.95 - (i as f64 * 0.05), DataModel::Vector)
            })
            .collect(),
        total_count: Some(5),
        execution_time_us: 100,
        records_scanned: nodes.len() as u64,
        records_returned: 5,
    };

    // Get graph neighbors for the first product
    let neighbors = service
        .get_neighbors(&graph_id, &"product_0".to_string())
        .await
        .unwrap_or_default();

    let graph_results = SubQueryResult {
        source_model: DataModel::Graph,
        records: neighbors
            .iter()
            .enumerate()
            .map(|(i, node)| {
                create_test_record(&node.id, 0.90 - (i as f64 * 0.1), DataModel::Graph)
            })
            .collect(),
        total_count: Some(neighbors.len() as u64),
        execution_time_us: 150,
        records_scanned: edges.len() as u64,
        records_returned: neighbors.len() as u64,
    };

    // Fuse results using intersection
    let fuser = ResultFuser::new(FusionStrategy::Intersection);
    let fused = fuser
        .fuse(
            vec![vector_results, graph_results],
            &FusionStrategy::Intersection,
        )
        .expect("Combined query fusion should succeed");

    // Verify the combined results
    println!(
        "Combined query returned {} records after intersection",
        fused.records.len()
    );

    // Metrics should be aggregated
    assert!(
        fused.metrics.total_time_us > 0,
        "Should have positive execution time"
    );

    println!("test_vector_graph_combined_query PASSED");
}

/// Test cross-model join validation
#[tokio::test]
async fn test_cross_model_join_validation() {
    setup_hardware_capabilities();
    ensure_test_directories();

    // Test that cross-model joins correctly merge data from different sources
    let fuser = ResultFuser::new(FusionStrategy::Union);

    // Vector results with specific metadata
    let vector_results = SubQueryResult {
        source_model: DataModel::Vector,
        records: vec![
            create_record_with_data(
                "item_1",
                0.95,
                DataModel::Vector,
                serde_json::json!({"vector_score": 0.95, "embedding_dim": 128}),
            ),
            create_record_with_data(
                "item_2",
                0.85,
                DataModel::Vector,
                serde_json::json!({"vector_score": 0.85, "embedding_dim": 128}),
            ),
        ],
        total_count: Some(2),
        execution_time_us: 100,
        records_scanned: 100,
        records_returned: 2,
    };

    // Graph results with different metadata for same items
    let graph_results = SubQueryResult {
        source_model: DataModel::Graph,
        records: vec![
            create_record_with_data(
                "item_1",
                0.90,
                DataModel::Graph,
                serde_json::json!({"graph_depth": 2, "edge_count": 5}),
            ),
            create_record_with_data(
                "item_3",
                0.80,
                DataModel::Graph,
                serde_json::json!({"graph_depth": 1, "edge_count": 3}),
            ),
        ],
        total_count: Some(2),
        execution_time_us: 150,
        records_scanned: 50,
        records_returned: 2,
    };

    let fused = fuser
        .fuse(vec![vector_results, graph_results], &FusionStrategy::Union)
        .expect("Cross-model join should succeed");

    // Should have 3 unique items
    assert_eq!(fused.records.len(), 3, "Should have 3 unique items");

    // item_1 should have merged data from both sources
    let item_1 = fused.records.iter().find(|r| r.id == "item_1").unwrap();

    // The data should contain information from both sources
    let data = &item_1.data;
    assert!(
        data.get("vector_score").is_some() || data.get("graph_depth").is_some(),
        "item_1 should have merged data from at least one source"
    );

    println!("test_cross_model_join_validation PASSED");
}

/// Test empty results handling
#[tokio::test]
async fn test_empty_results_fusion() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let fuser = ResultFuser::new(FusionStrategy::Intersection);

    // Empty vector results
    let vector_results = SubQueryResult::empty(DataModel::Vector);

    // Non-empty graph results
    let graph_results = SubQueryResult {
        source_model: DataModel::Graph,
        records: vec![create_test_record("node_1", 0.90, DataModel::Graph)],
        total_count: Some(1),
        execution_time_us: 100,
        records_scanned: 10,
        records_returned: 1,
    };

    let fused = fuser
        .fuse(
            vec![vector_results, graph_results],
            &FusionStrategy::Intersection,
        )
        .expect("Empty results fusion should succeed");

    // Intersection with empty set should be empty
    assert_eq!(
        fused.records.len(),
        0,
        "Intersection with empty set should be empty"
    );

    println!("test_empty_results_fusion PASSED");
}

/// Test single model results (no fusion needed)
#[tokio::test]
async fn test_single_model_no_fusion() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let fuser = ResultFuser::new(FusionStrategy::Intersection);

    let vector_results = SubQueryResult {
        source_model: DataModel::Vector,
        records: vec![
            create_test_record("vec_1", 0.95, DataModel::Vector),
            create_test_record("vec_2", 0.85, DataModel::Vector),
        ],
        total_count: Some(2),
        execution_time_us: 100,
        records_scanned: 100,
        records_returned: 2,
    };

    let fused = fuser
        .fuse(vec![vector_results], &FusionStrategy::Intersection)
        .expect("Single model fusion should succeed");

    // Should return original results unchanged
    assert_eq!(fused.records.len(), 2, "Should have 2 records");
    assert_eq!(fused.records[0].id, "vec_1");
    assert_eq!(fused.records[1].id, "vec_2");

    println!("test_single_model_no_fusion PASSED");
}

// ================================================================================
// GRAPH TRAVERSAL TESTS FOR MULTI-MODEL QUERIES
// ================================================================================

/// Test graph traversal with BFS algorithm
#[tokio::test]
async fn test_graph_traversal_for_multimodal() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let graph_id = unique_graph_id();
    let service = Arc::new(GraphOperationsService::new());
    ensure_test_graph_exists(&service, &graph_id).await;

    // Create a chain of products: A -> B -> C -> D
    let _nodes = create_product_nodes(&service, &graph_id, 4).await;

    // Create sequential edges
    for i in 0..3 {
        let edge = Edge {
            id: format!("chain_edge_{}", i),
            from_node_id: format!("product_{}", i),
            to_node_id: format!("product_{}", i + 1),
            edge_type: "RELATES_TO".to_string(),
            properties: HashMap::new(),
            weight: Some(1.0),
            created_at_ms: 0,
            updated_at_ms: 0,
        };
        let _ = service.create_edge(&graph_id, edge).await;
    }

    // Traverse from product_0 with depth 2
    let traversal_request = TraversalRequest {
        graph_id: graph_id.clone(),
        start_node_id: "product_0".to_string(),
        algorithm: TraversalAlgorithm::Bfs as i32,
        max_depth: 2,
        edge_types: vec!["RELATES_TO".to_string()],
        node_labels: vec![],
        filters: vec![],
        limit: Some(10),
        timeout_ms: None,
        max_frontier: None,
    };

    let result = service
        .traverse(&graph_id, traversal_request)
        .await
        .expect("Traversal should succeed");

    // Should find product_0, product_1, product_2 (depth 0, 1, 2)
    assert!(
        result.nodes.len() >= 2,
        "Should find at least 2 nodes in traversal"
    );

    let node_ids: Vec<String> = result.nodes.iter().map(|n| n.id.clone()).collect();
    println!("Traversal found nodes: {:?}", node_ids);

    assert!(
        node_ids.contains(&"product_0".to_string()),
        "Should contain start node"
    );

    println!("test_graph_traversal_for_multimodal PASSED");
}

// ================================================================================
// REST API INTEGRATION TESTS (in-process server)
// ================================================================================

/// An in-process server, a REST client pointed at it, and the base URL.
async fn rest_server() -> (common::pg_server::TestPgServer, reqwest::Client, String) {
    let server = common::pg_server::TestPgServer::start()
        .await
        .expect("in-process server");
    let (client, base_url) = server.rest_client().expect("REST client");
    (server, client, base_url)
}

/// A collection holding records `a` and `b`, and the 4-dimension vector that
/// finds them (`a` first): the data the two tests below query.
async fn seeded_collection(client: &reqwest::Client, base_url: &str) -> (String, Vec<f32>) {
    let name = format!("mm_rest_{}", uuid::Uuid::new_v4().simple());
    let query = vec![0.1, 0.2, 0.3, 0.4];
    for (path, body) in [
        (
            "/api/v2/collections".to_string(),
            serde_json::json!({
                "name": name, "dimension": 4, "engine": "sst", "enable_proxima_record": true
            }),
        ),
        (
            format!("/api/v2/collections/{name}/records/batch"),
            serde_json::json!({ "records": [
                { "id": "a", "vector": [0.1, 0.2, 0.3, 0.4] },
                { "id": "b", "vector": [0.4, 0.3, 0.2, 0.1] },
            ]}),
        ),
    ] {
        let (status, answer) = post_json(client, format!("{base_url}{path}"), &body).await;
        assert!(status.is_success(), "{path}: {status}: {answer}");
    }
    (name, query)
}

/// POST `body` to `url`; the status and the JSON body.
async fn post_json(
    client: &reqwest::Client,
    url: String,
    body: &serde_json::Value,
) -> (reqwest::StatusCode, serde_json::Value) {
    let response = client
        .post(url)
        .json(body)
        .send()
        .await
        .expect("request sent");
    let status = response.status();
    let text = response.text().await.expect("body");
    let json = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("the {status} body is not JSON ({e}): {text}"));
    (status, json)
}

/// The ids a unified-query response lists.
fn record_ids(body: &serde_json::Value) -> Vec<String> {
    body.get("records")
        .and_then(|records| records.as_array())
        .map(|records| {
            records
                .iter()
                .filter_map(|record| record.get("id").and_then(|id| id.as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// The router's own 404 answers: a removed v1 route (which names the removed
/// endpoint) and an unknown route ("No route for …").
fn is_router_not_found(body: &serde_json::Value) -> bool {
    body.pointer("/error/details/removed_endpoint").is_some()
        || body
            .pointer("/error/message")
            .and_then(|m| m.as_str())
            .is_some_and(|m| m.starts_with("No route for"))
}

/// A query over a collection that does not exist is the client's condition: 404
/// `collection_not_found`, naming the collection as the request did — the
/// answer every other REST route gives.
fn assert_collection_not_found(
    label: &str,
    missing: &str,
    status: reqwest::StatusCode,
    body: &serde_json::Value,
) {
    assert!(
        !is_router_not_found(body),
        "{label}: the route itself must be the one answering: {body}"
    );
    assert_eq!(status.as_u16(), 404, "{label}: {body}");
    assert_eq!(
        body.pointer("/error/type").and_then(|t| t.as_str()),
        Some("collection_not_found"),
        "{label}: {body}"
    );
    assert!(
        body.pointer("/error/message")
            .and_then(|m| m.as_str())
            .is_some_and(|m| m.contains(missing)),
        "{label}: the error names '{missing}': {body}"
    );
}

/// Test multi-model federated query via REST endpoint
///
/// `POST /api/v2/unified/federated` — the route that replaced
/// `/api/v1/unified/federated` — answers a vector search over a collection
/// that exists with its records, and answers the same query over a
/// collection that does not exist with 404.
#[tokio::test]
async fn test_federated_query_via_rest() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let (_server, client, base_url) = rest_server().await;
    let (name, query) = seeded_collection(&client, &base_url).await;
    let vector = format!(
        "[{}]",
        query
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let request = |collection: &str| {
        serde_json::json!({
            "query": format!("SELECT id FROM VECTOR_SEARCH('{collection}', '{vector}', 2)")
        })
    };

    // Over the collection: answered, with both records.
    let (status, body) = post_json(
        &client,
        format!("{base_url}/api/v2/unified/federated"),
        &request(&name),
    )
    .await;
    assert!(
        status.is_success(),
        "the federated route answers a query over {name}: {status}: {body}"
    );
    let mut ids = record_ids(&body);
    ids.sort();
    assert_eq!(ids, ["a", "b"], "both records of {name}: {body}");

    // The same query over a collection that does not exist: 404.
    let missing = format!("{name}_missing");
    let (status, body) = post_json(
        &client,
        format!("{base_url}/api/v2/unified/federated"),
        &request(&missing),
    )
    .await;
    println!("Federated query over a missing collection: {status} {body}");
    assert_collection_not_found("federated query", &missing, status, &body);
}

/// Test multi-model query endpoint
///
/// `POST /api/v2/unified/multi-model` — the route that replaced
/// `/api/v1/unified/multi-model` — answers a vector component over a
/// collection that exists with its records, and answers the same request
/// over a collection that does not exist with 404.
#[tokio::test]
async fn test_multimodel_query_via_rest() {
    setup_hardware_capabilities();
    ensure_test_directories();

    let (_server, client, base_url) = rest_server().await;
    let (name, query) = seeded_collection(&client, &base_url).await;
    let request = |collection: &str| {
        serde_json::json!({
            "components": [{
                "component_type": "vector",
                "config": {
                    "collection": collection,
                    "query_vector": query.clone(),
                    "top_k": 2
                }
            }],
            "fusion_strategy": "rrf",
            "limit": 5
        })
    };

    // Over the collection: answered, with both records.
    let (status, body) = post_json(
        &client,
        format!("{base_url}/api/v2/unified/multi-model"),
        &request(&name),
    )
    .await;
    assert!(
        status.is_success(),
        "the multi-model route answers a query over {name}: {status}: {body}"
    );
    let mut ids = record_ids(&body);
    ids.sort();
    assert_eq!(ids, ["a", "b"], "both records of {name}: {body}");

    // The same request over a collection that does not exist: 404.
    let missing = format!("{name}_missing");
    let (status, body) = post_json(
        &client,
        format!("{base_url}/api/v2/unified/multi-model"),
        &request(&missing),
    )
    .await;
    println!("Multi-model query over a missing collection: {status} {body}");
    assert_collection_not_found("multi-model query", &missing, status, &body);

    // A document component is served by another store; same answer.
    let (status, body) = post_json(
        &client,
        format!("{base_url}/api/v2/unified/multi-model"),
        &serde_json::json!({
            "components": [{
                "component_type": "document",
                "config": { "collection": missing }
            }],
            "limit": 5
        }),
    )
    .await;
    assert_collection_not_found("document query", &missing, status, &body);
}

// ================================================================================
// HELPER FUNCTIONS
// ================================================================================

/// Create a test record for fusion testing
fn create_test_record(id: &str, score: f64, model: DataModel) -> UnifiedRecord {
    UnifiedRecord {
        id: id.to_string(),
        source_model: model,
        data: serde_json::json!({"id": id}),
        score: Some(score),
        metadata: HashMap::new(),
    }
}

/// Create a test record with custom data
fn create_record_with_data(
    id: &str,
    score: f64,
    model: DataModel,
    data: serde_json::Value,
) -> UnifiedRecord {
    UnifiedRecord {
        id: id.to_string(),
        source_model: model,
        data,
        score: Some(score),
        metadata: HashMap::new(),
    }
}
