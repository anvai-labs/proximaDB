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

//! V2 REST API Integration Tests
//!
//! This module provides comprehensive integration tests for the ProximaDB V2 REST API,
//! covering ProximaRecord and typed schema support.
//!
//! ## Test Coverage
//!
//! - `POST /api/v2/collections` - Create collection with schema
//! - `GET /api/v2/collections` - List collections
//! - `GET /api/v2/collections/{id}` - Get collection details
//! - `POST /api/v2/collections/{id}/records/batch` - Insert ProximaRecords
//! - `POST /api/v2/collections/{id}/search` - Search with typed filters
//!
//! ## Running Tests
//!
//! Every test boots its own in-process server (`tests/common/pg_server.rs`) on
//! free ports, so nothing here needs a server started beforehand — and no test
//! can pass by skipping: a step that fails fails its test. (Until TD-LANECOV-1
//! this suite talked to a fixed address and returned before its first assertion
//! when nothing answered there.)
//!
//! ```bash
//! cargo nextest run -p proximadb --test api_v2_integration_test
//! ```

#[path = "common/pg_server.rs"]
mod pg_server;

use reqwest::Client as HttpClient;
use serde_json::{Value as JsonValue, json};

/// Test dimension for vectors
const TEST_DIMENSION: u32 = 128;

// ================================================================================
// TEST INFRASTRUCTURE
// ================================================================================

/// V2 API Test Harness
///
/// Provides methods for testing V2 REST API endpoints with proper setup/teardown.
struct V2ApiTestHarness {
    /// The server this harness talks to; dropped with the harness.
    _server: pg_server::TestPgServer,
    base_url: String,
    http_client: HttpClient,
    test_collection_name: String,
}

/// How many results a search response carries.
fn result_count(response: &JsonValue) -> usize {
    response
        .get("results")
        .and_then(|v| v.as_array())
        .map_or(0, Vec::len)
}

impl V2ApiTestHarness {
    /// Boot an in-process server and point a harness at it, with a unique
    /// collection name. An error here fails the test: nothing in this suite can
    /// run without a server, and `TestPgServer::start` returns only once
    /// `/health` answers.
    async fn new() -> anyhow::Result<Self> {
        let server = pg_server::TestPgServer::start().await?;
        let (http_client, base_url) = server.rest_client()?;

        // Generate unique test name to avoid conflicts
        let test_id = uuid::Uuid::new_v4().to_string()[..8].to_string();
        let test_collection_name = format!("v2_test_coll_{}", test_id);

        Ok(Self {
            _server: server,
            base_url,
            http_client,
            test_collection_name,
        })
    }

    /// Send a request and return its status; the body is not read.
    async fn send_status(
        &self,
        request: reqwest::RequestBuilder,
    ) -> Result<reqwest::StatusCode, Box<dyn std::error::Error>> {
        Ok(request.send().await?.status())
    }

    /// POST `body` to `url` and return the status. A transport error fails the
    /// test: these requests are meant to be answered, with a 4xx.
    async fn post_status(&self, url: String, body: &JsonValue) -> reqwest::StatusCode {
        self.send_status(self.http_client.post(url).json(body))
            .await
            .expect("request sent")
    }

    /// Send a request that must succeed and return its JSON body. `what` names
    /// the request in the error: "Failed to <what> (status …): …".
    async fn send_ok(
        &self,
        what: &str,
        request: reqwest::RequestBuilder,
    ) -> Result<JsonValue, Box<dyn std::error::Error>> {
        let response = request.send().await?;
        let status = response.status();
        // The body as text first: an error body that is not JSON must not
        // hide the status behind a decoding error.
        let text = response.text().await?;
        if !status.is_success() {
            return Err(format!("Failed to {what} (status {status}): {text}").into());
        }
        serde_json::from_str(&text).map_err(|e| {
            format!("Failed to {what}: the {status} body is not JSON ({e}): {text}").into()
        })
    }

    /// `search` right after a write, which must already see it: a search
    /// defaults to `VectorFreshnessMode::Strong`, so a record is searchable
    /// from the moment its insert was answered. One attempt, on purpose — a
    /// wait here would hide a broken read-after-write.
    async fn search_after_write(
        &self,
        query_vector: Vec<f32>,
        top_k: usize,
        filters: Option<Vec<JsonValue>>,
        include_text: Option<bool>,
        include_vector: Option<bool>,
    ) -> JsonValue {
        let response = self
            .search(query_vector, top_k, filters, include_text, include_vector)
            .await
            .expect("search");
        assert!(
            result_count(&response) > 0,
            "the first search after an insert must see the inserted records: {response}"
        );
        response
    }

    /// Create a collection via V2 API with schema
    async fn create_collection_with_schema(
        &self,
        schema: Option<JsonValue>,
        enable_proxima_record: bool,
    ) -> Result<JsonValue, Box<dyn std::error::Error>> {
        let mut request = json!({
            "name": self.test_collection_name,
            "dimension": TEST_DIMENSION,
            "engine": "sst",
            "enable_proxima_record": enable_proxima_record
        });

        if let Some(s) = schema {
            request["schema"] = s;
        }

        self.send_ok(
            "create collection",
            self.http_client
                .post(format!("{}/api/v2/collections", self.base_url))
                .json(&request),
        )
        .await
    }

    /// Create a basic collection without schema
    async fn create_basic_collection(&self) -> Result<JsonValue, Box<dyn std::error::Error>> {
        self.create_collection_with_schema(None, false).await
    }

    /// `{base_url}/api/v2/collections/{name}`, with `name` under this harness.
    fn collection_url(&self, name: &str, suffix: &str) -> String {
        format!("{}/api/v2/collections/{name}{suffix}", self.base_url)
    }

    /// List collections via V2 API
    async fn list_collections(
        &self,
        limit: Option<u32>,
        offset: Option<u32>,
        include_stats: Option<bool>,
    ) -> Result<JsonValue, Box<dyn std::error::Error>> {
        let mut params = Vec::new();

        if let Some(l) = limit {
            params.push(format!("limit={}", l));
        }
        if let Some(o) = offset {
            params.push(format!("offset={}", o));
        }
        if let Some(s) = include_stats {
            params.push(format!("include_stats={}", s));
        }

        let mut url = format!("{}/api/v2/collections", self.base_url);
        if !params.is_empty() {
            url = format!("{}?{}", url, params.join("&"));
        }

        self.send_ok("list collections", self.http_client.get(&url))
            .await
    }

    /// Get collection details via V2 API
    async fn get_collection(&self) -> Result<JsonValue, Box<dyn std::error::Error>> {
        let url = self.collection_url(&self.test_collection_name, "");
        self.send_ok("get collection", self.http_client.get(url))
            .await
    }

    /// Insert ProximaRecords via V2 API
    async fn insert_records(
        &self,
        records: Vec<JsonValue>,
        validate_schema: Option<bool>,
    ) -> Result<JsonValue, Box<dyn std::error::Error>> {
        let mut request = json!({
            "records": records
        });

        if let Some(v) = validate_schema {
            request["validate_schema"] = json!(v);
        }

        let url = self.collection_url(&self.test_collection_name, "/records/batch");
        self.send_ok("insert records", self.http_client.post(url).json(&request))
            .await
    }

    /// Search with typed filters via V2 API
    async fn search(
        &self,
        query_vector: Vec<f32>,
        top_k: usize,
        filters: Option<Vec<JsonValue>>,
        include_text: Option<bool>,
        include_vector: Option<bool>,
    ) -> Result<JsonValue, Box<dyn std::error::Error>> {
        let mut request = json!({
            "vector": query_vector,
            "top_k": top_k
        });

        if let Some(f) = filters {
            request["filters"] = json!(f);
        }
        if let Some(t) = include_text {
            request["include_text"] = json!(t);
        }
        if let Some(v) = include_vector {
            request["include_vector"] = json!(v);
        }

        let url = self.collection_url(&self.test_collection_name, "/search");
        self.send_ok("search", self.http_client.post(url).json(&request))
            .await
    }

    /// Get collection details by an arbitrary identifier (name OR UUID).
    async fn get_collection_by(
        &self,
        identifier: &str,
    ) -> Result<(reqwest::StatusCode, JsonValue), Box<dyn std::error::Error>> {
        let response = self
            .http_client
            .get(self.collection_url(identifier, ""))
            .send()
            .await?;
        let status = response.status();
        let body: JsonValue = response.json().await?;
        Ok((status, body))
    }

    /// Insert records targeting an arbitrary identifier (name OR UUID).
    async fn insert_records_to(
        &self,
        identifier: &str,
        records: Vec<JsonValue>,
    ) -> Result<reqwest::StatusCode, Box<dyn std::error::Error>> {
        self.send_status(
            self.http_client
                .post(self.collection_url(identifier, "/records/batch"))
                .json(&json!({ "records": records })),
        )
        .await
    }

    /// Search targeting an arbitrary identifier (name OR UUID).
    async fn search_in(
        &self,
        identifier: &str,
        query_vector: Vec<f32>,
        top_k: usize,
    ) -> Result<reqwest::StatusCode, Box<dyn std::error::Error>> {
        self.send_status(
            self.http_client
                .post(self.collection_url(identifier, "/search"))
                .json(&json!({ "vector": query_vector, "top_k": top_k })),
        )
        .await
    }

    /// Delete a collection via V2 API by an arbitrary identifier (name OR UUID).
    async fn delete_collection_by(
        &self,
        identifier: &str,
    ) -> Result<reqwest::StatusCode, Box<dyn std::error::Error>> {
        self.send_status(self.http_client.delete(self.collection_url(identifier, "")))
            .await
    }

    /// Cleanup: delete the test collection through the V2 API, by the name
    /// the caller addressed it with. (This used to call the v1 route — gone,
    /// answering 404 — and to ignore the result.)
    async fn cleanup(&self) {
        let status = self
            .delete_collection_by(&self.test_collection_name)
            .await
            .expect("delete test collection");
        assert!(
            status.is_success(),
            "deleting {} by name should succeed, got {}",
            self.test_collection_name,
            status
        );
    }
}

/// Generate test records for insertion
fn generate_test_records(count: usize, dimension: usize) -> Vec<JsonValue> {
    (0..count)
        .map(|i| {
            let vector: Vec<f32> = (0..dimension)
                .map(|j| (i * dimension + j) as f32 / (count * dimension) as f32)
                .collect();

            // TD-REC-1: the record contract is {id, vector, props (alias
            // metadata), text_fields} with unknown fields rejected. The old
            // `typed_fields` key was never a contract field — the server
            // silently dropped it, so the filter assertions over `category`
            // were vacuous. The typed values now ride in `props` (merged with
            // the former `metadata` map: both keys in one record is a
            // duplicate-field rejection), making this suite actually
            // exercise persistence + filtering.
            json!({
                "id": format!("record_{}", i),
                "vector": vector,
                "props": {
                    "category": format!("category_{}", i % 3),
                    "price": 10.0 + (i as f64 * 5.0),
                    "in_stock": i % 2 == 0,
                    "quantity": i * 10,
                    "source": "test",
                    "index": i
                }
            })
        })
        .collect()
}

/// Generate test records with text fields
fn generate_test_records_with_text(count: usize, dimension: usize) -> Vec<JsonValue> {
    (0..count)
        .map(|i| {
            let vector: Vec<f32> = (0..dimension)
                .map(|j| (i * dimension + j) as f32 / (count * dimension) as f32)
                .collect();

            json!({
                "id": format!("doc_{}", i),
                "vector": vector,
                "props": {
                    "title": format!("Document Title {}", i),
                    "category": format!("cat_{}", i % 5),
                    "author": format!("author_{}", i % 3)
                },
                "text_fields": [
                    {
                        "name": "description",
                        "content": format!("This is the description for document {}. It contains sample text for testing purposes.", i),
                        "storage_hint": "adaptive"
                    }
                ]
            })
        })
        .collect()
}

// ================================================================================
// COLLECTION CREATION TESTS
// ================================================================================

/// Test: Create collection with basic configuration (no schema)
#[tokio::test]
async fn test_create_collection_basic() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    let result = harness.create_basic_collection().await;
    let response = result.expect("request succeeded");
    println!("Collection created: {:?}", response);

    // Verify response fields
    assert!(
        response.get("collection_id").is_some(),
        "Response should contain collection_id"
    );
    assert!(
        response.get("name").is_some(),
        "Response should contain name"
    );
    assert!(
        response.get("dimension").is_some(),
        "Response should contain dimension"
    );
    assert_eq!(
        response.get("dimension").and_then(|v| v.as_u64()),
        Some(TEST_DIMENSION as u64),
        "Dimension should match"
    );
    assert!(
        response.get("engine").is_some(),
        "Response should contain engine"
    );
    assert!(
        response.get("created_at").is_some(),
        "Response should contain created_at"
    );

    println!("test_create_collection_basic PASSED");

    harness.cleanup().await;
}

/// Regression (#176 follow-up): the v2 `collection_id` identity is the
/// collection's canonical UUID on create/get/list — NOT the request echo —
/// while `name` stays the user-supplied name, and the returned UUID is a valid
/// lookup key on every endpoint (get/insert/search/delete) alongside the name.
#[tokio::test]
async fn test_collection_id_is_canonical_uuid_and_resolves_both_ways() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    let name = harness.test_collection_name.clone();

    // --- CREATE: collection_id must be a UUID (≠ name), name == user name. ---
    let create = harness
        .create_basic_collection()
        .await
        .expect("create collection");
    let uuid = create
        .get("collection_id")
        .and_then(|v| v.as_str())
        .expect("create response has collection_id")
        .to_string();
    assert_ne!(
        uuid, name,
        "create collection_id must be the canonical UUID, not the request name"
    );
    assert!(
        !uuid.is_empty(),
        "create collection_id (UUID) must not be empty"
    );
    assert_eq!(
        create.get("name").and_then(|v| v.as_str()),
        Some(name.as_str()),
        "create name must be the user-supplied name"
    );

    // --- GET by NAME: collection_id is the same UUID, name is the user name. ---
    let (st, by_name) = harness.get_collection_by(&name).await.expect("get by name");
    assert!(st.is_success(), "get by name should succeed, got {}", st);
    assert_eq!(
        by_name.get("collection_id").and_then(|v| v.as_str()),
        Some(uuid.as_str()),
        "get-by-name collection_id must be the canonical UUID"
    );
    assert_eq!(
        by_name.get("name").and_then(|v| v.as_str()),
        Some(name.as_str()),
        "get-by-name name must be the user-supplied name"
    );

    // --- GET by UUID: must succeed and round-trip the same identity. ---
    let (st, by_uuid) = harness.get_collection_by(&uuid).await.expect("get by uuid");
    assert!(st.is_success(), "get by UUID should succeed, got {}", st);
    assert_eq!(
        by_uuid.get("collection_id").and_then(|v| v.as_str()),
        Some(uuid.as_str()),
        "get-by-UUID collection_id must be the canonical UUID"
    );
    assert_eq!(
        by_uuid.get("name").and_then(|v| v.as_str()),
        Some(name.as_str()),
        "get-by-UUID name must be the user-supplied name"
    );

    // --- LIST: our collection appears with UUID collection_id + user name. ---
    let list = harness
        .list_collections(Some(1000), Some(0), Some(false))
        .await
        .expect("list collections");
    let empty = vec![];
    let cols = list
        .get("collections")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let ours = cols
        .iter()
        .find(|c| c.get("name").and_then(|v| v.as_str()) == Some(name.as_str()))
        .expect("listed by user name");
    assert_eq!(
        ours.get("collection_id").and_then(|v| v.as_str()),
        Some(uuid.as_str()),
        "list collection_id must be the canonical UUID"
    );

    // --- INSERT + SEARCH by UUID (the create-returned key) must work. ---
    let records = generate_test_records(3, TEST_DIMENSION as usize);
    let st = harness
        .insert_records_to(&uuid, records)
        .await
        .expect("insert by uuid");
    assert!(
        st.is_success(),
        "insert by the returned UUID should succeed, got {}",
        st
    );
    let st = harness
        .search_in(&uuid, vec![0.1f32; TEST_DIMENSION as usize], 3)
        .await
        .expect("search by uuid");
    assert!(
        st.is_success(),
        "search by the returned UUID should succeed, got {}",
        st
    );

    // --- DELETE by the returned UUID must succeed (the create→delete flow). ---
    // (Post-delete read-visibility is a separate, pre-existing concern — a stale
    // read may briefly return a default stub — so we don't assert a 404 here.)
    let st = harness
        .delete_collection_by(&uuid)
        .await
        .expect("delete by uuid");
    assert!(
        st.is_success(),
        "delete by the returned UUID should succeed, got {}",
        st
    );

    // No `cleanup()` here: the collection is gone — deleted by its id above,
    // which this test asserts — and a second delete answers 404.
    println!("test_collection_id_is_canonical_uuid_and_resolves_both_ways PASSED");
}

/// Test: Create collection with typed schema
#[tokio::test]
async fn test_create_collection_with_schema() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create schema with various column types
    let schema = json!({
        "columns": [
            {"name": "category", "data_type": "text", "indexed": true, "filterable": true},
            {"name": "price", "data_type": "float", "filterable": true},
            {"name": "quantity", "data_type": "integer", "indexed": true},
            {"name": "in_stock", "data_type": "boolean"},
            {"name": "tags", "data_type": "array_text", "nullable": true}
        ],
        "enforcement": "hybrid",
        "allow_additional_fields": true
    });

    let result = harness
        .create_collection_with_schema(Some(schema), true)
        .await;
    let response = result.expect("request succeeded");
    println!("Collection with schema created: {:?}", response);

    assert!(
        response.get("collection_id").is_some(),
        "Response should contain collection_id"
    );
    assert_eq!(
        response
            .get("proxima_record_enabled")
            .and_then(|v| v.as_bool()),
        Some(true),
        "proxima_record_enabled should be true"
    );
    assert!(
        response.get("schema_id").is_some(),
        "Response should contain schema_id for collections with schema"
    );

    println!("test_create_collection_with_schema PASSED");

    harness.cleanup().await;
}

/// Test: Create collection fails with invalid engine
#[tokio::test]
async fn test_create_collection_invalid_engine() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Try to create with invalid engine
    let request = json!({
        "name": format!("{}_invalid", harness.test_collection_name),
        "dimension": TEST_DIMENSION,
        "engine": "invalid_engine"
    });

    let status = harness
        .post_status(format!("{}/api/v2/collections", harness.base_url), &request)
        .await;
    assert!(
        status.as_u16() == 400,
        "Should return 400 Bad Request for invalid engine, got {}",
        status
    );
    // Nothing to clean up: the only collection this test tried to create was
    // rejected.
    println!("test_create_collection_invalid_engine PASSED");
}

/// Test: Create collection fails with zero dimension
#[tokio::test]
async fn test_create_collection_invalid_dimension() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    let request = json!({
        "name": format!("{}_zero_dim", harness.test_collection_name),
        "dimension": 0,
        "engine": "sst"
    });

    let status = harness
        .post_status(format!("{}/api/v2/collections", harness.base_url), &request)
        .await;
    assert!(
        status.as_u16() == 400,
        "Should return 400 Bad Request for zero dimension, got {}",
        status
    );
    // Nothing to clean up: the only collection this test tried to create was
    // rejected.
    println!("test_create_collection_invalid_dimension PASSED");
}

// ================================================================================
// LIST COLLECTIONS TESTS
// ================================================================================

/// Test: List collections with pagination
#[tokio::test]
async fn test_list_collections() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create a test collection first
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let response = harness
        .list_collections(Some(10), Some(0), Some(true))
        .await
        .expect("list collections");
    println!("Collections list: {:?}", response);

    assert!(
        response.get("collections").is_some(),
        "Response should contain collections array"
    );
    assert!(
        response.get("total").is_some(),
        "Response should contain total count"
    );
    assert!(
        response.get("limit").is_some(),
        "Response should contain limit"
    );
    assert!(
        response.get("offset").is_some(),
        "Response should contain offset"
    );
    assert!(
        response.get("has_more").is_some(),
        "Response should contain has_more flag"
    );

    // Verify our collection is in the list
    let empty_vec = vec![];
    let collections = response
        .get("collections")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_vec);

    let our_collection = collections
        .iter()
        .find(|c| c.get("name").and_then(|v| v.as_str()) == Some(&harness.test_collection_name));

    assert!(
        our_collection.is_some(),
        "Created collection should be in the list (matched by user-supplied name, not UUID id)"
    );

    // Regression (list_collections name vs UUID): the summary `name`
    // MUST be the user-supplied collection name, not the UUID id.
    let coll = our_collection.unwrap();
    let listed_name = coll.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let listed_id = coll
        .get("collection_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert_eq!(
        listed_name, harness.test_collection_name,
        "Listed name should equal the user-supplied name, got '{}'",
        listed_name
    );
    assert_ne!(
        listed_name, listed_id,
        "Listed name must not be the UUID collection_id ('{}')",
        listed_id
    );

    println!("test_list_collections PASSED");

    harness.cleanup().await;
}

/// Test: List collections with stats included
#[tokio::test]
async fn test_list_collections_with_stats() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection and insert some records
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let records = generate_test_records(5, TEST_DIMENSION as usize);
    harness
        .insert_records(records, None)
        .await
        .expect("insert records");

    let response = harness
        .list_collections(None, None, Some(true))
        .await
        .expect("list collections with stats");
    let empty_vec = vec![];
    let collections = response
        .get("collections")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_vec);

    // Find our collection
    let our_collection = collections
        .iter()
        .find(|c| c.get("name").and_then(|v| v.as_str()) == Some(&harness.test_collection_name));

    // When include_stats is true, record_count should be present. (This used
    // to sit in `if let Some(coll)`, which asserted nothing when the
    // collection was missing from the list.)
    let coll = our_collection.expect("created collection is listed");
    assert!(
        coll.get("record_count").is_some(),
        "Collection should have record_count when include_stats=true"
    );

    println!("test_list_collections_with_stats PASSED");

    harness.cleanup().await;
}

// ================================================================================
// GET COLLECTION DETAILS TESTS
// ================================================================================

/// Test: Get collection details
#[tokio::test]
async fn test_get_collection_details() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let response = harness.get_collection().await.expect("get collection");
    println!("Collection details: {:?}", response);

    assert!(
        response.get("collection_id").is_some(),
        "Response should contain collection_id"
    );
    assert!(
        response.get("name").is_some(),
        "Response should contain name"
    );
    // Regression (get_collection name vs UUID): `name` must be the
    // user-supplied collection name, not the UUID id.
    assert_eq!(
        response.get("name").and_then(|v| v.as_str()),
        Some(harness.test_collection_name.as_str()),
        "Get should return the user-supplied name, not the UUID id"
    );
    assert!(
        response.get("dimension").is_some(),
        "Response should contain dimension"
    );
    assert!(
        response.get("engine").is_some(),
        "Response should contain engine"
    );
    assert!(
        response.get("distance_metric").is_some(),
        "Response should contain distance_metric"
    );
    assert!(
        response.get("stats").is_some(),
        "Response should contain stats"
    );

    println!("test_get_collection_details PASSED");

    harness.cleanup().await;
}

/// Test: Get non-existent collection returns 404
#[tokio::test]
async fn test_get_collection_not_found() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Try to get non-existent collection
    let status = harness
        .send_status(
            harness
                .http_client
                .get(harness.collection_url("nonexistent_collection_xyz_123", "")),
        )
        .await
        .expect("request sent");
    assert!(
        status.as_u16() == 404,
        "Should return 404 for non-existent collection, got {}",
        status
    );
    println!("test_get_collection_not_found PASSED");
}

// ================================================================================
// INSERT RECORDS TESTS
// ================================================================================

/// Test: Insert ProximaRecords batch
#[tokio::test]
async fn test_insert_records_batch() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    // Insert records
    let records = generate_test_records(10, TEST_DIMENSION as usize);
    let result = harness.insert_records(records, Some(true)).await;
    let response = result.expect("request succeeded");
    println!("Insert response: {:?}", response);

    assert!(
        response.get("inserted_count").is_some(),
        "Response should contain inserted_count"
    );
    assert!(
        response.get("inserted_ids").is_some(),
        "Response should contain inserted_ids"
    );

    let inserted_count = response
        .get("inserted_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    assert_eq!(inserted_count, 10, "Should have inserted 10 records");

    let inserted_ids = response
        .get("inserted_ids")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    assert_eq!(inserted_ids, 10, "Should have 10 inserted IDs");

    println!("test_insert_records_batch PASSED");

    harness.cleanup().await;
}

/// Test: Insert records with text fields
#[tokio::test]
async fn test_insert_records_with_text_fields() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection with ProximaRecord enabled
    harness
        .create_collection_with_schema(None, true)
        .await
        .expect("create collection");

    // Insert records with text fields
    let records = generate_test_records_with_text(5, TEST_DIMENSION as usize);
    let result = harness.insert_records(records, None).await;
    let response = result.expect("request succeeded");
    println!("Insert with text fields response: {:?}", response);

    let inserted_count = response
        .get("inserted_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    assert_eq!(inserted_count, 5, "Should have inserted 5 records");

    println!("test_insert_records_with_text_fields PASSED");

    harness.cleanup().await;
}

/// The server stores the properties the client sent and adds none of its own,
/// whatever the text is. It used to derive `proximadb.pseudo_query` from fields
/// such as `content` and cut it at byte 512, which is inside a character here:
/// every `あ` is three bytes.
#[tokio::test]
async fn test_insert_long_multibyte_content_adds_no_derived_properties() {
    let harness = V2ApiTestHarness::new().await.expect("server");
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let content = "あ".repeat(300);
    let vector = vec![0.5_f32; TEST_DIMENSION as usize];
    harness
        .send_ok(
            "insert a long multibyte content",
            harness
                .http_client
                .post(harness.collection_url(&harness.test_collection_name, "/records/batch"))
                .json(&json!({
                    "records": [{
                        "id": "multibyte",
                        "vector": vector.clone(),
                        "props": { "content": content }
                    }]
                })),
        )
        .await
        .expect("insert");

    let found = harness
        .search_after_write(vector, 1, None, None, None)
        .await;
    let body = found.to_string();
    assert!(
        body.contains(&content),
        "the content must come back whole: {body}"
    );
    assert!(
        !body.contains("pseudo_query"),
        "the server must not add properties the client did not send: {body}"
    );

    harness.cleanup().await;
}

/// Test: Insert fails with empty vector
#[tokio::test]
async fn test_insert_records_empty_vector() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    // Try to insert record with empty vector
    let records = vec![json!({
        "id": "empty_vec_record",
        "vector": [],
        "props": {
            "test": "value"
        }
    })];

    // Two answers are right: 200 with the record reported failed, or a 4xx
    // that rejects the batch. Anything else is a defect. (Both arms used to
    // pass, whatever the status.)
    let url = harness.collection_url(&harness.test_collection_name, "/records/batch");
    let response = harness
        .http_client
        .post(url)
        .json(&json!({ "records": records }))
        .send()
        .await
        .expect("request sent");
    let status = response.status();
    let body: JsonValue = response.json().await.expect("JSON body");
    if status.is_success() {
        let failed_count = body
            .get("failed_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        assert!(
            failed_count > 0,
            "Should report failed count for empty vector: {body}"
        );
        let errors = body
            .get("errors")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        assert!(errors > 0, "Should report error for empty vector: {body}");
    } else {
        assert!(
            status.is_client_error(),
            "an empty vector is the client's error: a 200 that reports the record failed, or a 4xx; got {status}: {body}"
        );
    }
    println!("test_insert_records_empty_vector PASSED ({status})");

    harness.cleanup().await;
}

/// Test: Insert fails with no records
#[tokio::test]
async fn test_insert_records_empty_batch() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    // Try to insert empty batch
    let request = json!({
        "records": []
    });

    let url = harness.collection_url(&harness.test_collection_name, "/records/batch");
    let status = harness.post_status(url, &request).await;
    assert!(
        status.as_u16() == 400,
        "Should return 400 for empty batch, got {}",
        status
    );
    println!("test_insert_records_empty_batch PASSED");

    harness.cleanup().await;
}

// ================================================================================
// SEARCH TESTS
// ================================================================================

/// Test: Basic vector search
#[tokio::test]
async fn test_search_basic() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection and insert records
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let records = generate_test_records(20, TEST_DIMENSION as usize);
    harness
        .insert_records(records, None)
        .await
        .expect("insert records");

    // Search.
    let query_vector: Vec<f32> = (0..TEST_DIMENSION as usize)
        .map(|j| 0.5 + (j as f32 * 0.001))
        .collect();

    let response = harness
        .search_after_write(query_vector, 10, None, None, None)
        .await;
    println!("Search response: {:?}", response);

    assert!(
        response.get("results").is_some(),
        "Response should contain results"
    );
    assert!(
        response.get("latency_ms").is_some(),
        "Response should contain latency_ms"
    );
    assert!(
        response.get("request_id").is_some(),
        "Response should contain request_id"
    );

    let results = response
        .get("results")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    assert!(results > 0, "Should return some results");
    assert!(results <= 10, "Should respect top_k limit");

    println!("test_search_basic PASSED");

    harness.cleanup().await;
}

/// Test: Search with typed equality filter
#[tokio::test]
async fn test_search_with_eq_filter() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create and populate collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let records = generate_test_records(30, TEST_DIMENSION as usize);
    harness
        .insert_records(records, None)
        .await
        .expect("insert records");

    // Search with equality filter.
    let query_vector: Vec<f32> = vec![0.5; TEST_DIMENSION as usize];
    let filters = vec![json!({
        "field": "category",
        "op": "eq",
        "value": "category_0"
    })];

    let response = harness
        .search_after_write(query_vector, 10, Some(filters), None, None)
        .await;
    println!("Search with filter response: {:?}", response);

    let results = response
        .get("results")
        .and_then(|v| v.as_array())
        .expect("search response has a results array");
    assert!(
        !results.is_empty(),
        "10 of the 30 records carry category_0; the filtered search must return some"
    );

    // Every result carries category_0. A search result hands `props` back as
    // TYPED values (`{"type": …, "value": …}`); this used to read the value as
    // a plain string, never found one, and so skipped its own assertion for
    // every result.
    for result in results {
        let category = result
            .get("props")
            .and_then(|props| props.get("category"))
            .expect("result carries props.category");
        assert_eq!(
            category.get("type").and_then(|t| t.as_str()),
            Some("string"),
            "props.category comes back typed: {category}"
        );
        assert_eq!(
            category.get("value").and_then(|v| v.as_str()),
            Some("category_0"),
            "Filtered results should only have category_0"
        );
    }

    println!("test_search_with_eq_filter PASSED");

    harness.cleanup().await;
}

/// Test: Search with range filter
#[tokio::test]
async fn test_search_with_range_filter() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create and populate collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let records = generate_test_records(20, TEST_DIMENSION as usize);
    harness
        .insert_records(records, None)
        .await
        .expect("insert records");

    // Search with range filter (price < 50).
    let query_vector: Vec<f32> = vec![0.5; TEST_DIMENSION as usize];
    let filters = vec![json!({
        "field": "price",
        "op": "lt",
        "value": 50.0
    })];

    let response = harness
        .search_after_write(query_vector, 10, Some(filters), None, None)
        .await;
    println!("Search with range filter response: {:?}", response);

    // The filter bounds the results; it is not merely accepted. (This used to
    // assert only that a `results` key exists.)
    let results = response
        .get("results")
        .and_then(|v| v.as_array())
        .expect("search response has a results array");
    for result in results {
        let price = result
            .get("props")
            .and_then(|props| props.get("price"))
            .expect("result carries props.price");
        let value = price
            .get("value")
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| panic!("props.price is a number: {price}"));
        assert!(
            value < 50.0,
            "the range filter `price < 50` must bound the results, got {value}: {result}"
        );
    }

    println!("test_search_with_range_filter PASSED");

    harness.cleanup().await;
}

/// Test: Search with include_vector option
#[tokio::test]
async fn test_search_include_vector() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create and populate collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let records = generate_test_records(10, TEST_DIMENSION as usize);
    harness
        .insert_records(records, None)
        .await
        .expect("insert records");

    // Search with include_vector = true.
    let query_vector: Vec<f32> = vec![0.5; TEST_DIMENSION as usize];
    let response = harness
        .search_after_write(query_vector, 5, None, None, Some(true))
        .await;
    println!("Search with include_vector response: {:?}", response);

    // Every result carries its vector (the request asked for it), at the
    // collection's dimension. This used to loop with `if let` on both, so a
    // result without a vector — the thing the option is for — passed.
    let results = response
        .get("results")
        .and_then(|v| v.as_array())
        .expect("search response has a results array");
    assert!(
        !results.is_empty(),
        "10 records inserted; search must return some"
    );
    for result in results {
        let vector = result
            .get("vector")
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("include_vector=true: result {result} carries no vector"));
        assert_eq!(
            vector.len(),
            TEST_DIMENSION as usize,
            "Vector should have correct dimension"
        );
    }

    println!("test_search_include_vector PASSED");

    harness.cleanup().await;
}

/// Test: Search fails with empty vector
#[tokio::test]
async fn test_search_empty_vector() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    // Search with empty vector
    let request = json!({
        "vector": [],
        "top_k": 10
    });

    let url = harness.collection_url(&harness.test_collection_name, "/search");
    let status = harness.post_status(url, &request).await;
    assert!(
        status.as_u16() == 400,
        "Should return 400 for empty query vector, got {}",
        status
    );
    println!("test_search_empty_vector PASSED");

    harness.cleanup().await;
}

/// Test: Search fails with invalid filter operator
#[tokio::test]
async fn test_search_invalid_filter_operator() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    // Search with invalid filter operator
    let query_vector: Vec<f32> = vec![0.5; TEST_DIMENSION as usize];
    let request = json!({
        "vector": query_vector,
        "top_k": 10,
        "filters": [
            {"field": "category", "op": "invalid_op", "value": "test"}
        ]
    });

    let url = harness.collection_url(&harness.test_collection_name, "/search");
    let status = harness.post_status(url, &request).await;
    assert!(
        status.as_u16() == 400,
        "Should return 400 for invalid filter operator, got {}",
        status
    );
    println!("test_search_invalid_filter_operator PASSED");

    harness.cleanup().await;
}

/// Test: Search fails with between filter missing value_upper
#[tokio::test]
async fn test_search_between_filter_missing_upper() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Create collection
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    // Search with "between" filter but missing value_upper
    let query_vector: Vec<f32> = vec![0.5; TEST_DIMENSION as usize];
    let request = json!({
        "vector": query_vector,
        "top_k": 10,
        "filters": [
            {"field": "price", "op": "between", "value": 10}
        ]
    });

    let url = harness.collection_url(&harness.test_collection_name, "/search");
    let status = harness.post_status(url, &request).await;
    assert!(
        status.as_u16() == 400,
        "Should return 400 for between filter missing value_upper, got {}",
        status
    );
    println!("test_search_between_filter_missing_upper PASSED");

    harness.cleanup().await;
}

/// Test: a search body with a key the route does not declare is refused.
///
/// The route ignored unknown keys, so a client that sent `filter` in place of
/// `filters` (the Node and Rust SDKs did) got unfiltered rows and no error.
#[tokio::test]
async fn test_search_refuses_an_undeclared_key() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");
    harness
        .create_basic_collection()
        .await
        .expect("create collection");

    let query_vector: Vec<f32> = vec![0.5; TEST_DIMENSION as usize];
    let url = harness.collection_url(&harness.test_collection_name, "/search");

    for key in [
        "filter",
        "search_mode",
        "include_vectors",
        "include_metadata",
        "timeout_ms",
        "search_optimization",
    ] {
        let mut request = json!({ "vector": query_vector, "top_k": 10 });
        request[key] = json!("x");
        let response = harness
            .http_client
            .post(url.clone())
            .json(&request)
            .send()
            .await
            .expect("send search");
        let status = response.status();
        let body = response.text().await.expect("body");
        assert_eq!(
            status.as_u16(),
            400,
            "`{key}` must be refused with 400, got {status}: {body}"
        );
        let parsed: JsonValue = serde_json::from_str(&body)
            .unwrap_or_else(|e| panic!("400 body is JSON ({e}): {body}"));
        let message = parsed["error"]["message"].as_str().unwrap_or_default();
        // The whole phrase, not the bare key: the list of expected keys that
        // follows contains `filters`, which a search for `filter` would match.
        assert!(
            message.contains(&format!("unknown field `{key}`")),
            "the error must name `{key}` as the unknown field: {body}"
        );
    }

    // The declared keys are still accepted together.
    let request = json!({
        "vector": query_vector,
        "top_k": 10,
        "shortlist_multiplier": 2,
        "nprobe": 4,
        "filters": [
            {"field": "category", "op": "eq", "value": "test"},
            {"field": "rank", "op": "between", "value": 0, "value_upper": 10}
        ],
        "include_text": true,
        "include_vector": true,
        "debug": true
    });
    let status = harness.post_status(url, &request).await;
    assert_eq!(
        status.as_u16(),
        200,
        "every declared key together: {status}"
    );

    harness.cleanup().await;
}

// ================================================================================
// END-TO-END WORKFLOW TEST
// ================================================================================

/// Test: Complete workflow - create, insert, search
///
/// Every step asserts. Until TD-LANECOV-1 this test printed what each step
/// returned and asserted nothing, so it passed whatever the server did.
#[tokio::test]
async fn test_complete_workflow() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");

    // Step 1: Create collection with schema
    let schema = json!({
        "columns": [
            {"name": "title", "data_type": "text", "indexed": true},
            {"name": "category", "data_type": "text", "filterable": true},
            {"name": "price", "data_type": "float", "filterable": true}
        ],
        "enforcement": "hybrid"
    });
    let created = harness
        .create_collection_with_schema(Some(schema), true)
        .await
        .expect("create collection with schema");
    let collection_id = created
        .get("collection_id")
        .and_then(|v| v.as_str())
        .filter(|id| !id.is_empty())
        .expect("create returns the collection id");
    println!("  Collection created: {collection_id}");

    // Step 2: Insert records
    let records = generate_test_records_with_text(15, TEST_DIMENSION as usize);
    let inserted = harness
        .insert_records(records, None)
        .await
        .expect("insert records");
    let count = inserted
        .get("inserted_count")
        .and_then(|v| v.as_u64())
        .expect("insert response carries inserted_count");
    assert_eq!(count, 15, "all 15 records are inserted");

    // Step 3: Get collection details
    let details = harness.get_collection().await.expect("get collection");
    assert_eq!(
        details.get("name").and_then(|v| v.as_str()),
        Some(harness.test_collection_name.as_str()),
        "get finds the collection by the name it was created with"
    );
    assert!(details.get("stats").is_some(), "get returns stats");

    // Step 4: Search without filters.
    let query_vector: Vec<f32> = vec![0.5; TEST_DIMENSION as usize];
    let response = harness
        .search_after_write(query_vector.clone(), 5, None, None, None)
        .await;
    let results = response
        .get("results")
        .and_then(|v| v.as_array())
        .expect("search response has a results array");
    println!("  Found {} results", results.len());
    assert!(
        results.len() <= 5,
        "top_k=5 bounds the unfiltered search, got {}",
        results.len()
    );

    // Step 5: Search with filter
    let filters = vec![json!({
        "field": "category",
        "op": "eq",
        "value": "cat_0"
    })];
    let response = harness
        .search(query_vector, 10, Some(filters), None, Some(true))
        .await
        .expect("filtered search");
    let filtered = response
        .get("results")
        .and_then(|v| v.as_array())
        .expect("filtered search response has a results array");
    println!("  Found {} filtered results", filtered.len());
    // `generate_test_records_with_text` sets category = `cat_{i % 5}`.
    assert!(
        !filtered.is_empty(),
        "3 of the 15 records are cat_0; the filtered search returns some"
    );
    for result in filtered {
        let category = result
            .get("props")
            .and_then(|props| props.get("category"))
            .expect("result carries props.category");
        assert_eq!(
            category.get("value").and_then(|v| v.as_str()),
            Some("cat_0"),
            "the filtered search returns only cat_0: {result}"
        );
    }

    // Step 6: List collections
    let list = harness
        .list_collections(Some(5), None, Some(true))
        .await
        .expect("list collections");
    let listed = list
        .get("collections")
        .and_then(|v| v.as_array())
        .expect("list response has a collections array");
    let ours = listed
        .iter()
        .find(|c| {
            c.get("name").and_then(|v| v.as_str()) == Some(harness.test_collection_name.as_str())
        })
        .expect("the created collection is listed");
    assert_eq!(
        ours.get("collection_id").and_then(|v| v.as_str()),
        Some(collection_id),
        "listed under the id create returned"
    );
    let total = list
        .get("total")
        .and_then(|v| v.as_u64())
        .expect("list response carries total");
    println!("  Found {total} total collections");
    assert!(total >= 1, "at least the collection this test created");

    // Cleanup
    harness.cleanup().await;

    println!("\ntest_complete_workflow PASSED");
}

// ================================================================================
// SUMMARY TEST
// ================================================================================

/// Summary test: prints what this suite covers and asserts the one thing it
/// used to only print — that the server the suite talks to answers.
#[tokio::test]
async fn test_v2_api_summary() {
    let separator = "=".repeat(70);
    println!("\n");
    println!("{}", separator);
    println!("V2 REST API INTEGRATION TEST SUITE");
    println!("{}", separator);
    println!("\nThis test suite verifies the ProximaDB V2 REST API endpoints:");
    println!("  - POST /api/v2/collections - Create collection with schema");
    println!("  - GET /api/v2/collections - List collections");
    println!("  - GET /api/v2/collections/{{id}} - Get collection details");
    println!("  - POST /api/v2/collections/{{id}}/records/batch - Insert ProximaRecords");
    println!("  - POST /api/v2/collections/{{id}}/search - Search with typed filters");
    println!("\nEvery test boots its own in-process server; run with:");
    println!("  cargo nextest run -p proximadb --test api_v2_integration_test");
    println!("{}", separator);

    let harness = V2ApiTestHarness::new().await.expect("in-process server");
    let health = harness
        .http_client
        .get(format!("{}/health", harness.base_url))
        .send()
        .await
        .expect("GET /health");
    println!(
        "\nServer Status ({}): HTTP {}",
        harness.base_url,
        health.status()
    );
    assert!(
        health.status().is_success(),
        "the in-process server answers /health, got {}",
        health.status()
    );
}

async fn post_typed_float_record(
    harness: &V2ApiTestHarness,
    batch_url: &str,
    record_id: &str,
    type_name: &str,
    val: JsonValue,
    vector: &[f32],
) -> (reqwest::StatusCode, String) {
    let resp = harness
        .http_client
        .post(batch_url)
        .json(&json!({
            "records": [{
                "id": record_id,
                "vector": vector,
                "props": {
                    "metric": { "type": type_name, "value": val }
                }
            }],
            "upsert": true
        }))
        .send()
        .await
        .expect("post typed float");
    let status = resp.status();
    let body = resp.text().await.expect("body");
    (status, body)
}

/// TD-RESTV2-1: typed `float32` and `float16` property values on
/// `POST /api/v2/collections/{id}/records/batch` must be range-checked and
/// reject overflow or non-zero underflow with HTTP 400 without storing
/// anything, while accepting in-range finite values and 0.0.
#[tokio::test]
async fn td_restv2_1_typed_float_values_are_range_checked() {
    let harness = V2ApiTestHarness::new().await.expect("in-process server");
    let _created = harness
        .create_collection_with_schema(None, true)
        .await
        .expect("create collection");
    let batch_url = harness.collection_url(&harness.test_collection_name, "/records/batch");
    let vec_4 = vec![0.25_f32; TEST_DIMENSION as usize];

    // Out-of-range float32 and float16 values must return HTTP 400 and store nothing.
    let invalid_cases = [
        ("bad_f32_overflow", "float32", json!(1e300_f64)),
        ("bad_f32_underflow", "float32", json!(1e-50_f64)),
        ("bad_f16_overflow", "float16", json!(1e5_f64)),
        ("bad_f16_underflow", "float16", json!(1e-10_f64)),
    ];
    for (record_id, type_name, val) in invalid_cases {
        let (status, body) = post_typed_float_record(
            &harness,
            &batch_url,
            record_id,
            type_name,
            val.clone(),
            &vec_4,
        )
        .await;
        assert_eq!(
            status,
            reqwest::StatusCode::BAD_REQUEST,
            "{record_id} ({type_name} {val}) must answer 400, got {status}: {body}"
        );
        assert!(
            body.contains(&format!("{type_name} out of range")),
            "{record_id} error body must explain range error, got: {body}"
        );
        // Confirm nothing was stored.
        let get_url = harness.collection_url(
            &harness.test_collection_name,
            &format!("/records/{record_id}"),
        );
        let get_resp = harness
            .http_client
            .get(&get_url)
            .send()
            .await
            .expect("get rejected record");
        assert_eq!(
            get_resp.status(),
            reqwest::StatusCode::NOT_FOUND,
            "rejected record {record_id} must not be stored, got {}",
            get_resp.status()
        );
    }

    // Valid in-range float32 and float16 values (including 0.0) must return HTTP 200
    // and read back faithfully.
    let valid_cases = [
        ("ok_f32_small", "float32", 1e-30_f64, false),
        ("ok_f32_zero", "float32", 0.0_f64, true),
        ("ok_f16_normal", "float16", 1.5_f64, false),
        ("ok_f16_zero", "float16", 0.0_f64, true),
    ];
    for (record_id, type_name, val, expect_zero) in valid_cases {
        let (status, body) = post_typed_float_record(
            &harness,
            &batch_url,
            record_id,
            type_name,
            json!(val),
            &vec_4,
        )
        .await;
        assert!(
            status.is_success(),
            "{record_id} ({type_name} {val}) must answer 200, got {status}: {body}"
        );
        let get_url = harness.collection_url(
            &harness.test_collection_name,
            &format!("/records/{record_id}"),
        );
        let get_resp = harness
            .http_client
            .get(&get_url)
            .send()
            .await
            .expect("get valid record");
        let get_status = get_resp.status();
        let get_text = get_resp.text().await.expect("get body");
        assert!(
            get_status.is_success(),
            "GET {record_id}: {get_status} {get_text}"
        );
        let get_json: JsonValue = serde_json::from_str(&get_text).expect("get json");
        let metric = get_json
            .pointer("/record/props/metric")
            .or_else(|| get_json.pointer("/props/metric"))
            .unwrap_or_else(|| panic!("missing props.metric in {get_json}"));
        let read_val = metric
            .get("value")
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| panic!("metric.value must be finite JSON number in {get_json}"));
        assert!(
            read_val.is_finite(),
            "{record_id} must read back finite: {read_val}"
        );
        if expect_zero {
            assert_eq!(read_val, 0.0, "{record_id} must read back 0.0");
        } else {
            assert!(
                read_val != 0.0,
                "{record_id} must read back finite non-zero, got {read_val} ({get_json})"
            );
        }
    }

    harness.cleanup().await;
}
