//! Search operations and fluent query builder for ProximaDB
//!
//! This module provides the `SearchBuilder` for building and executing
//! vector similarity searches with filtering and configuration options.
//!
//! # Examples
//!
//! ```rust,ignore
//! use proximadb_sdk::{ProximaClient, FilterBuilder};
//!
//! let client = ProximaClient::connect("http://localhost:5678")?;
//!
//! // Basic search
//! let results = client.collection("products")
//!     .search()
//!     .vector(&query)
//!     .top_k(10)
//!     .execute()
//!     .await?;
//!
//! // Search with a filter on one field
//! let results = client.collection("products")
//!     .search()
//!     .vector(&query)
//!     .top_k(10)
//!     .filter_eq("category", "electronics")
//!     .execute()
//!     .await?;
//!
//! // Search with fluent filter builder
//! let filter = FilterBuilder::new()
//!     .eq("category", "electronics")
//!     .gte("price", 100)
//!     .lte("price", 500)
//!     .build();
//!
//! let results = client.collection("products")
//!     .search()
//!     .vector(&query)
//!     .top_k(10)
//!     .with_filter(filter)
//!     .execute()
//!     .await?;
//!
//! // Search with inline filter methods
//! let results = client.collection("products")
//!     .search()
//!     .vector(&query)
//!     .top_k(10)
//!     .filter_eq("category", "electronics")
//!     .filter_range("price", 100, 500)
//!     .execute()
//!     .await?;
//! ```

use crate::error::{ProximaError, Result, SearchError};
use crate::filter::{Filter, FilterBuilder, TypedFilter};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Search mode. Over REST only an explicit `nprobe` reaches the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchMode {
    /// Sends nothing: the search route has no key for it.
    #[default]
    Exact,
    /// Sends `nprobe` when one is given, and nothing otherwise.
    Approximate {
        /// Number of partitions to probe (None = auto)
        nprobe: Option<usize>,
    },
    /// Sends nothing: the search route has no threshold key.
    Adaptive {
        /// Threshold for switching to approximate
        threshold: usize,
    },
}

impl SearchMode {
    /// Convert to string representation for API
    pub fn as_str(&self) -> String {
        match self {
            SearchMode::Exact => "exact".to_string(),
            SearchMode::Approximate { nprobe: None } => "approximate".to_string(),
            SearchMode::Approximate { nprobe: Some(n) } => format!("approximate:{n}"),
            SearchMode::Adaptive { threshold } => format!("adaptive:{threshold}"),
        }
    }
}

/// Builder for search queries
///
/// # Example
///
/// ```rust,ignore
/// let results = client.collection("embeddings")
///     .search()
///     .vector(&query_embedding)
///     .top_k(10)
///     .filter_eq("category", "tech")
///     .mode(SearchMode::Approximate { nprobe: Some(5) })
///     .execute()
///     .await?;
///
/// for result in results {
///     println!("ID: {}, Score: {}", result.id, result.score);
/// }
/// ```
pub struct SearchBuilder<'a> {
    #[cfg(feature = "client")]
    client: Option<&'a crate::client::ProximaClient>,
    collection: String,
    vector: Option<Vec<f32>>,
    top_k: usize,
    filter: Option<String>,
    prebuilt_filter: Option<Filter>,
    filter_builder: Option<FilterBuilder>,
    mode: SearchMode,
    include_vectors: bool,
    min_score: Option<f32>,
}

impl<'a> SearchBuilder<'a> {
    /// Create a new search builder (client mode)
    #[cfg(feature = "client")]
    pub fn new_client(client: &'a crate::client::ProximaClient, collection: &str) -> Self {
        Self {
            client: Some(client),
            collection: collection.to_string(),
            vector: None,
            top_k: 10,
            filter: None,
            prebuilt_filter: None,
            filter_builder: None,
            mode: SearchMode::default(),
            include_vectors: false,
            min_score: None,
        }
    }

    /// Set the query vector
    pub fn vector(mut self, vector: &[f32]) -> Self {
        self.vector = Some(vector.to_vec());
        self
    }

    /// Set the query vector from owned Vec
    pub fn vector_owned(mut self, vector: Vec<f32>) -> Self {
        self.vector = Some(vector);
        self
    }

    /// Set the number of results to return
    pub fn top_k(mut self, k: usize) -> Self {
        self.top_k = k;
        self
    }

    /// Alias for top_k
    pub fn limit(self, k: usize) -> Self {
        self.top_k(k)
    }

    /// Set a filter expression string.
    ///
    /// The REST search route takes a typed list of conditions and cannot take
    /// an expression string, so [`execute`](Self::execute) refuses a search
    /// that carries one with `InvalidFilter` instead of sending it without
    /// the filter. Use the typed methods (`filter_eq`, `filter_gte`,
    /// `filter_range`, `filter_in`, …) or [`with_filter`](Self::with_filter).
    pub fn filter(mut self, filter: impl Into<String>) -> Self {
        self.filter = Some(filter.into());
        self
    }

    /// Set the search mode
    pub fn mode(mut self, mode: SearchMode) -> Self {
        self.mode = mode;
        self
    }

    /// Kept for source compatibility: the search route has no key for it,
    /// so this sends nothing.
    pub fn exact(mut self) -> Self {
        self.mode = SearchMode::Exact;
        self
    }

    /// Kept for source compatibility: without an `nprobe` it sends nothing.
    pub fn approximate(mut self) -> Self {
        self.mode = SearchMode::Approximate { nprobe: None };
        self
    }

    /// Send `nprobe`: the number of coarse-index cells the search reads.
    pub fn approximate_with_nprobe(mut self, nprobe: usize) -> Self {
        self.mode = SearchMode::Approximate {
            nprobe: Some(nprobe),
        };
        self
    }

    /// Kept for source compatibility: the search route has no threshold
    /// key, so this sends nothing.
    pub fn adaptive(mut self, threshold: usize) -> Self {
        self.mode = SearchMode::Adaptive { threshold };
        self
    }

    /// Include vectors in results
    pub fn include_vectors(mut self, include: bool) -> Self {
        self.include_vectors = include;
        self
    }

    /// The search route always returns a result's fields and has no parameter
    /// to leave them out. Kept for source compatibility; it sends nothing.
    pub fn include_metadata(self, _include: bool) -> Self {
        self
    }

    /// Set minimum score threshold
    pub fn min_score(mut self, score: f32) -> Self {
        self.min_score = Some(score);
        self
    }

    /// The search route has no per-request timeout parameter; the client's
    /// own request timeout applies. Kept for source compatibility; it sends
    /// nothing.
    pub fn timeout_ms(self, _timeout: u64) -> Self {
        self
    }

    /// See [`SearchBuilder::timeout_ms`].
    pub fn timeout_secs(self, _secs: u64) -> Self {
        self
    }

    /// Apply a pre-built filter
    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.prebuilt_filter = Some(filter);
        self
    }

    /// Add an equality filter condition
    pub fn filter_eq(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).eq(field, value);
        }
        self
    }

    /// Add a not-equal filter condition
    pub fn filter_ne(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).ne(field, value);
        }
        self
    }

    /// Add a greater-than filter condition
    pub fn filter_gt(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).gt(field, value);
        }
        self
    }

    /// Add a greater-than-or-equal filter condition
    pub fn filter_gte(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).gte(field, value);
        }
        self
    }

    /// Add a less-than filter condition
    pub fn filter_lt(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).lt(field, value);
        }
        self
    }

    /// Add a less-than-or-equal filter condition
    pub fn filter_lte(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).lte(field, value);
        }
        self
    }

    /// Add a range filter condition (inclusive)
    pub fn filter_range<V: Into<Value> + Clone>(
        mut self,
        field: impl Into<String>,
        min: V,
        max: V,
    ) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).range(field, min, max);
        }
        self
    }

    /// Add an IN filter condition
    pub fn filter_in<V: Into<Value>>(mut self, field: impl Into<String>, values: Vec<V>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).in_list(field, values);
        }
        self
    }

    /// Add a contains filter condition
    pub fn filter_contains(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).contains(field, value);
        }
        self
    }

    /// Add an exists filter condition. The REST search route has no such
    /// operator: `execute` refuses a search that carries one.
    pub fn filter_exists(mut self, field: impl Into<String>) -> Self {
        self.ensure_filter_builder();
        if let Some(ref mut fb) = self.filter_builder {
            *fb = std::mem::take(fb).exists(field);
        }
        self
    }

    /// Helper to ensure filter builder exists
    fn ensure_filter_builder(&mut self) {
        if self.filter_builder.is_none() {
            self.filter_builder = Some(FilterBuilder::new());
        }
    }

    /// Lower the filter to the search route's typed list.
    ///
    /// An expression string set through [`SearchBuilder::filter`] has no route
    /// parameter, and neither has a filter the list cannot express; both are an
    /// error, because a search sent without them returns unfiltered rows.
    fn build_filters(&self) -> Result<Option<Vec<TypedFilter>>> {
        if self.filter.is_some() {
            return Err(ProximaError::Search(SearchError::InvalidFilter {
                reason: "expression strings are not supported by the REST search route; \
                         use the filter_eq/filter_gt/... methods"
                    .to_string(),
            }));
        }
        let invalid = |reason| ProximaError::Search(SearchError::InvalidFilter { reason });
        let mut filters = Vec::new();
        if let Some(ref filter) = self.prebuilt_filter {
            filters.extend(filter.to_typed_filters().map_err(invalid)?);
        }
        if let Some(ref fb) = self.filter_builder {
            filters.extend(fb.clone().build().to_typed_filters().map_err(invalid)?);
        }
        Ok((!filters.is_empty()).then_some(filters))
    }

    /// Validate the builder and produce the request body.
    fn into_request(self) -> Result<SearchRequest> {
        let filters = self.build_filters()?;

        let vector = self.vector.ok_or_else(|| {
            ProximaError::Search(SearchError::InvalidFilter {
                reason: "query vector is required".to_string(),
            })
        })?;

        if self.top_k == 0 || self.top_k > 10000 {
            return Err(ProximaError::Search(SearchError::InvalidTopK {
                value: self.top_k,
                max: 10000,
            }));
        }

        // The route has one mode parameter: `nprobe`, which selects the
        // approximate cascade with that many cells. Every other mode is the
        // server's choice.
        let nprobe = match self.mode {
            SearchMode::Approximate { nprobe: Some(n) } => Some(n),
            _ => None,
        };

        Ok(SearchRequest {
            collection: self.collection,
            vector,
            top_k: self.top_k,
            filters,
            nprobe,
            include_vector: self.include_vectors,
        })
    }

    /// Execute the search (async, client mode)
    #[cfg(feature = "client")]
    pub async fn execute(self) -> Result<Vec<SearchResult>> {
        let client = self
            .client
            .ok_or_else(|| ProximaError::Internal("No client reference for search".to_string()))?;

        let min_score = self.min_score;
        let request = self.into_request()?;

        let url = format!(
            "{}/api/v2/collections/{}/search",
            client.url(),
            request.collection
        );
        let response: SearchResponse = client.post(&url, &request).await?;

        let mut results: Vec<SearchResult> = response
            .results
            .into_iter()
            .map(SearchResult::from)
            .collect();

        // Apply min_score filter if set
        if let Some(min) = min_score {
            results.retain(|r| r.score >= min);
        }

        Ok(results)
    }
}

/// A single search result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// Vector ID
    pub id: String,
    /// Similarity score (interpretation depends on metric)
    pub score: f32,
    /// Associated metadata
    #[serde(default)]
    pub metadata: HashMap<String, String>,
    /// Optional vector data (if include_vectors was set)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<Vec<f32>>,
}

impl SearchResult {
    /// Create a new search result
    pub fn new(id: impl Into<String>, score: f32) -> Self {
        Self {
            id: id.into(),
            score,
            metadata: HashMap::new(),
            vector: None,
        }
    }

    /// Add metadata to the result
    pub fn with_metadata(mut self, metadata: HashMap<String, String>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Add a single metadata field
    pub fn with_meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Get a metadata value by key
    pub fn get_meta(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(|s| s.as_str())
    }
}

// Request/Response types for HTTP API

#[derive(Debug, Serialize)]
struct SearchRequest {
    #[serde(skip_serializing)]
    collection: String,
    vector: Vec<f32>,
    top_k: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    filters: Option<Vec<TypedFilter>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nprobe: Option<usize>,
    include_vector: bool,
}

#[derive(Debug, Deserialize)]
struct SearchResponse {
    results: Vec<WireSearchResult>,
}

/// A result as the search route sends it: fields arrive under `props`.
#[derive(Debug, Deserialize)]
struct WireSearchResult {
    id: String,
    score: f32,
    #[serde(default)]
    props: HashMap<String, serde_json::Value>,
    #[serde(default)]
    vector: Option<Vec<f32>>,
}

/// The value of a typed cell (`{"type": …, "value": …}`), or the value itself
/// when it is not one.
///
/// An `array` cell holds a list of cells and a `map` or `struct` cell holds
/// cells by key; those are unwrapped too. Any other cell's value is taken as
/// it is, so a `json` value that happens to have the keys `type` and `value`
/// stays whole.
fn unwrap_cell(value: serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    let mut cell = match value {
        Value::Object(cell) => cell,
        other => return other,
    };
    if cell.len() != 2 || !cell.contains_key("value") {
        return Value::Object(cell);
    }
    let Some(Value::String(type_name)) = cell.get("type").cloned() else {
        return Value::Object(cell);
    };
    let inner = cell.remove("value").unwrap_or(Value::Null);
    match (type_name.as_str(), inner) {
        ("array", Value::Array(items)) => {
            Value::Array(items.into_iter().map(unwrap_cell).collect())
        }
        ("map" | "struct", Value::Object(fields)) => Value::Object(
            fields
                .into_iter()
                .map(|(k, v)| (k, unwrap_cell(v)))
                .collect(),
        ),
        (_, inner) => inner,
    }
}

impl From<WireSearchResult> for SearchResult {
    fn from(wire: WireSearchResult) -> Self {
        // The route sends each field as a typed cell, `{"type": …, "value": …}`.
        // `metadata` is a string map: the cell's value is taken, a string keeps
        // its text, any other JSON value keeps its JSON spelling.
        let metadata = wire
            .props
            .into_iter()
            .map(|(k, v)| match unwrap_cell(v) {
                serde_json::Value::String(s) => (k, s),
                other => (k, other.to_string()),
            })
            .collect();
        SearchResult {
            id: wire.id,
            score: wire.score,
            metadata,
            vector: wire.vector,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::ProximaClient;
    use serde_json::json;
    use std::collections::HashMap;

    #[test]
    fn test_search_mode_as_str() {
        assert_eq!(SearchMode::Exact.as_str(), "exact");
        assert_eq!(
            SearchMode::Approximate { nprobe: None }.as_str(),
            "approximate"
        );
        assert_eq!(
            SearchMode::Approximate { nprobe: Some(5) }.as_str(),
            "approximate:5"
        );
        assert_eq!(
            SearchMode::Adaptive { threshold: 10000 }.as_str(),
            "adaptive:10000"
        );
    }

    #[test]
    fn test_search_result() {
        let result = SearchResult::new("vec_1", 0.95)
            .with_meta("category", "tech")
            .with_meta("source", "api");

        assert_eq!(result.id, "vec_1");
        assert_eq!(result.score, 0.95);
        assert_eq!(result.get_meta("category"), Some("tech"));
        assert_eq!(result.get_meta("source"), Some("api"));
        assert_eq!(result.get_meta("missing"), None);
    }

    fn body(builder: SearchBuilder<'_>) -> serde_json::Value {
        serde_json::to_value(builder.into_request().expect("request")).expect("json")
    }

    fn refusal(builder: SearchBuilder<'_>) -> String {
        match builder.into_request() {
            Err(e) => e.to_string(),
            Ok(request) => panic!("accepted: {}", serde_json::to_string(&request).unwrap()),
        }
    }

    /// The body carries only keys the search route reads. Before this test it
    /// carried `filter`, `search_mode`, `include_vectors`, `include_metadata`
    /// and `timeout_ms`; the route ignored all five.
    #[test]
    fn request_body_has_only_the_routes_keys() {
        let client = ProximaClient::for_tests("http://localhost:5678");
        let sent = body(
            SearchBuilder::new_client(&client, "products")
                .vector(&[0.5, 0.25])
                .top_k(25)
                .approximate_with_nprobe(8)
                .include_vectors(true)
                .include_metadata(false)
                .min_score(0.8)
                .timeout_secs(3)
                .filter_eq("category", "books"),
        );

        assert_eq!(
            sent,
            json!({
                "vector": [0.5, 0.25],
                "top_k": 25,
                "nprobe": 8,
                "include_vector": true,
                "filters": [{"field": "category", "op": "eq", "value": "books"}],
            })
        );
    }

    #[test]
    fn builder_filters_are_sent_as_the_typed_list() {
        let client = ProximaClient::for_tests("http://localhost:5678");
        let sent = body(
            SearchBuilder::new_client(&client, "products")
                .vector(&[0.5])
                .filter_eq("category", "tech")
                .filter_ne("status", "draft")
                .filter_gt("rating", 3)
                .filter_gte("price", 10)
                .filter_lt("price", 100)
                .filter_lte("discount", 50)
                .filter_range("year", 2020, 2024)
                .filter_in("tag", vec!["ai", "db"])
                .filter_contains("title", "vector"),
        );

        assert_eq!(
            sent["filters"],
            json!([
                {"field": "category", "op": "eq", "value": "tech"},
                {"field": "status", "op": "neq", "value": "draft"},
                {"field": "rating", "op": "gt", "value": 3},
                {"field": "price", "op": "gte", "value": 10},
                {"field": "price", "op": "lt", "value": 100},
                {"field": "discount", "op": "lte", "value": 50},
                {"field": "year", "op": "gte", "value": 2020},
                {"field": "year", "op": "lte", "value": 2024},
                {"field": "tag", "op": "in", "value": ["ai", "db"]},
                {"field": "title", "op": "contains", "value": "vector"},
            ])
        );
    }

    #[test]
    fn a_prebuilt_filter_is_sent_and_no_filter_sends_no_key() {
        let client = ProximaClient::for_tests("http://localhost:5678");
        let filter = FilterBuilder::new().eq("a", 1).build();
        let sent = body(
            SearchBuilder::new_client(&client, "c")
                .vector(&[0.5])
                .with_filter(filter),
        );
        assert_eq!(
            sent["filters"],
            json!([{"field": "a", "op": "eq", "value": 1}])
        );

        let bare = body(SearchBuilder::new_client(&client, "c").vector(&[0.5]));
        assert!(bare.get("filters").is_none(), "{bare}");
        assert!(bare.get("nprobe").is_none(), "{bare}");
    }

    /// A filter the typed list cannot express is refused; sent without it, the
    /// search would return unfiltered rows.
    #[test]
    fn filters_the_route_cannot_express_are_refused() {
        let client = ProximaClient::for_tests("http://localhost:5678");
        let base = || SearchBuilder::new_client(&client, "c").vector(&[0.5]);

        let msg = refusal(base().filter("category = 'books'"));
        assert!(
            msg.contains("expression strings are not supported"),
            "{msg}"
        );

        let msg = refusal(base().filter_exists("thumbnail"));
        assert!(msg.contains("'exists'"), "{msg}");

        let or = FilterBuilder::new().eq("a", 1).or().eq("b", 2).build();
        let msg = refusal(base().with_filter(or.clone()));
        assert!(msg.contains("OR groups are not supported"), "{msg}");

        // `(a OR b) AND c` must not be sent as `a AND b AND c`.
        let combined = crate::filter::and_filters(vec![or, crate::filter::eq("c", 3)]);
        let msg = refusal(base().with_filter(combined));
        assert!(msg.contains("OR groups are not supported"), "{msg}");
    }

    #[test]
    fn and_filters_joins_and_children_into_one_list() {
        let combined = crate::filter::and_filters(vec![
            crate::filter::eq("a", 1),
            FilterBuilder::new().eq("b", 2).eq("c", 3).build(),
        ]);
        let fields: Vec<String> = combined
            .to_typed_filters()
            .unwrap()
            .into_iter()
            .map(|f| f.field)
            .collect();
        assert_eq!(fields, vec!["a", "b", "c"]);
    }

    #[test]
    fn results_read_props_into_metadata() {
        let wire: SearchResponse = serde_json::from_value(json!({
            "results": [{"id": "r1", "score": 0.5, "props": {
                "tag": {"type": "string", "value": "a"},
                "n": {"type": "int", "value": 2},
                "tags": {"type": "array", "value": [
                    {"type": "string", "value": "x"},
                    {"type": "string", "value": "y"}
                ]},
                "dims": {"type": "struct", "value": {"w": {"type": "int64", "value": 3}}},
                "doc": {"type": "jsonb", "value": {"type": "t", "value": 1}},
                "plain": "p"
            }, "vector": [1.0]}],
            "latency_ms": 1,
            "request_id": "rq"
        }))
        .unwrap();
        let result = SearchResult::from(wire.results.into_iter().next().unwrap());
        assert_eq!(result.get_meta("tag"), Some("a"));
        assert_eq!(result.get_meta("n"), Some("2"));
        assert_eq!(result.get_meta("tags"), Some(r#"["x","y"]"#));
        assert_eq!(result.get_meta("dims"), Some(r#"{"w":3}"#));
        // A json value keeps its own `type` and `value` keys.
        assert_eq!(result.get_meta("doc"), Some(r#"{"type":"t","value":1}"#));
        assert_eq!(result.get_meta("plain"), Some("p"));
        assert_eq!(result.vector, Some(vec![1.0]));
    }

    #[test]
    fn mode_helpers_cover_exact_approximate_adaptive_and_limit_alias() {
        let client = ProximaClient::for_tests("http://localhost:5678");

        let exact = SearchBuilder::new_client(&client, "items")
            .approximate()
            .exact();
        assert_eq!(exact.mode, SearchMode::Exact);

        let approximate = SearchBuilder::new_client(&client, "items").approximate();
        assert_eq!(approximate.mode, SearchMode::Approximate { nprobe: None });

        let adaptive = SearchBuilder::new_client(&client, "items")
            .adaptive(50_000)
            .limit(99);
        assert_eq!(adaptive.mode, SearchMode::Adaptive { threshold: 50_000 });
        assert_eq!(adaptive.top_k, 99);
    }

    #[test]
    fn search_result_metadata_round_trip() {
        let result = SearchResult::new("vec_1", 0.91).with_metadata(HashMap::from([(
            "category".to_string(),
            "tech".to_string(),
        )]));
        let encoded = serde_json::to_value(vec![result.clone()]).unwrap();
        let decoded: Vec<SearchResult> = serde_json::from_value(encoded).unwrap();

        assert_eq!(decoded[0].id, result.id);
        assert_eq!(decoded[0].score, result.score);
        assert_eq!(decoded[0].get_meta("category"), Some("tech"));
        assert_eq!(decoded[0].vector, None);
    }
}
