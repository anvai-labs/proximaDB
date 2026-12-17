//! Shared observation helpers for the tenant-scope e2e files
//! (`search_collection_tenant_scope_e2e`, `collection_name_tenant_isolation_e2e`):
//! what a client can observe, reduced so that another tenant's collection and
//! a missing one compare equal.
//!
//! Include with `#[path = "common/tenant_scope.rs"] mod tenant_scope;`.

use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observed {
    pub status: String,
    pub body: String,
}

pub fn strip_request_ids(value: &mut Value) {
    match value {
        Value::Object(map) => {
            // Per-request ids and timings are not observable differences.
            for volatile in [
                "request_id",
                "query_id",
                "started_at_ms",
                "finished_at_ms",
                "wall_time_us",
                "latency_ms",
                "processing_time_us",
                "execution_time_ms",
            ] {
                map.remove(volatile);
            }
            for child in map.values_mut() {
                strip_request_ids(child);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(strip_request_ids),
        _ => {}
    }
}

/// Replace whole-word occurrences of `identifier` (word = `[A-Za-z0-9_]` run)
/// with `<C>`, so a numeric object id never rewrites digits elsewhere.
pub fn mask(text: &str, identifier: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        if word.as_str() == identifier {
            out.push_str("<C>");
        } else {
            out.push_str(word);
        }
        word.clear();
    };
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            word.push(ch);
        } else {
            flush(&mut word, &mut out);
            out.push(ch);
        }
    }
    flush(&mut word, &mut out);
    out
}

pub fn normalise(status: String, body: &str, identifier: &str) -> Observed {
    let body = match serde_json::from_str::<Value>(body) {
        Ok(mut json) => {
            strip_request_ids(&mut json);
            json.to_string()
        }
        Err(_) => body.to_string(),
    };
    // `(query_id: …)` suffixes in AQL error text.
    let body = match body.find("(query_id:") {
        Some(at) => body[..at].to_string(),
        None => body,
    };
    Observed {
        status,
        body: mask(&body, identifier),
    }
}

use std::time::Duration;

/// A REST client for one in-process server, addressing it as a tenant
/// (`X-Tenant-ID`; `None` sends no tenant).
pub struct Rest {
    pub http: reqwest::Client,
    pub base: String,
}

impl Rest {
    pub fn new(port: u16) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .no_proxy()
                .build()
                .expect("http client"),
            base: format!("http://127.0.0.1:{port}"),
        }
    }

    /// One request; the status and the body text.
    pub async fn call(
        &self,
        tenant: Option<&str>,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> (reqwest::StatusCode, String) {
        let mut request = self.http.request(method, format!("{}{path}", self.base));
        if let Some(tenant) = tenant {
            request = request.header("X-Tenant-ID", tenant);
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        let response = request.send().await.expect("request sent");
        let status = response.status();
        (status, response.text().await.unwrap_or_default())
    }

    /// Create a `dimension`-wide SST collection `name` as `tenant`; returns
    /// its object id.
    pub async fn create(&self, tenant: Option<&str>, name: &str, dimension: usize) -> String {
        let (status, body) = self
            .call(
                tenant,
                reqwest::Method::POST,
                "/api/v2/collections",
                Some(json!({
                    "name": name, "dimension": dimension, "engine": "sst",
                    "distance_metric": "cosine", "enable_proxima_record": false,
                })),
            )
            .await;
        assert!(status.is_success(), "create {name}: {status} {body}");
        let created: Value = serde_json::from_str(&body).expect("create json");
        created["collection_id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| panic!("create {name} returned no object id: {body}"))
            .to_string()
    }

    /// Insert four one-hot `dimension`-wide records `{prefix}-r0..r3` into `name`.
    /// Used by `search_collection_tenant_scope_e2e` only; the matrix file includes this module too.
    #[allow(dead_code)]
    pub async fn insert(&self, tenant: Option<&str>, name: &str, prefix: &str, dimension: usize) {
        let records: Vec<Value> = (0..4)
            .map(|i| {
                let mut v = vec![0.0f32; dimension];
                v[i % dimension] = 1.0;
                let topic = if i % 2 == 0 { "alpha" } else { "beta" };
                json!({ "id": format!("{prefix}-r{i}"), "vector": v, "props": { "topic": topic } })
            })
            .collect();
        let (status, body) = self
            .call(
                tenant,
                reqwest::Method::POST,
                &format!("/api/v2/collections/{name}/records/batch"),
                Some(json!({ "records": records })),
            )
            .await;
        assert!(status.is_success(), "insert into {name}: {status} {body}");
    }
}

/// An Arrow Flight client to the in-process server's Flight port.
#[allow(dead_code)]
pub async fn flight_client(
    port: u16,
) -> arrow_flight::flight_service_client::FlightServiceClient<tonic::transport::Channel> {
    let channel = tonic::transport::Endpoint::from_shared(format!("http://127.0.0.1:{port}"))
        .expect("flight endpoint")
        .connect()
        .await
        .expect("flight channel");
    arrow_flight::flight_service_client::FlightServiceClient::new(channel)
}
