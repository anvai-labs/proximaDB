//! Per-route REST metrics middleware.
//!
//! Emits Prometheus series for every REST request so operators get latency and
//! error-rate visibility per endpoint. Labels use the *matched route pattern*
//! (e.g. `/api/v2/collections/:collection_id`), not the raw path, to keep label
//! cardinality bounded. Scraped via the existing `/metrics/prometheus` surface.
use axum::extract::MatchedPath;
use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;
use std::sync::LazyLock;
use std::time::Instant;

use prometheus::{CounterVec, HistogramOpts, HistogramVec, Opts};

static HTTP_REQUESTS_TOTAL: LazyLock<Option<CounterVec>> = LazyLock::new(|| {
    let counter = CounterVec::new(
        Opts::new(
            "proximadb_http_requests_total",
            "Total ProximaDB REST requests by route, method, and status",
        ),
        &["route", "method", "status"],
    )
    .ok()?;
    let _ = prometheus::register(Box::new(counter.clone()));
    Some(counter)
});

static HTTP_REQUEST_DURATION_SECONDS: LazyLock<Option<HistogramVec>> = LazyLock::new(|| {
    let hist = HistogramVec::new(
        HistogramOpts::new(
            "proximadb_http_request_duration_seconds",
            "ProximaDB REST request latency (seconds) by route and method",
        ),
        &["route", "method"],
    )
    .ok()?;
    let _ = prometheus::register(Box::new(hist.clone()));
    Some(hist)
});

/// Records latency + count for each request, labelled by matched route.
pub async fn metrics_middleware(request: Request, next: Next) -> Response {
    let method = request.method().as_str().to_owned();
    let is_head = request.method() == axum::http::Method::HEAD;
    // Matched route pattern bounds cardinality; unmatched (fallback) requests
    // share a single `<unmatched>` bucket so random 404 paths can't explode it.
    let route = request
        .extensions()
        .get::<MatchedPath>()
        .map(|m| m.as_str().to_owned())
        .unwrap_or_else(|| "<unmatched>".to_owned());

    // KOU result-egress: classify the client and capture the resolved tenant
    // once, before the request is consumed by the handler. Same IP-extraction
    // seam as the rate limiter; `tenant_middleware` runs outside `route_layer`,
    // so `TenantContext` is already populated on `request.extensions()`.
    let edge = crate::metrics::consumption_metrics::EdgePolicyContext::classify(
        crate::network::middleware::rate_limit::get_client_ip(&request),
    );
    let tenant_id = request
        .extensions()
        .get::<crate::network::middleware::tenant::TenantContext>()
        .map(|ctx| ctx.tenant_id.clone());

    let start = Instant::now();
    let response = next.run(request).await;
    let elapsed = start.elapsed().as_secs_f64();
    let status = response.status().as_u16().to_string();

    if let Some(hist) = HTTP_REQUEST_DURATION_SECONDS.as_ref() {
        hist.with_label_values(&[&route, &method]).observe(elapsed);
    }
    if let Some(counter) = HTTP_REQUESTS_TOTAL.as_ref() {
        counter.with_label_values(&[&route, &method, &status]).inc();
    }

    // Meter response-body egress to the KOU meter (direction=result) when the
    // client is genuinely remote (the direct data-plane case) and the body size
    // is known. Skip HEAD requests: RFC 9110 allows HEAD responses to carry
    // `Content-Length` while transmitting zero body bytes on the wire.
    let body_len = response
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| axum::body::HttpBody::size_hint(response.body()).exact());
    if !is_head
        && edge.kou_locality.is_chargeable_egress()
        && let Some(len) = body_len
    {
        edge.record_result_egress(tenant_id.as_deref(), len);
    }

    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::consumption_metrics::{EdgePolicyContext, KOU_BYTES_TOTAL};
    use crate::network::middleware::tenant::{TenantContext, TenantIdSource};
    use axum::body::Body;
    use axum::extract::ConnectInfo;
    use axum::http::{Request, StatusCode};
    use axum::routing::get;
    use axum::{Router, middleware};
    use std::net::SocketAddr;
    use tower::ServiceExt;

    #[tokio::test]
    async fn kou_result_egress_attributes_bytes_to_resolved_tenant() {
        let tenant = "tenant-kou-attribution-test";
        let payload = "0123456789abcdef0123456789abcdef"; // 32 bytes
        let remote_addr = SocketAddr::from(([198, 51, 100, 77], 54321));
        let expected_locality = EdgePolicyContext::classify(remote_addr.ip()).kou_locality;
        assert!(
            expected_locality.is_chargeable_egress(),
            "public test IP must classify as chargeable egress"
        );

        let before = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, expected_locality.as_str(), "result"])
            .get();

        let app = Router::new()
            .route("/api/v2/items", get(move || async move { payload }))
            .route_layer(middleware::from_fn(metrics_middleware));

        let mut req = Request::builder()
            .uri("/api/v2/items")
            .body(Body::empty())
            .unwrap();
        req.extensions_mut().insert(ConnectInfo(remote_addr));
        req.extensions_mut()
            .insert(TenantContext::new(tenant, TenantIdSource::JwtClaim));

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let after = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, expected_locality.as_str(), "result"])
            .get();
        assert_eq!(
            (after - before) as u64,
            payload.len() as u64,
            "KOU result egress must be attributed to the request's resolved tenant, not default"
        );

        // HEAD transmits zero body bytes on the wire even when Content-Length
        // is set, so it must NOT bill KOU result egress.
        let mut head_req = Request::builder()
            .method(axum::http::Method::HEAD)
            .uri("/api/v2/items")
            .body(Body::empty())
            .unwrap();
        head_req.extensions_mut().insert(ConnectInfo(remote_addr));
        head_req
            .extensions_mut()
            .insert(TenantContext::new(tenant, TenantIdSource::JwtClaim));
        let head_resp = app.oneshot(head_req).await.unwrap();
        assert_eq!(head_resp.status(), StatusCode::OK);

        let after_head = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, expected_locality.as_str(), "result"])
            .get();
        assert_eq!(
            after_head, after,
            "HEAD responses send 0 body bytes and must not increment KOU result egress"
        );
    }
}
