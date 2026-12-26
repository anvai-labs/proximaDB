// Copyright 2026 ProximaDB
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Unified gRPC edge middleware: KOU result-egress metering and opt-in per-IP
//! rate limiting.
//!
//! Brings the gRPC surface to full edge-policy parity with REST and pgwire:
//! - [`GrpcKouMeteringLayer`]: sits inside `GrpcAuthLayer`, wraps outgoing
//!   `tonic::body::Body` frames (covering both unary and server-streaming RPCs)
//!   to meter exact emitted DATA-frame bytes into `EdgePolicyContext` when the
//!   observed client is chargeable egress. Skips Arrow Flight paths to avoid
//!   double-billing (Flight meters per-chunk in `arrow_ipc::service`).
//! - [`GrpcRateLimitLayer`]: reuses the converged `Arc<RateLimitState>` (opt-in
//!   via `PROXIMADB_GRPC_RATE_LIMIT_RPM`), exempts `/grpc.health.v1.Health/Check`
//!   unary probes unless `limit_health_endpoints` is enabled, and returns gRPC
//!   `RESOURCE_EXHAUSTED` (code 8) with a `retry-after` header when exceeded.

use std::convert::Infallible;
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::Bytes;
use hyper::body::{Body as HttpBody, Frame, SizeHint};
use tonic::Status;
use tonic::codegen::http::{self, Request as HttpRequest, Response as HttpResponse};
use tonic::transport::server::{TcpConnectInfo, TlsConnectInfo};
use tower::{Layer, Service};

use crate::metrics::consumption_metrics::EdgePolicyContext;
use crate::network::grpc::auth::{
    is_arrow_flight_path, request_scope_tenant, status_to_http_response,
};
use crate::network::middleware::rate_limit::{
    RateLimitConfig, RateLimitState, parse_rest_rate_limit_rpm, resolve_client_ip_with_headers,
};

/// Env gate mounting the opt-in gRPC per-IP rate limiter (requests per minute).
/// Unset / 0 / invalid ⇒ no limiter layer is mounted (zero overhead, unchanged
/// default behavior). Mirrors `PROXIMADB_REST_RATE_LIMIT_RPM` and
/// `PROXIMADB_PGWIRE_RATE_LIMIT_RPM`.
pub const GRPC_RATE_LIMIT_RPM_ENV: &str = "PROXIMADB_GRPC_RATE_LIMIT_RPM";

/// Pure parser for [`GRPC_RATE_LIMIT_RPM_ENV`]: returns `Some(rpm)` only for a
/// positive integer.
pub fn parse_grpc_rate_limit_rpm(raw: Option<&str>) -> Option<u32> {
    parse_rest_rate_limit_rpm(raw)
}

/// Pure constructor for the gRPC rate limiter from a raw optional RPM value,
/// matching the `RateLimitConfig::production(rpm, rpm)` shape shared with REST
/// and pgwire.
pub fn grpc_rate_limiter_from_raw(raw: Option<&str>) -> Option<Arc<RateLimitState>> {
    let rpm = parse_grpc_rate_limit_rpm(raw)?;
    Some(Arc::new(RateLimitState::new(
        RateLimitConfig::production(rpm, rpm).to_middleware_config(),
    )))
}

/// Build the opt-in gRPC per-IP rate limiter from [`GRPC_RATE_LIMIT_RPM_ENV`],
/// or `None` when unset / `0` / unparseable.
pub fn grpc_rate_limiter_from_env() -> Option<Arc<RateLimitState>> {
    grpc_rate_limiter_from_raw(std::env::var(GRPC_RATE_LIMIT_RPM_ENV).ok().as_deref())
}

/// Whether `path` is the exact standard gRPC unary health probe
/// (`/grpc.health.v1.Health/Check`), which stays reachable for Kubernetes
/// liveness/readiness checks when `limit_health_endpoints` is disabled.
/// Streaming `/Watch` and arbitrary unknown suffixes are NOT exempt.
pub fn is_grpc_health_path(path: &str) -> bool {
    path == "/grpc.health.v1.Health/Check"
}

/// Extract the observed client IP for a gRPC HTTP/2 request under the exact
/// same trusted-proxy policy REST uses (`get_client_ip` /
/// `resolve_client_ip_with_headers`).
///
/// Reads `TcpConnectInfo::remote_addr()` (and `TlsConnectInfo<TcpConnectInfo>`
/// on TLS/mTLS listeners), treats Unix-domain socket peers (`UdsConnectInfo`)
/// as local loopback, and falls back to `127.0.0.1` when no transport peer is
/// present without ever trusting unauthenticated forwarded headers.
pub fn extract_grpc_client_ip<B>(request: &HttpRequest<B>) -> IpAddr {
    #[cfg(unix)]
    if request
        .extensions()
        .get::<tonic::transport::server::UdsConnectInfo>()
        .is_some()
    {
        return proximadb_network_middleware::client_addr::local_socket_client_addr().ip;
    }

    let peer = request
        .extensions()
        .get::<TcpConnectInfo>()
        .and_then(|info| info.remote_addr())
        .or_else(|| {
            request
                .extensions()
                .get::<TlsConnectInfo<TcpConnectInfo>>()
                .and_then(|info| info.get_ref().remote_addr())
        })
        .map(|addr| addr.ip());

    resolve_client_ip_with_headers(peer, request.headers())
}

// ── KOU Result-Egress Metering Layer ─────────────────────────────────────────

/// Tower layer that meters emitted gRPC response DATA-frame bytes into the KOU
/// result-egress counter (`proximadb_kou_bytes_total{direction="result"}`).
///
/// Must sit **inside** `GrpcAuthLayer` (so `GrpcAuthContext` is populated on
/// `request.extensions()`). Skips Arrow Flight paths (already metered per chunk
/// inside `arrow_ipc::service`) and free/local clients (zero body-wrapping
/// overhead on the local path).
#[derive(Debug, Clone, Default)]
pub struct GrpcKouMeteringLayer;

impl GrpcKouMeteringLayer {
    pub fn new() -> Self {
        Self
    }
}

#[derive(Clone)]
pub struct GrpcKouMeteringService<S> {
    inner: S,
}

impl<S> Layer<S> for GrpcKouMeteringLayer {
    type Service = GrpcKouMeteringService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        GrpcKouMeteringService { inner }
    }
}

/// Shared boxed future alias for gRPC edge Tower services.
type BoxGrpcFuture<E> =
    Pin<Box<dyn Future<Output = Result<HttpResponse<tonic::body::Body>, E>> + Send>>;

impl<S, B> Service<HttpRequest<B>> for GrpcKouMeteringService<S>
where
    S: Service<HttpRequest<B>, Response = HttpResponse<tonic::body::Body>> + Send + 'static,
    S::Future: Send + 'static,
    S::Error: Send + 'static,
{
    type Response = HttpResponse<tonic::body::Body>;
    type Error = S::Error;
    type Future = BoxGrpcFuture<S::Error>;

    #[inline]
    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: HttpRequest<B>) -> Self::Future {
        // Arrow Flight already meters exact FlightData chunk egress in
        // `arrow_ipc::service` / `service/native.rs`; skip to avoid double billing.
        if is_arrow_flight_path(request.uri().path()) {
            return Box::pin(self.inner.call(request));
        }

        let edge = EdgePolicyContext::classify(extract_grpc_client_ip(&request));
        if !edge.kou_locality.is_chargeable_egress() {
            return Box::pin(self.inner.call(request));
        }

        let tenant_id = request_scope_tenant(&request);
        let future = self.inner.call(request);
        Box::pin(async move {
            let response = future.await?;
            Ok(response.map(|body| {
                tonic::body::Body::new(KouCountingBody {
                    inner: body,
                    edge,
                    tenant_id,
                })
            }))
        })
    }
}

/// Lightweight `http_body::Body` wrapper over `tonic::body::Body` that records
/// exact emitted DATA-frame byte counts to `EdgePolicyContext::record_result_egress`
/// across both unary and server-streaming gRPC responses.
struct KouCountingBody {
    inner: tonic::body::Body,
    edge: EdgePolicyContext,
    tenant_id: Option<String>,
}

impl HttpBody for KouCountingBody {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let poll = Pin::new(&mut self.inner).poll_frame(cx);
        if let Poll::Ready(Some(Ok(ref frame))) = poll
            && let Some(data) = frame.data_ref()
            && !data.is_empty()
        {
            self.edge
                .record_result_egress(self.tenant_id.as_deref(), data.len() as u64);
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

// ── Per-IP Rate Limit Layer ──────────────────────────────────────────────────

/// Tower layer enforcing per-IP (and global) rate limits on gRPC requests using
/// the converged [`RateLimitState`] shared with REST and pgwire.
///
/// Exempts `/grpc.health.v1.Health/Check` unary probes when
/// `limit_health_endpoints` is `false` so Kubernetes liveness/readiness checks
/// stay reachable when a peer's bucket is exhausted.
#[derive(Clone)]
pub struct GrpcRateLimitLayer {
    state: Arc<RateLimitState>,
}

impl GrpcRateLimitLayer {
    pub fn new(state: Arc<RateLimitState>) -> Self {
        Self { state }
    }
}

#[derive(Clone)]
pub struct GrpcRateLimitService<S> {
    inner: S,
    state: Arc<RateLimitState>,
}

impl<S> Layer<S> for GrpcRateLimitLayer {
    type Service = GrpcRateLimitService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        GrpcRateLimitService {
            inner,
            state: self.state.clone(),
        }
    }
}

fn rate_limited_response(retry_after_secs: u64) -> HttpResponse<tonic::body::Body> {
    let mut response = status_to_http_response(Status::resource_exhausted("rate limit exceeded"));
    if let Ok(value) = http::HeaderValue::from_str(&retry_after_secs.to_string()) {
        response
            .headers_mut()
            .insert(http::header::RETRY_AFTER, value);
    }
    response
}

impl<S, B> Service<HttpRequest<B>> for GrpcRateLimitService<S>
where
    B: Send + 'static,
    S: Clone
        + Send
        + 'static
        + Service<HttpRequest<B>, Response = HttpResponse<tonic::body::Body>, Error = Infallible>,
    S::Future: Send + 'static,
{
    type Error = Infallible;
    type Response = HttpResponse<tonic::body::Body>;
    type Future = BoxGrpcFuture<Infallible>;

    fn call(&mut self, request: HttpRequest<B>) -> Self::Future {
        if !self.state.enabled()
            || (!self.state.limit_health_endpoints() && is_grpc_health_path(request.uri().path()))
        {
            return Box::pin(self.inner.call(request));
        }

        let client_ip = extract_grpc_client_ip(&request);
        let state = self.state.clone();
        let clone = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, clone);

        Box::pin(async move {
            match state.check_and_consume(client_ip).await {
                Ok(()) => inner.call(request).await,
                Err(retry_after) => Ok(rate_limited_response(retry_after)),
            }
        })
    }

    #[inline]
    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::consumption_metrics::KOU_BYTES_TOTAL;
    use crate::network::grpc::auth::GrpcAuthContext;
    use crate::network::middleware::rate_limit::MiddlewareRateLimitConfig;
    use crate::security::UnifiedUserContext;
    use http_body_util::{BodyExt, Full, StreamBody};
    use std::net::SocketAddr;
    use std::time::Duration;
    use tower::{ServiceBuilder, ServiceExt};

    fn tcp_info(addr: SocketAddr) -> TcpConnectInfo {
        TcpConnectInfo {
            local_addr: Some(SocketAddr::from(([127, 0, 0, 1], 5679))),
            remote_addr: Some(addr),
        }
    }

    type MockService =
        tower::util::BoxCloneService<HttpRequest<()>, HttpResponse<tonic::body::Body>, Infallible>;

    fn unary_service(payload: &'static [u8]) -> MockService {
        tower::util::BoxCloneService::new(tower::service_fn(
            move |_req: HttpRequest<()>| async move {
                let body = tonic::body::Body::new(Full::new(Bytes::from_static(payload)));
                Ok::<_, Infallible>(HttpResponse::new(body))
            },
        ))
    }

    fn streaming_service(chunks: Vec<&'static [u8]>) -> MockService {
        tower::util::BoxCloneService::new(tower::service_fn(move |_req: HttpRequest<()>| {
            let frames: Vec<Result<Frame<Bytes>, Status>> = chunks
                .iter()
                .map(|c| Ok(Frame::data(Bytes::from_static(c))))
                .collect();
            async move {
                let body = tonic::body::Body::new(StreamBody::new(futures::stream::iter(frames)));
                Ok::<_, Infallible>(HttpResponse::new(body))
            }
        }))
    }

    async fn drain_body_bytes(resp: HttpResponse<tonic::body::Body>) -> usize {
        let collected = resp.into_body().collect().await.expect("collect body");
        collected.to_bytes().len()
    }

    #[tokio::test]
    async fn kou_metering_charges_remote_ip_for_unary_and_streaming_bodies() {
        let tenant = "tenant-grpc-kou-unary-stream";
        let remote_addr = SocketAddr::from(([198, 51, 100, 77], 50123));
        let locality = EdgePolicyContext::classify(remote_addr.ip()).kou_locality;
        assert!(
            locality.is_chargeable_egress(),
            "public test IP must classify as chargeable egress"
        );

        let before = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, locality.as_str(), "result"])
            .get();

        // 1. Single-frame unary response (32 bytes)
        let unary_payload = b"0123456789abcdef0123456789abcdef";
        let svc = ServiceBuilder::new()
            .layer(GrpcKouMeteringLayer::new())
            .service(unary_service(unary_payload));

        let mut req = HttpRequest::builder()
            .uri("/proximadb.v2.ProximaRecordService/Search")
            .header("x-tenant-id", tenant)
            .body(())
            .expect("request");
        req.extensions_mut().insert(tcp_info(remote_addr));

        let resp = svc.oneshot(req).await.expect("unary response");
        assert_eq!(drain_body_bytes(resp).await, unary_payload.len());

        let after_unary = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, locality.as_str(), "result"])
            .get();
        assert_eq!(
            (after_unary - before) as usize,
            unary_payload.len(),
            "unary gRPC response must bill exact emitted bytes"
        );

        // 2. Multi-frame server-streaming response (10 + 25 + 7 = 42 bytes)
        let chunks: Vec<&'static [u8]> =
            vec![b"0123456789", b"abcdefghijklmnopqrstuvwxy", b"1234567"];
        let expected_stream_bytes: usize = chunks.iter().map(|c| c.len()).sum();
        let stream_svc = ServiceBuilder::new()
            .layer(GrpcKouMeteringLayer::new())
            .service(streaming_service(chunks));

        let mut req = HttpRequest::builder()
            .uri("/proximadb.v2.ProximaRecordService/SearchStream")
            .header("x-tenant-id", tenant)
            .body(())
            .expect("request");
        req.extensions_mut().insert(tcp_info(remote_addr));

        let resp = stream_svc.oneshot(req).await.expect("streaming response");
        assert_eq!(drain_body_bytes(resp).await, expected_stream_bytes);

        let after_stream = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, locality.as_str(), "result"])
            .get();
        assert_eq!(
            (after_stream - after_unary) as usize,
            expected_stream_bytes,
            "streaming gRPC response must sum exact emitted bytes across all DATA frames"
        );
    }

    #[tokio::test]
    async fn kou_metering_does_not_charge_loopback_ip() {
        let tenant = "tenant-grpc-kou-loopback";
        let loopback = SocketAddr::from(([127, 0, 0, 1], 50124));
        let local_loc = EdgePolicyContext::classify(loopback.ip()).kou_locality;
        assert!(!local_loc.is_chargeable_egress());

        let before_local = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, local_loc.as_str(), "result"])
            .get();
        let before_internet = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, "internet", "result"])
            .get();

        let svc = ServiceBuilder::new()
            .layer(GrpcKouMeteringLayer::new())
            .service(unary_service(b"loopback-payload-bytes"));

        let mut req = HttpRequest::builder()
            .uri("/proximadb.v2.ProximaRecordService/Search")
            .header("x-tenant-id", tenant)
            .body(())
            .expect("request");
        req.extensions_mut().insert(tcp_info(loopback));

        let resp = svc.oneshot(req).await.expect("response");
        assert_eq!(
            drain_body_bytes(resp).await,
            b"loopback-payload-bytes".len()
        );

        assert_eq!(
            KOU_BYTES_TOTAL
                .with_label_values(&[tenant, local_loc.as_str(), "result"])
                .get(),
            before_local,
            "loopback IP must not increment local KOU counter"
        );
        assert_eq!(
            KOU_BYTES_TOTAL
                .with_label_values(&[tenant, "internet", "result"])
                .get(),
            before_internet,
            "loopback IP must not increment internet KOU counter"
        );
    }

    #[tokio::test]
    async fn kou_metering_skips_arrow_flight_paths_to_avoid_double_billing() {
        let tenant = "tenant-grpc-kou-flight-skip";
        let remote_addr = SocketAddr::from(([198, 51, 100, 77], 50125));
        let locality = EdgePolicyContext::classify(remote_addr.ip()).kou_locality;

        let before = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, locality.as_str(), "result"])
            .get();

        let svc = ServiceBuilder::new()
            .layer(GrpcKouMeteringLayer::new())
            .service(unary_service(b"arrow-flight-already-metered-payload"));

        let mut req = HttpRequest::builder()
            .uri("/arrow.flight.protocol.FlightService/DoGet")
            .header("x-tenant-id", tenant)
            .body(())
            .expect("request");
        req.extensions_mut().insert(tcp_info(remote_addr));

        let resp = svc.oneshot(req).await.expect("response");
        assert_eq!(
            drain_body_bytes(resp).await,
            b"arrow-flight-already-metered-payload".len()
        );

        let after = KOU_BYTES_TOTAL
            .with_label_values(&[tenant, locality.as_str(), "result"])
            .get();
        assert_eq!(
            after, before,
            "Arrow Flight paths must be skipped by GrpcKouMeteringLayer (0 double billing)"
        );
    }

    #[tokio::test]
    async fn kou_metering_prefers_auth_context_resolved_tenant_over_raw_header() {
        let auth_tenant = "tenant-grpc-kou-auth-wins";
        let header_tenant = "tenant-grpc-kou-raw-header-ignored";
        let remote_addr = SocketAddr::from(([198, 51, 100, 77], 50126));
        let locality = EdgePolicyContext::classify(remote_addr.ip()).kou_locality;

        let before_auth = KOU_BYTES_TOTAL
            .with_label_values(&[auth_tenant, locality.as_str(), "result"])
            .get();
        let before_header = KOU_BYTES_TOTAL
            .with_label_values(&[header_tenant, locality.as_str(), "result"])
            .get();

        let payload = b"authenticated-tenant-precedence-bytes";
        let svc = ServiceBuilder::new()
            .layer(GrpcKouMeteringLayer::new())
            .service(unary_service(payload));

        let mut req = HttpRequest::builder()
            .uri("/proximadb.v2.ProximaRecordService/Search")
            .header("x-tenant-id", header_tenant)
            .header("x-forwarded-for", "127.0.0.1") // untrusted spoof must be ignored
            .body(())
            .expect("request");
        req.extensions_mut().insert(tcp_info(remote_addr));
        req.extensions_mut().insert(GrpcAuthContext {
            user_context: UnifiedUserContext::anonymous(),
            capability: None,
            resolved_tenant: Some(auth_tenant.to_string()),
            tenant_stable_id: None,
        });

        let resp = svc.oneshot(req).await.expect("response");
        assert_eq!(drain_body_bytes(resp).await, payload.len());

        let after_auth = KOU_BYTES_TOTAL
            .with_label_values(&[auth_tenant, locality.as_str(), "result"])
            .get();
        let after_header = KOU_BYTES_TOTAL
            .with_label_values(&[header_tenant, locality.as_str(), "result"])
            .get();
        assert_eq!(
            (after_auth - before_auth) as usize,
            payload.len(),
            "GrpcAuthContext.resolved_tenant must receive KOU attribution"
        );
        assert_eq!(
            after_header, before_header,
            "raw x-tenant-id header must not override GrpcAuthContext.resolved_tenant"
        );
    }

    fn rate_limited_service(
        max_requests: u32,
        limit_health_endpoints: bool,
    ) -> GrpcRateLimitService<MockService> {
        let state = Arc::new(RateLimitState::new(MiddlewareRateLimitConfig {
            enabled: true,
            max_requests,
            window_duration: Duration::from_secs(60),
            limit_health_endpoints,
            global_max_requests: None,
        }));
        ServiceBuilder::new()
            .layer(GrpcRateLimitLayer::new(state))
            .service(unary_service(b"ok"))
    }

    #[tokio::test]
    async fn rate_limit_allows_within_limit_and_returns_resource_exhausted_with_retry_after() {
        let svc = rate_limited_service(2, false);

        let peer = SocketAddr::from(([198, 51, 100, 88], 55000));
        let make_req = |uri: &'static str| {
            let mut req = HttpRequest::builder().uri(uri).body(()).expect("request");
            req.extensions_mut().insert(tcp_info(peer));
            req
        };

        // First two requests within limit succeed (no grpc-status error header).
        for _ in 0..2 {
            let resp = svc
                .clone()
                .oneshot(make_req("/proximadb.v2.ProximaRecordService/Search"))
                .await
                .expect("ok response");
            assert_eq!(resp.status(), http::StatusCode::OK);
            assert!(
                resp.headers().get("grpc-status").is_none(),
                "within-limit request must reach inner service"
            );
            assert_eq!(drain_body_bytes(resp).await, 2);
        }

        // Third request exceeds limit → HTTP 200 + grpc-status: 8 + retry-after.
        let limited = svc
            .clone()
            .oneshot(make_req("/proximadb.v2.ProximaRecordService/Search"))
            .await
            .expect("rate-limited response");
        assert_eq!(limited.status(), http::StatusCode::OK);
        assert_eq!(
            limited
                .headers()
                .get("grpc-status")
                .and_then(|v| v.to_str().ok()),
            Some("8"),
            "exceeding limit must return gRPC RESOURCE_EXHAUSTED (code 8)"
        );
        assert_eq!(
            limited
                .headers()
                .get(http::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("60"),
            "exceeding limit must include valid retry-after header"
        );

        // Exact unary health probe bypasses rate limiting when bucket is exhausted.
        let health = svc
            .clone()
            .oneshot(make_req("/grpc.health.v1.Health/Check"))
            .await
            .expect("health response");
        assert_eq!(health.status(), http::StatusCode::OK);
        assert!(
            health.headers().get("grpc-status").is_none(),
            "/grpc.health.v1.Health/Check must bypass rate limiting"
        );
        assert_eq!(drain_body_bytes(health).await, 2);

        // Non-Check health paths (/Watch and bogus suffixes) MUST still be rate-limited.
        for path in [
            "/grpc.health.v1.Health/Watch",
            "/grpc.health.v1.Health/Bogus",
        ] {
            let denied = svc
                .clone()
                .oneshot(make_req(path))
                .await
                .expect("rate-limited non-check health path");
            assert_eq!(
                denied
                    .headers()
                    .get("grpc-status")
                    .and_then(|v| v.to_str().ok()),
                Some("8"),
                "{path} must NOT bypass rate limiting"
            );
        }
    }

    #[tokio::test]
    async fn rate_limit_enforces_health_check_when_limit_health_endpoints_is_true() {
        let svc = rate_limited_service(1, true);

        let peer = SocketAddr::from(([198, 51, 100, 89], 55001));
        let health_req = || {
            let mut req = HttpRequest::builder()
                .uri("/grpc.health.v1.Health/Check")
                .body(())
                .expect("request");
            req.extensions_mut().insert(tcp_info(peer));
            req
        };

        let first = svc.clone().oneshot(health_req()).await.expect("first ok");
        assert!(first.headers().get("grpc-status").is_none());

        let second = svc.oneshot(health_req()).await.expect("second limited");
        assert_eq!(
            second
                .headers()
                .get("grpc-status")
                .and_then(|v| v.to_str().ok()),
            Some("8"),
            "/grpc.health.v1.Health/Check must be rate-limited when limit_health_endpoints=true"
        );
    }

    #[test]
    fn grpc_rate_limiter_parser_truth_table() {
        assert_eq!(parse_grpc_rate_limit_rpm(None), None);
        assert_eq!(parse_grpc_rate_limit_rpm(Some("")), None);
        assert_eq!(parse_grpc_rate_limit_rpm(Some("0")), None);
        assert_eq!(parse_grpc_rate_limit_rpm(Some("-10")), None);
        assert_eq!(parse_grpc_rate_limit_rpm(Some("abc")), None);
        assert_eq!(parse_grpc_rate_limit_rpm(Some("120")), Some(120));
        assert_eq!(parse_grpc_rate_limit_rpm(Some(" 300 ")), Some(300));
        assert_eq!(
            parse_grpc_rate_limit_rpm(Some("429496730")),
            Some(429_496_730)
        );
        assert_eq!(
            parse_grpc_rate_limit_rpm(Some("4294967295")),
            Some(u32::MAX)
        );

        assert!(grpc_rate_limiter_from_raw(None).is_none());
        assert!(grpc_rate_limiter_from_raw(Some("0")).is_none());
        assert!(grpc_rate_limiter_from_raw(Some("invalid")).is_none());
        let state = grpc_rate_limiter_from_raw(Some("60")).expect("positive RPM builds state");
        assert!(state.enabled());

        // High RPM values near/above u32::MAX / 10 must saturate rather than
        // overflow/wrap `global_requests_per_minute` in debug or release builds.
        assert_eq!(
            RateLimitConfig::production(429_496_730, 429_496_730).global_requests_per_minute,
            Some(u32::MAX)
        );
        assert_eq!(
            RateLimitConfig::production(u32::MAX, u32::MAX).global_requests_per_minute,
            Some(u32::MAX)
        );
        assert!(
            grpc_rate_limiter_from_raw(Some("429496730"))
                .expect("near-overflow RPM must build without panic")
                .enabled()
        );
        assert!(
            grpc_rate_limiter_from_raw(Some("4294967295"))
                .expect("u32::MAX RPM must build without panic")
                .enabled()
        );
    }
}
