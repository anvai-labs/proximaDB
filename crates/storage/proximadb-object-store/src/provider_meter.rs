//! ADR-100 PR-1: the provider-request meter at the HTTP boundary.
//!
//! Every request `object_store` sends to a cloud provider passes through one
//! `HttpService::call`. [`MeteringHttpConnector`] wraps the connector the
//! factory ([`crate::provider_store`]) hands to each cloud builder, so each
//! physical request — every LIST page, every GET left after range coalescing,
//! every multipart create, part and complete, every retry attempt, every token
//! refresh — is one [`ProviderRequestEntry`].
//!
//! The owner of an entry is read from the task-local per-query trace through an
//! injected [`ProviderMeterSink`] (the root installs one that reads
//! `io_trace::current_handle()`), so this storage crate never depends upward on
//! the observability layer. The sink decides where an entry lands: the owning
//! trace, or the process-level operator line (`_operator`) with a reason.
//!
//! Recording only: PR-1 changes no bill (ADR-100 D5).

use std::any::Any;
use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};

use async_trait::async_trait;
use bytes::Bytes;
use futures::future::BoxFuture;
use http_body::{Body, Frame, SizeHint};
use object_store::ClientOptions;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse,
    HttpResponseBody, HttpService,
};
use proximadb_storage_filesystem_types::ObjectAccessTier;
use url::Url;

/// Test-only gate (ENV_GATE_REGISTRY.adoc, tier *test-only* — never read in a
/// production build): when `1`/`true`/`on` in a test build, a provider request
/// with no owning billing scope fails instead of landing on `_operator/unscoped`.
///
/// How a lane switches it on: the gate is read only under `cfg(test)` of THIS
/// crate or under the crate's test-only feature `strict-metering`. A dependency
/// is built without `cfg(test)`, so the root crate's own test builds (and any
/// integration lane) must be built with `--features strict-metering` (the root
/// crate's feature of the same name forwards to it) AND set the variable; the
/// feature only compiles the read in, the variable turns it on. Without the
/// feature a production build compiles the read out entirely, so a production
/// store always records (never fails) an unscoped request. A test on a store
/// built outside a test target can also pass
/// `ProviderStoreOptions::with_strict(true)` explicitly.
pub const STRICT_UNSCOPED_ENV: &str = "PROXIMADB_METER_STRICT_UNSCOPED";

/// Whether the strict-unscoped test mode is on for this process: test builds
/// and builds with the test-only `strict-metering` feature. See
/// [`STRICT_UNSCOPED_ENV`].
#[cfg(any(test, feature = "strict-metering"))]
pub fn strict_unscoped_from_env() -> bool {
    std::env::var(STRICT_UNSCOPED_ENV)
        .map(|v| parse_strict_flag(&v))
        .unwrap_or(false)
}

/// A production build never reads the gate: see [`STRICT_UNSCOPED_ENV`].
#[cfg(not(any(test, feature = "strict-metering")))]
pub fn strict_unscoped_from_env() -> bool {
    false
}

#[cfg(any(test, feature = "strict-metering"))]
fn parse_strict_flag(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

/// The reserved operator-line tenant label (already refused as a user id by
/// `DrPathBuilder::validate_id`).
pub const OPERATOR_TENANT: &str = "_operator";

/// Which cloud provider a metered store talks to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MeteredProvider {
    S3,
    Azure,
    Gcs,
}

impl MeteredProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::S3 => "s3",
            Self::Azure => "azure",
            Self::Gcs => "gcs",
        }
    }
}

/// The kind of one physical provider request (ADR-100 D2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProviderRequestKind {
    Get,
    GetRange,
    Head,
    Put,
    PutConditional,
    Copy,
    MultipartCreate,
    MultipartPart,
    MultipartComplete,
    MultipartAbort,
    /// A request to any authority other than the storage endpoint (D2a).
    Credential,
    Delete,
    DeleteBulk,
    ListPage,
    /// An unrecognised shape: counted, never dropped.
    Other,
}

impl ProviderRequestKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "get",
            Self::GetRange => "get_range",
            Self::Head => "head",
            Self::Put => "put",
            Self::PutConditional => "put_conditional",
            Self::Copy => "copy",
            Self::MultipartCreate => "multipart_create",
            Self::MultipartPart => "multipart_part",
            Self::MultipartComplete => "multipart_complete",
            Self::MultipartAbort => "multipart_abort",
            Self::Credential => "credential",
            Self::Delete => "delete",
            Self::DeleteBulk => "delete_bulk",
            Self::ListPage => "list_page",
            Self::Other => "other",
        }
    }
}

/// The status class of one attempt (ADR-100 decision 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProviderStatusClass {
    Informational,
    Success,
    Redirect,
    ClientError,
    ServerError,
    /// The connector failed or was cancelled before receiving a response head.
    Transport,
}

impl ProviderStatusClass {
    pub fn from_status(code: u16) -> Self {
        match code {
            0..=199 => Self::Informational,
            200..=299 => Self::Success,
            300..=399 => Self::Redirect,
            400..=499 => Self::ClientError,
            _ => Self::ServerError,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Informational => "1xx",
            Self::Success => "2xx",
            Self::Redirect => "3xx",
            Self::ClientError => "4xx",
            Self::ServerError => "5xx",
            Self::Transport => "transport",
        }
    }
}

/// Why an entry is on the operator line rather than a tenant's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MeterOperatorReason {
    /// A credential request (D2a): never a tenant's cost.
    Auth,
    /// No owning billing scope at the boundary (D3 fail-closed rule).
    Unscoped,
}

impl MeterOperatorReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auth => "auth",
            Self::Unscoped => "unscoped",
        }
    }
}

/// The reason label of a late entry: recorded after its owning trace emitted.
pub const LATE_REASON: &str = "late";

/// A scheme + host + port triple; two requests share an authority when all
/// three match (host compared case-insensitively, the port defaulted by scheme).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Authority {
    scheme: String,
    host: String,
    port: u16,
}

impl Authority {
    /// Build from parts; `None` when the host is missing or the scheme has no
    /// default port and none is given.
    pub fn new(scheme: &str, host: Option<&str>, port: Option<u16>) -> Option<Self> {
        let scheme = scheme.to_ascii_lowercase();
        let host = host?.trim_matches(['[', ']']).to_ascii_lowercase();
        if host.is_empty() {
            return None;
        }
        let port = match port {
            Some(p) => p,
            None => match scheme.as_str() {
                "http" => 80,
                "https" => 443,
                _ => return None,
            },
        };
        Some(Self { scheme, host, port })
    }

    /// The authority of an endpoint URL string.
    pub fn from_url_str(url: &str) -> Option<Self> {
        Url::parse(url).ok().and_then(|u| Self::from_url(&u))
    }

    pub fn from_url(url: &Url) -> Option<Self> {
        Self::new(url.scheme(), url.host_str(), url.port())
    }
}

impl fmt::Display for Authority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}://{}:{}", self.scheme, self.host, self.port)
    }
}

/// One ledger entry (ADR-100 D2). `requests` is 1 for the entry recorded at a
/// response head (or a transport failure) and 0 for the follow-up that carries
/// a streamed body's bytes when the response had no `Content-Length`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderRequestEntry {
    pub provider: MeteredProvider,
    pub kind: ProviderRequestKind,
    pub status: ProviderStatusClass,
    pub requests: u64,
    pub bytes_out: u64,
    pub bytes_in: u64,
    /// Canonical tier (`hot`/`cool`/`cold`/`archive`) from the PUT/copy tier
    /// header, `other` for an unmapped value, empty when absent.
    pub tier: &'static str,
}

/// An opaque captured owner: the root stores its `Arc<IoTrace>` here.
#[derive(Clone)]
pub struct CapturedOwner(Arc<dyn Any + Send + Sync>);

impl CapturedOwner {
    pub fn new<T: Any + Send + Sync>(owner: Arc<T>) -> Self {
        Self(owner)
    }

    /// The captured value, when it is a `T`.
    pub fn downcast<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.0.clone().downcast::<T>().ok()
    }
}

impl fmt::Debug for CapturedOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CapturedOwner(..)")
    }
}

/// Who an entry belongs to, as the connector sees it at the boundary.
#[derive(Debug, Clone)]
pub enum MeterAttribution {
    /// The owning billing scope captured on the caller's task.
    Owner(CapturedOwner),
    /// The operator line, with its reason.
    Operator(MeterOperatorReason),
}

/// The injected owner/recording seam. The root installs one implementation
/// (`io_trace`-backed); tests install their own.
pub trait ProviderMeterSink: Send + Sync + fmt::Debug + 'static {
    /// The billing scope active on the current task, if any. A scope that will
    /// never emit to billing must return `None`, so its entries are `unscoped`.
    fn capture(&self) -> Option<CapturedOwner>;

    /// Record one entry. The sink resolves an `Owner` whose scope already
    /// emitted to that owner with reason `late`, exactly once.
    fn record(&self, attribution: &MeterAttribution, entry: &ProviderRequestEntry);

    /// Run `fut` with `owner` as the current billing scope (the root uses
    /// `io_trace::scope_with_handle`). Used where `object_store` spawns.
    fn scope<'a>(&self, owner: CapturedOwner, fut: BoxFuture<'a, ()>) -> BoxFuture<'a, ()>;
}

static PROVIDER_METER_SINK: OnceLock<Arc<dyn ProviderMeterSink>> = OnceLock::new();

/// Install the process-wide sink. First call wins (a test cannot displace the
/// server's). Stores built before the install carry no sink and pass through.
pub fn install_provider_meter_sink(sink: Arc<dyn ProviderMeterSink>) {
    let _ = PROVIDER_METER_SINK.set(sink);
}

/// The installed process-wide sink, if any.
pub fn provider_meter_sink() -> Option<Arc<dyn ProviderMeterSink>> {
    PROVIDER_METER_SINK.get().cloned()
}

/// Where a metered store finds its sink: the process-wide one, resolved at use
/// time (so a store built before the server installs it is still metered), or
/// an explicit one (tests).
#[derive(Debug, Clone)]
pub enum MeterSinkSource {
    Installed,
    Explicit(Arc<dyn ProviderMeterSink>),
}

impl MeterSinkSource {
    pub fn resolve(&self) -> Option<Arc<dyn ProviderMeterSink>> {
        match self {
            Self::Installed => provider_meter_sink(),
            Self::Explicit(sink) => Some(sink.clone()),
        }
    }
}

fn query_has_key(query: &str, key: &str) -> bool {
    query
        .split('&')
        .any(|pair| pair.split('=').next().is_some_and(|k| k == key))
}

fn query_param<'q>(query: &'q str, key: &str) -> Option<&'q str> {
    query.split('&').find_map(|pair| {
        let mut it = pair.splitn(2, '=');
        match (it.next(), it.next()) {
            (Some(k), v) if k == key => Some(v.unwrap_or("")),
            _ => None,
        }
    })
}

/// Classify one request (ADR-100 D2). `has_header` is case-insensitive.
/// A request to any authority other than `storage` is a credential request
/// (D2a, by exclusion), whatever its shape.
pub fn classify_request(
    method: &str,
    request_authority: Option<&Authority>,
    storage: &Authority,
    query: &str,
    has_header: &dyn Fn(&str) -> bool,
) -> ProviderRequestKind {
    use ProviderRequestKind as K;
    if request_authority != Some(storage) {
        return K::Credential;
    }
    let comp = query_param(query, "comp");
    match method.to_ascii_uppercase().as_str() {
        "GET" => {
            if query_param(query, "list-type") == Some("2") || comp == Some("list") {
                K::ListPage
            } else if has_header("range") {
                K::GetRange
            } else {
                K::Get
            }
        }
        "HEAD" => K::Head,
        "PUT" => {
            if (query_has_key(query, "partNumber") && query_has_key(query, "uploadId"))
                || comp == Some("block")
            {
                K::MultipartPart
            } else if comp == Some("blocklist") {
                K::MultipartComplete
            } else if has_header("x-amz-copy-source")
                || has_header("x-ms-copy-source")
                || has_header("x-goog-copy-source")
            {
                K::Copy
            } else if has_header("if-none-match") || has_header("if-match") {
                K::PutConditional
            } else {
                K::Put
            }
        }
        "POST" => {
            if query_has_key(query, "uploads") {
                K::MultipartCreate
            } else if query_has_key(query, "uploadId") {
                K::MultipartComplete
            } else if query_has_key(query, "delete") || comp == Some("batch") {
                K::DeleteBulk
            } else {
                K::Other
            }
        }
        "DELETE" => {
            if query_has_key(query, "uploadId") {
                K::MultipartAbort
            } else {
                K::Delete
            }
        }
        _ => K::Other,
    }
}

/// Map a provider-native tier header value back to the canonical tier name.
pub fn canonical_tier(provider: MeteredProvider, native: &str) -> &'static str {
    const ALL: [ObjectAccessTier; 4] = [
        ObjectAccessTier::Hot,
        ObjectAccessTier::Cool,
        ObjectAccessTier::Cold,
        ObjectAccessTier::Archive,
    ];
    for tier in ALL {
        let spelled = match provider {
            MeteredProvider::S3 => tier.as_s3_storage_class(),
            MeteredProvider::Azure => tier.as_azure_access_tier(),
            MeteredProvider::Gcs => tier.as_gcs_storage_class(),
        };
        if spelled.eq_ignore_ascii_case(native.trim()) {
            return tier.as_str();
        }
    }
    "other"
}

fn tier_header(provider: MeteredProvider) -> &'static str {
    match provider {
        MeteredProvider::S3 => "x-amz-storage-class",
        MeteredProvider::Azure => "x-ms-access-tier",
        MeteredProvider::Gcs => "x-goog-storage-class",
    }
}

/// The error a strict-mode store returns for an unscoped request.
#[derive(Debug)]
struct UnscopedRequest {
    provider: MeteredProvider,
    kind: ProviderRequestKind,
}

impl fmt::Display for UnscopedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} request issued with no owning billing scope ({STRICT_UNSCOPED_ENV} is on): \
             wrap the work in io_trace::instrument_with_stable_tenant",
            self.provider.as_str(),
            self.kind.as_str()
        )
    }
}

impl std::error::Error for UnscopedRequest {}

/// The meter: an [`HttpConnector`] wrapping the connector that really sends.
#[derive(Debug)]
pub struct MeteringHttpConnector {
    inner: Arc<dyn HttpConnector>,
    provider: MeteredProvider,
    storage: Authority,
    sink: MeterSinkSource,
    strict: bool,
}

impl MeteringHttpConnector {
    pub fn new(
        inner: Arc<dyn HttpConnector>,
        provider: MeteredProvider,
        storage: Authority,
        sink: MeterSinkSource,
        strict: bool,
    ) -> Self {
        Self {
            inner,
            provider,
            storage,
            sink,
            strict,
        }
    }

    /// The storage endpoint authority this connector classifies against.
    pub fn storage_authority(&self) -> &Authority {
        &self.storage
    }
}

impl HttpConnector for MeteringHttpConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        let inner = self.inner.connect(options)?;
        Ok(HttpClient::new(MeteringHttpService {
            inner,
            provider: self.provider,
            storage: self.storage.clone(),
            sink: self.sink.clone(),
            strict: self.strict,
        }))
    }
}

/// Wrap the GCS JSON client's existing connection pool. The JSON media path
/// needs the raw generation and 206 span, which the high-level SDK discards.
pub fn metered_gcs_media_client(client: reqwest::Client, endpoint: &str) -> Option<HttpClient> {
    let url = Url::parse(endpoint).ok()?;
    if url.query().is_some() || url.fragment().is_some() {
        return None;
    }
    Some(HttpClient::new(MeteringHttpService {
        inner: HttpClient::new(client),
        provider: MeteredProvider::Gcs,
        storage: Authority::from_url(&url)?,
        sink: MeterSinkSource::Installed,
        strict: strict_unscoped_from_env(),
    }))
}

#[derive(Debug)]
struct MeteringHttpService {
    inner: HttpClient,
    provider: MeteredProvider,
    storage: Authority,
    sink: MeterSinkSource,
    strict: bool,
}

/// Once dispatched, a transport attempt still counts if its caller drops
/// the future before the response head (e.g. a sibling manifest failed).
/// Use the owner captured at dispatch, even if the cancelling task differs.
struct PendingHead<'a> {
    sink: &'a dyn ProviderMeterSink,
    attribution: &'a MeterAttribution,
    entry: &'a ProviderRequestEntry,
    received: bool,
}

impl Drop for PendingHead<'_> {
    fn drop(&mut self) {
        if !self.received {
            self.sink.record(self.attribution, self.entry);
        }
    }
}

/// Preserve the evidence erased by object_store's unbounded GET decoder.
/// The HTTP layer still reports the provider's actual status and byte count.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnsolicitedS3Partial;

impl MeteringHttpService {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        let whole = self.provider == MeteredProvider::S3
            && req.method() == "GET"
            && !req.headers().contains_key("range");
        let mut response = self.inner.execute(req).await?;
        if whole
            && (response.status().as_u16() == 206
                || response.headers().contains_key("content-range"))
        {
            response.extensions_mut().insert(UnsolicitedS3Partial);
        }
        Ok(response)
    }
}

#[async_trait]
impl HttpService for MeteringHttpService {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        crate::conditional::guarded(req, self.provider, |req| self.meter(req)).await
    }
}

impl MeteringHttpService {
    async fn meter(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        let Some(sink) = self.sink.resolve() else {
            return self.send(req).await;
        };
        let uri = req.uri();
        let request_authority = Authority::new(
            uri.scheme_str().unwrap_or("https"),
            uri.host(),
            uri.port_u16(),
        );
        let headers = req.headers();
        let has_header = |name: &str| headers.contains_key(name);
        let kind = classify_request(
            req.method().as_str(),
            request_authority.as_ref(),
            &self.storage,
            uri.query().unwrap_or(""),
            &has_header,
        );
        // A guarded object GET must never fall through to the operator's
        // credential line, even if the SDK changes its routing rules.
        if kind != ProviderRequestKind::GetRange
            && req
                .extensions()
                .get::<Arc<crate::conditional::RangeGuard>>()
                .is_some()
        {
            return Err(HttpError::new(
                HttpErrorKind::Unknown,
                std::io::Error::other("conditional GET outside metered storage authority"),
            ));
        }
        let tier = headers
            .get(tier_header(self.provider))
            .and_then(|v| v.to_str().ok())
            .map(|v| canonical_tier(self.provider, v))
            .unwrap_or("");
        let bytes_out = req.body().content_length() as u64;
        let attribution = if kind == ProviderRequestKind::Credential {
            MeterAttribution::Operator(MeterOperatorReason::Auth)
        } else {
            match sink.capture() {
                Some(owner) => MeterAttribution::Owner(owner),
                None => {
                    if self.strict {
                        return Err(HttpError::new(
                            HttpErrorKind::Unknown,
                            UnscopedRequest {
                                provider: self.provider,
                                kind,
                            },
                        ));
                    }
                    MeterAttribution::Operator(MeterOperatorReason::Unscoped)
                }
            }
        };
        let mut entry = ProviderRequestEntry {
            provider: self.provider,
            kind,
            status: ProviderStatusClass::Transport,
            requests: 1,
            bytes_out,
            bytes_in: 0,
            tier,
        };
        let response = {
            let mut pending = PendingHead {
                sink: sink.as_ref(),
                attribution: &attribution,
                entry: &entry,
                received: false,
            };
            let response = self.send(req).await?;
            pending.received = true;
            response
        };
        entry.status = ProviderStatusClass::from_status(response.status().as_u16());
        // A HEAD response's Content-Length describes the object, not bytes sent.
        let content_length = if kind == ProviderRequestKind::Head {
            Some(0)
        } else {
            response
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<u64>().ok())
        };
        match content_length {
            Some(n) => {
                entry.bytes_in = n;
                sink.record(&attribution, &entry);
                Ok(response)
            }
            None => {
                sink.record(&attribution, &entry);
                let (parts, body) = response.into_parts();
                let counting = CountingBody {
                    inner: body,
                    counted: 0,
                    pending: Some(PendingBytes {
                        sink,
                        attribution,
                        entry: ProviderRequestEntry {
                            requests: 0,
                            bytes_out: 0,
                            ..entry
                        },
                    }),
                };
                Ok(HttpResponse::from_parts(
                    parts,
                    HttpResponseBody::new(counting),
                ))
            }
        }
    }
}

struct PendingBytes {
    sink: Arc<dyn ProviderMeterSink>,
    attribution: MeterAttribution,
    entry: ProviderRequestEntry,
}

/// A response body with no `Content-Length`: its bytes are counted as they
/// stream and recorded once, when the body ends or is dropped.
struct CountingBody {
    inner: HttpResponseBody,
    counted: u64,
    pending: Option<PendingBytes>,
}

impl CountingBody {
    fn flush(&mut self) {
        if let Some(mut pending) = self.pending.take()
            && self.counted > 0
        {
            pending.entry.bytes_in = self.counted;
            pending.sink.record(&pending.attribution, &pending.entry);
        }
    }
}

impl Body for CountingBody {
    type Data = Bytes;
    type Error = HttpError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.inner).poll_frame(cx);
        match &polled {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    this.counted += data.len() as u64;
                }
            }
            Poll::Ready(None) => this.flush(),
            _ => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for CountingBody {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn storage() -> Authority {
        Authority::new("http", Some("fake-s3.local"), Some(9000)).unwrap_or_else(|| {
            unreachable!("valid authority");
        })
    }

    fn classify(method: &str, query: &str, headers: &[&str]) -> ProviderRequestKind {
        let s = storage();
        let has = |h: &str| headers.iter().any(|x| x.eq_ignore_ascii_case(h));
        classify_request(method, Some(&s), &s, query, &has)
    }

    #[test]
    fn classifies_every_provider_request_shape() {
        use ProviderRequestKind as K;
        assert_eq!(classify("GET", "", &[]), K::Get);
        assert_eq!(classify("GET", "", &["range"]), K::GetRange);
        assert_eq!(classify("GET", "list-type=2&prefix=a", &[]), K::ListPage);
        assert_eq!(
            classify("GET", "restype=container&comp=list", &[]),
            K::ListPage
        );
        assert_eq!(classify("HEAD", "", &[]), K::Head);
        assert_eq!(classify("PUT", "", &[]), K::Put);
        assert_eq!(classify("PUT", "", &["if-none-match"]), K::PutConditional);
        assert_eq!(classify("PUT", "", &["if-match"]), K::PutConditional);
        assert_eq!(classify("PUT", "", &["x-amz-copy-source"]), K::Copy);
        assert_eq!(classify("PUT", "", &["x-ms-copy-source"]), K::Copy);
        assert_eq!(classify("PUT", "", &["x-goog-copy-source"]), K::Copy);
        assert_eq!(classify("POST", "uploads", &[]), K::MultipartCreate);
        assert_eq!(
            classify("PUT", "partNumber=1&uploadId=u", &[]),
            K::MultipartPart
        );
        assert_eq!(
            classify("PUT", "comp=block&blockid=AA", &[]),
            K::MultipartPart
        );
        assert_eq!(classify("POST", "uploadId=u", &[]), K::MultipartComplete);
        assert_eq!(classify("PUT", "comp=blocklist", &[]), K::MultipartComplete);
        assert_eq!(classify("DELETE", "uploadId=u", &[]), K::MultipartAbort);
        assert_eq!(classify("DELETE", "", &[]), K::Delete);
        assert_eq!(classify("POST", "delete", &[]), K::DeleteBulk);
        assert_eq!(
            classify("POST", "restype=container&comp=batch", &[]),
            K::DeleteBulk
        );
        assert_eq!(classify("PATCH", "", &[]), K::Other);
        assert_eq!(classify("POST", "", &[]), K::Other);
    }

    #[test]
    fn a_request_to_another_authority_is_a_credential_request() {
        let s = storage();
        let none = |_: &str| false;
        // Same host, different port: a different authority.
        let other_port = Authority::new("http", Some("fake-s3.local"), Some(9001));
        assert_eq!(
            classify_request("GET", other_port.as_ref(), &s, "", &none),
            ProviderRequestKind::Credential
        );
        // Same host and port, different scheme.
        let other_scheme = Authority::new("https", Some("fake-s3.local"), Some(9000));
        assert_eq!(
            classify_request("GET", other_scheme.as_ref(), &s, "", &none),
            ProviderRequestKind::Credential
        );
        // A data-shaped request (a PUT) to a token host is still a credential.
        let token = Authority::new("http", Some("169.254.170.2"), None);
        assert_eq!(
            classify_request("PUT", token.as_ref(), &s, "", &none),
            ProviderRequestKind::Credential
        );
        // Host case and the scheme's default port do not split an authority.
        let same = Authority::new("HTTP", Some("FAKE-S3.local"), Some(9000));
        assert_eq!(
            classify_request("GET", same.as_ref(), &s, "", &none),
            ProviderRequestKind::Get
        );
        assert_eq!(
            Authority::from_url_str("https://acct.blob.core.windows.net"),
            Authority::new("https", Some("acct.blob.core.windows.net"), Some(443))
        );
    }

    #[test]
    fn tier_headers_map_back_to_canonical_names() {
        assert_eq!(canonical_tier(MeteredProvider::S3, "STANDARD_IA"), "cool");
        assert_eq!(canonical_tier(MeteredProvider::Azure, "Archive"), "archive");
        assert_eq!(canonical_tier(MeteredProvider::Gcs, "COLDLINE"), "cold");
        assert_eq!(
            canonical_tier(MeteredProvider::S3, "REDUCED_REDUNDANCY"),
            "other"
        );
    }

    #[test]
    fn strict_flag_parsing() {
        assert!(parse_strict_flag("1"));
        assert!(parse_strict_flag(" true "));
        assert!(!parse_strict_flag("0"));
        assert!(!parse_strict_flag(""));
    }
}
