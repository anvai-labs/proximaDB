//! Current-object GETs through the ordinary signed, metered provider clients.
//! Validate raw headers before the SDK normalizes them. An SDK retry may
//! repeat the request, but may not silently stitch a different suffix onto it.

use bytes::Bytes;
use http::{HeaderMap, StatusCode};
use object_store::client::{HttpClient, HttpError, HttpErrorKind, HttpRequest, HttpResponse};
use object_store::{GetOptions, GetRange, ObjectStore, path::Path};
use proximadb_storage_filesystem_types::{FilesystemError, FsResult, ObjectCondition, PinnedRange};
use std::sync::Arc;

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::{ClientConfigKey, ClientOptions};

    #[test]
    fn guarded_get_cannot_reenable_system_roots_with_deferred_flags() {
        let mut transport = ProviderTransport {
            ordinary: HttpClient::new(reqwest::Client::new()),
            options: ClientOptions::default(),
            exact: std::sync::OnceLock::new(),
        };
        for (value, allowed) in [
            ("1", false),
            ("TRUE", false),
            ("On", false),
            ("YES", false),
            ("y", false),
            ("unknown", false),
            ("0", true),
            ("no", true),
        ] {
            transport.options =
                ClientOptions::default().with_config(ClientConfigKey::NoSystemCertificates, value);
            assert_eq!(transport.exact_client().is_some(), allowed, "{value}");
        }
    }
}

fn one(headers: &HeaderMap, name: &'static str, expected: &str) -> bool {
    let mut values = headers.get_all(name).iter();
    values
        .next()
        .is_some_and(|v| v.as_bytes() == expected.as_bytes())
        && values.next().is_none()
}

/// The SDK's stock connector follows redirects below the meter. Keep it for
/// ordinary operations. Open at most one no-redirect pool per provider client,
/// lazily on its first guarded GET. Signing and retry still belong to the SDK.
#[derive(Debug)]
pub(crate) struct ProviderConnector;

impl object_store::client::HttpConnector for ProviderConnector {
    fn connect(&self, options: &object_store::ClientOptions) -> object_store::Result<HttpClient> {
        let ordinary = object_store::client::ReqwestConnector::default().connect(options)?;
        Ok(HttpClient::new(ProviderTransport {
            ordinary,
            options: options.clone(),
            exact: std::sync::OnceLock::new(),
        }))
    }
}

struct ProviderTransport {
    ordinary: HttpClient,
    options: object_store::ClientOptions,
    exact: std::sync::OnceLock<Option<HttpClient>>,
}

impl std::fmt::Debug for ProviderTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ProviderTransport")
    }
}

impl ProviderTransport {
    fn exact_client(&self) -> Option<HttpClient> {
        use object_store::ClientConfigKey as Key;
        let value = |key| self.options.get_config_value(&key);
        // ClientOptions retains deferred spellings from object_store's config.
        // Unknown spellings cannot safely weaken the guarded transport.
        let enabled = |key| crate::provider_store::sdk_bool(&value(key)?);
        // Do not silently drop a custom trust policy or bypass an explicit proxy.
        if enabled(Key::NoSystemCertificates)?
            || enabled(Key::AllowInvalidCertificates)?
            || [Key::ProxyUrl, Key::ProxyCaCertificate, Key::ProxyExcludes]
                .into_iter()
                .any(|k| value(k).is_some())
            || self.options.get_default_headers().is_some()
        {
            return None;
        }
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .https_only(!enabled(Key::AllowHttp)?)
            .no_gzip()
            .no_brotli()
            .no_zstd()
            .no_deflate();
        if let Some(v) = value(Key::Timeout) {
            builder = builder.timeout(humantime::parse_duration(&v).ok()?);
        }
        if let Some(v) = value(Key::ConnectTimeout) {
            builder = builder.connect_timeout(humantime::parse_duration(&v).ok()?);
        }
        if let Some(v) = value(Key::ReadTimeout) {
            builder = builder.read_timeout(humantime::parse_duration(&v).ok()?);
        }
        if enabled(Key::Http1Only)? {
            builder = builder.http1_only();
        }
        if enabled(Key::Http2Only)? {
            builder = builder.http2_prior_knowledge();
        }
        if let Some(v) = value(Key::UserAgent) {
            builder = builder.user_agent(v);
        }
        builder.build().ok().map(HttpClient::new)
    }
}

#[async_trait::async_trait]
impl object_store::client::HttpService for ProviderTransport {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        if req.extensions().get::<Arc<RangeGuard>>().is_none() {
            return self.ordinary.execute(req).await;
        }
        let client = self
            .exact
            .get_or_init(|| self.exact_client())
            .as_ref()
            .ok_or_else(|| {
                HttpError::new(
                    HttpErrorKind::Unknown,
                    std::io::Error::other("unsupported conditional HTTP configuration"),
                )
            })?;
        client.execute(req).await
    }
}

/// The same wire checks apply to signed SDK requests and GCS JSON media GETs.
pub struct RangeGuard {
    target: String,
    range: String,
    content_range: String,
    length: String,
    identity: (&'static str, String),
}

impl RangeGuard {
    pub fn new(request: PinnedRange<'_>) -> Self {
        let identity = match request.pin().condition() {
            ObjectCondition::ETag(tag) => ("etag", tag.clone()),
            ObjectCondition::GcsGeneration(generation) => {
                ("x-goog-generation", generation.to_string())
            }
        };
        let range = request.range();
        Self {
            target: request.pin().path().into(),
            range: request.range_header(),
            content_range: request.content_range(),
            length: (range.end - range.start).to_string(),
            identity,
        }
    }

    fn targets_current_object(
        &self,
        provider: crate::provider_meter::MeteredProvider,
        uri: &http::Uri,
    ) -> bool {
        use crate::provider_meter::MeteredProvider;
        // Use the transport's URL parser before classifying the host. In
        // particular, DNS case and IDNA must not change which rule applies.
        let Ok(url) = url::Url::parse(&uri.to_string()) else {
            return false;
        };
        let Some(host) = url.host_str() else {
            return false;
        };
        if !matches!(url.scheme(), "http" | "https")
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || host.ends_with('.')
            || url.path() != uri.path()
            || url.path().ends_with('/')
        {
            return false;
        }
        let Some((scheme, full)) = self.target.split_once("://") else {
            return false;
        };
        let Some((bucket, key)) = full.split_once('/') else {
            return false;
        };
        let Ok(path) = Path::from_url_path(uri.path()) else {
            return false;
        };
        let path = path.as_ref();
        match (provider, scheme) {
            (MeteredProvider::S3, "s3" | "s3a") => {
                // A path alone cannot establish the bucket on a virtual host.
                // Require exactly one interpretation, including for dotted buckets.
                let name = host
                    .strip_suffix(".amazonaws.com")
                    .or_else(|| host.strip_suffix(".amazonaws.com.cn"));
                let Some(name) = name else {
                    // A trusted custom endpoint must use path-style addressing.
                    return path == full;
                };
                let is_service = |name: &str| {
                    name == "s3"
                        || name.strip_prefix("s3.").is_some_and(|region| {
                            !region.is_empty()
                                && region
                                    .bytes()
                                    .all(|c| c.is_ascii_alphanumeric() || c == b'-')
                        })
                };
                if is_service(name) {
                    path == full
                } else {
                    path == key
                        && name
                            .strip_prefix(bucket)
                            .and_then(|s| s.strip_prefix('.'))
                            .is_some_and(is_service)
                }
            }
            (MeteredProvider::Azure, "az" | "azure" | "abfs" | "adls") => {
                // Azurite prefixes the emulator account. Arbitrary prefix
                // removal could select a blob in another container.
                path == full
                    || (matches!(host, "127.0.0.1" | "localhost" | "[::1]")
                        && path.strip_prefix("devstoreaccount1/") == Some(full))
            }
            _ => false,
        }
    }

    pub fn accepts(&self, status: StatusCode, headers: &HeaderMap) -> bool {
        status == StatusCode::PARTIAL_CONTENT
            && one(headers, self.identity.0, &self.identity.1)
            && one(headers, "content-range", &self.content_range)
            && one(headers, "content-length", &self.length)
    }
}

#[derive(Clone, Copy)]
struct Verified;

// Validate above metering so even a malformed successful response is charged
// once with its real status. Leave provider errors to the existing SDK policy.
pub(crate) async fn guarded<F, Fut>(
    req: HttpRequest,
    provider: crate::provider_meter::MeteredProvider,
    send: F,
) -> Result<HttpResponse, HttpError>
where
    F: FnOnce(HttpRequest) -> Fut,
    Fut: std::future::Future<Output = Result<HttpResponse, HttpError>>,
{
    let Some(guard) = req.extensions().get::<Arc<RangeGuard>>().cloned() else {
        return send(req).await;
    };
    let rejected = || {
        HttpError::new(
            HttpErrorKind::Unknown,
            std::io::Error::other("invalid conditional range exchange"),
        )
    };
    if req.method() != "GET"
        || !guard.targets_current_object(provider, req.uri())
        || !one(req.headers(), "if-match", &guard.identity.1)
        || !one(req.headers(), "range", &guard.range)
    {
        return Err(rejected());
    }
    let mut res = send(req).await?;
    if res.status().is_success() {
        if !guard.accepts(res.status(), res.headers()) {
            return Err(rejected());
        }
        res.extensions_mut().insert(Verified);
    }
    Ok(res)
}

/// The caller selects an S3 or Azure store for the pin's bucket/container.
pub async fn get_range(
    store: &dyn ObjectStore,
    key: &Path,
    request: PinnedRange<'_>,
) -> FsResult<Bytes> {
    let invalid = || FilesystemError::InvalidOperation("unverified conditional range".into());
    // Ordinary object_store writers use Path::from, which can rewrite special
    // characters. Never send a signed request against a different raw key.
    let (_, raw_key) = request
        .pin()
        .path()
        .split_once("://")
        .and_then(|(_, rest)| rest.split_once('/'))
        .ok_or_else(invalid)?;
    if key.as_ref() != raw_key {
        return Err(invalid());
    }
    let ObjectCondition::ETag(tag) = request.pin().condition() else {
        return Err(invalid());
    };
    let mut options = GetOptions {
        if_match: Some(tag.clone()),
        range: Some(GetRange::Bounded(request.range())),
        ..Default::default()
    };
    options
        .extensions
        .insert(Arc::new(RangeGuard::new(request)));
    let result = store.get_opts(key, options).await.map_err(|e| match e {
        object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. } => {
            FilesystemError::PermissionDenied("conditional GET denied".into())
        }
        object_store::Error::NotFound { .. } => {
            FilesystemError::NotFound("conditional object".into())
        }
        object_store::Error::Precondition { .. } => invalid(),
        _ => FilesystemError::Network("conditional GET failed".into()),
    })?;
    if result.extensions.get::<Verified>().is_none()
        || result.meta.e_tag.as_ref() != Some(tag)
        || result.meta.size != request.pin().size()
        || result.range != request.range()
    {
        return Err(invalid());
    }
    let bytes = result.bytes().await.map_err(|_| invalid())?;
    if bytes.len() as u64 != request.range().end - request.range().start {
        return Err(invalid());
    }
    Ok(bytes)
}
