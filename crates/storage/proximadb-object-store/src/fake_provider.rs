//! ADR-100 D4 test fixture: an in-process fake provider.
//!
//! An [`HttpConnector`] whose service answers S3- and Azure-shaped requests from
//! an in-memory map, plus OAuth token requests, and records every request it
//! received. It is plugged in *under* the [`crate::provider_meter::MeteringHttpConnector`]
//! (through `ProviderStoreOptions::with_connector`), so a test compares the
//! meter's ledger with the requests the fake actually served.
//!
//! Path-style addressing only: S3 `/{bucket}/{key}`, Azure `/{container}/{blob}`.
//! Test support; compiled only for tests and the `fake-provider` feature.

use std::collections::{BTreeMap, HashMap};
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use http_body::Body;
use object_store::ClientOptions;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpRequest, HttpRequestBody, HttpResponse,
    HttpResponseBody, HttpService,
};

const LAST_MODIFIED_HTTP: &str = "Thu, 10 Dec 2026 00:00:00 GMT";
const LAST_MODIFIED_ISO: &str = "2026-12-10T00:00:00.000Z";

/// One request the fake received.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceivedRequest {
    pub method: String,
    /// `host:port`.
    pub authority: String,
    pub path: String,
    pub query: String,
    /// The status the fake answered with.
    pub status: u16,
}

#[derive(Debug, Default)]
struct FakeState {
    objects: BTreeMap<String, Bytes>,
    received: Vec<ReceivedRequest>,
    list_page_size: Option<usize>,
    /// Serve this many data requests, then answer N with this status.
    inject: Option<(u32, u32, u16)>,
    /// After this many more data requests, store these bytes at this path.
    replace: Option<(u32, String, Bytes)>,
    /// Answer a copy with 200 and an error in the body, and store nothing.
    broken_copies: bool,
    /// Omit `Content-Length` on LIST responses (exercises the streamed count).
    chunked_lists: bool,
    token_expires_in_secs: u64,
    s3_uploads: HashMap<String, (String, BTreeMap<u32, Bytes>)>,
    next_upload: u64,
    azure_blocks: HashMap<String, HashMap<String, Bytes>>,
}

/// See the module docs. Cheap to clone; clones share state.
#[derive(Debug, Clone, Default)]
pub struct FakeProvider {
    state: Arc<Mutex<FakeState>>,
}

impl FakeProvider {
    pub fn new() -> Self {
        let fake = Self::default();
        fake.lock().token_expires_in_secs = 3600;
        fake
    }

    fn lock(&self) -> MutexGuard<'_, FakeState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Return at most `n` entries per LIST page.
    pub fn with_list_page_size(self, n: usize) -> Self {
        self.lock().list_page_size = Some(n.max(1));
        self
    }

    /// Answer LIST pages without a `Content-Length`.
    pub fn with_chunked_lists(self) -> Self {
        self.lock().chunked_lists = true;
        self
    }

    /// Token lifetime handed out by the token endpoint.
    pub fn with_token_expires_in(self, secs: u64) -> Self {
        self.lock().token_expires_in_secs = secs;
        self
    }

    /// Answer the next `n` data requests (not token requests) with `status`.
    pub fn fail_next(&self, n: u32, status: u16) {
        self.fail_after(0, n, status);
    }

    /// Serve `served` data requests, then answer the next `n` with `status`.
    pub fn fail_after(&self, served: u32, n: u32, status: u16) {
        self.lock().inject = Some((served, n, status));
    }

    /// Serve `served` data requests, then store `bytes` at `path`, as another
    /// writer would.
    pub fn replace_after(&self, served: u32, path: &str, bytes: impl Into<Bytes>) {
        self.lock().replace = Some((served, path.to_string(), bytes.into()));
    }

    /// Answer every copy with 200 and an error in the body, storing nothing, as
    /// S3 may.
    pub fn break_copies(&self) {
        self.lock().broken_copies = true;
    }

    /// Seed an object at `path` (e.g. `/bucket/key`).
    pub fn seed(&self, path: &str, bytes: impl Into<Bytes>) {
        self.lock().objects.insert(path.to_string(), bytes.into());
    }

    pub fn object(&self, path: &str) -> Option<Bytes> {
        self.lock().objects.get(path).cloned()
    }

    /// Every request received so far.
    pub fn received(&self) -> Vec<ReceivedRequest> {
        self.lock().received.clone()
    }

    pub fn clear_received(&self) {
        self.lock().received.clear();
    }
}

impl HttpConnector for FakeProvider {
    fn connect(&self, _options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(FakeService { fake: self.clone() }))
    }
}

#[derive(Debug)]
struct FakeService {
    fake: FakeProvider,
}

fn query_pairs(query: &str) -> HashMap<String, String> {
    url::form_urlencoded::parse(query.as_bytes())
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

async fn collect(mut body: HttpRequestBody) -> Bytes {
    let mut out = BytesMut::new();
    while let Some(frame) = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        if let Ok(frame) = frame
            && let Some(data) = frame.data_ref()
        {
            out.extend_from_slice(data);
        }
    }
    out.freeze()
}

fn respond(status: u16, headers: &[(&str, String)], body: Bytes, length: bool) -> HttpResponse {
    let len = body.len();
    let mut response = HttpResponse::new(HttpResponseBody::from(body));
    *response.status_mut() =
        http::StatusCode::from_u16(status).unwrap_or(http::StatusCode::INTERNAL_SERVER_ERROR);
    let headers_mut = response.headers_mut();
    for (name, value) in headers {
        if let (Ok(n), Ok(v)) = (
            http::HeaderName::from_bytes(name.as_bytes()),
            http::HeaderValue::from_str(value),
        ) {
            headers_mut.insert(n, v);
        }
    }
    if length {
        headers_mut.insert(http::header::CONTENT_LENGTH, http::HeaderValue::from(len));
    }
    response
}

fn object_headers(bytes: &Bytes) -> Vec<(&'static str, String)> {
    vec![
        ("etag", format!("\"e{}\"", bytes.len())),
        ("last-modified", LAST_MODIFIED_HTTP.to_string()),
    ]
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn parse_range(header: &str, size: usize) -> Option<(usize, usize)> {
    let spec = header.trim().strip_prefix("bytes=")?;
    let (start, end) = spec.split_once('-')?;
    let last = size.checked_sub(1)?;
    if start.is_empty() {
        // A suffix range (`bytes=-N`): the last N bytes, as S3 answers it. A
        // parquet footer read asks for exactly this shape.
        let suffix: usize = end.parse().ok()?;
        let start = size.saturating_sub(suffix);
        return (start <= last).then_some((start, last));
    }
    let start: usize = start.parse().ok()?;
    let end: usize = if end.is_empty() {
        last
    } else {
        end.parse::<usize>().ok()?.min(last)
    };
    (start <= end).then_some((start, end))
}

impl FakeState {
    fn list_page(
        &self,
        bucket: &str,
        prefix: &str,
        token: Option<&str>,
    ) -> (Vec<(String, usize)>, Option<String>) {
        let root = format!("/{bucket}/");
        let all: Vec<(String, usize)> = self
            .objects
            .iter()
            .filter_map(|(k, v)| {
                k.strip_prefix(&root)
                    .filter(|name| name.starts_with(prefix))
                    .map(|name| (name.to_string(), v.len()))
            })
            .collect();
        let start: usize = token.and_then(|t| t.parse().ok()).unwrap_or(0);
        let size = self.list_page_size.unwrap_or(1000);
        let end = (start + size).min(all.len());
        let next = (end < all.len()).then(|| end.to_string());
        (all.get(start..end).unwrap_or_default().to_vec(), next)
    }

    fn handle(
        &mut self,
        method: &str,
        path: &str,
        q: &HashMap<String, String>,
        headers: &http::HeaderMap,
        body: Bytes,
    ) -> HttpResponse {
        let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
        let bucket = path
            .trim_start_matches('/')
            .split('/')
            .next()
            .unwrap_or("")
            .to_string();
        match method {
            "GET" if q.get("list-type").is_some_and(|v| v == "2") => {
                let prefix = q.get("prefix").map(String::as_str).unwrap_or("");
                let (page, next) = self.list_page(
                    &bucket,
                    prefix,
                    q.get("continuation-token").map(String::as_str),
                );
                let mut xml =
                    String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?><ListBucketResult>");
                for (key, size) in &page {
                    xml.push_str(&format!(
                        "<Contents><Key>{}</Key><Size>{size}</Size><LastModified>{LAST_MODIFIED_ISO}</LastModified><ETag>\"e{size}\"</ETag></Contents>",
                        xml_escape(key)
                    ));
                }
                if let Some(next) = next {
                    xml.push_str(&format!(
                        "<IsTruncated>true</IsTruncated><NextContinuationToken>{next}</NextContinuationToken>"
                    ));
                }
                xml.push_str("</ListBucketResult>");
                respond(200, &[], Bytes::from(xml), !self.chunked_lists)
            }
            "GET" if q.get("comp").is_some_and(|v| v == "list") => {
                let prefix = q.get("prefix").map(String::as_str).unwrap_or("");
                let (page, next) =
                    self.list_page(&bucket, prefix, q.get("marker").map(String::as_str));
                let mut xml = String::from(
                    "<?xml version=\"1.0\" encoding=\"utf-8\"?><EnumerationResults><Blobs>",
                );
                for (name, size) in &page {
                    xml.push_str(&format!(
                        "<Blob><Name>{}</Name><Properties><Last-Modified>{LAST_MODIFIED_HTTP}</Last-Modified><Content-Length>{size}</Content-Length><Content-Type>application/octet-stream</Content-Type><Etag>\"e{size}\"</Etag></Properties></Blob>",
                        xml_escape(name)
                    ));
                }
                xml.push_str("</Blobs>");
                match next {
                    Some(next) => xml.push_str(&format!("<NextMarker>{next}</NextMarker>")),
                    None => xml.push_str("<NextMarker />"),
                }
                xml.push_str("</EnumerationResults>");
                respond(200, &[], Bytes::from(xml), !self.chunked_lists)
            }
            "GET" | "HEAD" => {
                let Some(bytes) = self.objects.get(path).cloned() else {
                    return respond(404, &[], Bytes::new(), true);
                };
                let mut headers = object_headers(&bytes);
                if header("if-match").is_some_and(|wanted| wanted != headers[0].1) {
                    return respond(412, &[], Bytes::new(), true);
                }
                if method == "HEAD" {
                    let mut r = respond(200, &headers, Bytes::new(), false);
                    r.headers_mut().insert(
                        http::header::CONTENT_LENGTH,
                        http::HeaderValue::from(bytes.len()),
                    );
                    return r;
                }
                match header("range").and_then(|r| parse_range(r, bytes.len())) {
                    Some((start, end)) => {
                        headers.push((
                            "content-range",
                            format!("bytes {start}-{end}/{}", bytes.len()),
                        ));
                        respond(206, &headers, bytes.slice(start..=end), true)
                    }
                    None => respond(200, &headers, bytes, true),
                }
            }
            "PUT" if q.contains_key("partNumber") && q.contains_key("uploadId") => {
                let part: u32 = q
                    .get("partNumber")
                    .and_then(|p| p.parse().ok())
                    .unwrap_or(0);
                let id = q.get("uploadId").cloned().unwrap_or_default();
                match self.s3_uploads.get_mut(&id) {
                    Some((_, parts)) => {
                        parts.insert(part, body);
                        respond(200, &[("etag", format!("\"p{part}\""))], Bytes::new(), true)
                    }
                    None => respond(404, &[], Bytes::new(), true),
                }
            }
            "PUT" if q.get("comp").is_some_and(|v| v == "block") => {
                let id = q.get("blockid").cloned().unwrap_or_default();
                self.azure_blocks
                    .entry(path.to_string())
                    .or_default()
                    .insert(id, body);
                respond(201, &[], Bytes::new(), true)
            }
            "PUT" if q.get("comp").is_some_and(|v| v == "blocklist") => {
                let text = String::from_utf8_lossy(&body).to_string();
                let blocks = self.azure_blocks.remove(path).unwrap_or_default();
                let mut out = BytesMut::new();
                for chunk in text.split("<Uncommitted>").skip(1) {
                    let id = chunk.split("</Uncommitted>").next().unwrap_or("");
                    if let Some(b) = blocks.get(id) {
                        out.extend_from_slice(b);
                    }
                }
                let bytes = out.freeze();
                let headers = object_headers(&bytes);
                self.objects.insert(path.to_string(), bytes);
                respond(201, &headers, Bytes::new(), true)
            }
            "PUT" => {
                if header("if-none-match") == Some("*") && self.objects.contains_key(path) {
                    return respond(412, &[], Bytes::new(), true);
                }
                let source = header("x-amz-copy-source").or_else(|| header("x-ms-copy-source"));
                if source.is_some() && self.broken_copies {
                    let xml = "<Error><Code>AccessDenied</Code></Error>";
                    return respond(200, &[], Bytes::from(xml), true);
                }
                let bytes = match source {
                    Some(src) => {
                        // S3 sends `bucket/key`; Azure sends a full URL.
                        let src = match src.split_once("://") {
                            Some((_, rest)) => rest.find('/').map(|i| &rest[i..]).unwrap_or(rest),
                            None => src,
                        };
                        let src = if src.starts_with('/') {
                            src.to_string()
                        } else {
                            format!("/{src}")
                        };
                        match self.objects.get(&src) {
                            Some(b) => b.clone(),
                            None => return respond(404, &[], Bytes::new(), true),
                        }
                    }
                    None => body,
                };
                let headers = object_headers(&bytes);
                self.objects.insert(path.to_string(), bytes);
                respond(
                    if source.is_some() { 202 } else { 201 },
                    &headers,
                    Bytes::new(),
                    true,
                )
            }
            "POST" if q.contains_key("uploads") => {
                self.next_upload += 1;
                let id = format!("upload-{}", self.next_upload);
                self.s3_uploads
                    .insert(id.clone(), (path.to_string(), BTreeMap::new()));
                let xml = format!(
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?><InitiateMultipartUploadResult><Bucket>{bucket}</Bucket><Key>k</Key><UploadId>{id}</UploadId></InitiateMultipartUploadResult>"
                );
                respond(200, &[], Bytes::from(xml), true)
            }
            "POST" if q.contains_key("uploadId") => {
                let id = q.get("uploadId").cloned().unwrap_or_default();
                let Some((target, parts)) = self.s3_uploads.remove(&id) else {
                    return respond(404, &[], Bytes::new(), true);
                };
                let mut out = BytesMut::new();
                for bytes in parts.values() {
                    out.extend_from_slice(bytes);
                }
                self.objects.insert(target, out.freeze());
                let xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><CompleteMultipartUploadResult><ETag>\"done\"</ETag></CompleteMultipartUploadResult>";
                respond(200, &[], Bytes::from(xml), true)
            }
            "POST" if q.contains_key("delete") => {
                // S3 DeleteObjects: `object_store` 0.14 deletes even one key this way.
                let text = String::from_utf8_lossy(&body).to_string();
                let mut xml =
                    String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?><DeleteResult>");
                for chunk in text.split("<Key>").skip(1) {
                    let key = chunk.split("</Key>").next().unwrap_or("");
                    self.objects.remove(&format!("/{bucket}/{key}"));
                    xml.push_str(&format!("<Deleted><Key>{key}</Key></Deleted>"));
                }
                xml.push_str("</DeleteResult>");
                respond(200, &[], Bytes::from(xml), true)
            }
            "DELETE" if q.contains_key("uploadId") => {
                let id = q.get("uploadId").cloned().unwrap_or_default();
                self.s3_uploads.remove(&id);
                respond(204, &[], Bytes::new(), true)
            }
            "DELETE" => {
                self.objects.remove(path);
                respond(
                    if bucket.is_empty() { 404 } else { 204 },
                    &[],
                    Bytes::new(),
                    true,
                )
            }
            _ => respond(400, &[], Bytes::new(), true),
        }
    }
}

#[async_trait]
impl HttpService for FakeService {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        let (parts, body) = req.into_parts();
        let body = collect(body).await;
        let method = parts.method.as_str().to_string();
        let path = percent_decode(parts.uri.path());
        let query = parts.uri.query().unwrap_or("").to_string();
        let authority = parts
            .uri
            .authority()
            .map(|a| a.as_str().to_string())
            .unwrap_or_default();
        let q = query_pairs(&query);
        let mut state = self.fake.lock();
        let response = if method == "POST" && path.ends_with("/oauth2/v2.0/token") {
            let body = format!(
                "{{\"access_token\":\"fake-token\",\"expires_in\":{},\"token_type\":\"Bearer\"}}",
                state.token_expires_in_secs
            );
            respond(
                200,
                &[("content-type", "application/json".to_string())],
                Bytes::from(body),
                true,
            )
        } else if let Some((0, n, status)) = state.inject.filter(|(_, n, _)| *n > 0) {
            state.inject = (n > 1).then_some((0, n - 1, status));
            respond(status, &[], Bytes::new(), true)
        } else {
            if let Some((served, _, _)) = state.inject.as_mut() {
                *served = served.saturating_sub(1);
            }
            let response = state.handle(&method, &path, &q, &parts.headers, body);
            match state.replace.take() {
                Some((served, path, bytes)) if served <= 1 => {
                    state.objects.insert(path, bytes);
                }
                Some((served, path, bytes)) => state.replace = Some((served - 1, path, bytes)),
                None => {}
            }
            response
        };
        state.received.push(ReceivedRequest {
            method,
            authority,
            path,
            query,
            status: response.status().as_u16(),
        });
        Ok(response)
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let Some(hex) = s.get(i + 1..i + 3)
            && let Ok(b) = u8::from_str_radix(hex, 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod range_tests {
    use super::parse_range;

    /// S3 answers the three `Range` shapes. The suffix shape (`bytes=-N`) is
    /// what a parquet footer read asks for; before this the fake answered it
    /// with 200 and `object_store` rejected the response.
    #[test]
    fn every_range_shape_is_answered() {
        assert_eq!(parse_range("bytes=3-7", 100), Some((3, 7)));
        assert_eq!(parse_range("bytes=5-", 100), Some((5, 99)));
        assert_eq!(parse_range("bytes=-8", 100), Some((92, 99)));
        assert_eq!(parse_range("bytes=-200", 100), Some((0, 99)));
        assert_eq!(parse_range("bytes=-0", 100), None);
        assert_eq!(parse_range("bytes=120-130", 100), None);
        assert_eq!(parse_range("bytes=7-3", 100), None);
        assert_eq!(parse_range("items=0-1", 100), None);
    }
}
