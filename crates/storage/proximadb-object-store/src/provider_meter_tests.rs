//! ADR-100 PR-1 acceptance: the fake-provider suite. Every test compares the
//! meter's ledger with the requests the fake provider actually served.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::TryStreamExt;
use futures::future::BoxFuture;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload, WriteMultipart};

use crate::ProximaObjectStore;
use crate::fake_provider::FakeProvider;
use crate::provider_meter::{
    CapturedOwner, MeterAttribution, ProviderMeterSink, ProviderRequestEntry,
    ProviderRequestKind as K,
};
use crate::provider_store::{ProviderStoreOptions, provider_store};

tokio::task_local! {
    static OWNER: Arc<String>;
}

/// A sink whose "billing scope" is a task-local owner name.
#[derive(Debug, Default)]
struct TestSink {
    entries: Mutex<Vec<(String, ProviderRequestEntry)>>,
}

impl TestSink {
    fn entries(&self) -> Vec<(String, ProviderRequestEntry)> {
        self.entries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Request entries (requests == 1) as (owner, kind).
    fn requests(&self) -> Vec<(String, K)> {
        self.entries()
            .into_iter()
            .filter(|(_, e)| e.requests == 1)
            .map(|(o, e)| (o, e.kind))
            .collect()
    }

    fn count(&self, owner: &str, kind: K) -> usize {
        self.requests()
            .iter()
            .filter(|(o, k)| o == owner && *k == kind)
            .count()
    }
}

impl ProviderMeterSink for TestSink {
    fn capture(&self) -> Option<CapturedOwner> {
        OWNER.try_with(|o| CapturedOwner::new(o.clone())).ok()
    }

    fn record(&self, attribution: &MeterAttribution, entry: &ProviderRequestEntry) {
        let owner = match attribution {
            MeterAttribution::Owner(o) => o
                .downcast::<String>()
                .map(|s| s.as_str().to_string())
                .unwrap_or_else(|| "?".into()),
            MeterAttribution::Operator(r) => format!("_operator/{}", r.as_str()),
        };
        self.entries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((owner, entry.clone()));
    }

    fn scope<'a>(&self, owner: CapturedOwner, fut: BoxFuture<'a, ()>) -> BoxFuture<'a, ()> {
        match owner.downcast::<String>() {
            Some(o) => Box::pin(OWNER.scope(o, fut)),
            None => fut,
        }
    }
}

const S3_ENDPOINT: &str = "http://fake-s3.local:9000";
const AZURE_ENDPOINT: &str = "http://fake-azure.local:10000";

fn s3(fake: &FakeProvider, sink: &Arc<TestSink>, strict: bool) -> Arc<dyn ObjectStore> {
    s3_connector(Arc::new(fake.clone()), sink, strict)
}

fn s3_connector(
    connector: Arc<dyn object_store::client::HttpConnector>,
    sink: &Arc<TestSink>,
    strict: bool,
) -> Arc<dyn ObjectStore> {
    let opts = s3_options(connector)
        .with_sink(sink.clone())
        .with_strict(strict);
    provider_store("s3://bucket", opts)
        .expect("build s3 store")
        .0
}

fn s3_options(connector: Arc<dyn object_store::client::HttpConnector>) -> ProviderStoreOptions {
    ProviderStoreOptions::new()
        .with_config("aws_endpoint", S3_ENDPOINT)
        .with_config("aws_access_key_id", "k")
        .with_config("aws_secret_access_key", "s")
        .with_config("aws_region", "us-east-1")
        .with_config("aws_virtual_hosted_style_request", "false")
        .with_config("allow_http", "true")
        .with_connector(connector)
}

fn azure(
    fake: &FakeProvider,
    sink: &Arc<TestSink>,
    extra: &[(&str, &str)],
) -> Arc<dyn ObjectStore> {
    let mut opts = ProviderStoreOptions::new()
        .with_config("azure_storage_account_name", "acct")
        .with_config("azure_storage_endpoint", AZURE_ENDPOINT)
        .with_config("allow_http", "true");
    for (k, v) in extra {
        opts = opts.with_config(*k, *v);
    }
    let opts = opts
        .with_connector(Arc::new(fake.clone()))
        .with_sink(sink.clone())
        .with_strict(false);
    provider_store("az://container", opts)
        .expect("build azure store")
        .0
}

fn owned<F: std::future::Future>(
    name: &str,
    fut: F,
) -> tokio::task::futures::TaskLocalFuture<Arc<String>, F> {
    OWNER.scope(Arc::new(name.to_string()), fut)
}

mod conditional_tests;

#[tokio::test]
async fn ordered_s3_whole_get_rejects_unsolicited_partial_responses_with_or_without_a_sink() {
    use futures::StreamExt;
    use object_store::client::{
        HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse, HttpService,
    };

    #[derive(Clone, Debug)]
    struct ShortReply(HttpClient);
    impl HttpConnector for ShortReply {
        fn connect(&self, _: &object_store::ClientOptions) -> object_store::Result<HttpClient> {
            Ok(HttpClient::new(self.clone()))
        }
    }
    #[async_trait::async_trait]
    impl HttpService for ShortReply {
        async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
            let whole = !req.headers().contains_key("range");
            let header_only = req.uri().path().ends_with("/header");
            let status_only = req.uri().path().ends_with("/status");
            let mut response = self.0.execute(req).await?;
            if whole && !header_only {
                *response.status_mut() = http::StatusCode::PARTIAL_CONTENT;
            }
            if whole && !status_only {
                response
                    .headers_mut()
                    .insert("content-range", "bytes 0-5/65536".parse().unwrap());
            }
            Ok(response)
        }
    }
    let fake = FakeProvider::new();
    for name in ["obj", "header", "status"] {
        fake.seed(&format!("/bucket/{name}"), Bytes::from_static(b"prefix"));
    }
    let sink = Arc::new(TestSink::default());
    let connector = Arc::new(ShortReply(fake.connect(&Default::default()).unwrap()));
    for opts in [
        s3_options(connector.clone())
            .with_strict(true)
            .with_sink(sink.clone()),
        s3_options(connector).with_strict(false),
    ] {
        let (inner, path) = provider_store("s3://bucket", opts).unwrap();
        let store = ProximaObjectStore::from_factory("s3://bucket", inner, path);
        owned("partial", async {
            for (name, width) in ["obj", "header", "status"]
                .into_iter()
                .flat_map(|name| [1, 4].map(|w| (name, w)))
            {
                let stream = store.get_ordered(vec![Path::from(name)], width.try_into().unwrap());
                futures::pin_mut!(stream);
                let err = stream
                    .next()
                    .await
                    .unwrap()
                    .expect_err("partial GET returned as whole");
                assert!(err.to_string().contains("partial"), "{err}");
                assert!(stream.next().await.is_none());
            }
            assert_eq!(
                store.get_range(&Path::from("obj"), 1..4).await.unwrap(),
                "ref"
            );
        })
        .await;
    }
    // Transport receipts still belong to the original caller, even if
    // the storage layer cannot accept the response as a whole object.
    assert_eq!(fake.received().len(), 14);
    assert_eq!(sink.count("partial", K::Get), 6);
    assert_eq!(sink.count("partial", K::GetRange), 1);
}

#[tokio::test]
async fn ordered_get_overlaps_headers_preserving_order_and_owner() {
    use futures::StreamExt;
    use object_store::client::{
        HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse, HttpResponseBody,
        HttpService,
    };
    use std::pin::Pin;
    use std::task::{Context, Poll};

    struct HeldBody {
        pause: Option<Pin<Box<dyn Future<Output = ()> + Send + Sync>>>,
        body: HttpResponseBody,
    }
    impl http_body::Body for HeldBody {
        type Data = Bytes;
        type Error = HttpError;

        fn poll_frame(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<Option<Result<http_body::Frame<Bytes>, HttpError>>> {
            let this = self.get_mut();
            if let Some(pause) = &mut this.pause {
                std::task::ready!(pause.as_mut().poll(cx));
                this.pause = None;
            }
            Pin::new(&mut this.body).poll_frame(cx)
        }
    }

    #[derive(Debug, Clone)]
    struct Gate(HttpClient, Arc<tokio::sync::Notify>);
    impl HttpConnector for Gate {
        fn connect(&self, _: &object_store::ClientOptions) -> object_store::Result<HttpClient> {
            Ok(HttpClient::new(self.clone()))
        }
    }
    #[async_trait::async_trait]
    impl HttpService for Gate {
        async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
            if req.uri().path().ends_with("/first") {
                self.1.notified().await;
            }
            // This response has reached the provider but its headers
            // have not returned through the metered connector.
            let held = req.uri().path().ends_with("/held");
            let hold_body = req.uri().path().ends_with("/body");
            let response = self.0.execute(req).await?;
            if held {
                self.1.notified().await;
            }
            if hold_body {
                return Ok(response.map(|body| {
                    HttpResponseBody::new(HeldBody {
                        pause: Some(Box::pin(self.1.clone().notified_owned())),
                        body,
                    })
                }));
            }
            Ok(response)
        }
    }
    let fake = FakeProvider::new();
    let keys = ["first", "second", "third", "fourth"];
    for key in keys {
        fake.seed(
            &format!("/bucket/{key}"),
            Bytes::from_static(key.as_bytes()),
        );
    }
    let release = Arc::new(tokio::sync::Notify::new());
    let connector = Gate(fake.connect(&Default::default()).unwrap(), release.clone());
    // An injected handle can limit open bodies, even when it identifies
    // as S3. It must stay serial. Dropping a pending first call must never
    // release work for the following paths.
    let injected_sink = Arc::new(TestSink::default());
    let injected = ProximaObjectStore::new(s3_connector(
        Arc::new(connector.clone()),
        &injected_sink,
        true,
    ));
    owned("injected", async {
        let stream = injected.get_ordered(keys.map(Path::from).to_vec(), 4.try_into().unwrap());
        futures::pin_mut!(stream);
        assert!(futures::poll!(stream.next()).is_pending());
    })
    .await;
    tokio::task::yield_now().await;
    assert!(fake.received().is_empty());
    let sink = Arc::new(TestSink::default());
    let store = ProximaObjectStore::from_factory(
        "s3://bucket",
        s3_connector(Arc::new(connector), &sink, true),
        Path::ROOT,
    );
    owned("catalog", async {
        let stream = store.get_ordered(keys.map(Path::from).to_vec(), 2.try_into().unwrap());
        futures::pin_mut!(stream);
        // The first reply is blocked. Only the second request may get through.
        assert!(futures::poll!(stream.next()).is_pending());
        let received = fake.received();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].path, "/bucket/second");
        release.notify_one();
        for key in keys {
            assert_eq!(
                stream.next().await.unwrap().unwrap().as_ref(),
                key.as_bytes()
            );
        }
        assert!(stream.next().await.is_none());
    })
    .await;
    assert_eq!(fake.received().len(), 4);
    assert_eq!(sink.count("catalog", K::Get), 4);
    assert_eq!(
        sink.entries().iter().map(|(_, e)| e.bytes_in).sum::<u64>(),
        22
    );
    fake.seed("/bucket/held", Bytes::from_static(b"held"));
    owned("cancelled", async {
        let paths = ["held", "second", "third", "fourth"]
            .map(Path::from)
            .to_vec();
        let stream = store.get_ordered(paths, 2.try_into().unwrap());
        futures::pin_mut!(stream);
        assert!(futures::poll!(stream.next()).is_pending());
    })
    .await;
    release.notify_one();
    tokio::task::yield_now().await;
    assert_eq!(fake.received().len(), 6);
    assert_eq!(sink.count("cancelled", K::Get), 2);
    let entries = sink.entries();
    let held = entries
        .iter()
        .filter(|(_, entry)| entry.status == crate::provider_meter::ProviderStatusClass::Transport)
        .collect::<Vec<_>>();
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].0, "cancelled");
    assert_eq!(held[0].1.bytes_in, 0);

    // A slow consumer must never leave an active response from the
    // same group waiting on Avro decoding. No third request starts
    // before both bodies in the first group are delivered.
    let slow = Arc::new(tokio::sync::Notify::new());
    fake.seed("/bucket/body", Bytes::from_static(b"body"));
    let gate = Gate(fake.connect(&Default::default()).unwrap(), slow.clone());
    let direct = ProximaObjectStore::from_factory(
        "s3://bucket",
        s3_connector(Arc::new(gate), &sink, true),
        Path::ROOT,
    );
    owned("consumer", async {
        let paths = ["second", "body", "third"].map(Path::from).to_vec();
        let stream = direct.get_ordered(paths, 2.try_into().unwrap());
        futures::pin_mut!(stream);
        assert!(futures::poll!(stream.next()).is_pending());
        assert_eq!(fake.received().len(), 8);
        // Both content lengths are already metered. The pending second
        // body must hold the first result back from the decoder.
        assert_eq!(sink.count("consumer", K::Get), 2);
        slow.notify_one();
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"second");
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"body");
        assert_eq!(fake.received().len(), 8);
    })
    .await;
}

#[tokio::test]
async fn ordered_get_limits_actual_response_size_and_keeps_large_serial_reads() {
    use futures::StreamExt;
    let fake = FakeProvider::new();
    fake.seed("/bucket/wide", Bytes::from(vec![3; 32_769]));
    fake.seed("/bucket/fit", Bytes::from(vec![2; 32_768]));
    let sink = Arc::new(TestSink::default());
    let store = ProximaObjectStore::from_factory("s3://bucket", s3(&fake, &sink, true), Path::ROOT);
    owned("sizes", async {
        let paths = ["fit", "wide"].map(Path::from).to_vec();
        let stream = store.get_ordered(paths, 2.try_into().unwrap());
        futures::pin_mut!(stream);
        assert_eq!(stream.next().await.unwrap().unwrap().len(), 32_768);
        assert!(stream.next().await.unwrap().is_err());
        let serial = store.get_ordered(vec![Path::from("wide")], std::num::NonZeroUsize::MIN);
        futures::pin_mut!(serial);
        assert_eq!(serial.next().await.unwrap().unwrap().len(), 32_769);
    })
    .await;
}

#[tokio::test]
async fn ordered_get_error_ends_serial_reads_without_drop() {
    use futures::StreamExt;
    let fake = FakeProvider::new();
    fake.seed("/bucket/good", Bytes::from_static(b"ok"));
    let sink = Arc::new(TestSink::default());
    let store = ProximaObjectStore::new(s3(&fake, &sink, true));
    owned("catalog", async {
        let paths = ["good", "missing", "good", "good"].map(Path::from).to_vec();
        let stream = store.get_ordered(paths, 1.try_into().unwrap());
        futures::pin_mut!(stream);
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"ok");
        assert!(stream.next().await.unwrap().is_err());
        assert!(stream.next().await.is_none());
    })
    .await;
    tokio::task::yield_now().await;
    assert_eq!(fake.received().len(), 2);
    assert_eq!(sink.count("catalog", K::Get), 2);
}

#[tokio::test]
async fn ordered_get_error_ends_concurrent_reads_without_skip_or_new_group() {
    use futures::StreamExt;
    let fake = FakeProvider::new();
    fake.seed("/bucket/good", Bytes::from_static(b"ok"));
    fake.seed("/bucket/later", Bytes::from_static(b"not this group"));
    let sink = Arc::new(TestSink::default());
    let store = ProximaObjectStore::from_factory("s3://bucket", s3(&fake, &sink, true), Path::ROOT);
    owned("catalog", async {
        let paths = ["good", "missing", "good", "good", "later"]
            .map(Path::from)
            .to_vec();
        let stream = store.get_ordered(paths, 4.try_into().unwrap());
        futures::pin_mut!(stream);
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"ok");
        assert!(stream.next().await.unwrap().is_err());
        assert!(stream.next().await.is_none());
    })
    .await;
    let received = fake.received();
    assert!((2..=4).contains(&received.len()));
    assert!(received.iter().all(|r| r.path != "/bucket/later"));
    assert_eq!(sink.count("catalog", K::Get), received.len());
}

#[tokio::test]
async fn s3_three_page_list_is_three_entries() {
    let fake = FakeProvider::new().with_list_page_size(2);
    for i in 0..5 {
        fake.seed(&format!("/bucket/p/o{i}"), Bytes::from_static(b"x"));
    }
    let sink = Arc::new(TestSink::default());
    let store = s3(&fake, &sink, false);
    let listed: Vec<_> = owned("t1", store.list(Some(&Path::from("p"))).try_collect())
        .await
        .expect("list");
    assert_eq!(listed.len(), 5);
    assert_eq!(fake.received().len(), 3, "the fake served three pages");
    assert_eq!(sink.count("t1", K::ListPage), 3);
    assert_eq!(sink.requests().len(), 3);
}

#[tokio::test]
async fn azure_three_page_list_is_three_entries_and_a_streamed_body_is_counted() {
    let fake = FakeProvider::new()
        .with_list_page_size(2)
        .with_chunked_lists();
    for i in 0..5 {
        fake.seed(&format!("/container/p/o{i}"), Bytes::from_static(b"x"));
    }
    let sink = Arc::new(TestSink::default());
    let store = azure(&fake, &sink, &[("azure_storage_access_key", "a2V5")]);
    let listed: Vec<_> = owned("t1", store.list(Some(&Path::from("p"))).try_collect())
        .await
        .expect("list");
    assert_eq!(listed.len(), 5);
    assert_eq!(fake.received().len(), 3);
    assert_eq!(sink.count("t1", K::ListPage), 3);
    // No Content-Length: the bytes arrive as follow-up entries (requests = 0).
    let streamed: u64 = sink
        .entries()
        .iter()
        .filter(|(_, e)| e.requests == 0)
        .map(|(_, e)| e.bytes_in)
        .sum();
    assert!(streamed > 0, "streamed LIST bytes were counted");
}

#[tokio::test]
async fn coalesced_get_ranges_is_the_gets_sent() {
    let fake = FakeProvider::new();
    let size = 4 * 1024 * 1024;
    fake.seed("/bucket/obj", Bytes::from(vec![7u8; size]));
    let sink = Arc::new(TestSink::default());
    let store = s3(&fake, &sink, false);
    let ranges = [0..10, 20..30, 3 * 1024 * 1024..3 * 1024 * 1024 + 10];
    let got = owned("t1", store.get_ranges(&Path::from("obj"), &ranges))
        .await
        .expect("get_ranges");
    assert_eq!(got.len(), 3);
    let served = fake.received().iter().filter(|r| r.method == "GET").count();
    assert_eq!(served, 2, "the first two ranges coalesce");
    assert_eq!(sink.count("t1", K::GetRange), served);
}

#[tokio::test]
async fn s3_multipart_is_create_parts_complete_and_parts_keep_the_owner() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let store = s3(&fake, &sink, false);
    owned("t1", async {
        let upload = store
            .put_multipart(&Path::from("big"))
            .await
            .expect("create");
        let mut writer = WriteMultipart::new_with_chunk_size(upload, 1024);
        writer.write(&vec![1u8; 3000]);
        writer.finish().await.expect("complete");
    })
    .await;
    assert_eq!(fake.object("/bucket/big").map(|b| b.len()), Some(3000));
    assert_eq!(sink.count("t1", K::MultipartCreate), 1);
    // Parts run on tasks `WriteMultipart` spawns: the decorator carries "t1".
    assert_eq!(sink.count("t1", K::MultipartPart), 3);
    assert_eq!(sink.count("t1", K::MultipartComplete), 1);
    assert_eq!(sink.count("_operator/unscoped", K::MultipartPart), 0);
    assert_eq!(sink.requests().len(), fake.received().len());
}

#[tokio::test]
async fn azure_multipart_is_blocks_and_block_list_owned_by_the_caller() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let store = azure(&fake, &sink, &[("azure_storage_access_key", "a2V5")]);
    owned("t1", async {
        let upload = store
            .put_multipart(&Path::from("big"))
            .await
            .expect("create");
        let mut writer = WriteMultipart::new_with_chunk_size(upload, 1024);
        writer.write(&vec![1u8; 3000]);
        writer.finish().await.expect("complete");
    })
    .await;
    assert_eq!(fake.object("/container/big").map(|b| b.len()), Some(3000));
    assert_eq!(sink.count("t1", K::MultipartPart), 3);
    assert_eq!(sink.count("t1", K::MultipartComplete), 1);
    assert_eq!(sink.requests().len(), fake.received().len());
}

#[tokio::test]
async fn a_retried_503_is_two_entries_with_their_status() {
    let fake = FakeProvider::new();
    fake.seed("/bucket/obj", Bytes::from_static(b"hello"));
    fake.fail_next(1, 503);
    let sink = Arc::new(TestSink::default());
    let store = s3(&fake, &sink, false);
    let got = owned("t1", store.get(&Path::from("obj")))
        .await
        .expect("get after retry")
        .bytes()
        .await
        .expect("body");
    assert_eq!(&got[..], b"hello");
    assert_eq!(fake.received().len(), 2);
    let statuses: Vec<&str> = sink
        .entries()
        .iter()
        .filter(|(_, e)| e.requests == 1)
        .map(|(_, e)| e.status.as_str())
        .collect();
    assert_eq!(statuses, vec!["5xx", "2xx"]);
}

#[tokio::test]
async fn every_kind_is_one_entry_per_request_served() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let store = s3(&fake, &sink, false);
    owned("t1", async {
        store
            .put(&Path::from("a"), PutPayload::from_static(b"abc"))
            .await
            .expect("put");
        store.head(&Path::from("a")).await.expect("head");
        store.get(&Path::from("a")).await.expect("get");
        store
            .copy(&Path::from("a"), &Path::from("b"))
            .await
            .expect("copy");
        store.delete(&Path::from("b")).await.expect("delete");
    })
    .await;
    // `object_store` 0.14's S3 `delete` is a one-key DeleteObjects POST.
    for kind in [K::Put, K::Head, K::Get, K::Copy, K::DeleteBulk] {
        assert_eq!(sink.count("t1", kind), 1, "{kind:?}");
    }
    assert_eq!(sink.requests().len(), fake.received().len());
    assert_eq!(
        fake.object("/bucket/b"),
        None,
        "the delete reached the fake"
    );
    let head = sink
        .entries()
        .into_iter()
        .find(|(_, e)| e.kind == K::Head)
        .map(|(_, e)| e.bytes_in);
    assert_eq!(head, Some(0), "a HEAD carries no body bytes");
    let put_out: u64 = sink
        .entries()
        .iter()
        .filter(|(_, e)| e.kind == K::Put)
        .map(|(_, e)| e.bytes_out)
        .sum();
    assert_eq!(put_out, 3);
}

#[tokio::test]
async fn an_unscoped_call_is_operator_unscoped_and_an_error_under_strict_mode() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let lenient = s3(&fake, &sink, false);
    lenient
        .put(&Path::from("a"), PutPayload::from_static(b"x"))
        .await
        .expect("unscoped put is recorded, never failed");
    assert_eq!(sink.count("_operator/unscoped", K::Put), 1);

    let strict = s3(&fake, &sink, true);
    let served_before = fake.received().len();
    let err = strict
        .put(&Path::from("b"), PutPayload::from_static(b"x"))
        .await
        .expect_err("strict mode refuses an unscoped request");
    assert!(err.to_string().contains("no owning billing scope"), "{err}");
    assert_eq!(fake.received().len(), served_before, "nothing was sent");
    // Scoped requests still pass under strict mode.
    owned(
        "t1",
        strict.put(&Path::from("c"), PutPayload::from_static(b"x")),
    )
    .await
    .expect("scoped put under strict mode");
    assert_eq!(sink.count("t1", K::Put), 1);
}

#[tokio::test]
async fn a_custom_token_endpoint_on_another_authority_is_operator_auth() {
    // Azure client-secret auth against an overridden authority host. Tokens
    // expire at once, so the second request refreshes mid-test.
    let fake = FakeProvider::new().with_token_expires_in(1);
    let sink = Arc::new(TestSink::default());
    let store = azure(
        &fake,
        &sink,
        &[
            ("azure_client_id", "cid"),
            ("azure_client_secret", "secret"),
            ("azure_tenant_id", "tid"),
            ("azure_authority_host", "http://fake-login.local:7777"),
        ],
    );
    owned("t1", async {
        store
            .put(&Path::from("a"), PutPayload::from_static(b"x"))
            .await
            .expect("put");
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        store.get(&Path::from("a")).await.expect("get");
    })
    .await;
    let token_requests = fake
        .received()
        .iter()
        .filter(|r| r.authority == "fake-login.local:7777")
        .count();
    assert_eq!(token_requests, 2, "the token was refreshed mid-test");
    assert_eq!(sink.count("_operator/auth", K::Credential), token_requests);
    assert!(
        sink.requests()
            .iter()
            .all(|(o, k)| (o == "_operator/auth") == (*k == K::Credential)),
        "no credential entry on the tenant, no data entry on the operator: {:?}",
        sink.requests()
    );
    assert_eq!(sink.count("t1", K::Put), 1);
    assert_eq!(sink.count("t1", K::Get), 1);
}

fn detected(store: Arc<dyn ObjectStore>) -> (crate::ObjectBackendKind, bool) {
    let p = ProximaObjectStore::new(store);
    (p.backend(), p.supports_conditional_replace())
}

#[test]
fn the_decorator_is_transparent_to_backend_and_conditional_replace_detection() {
    let sink: Arc<TestSink> = Arc::new(TestSink::default());
    let fake = FakeProvider::new();
    let s3_built = s3(&fake, &sink, false);
    assert!(
        s3_built
            .to_string()
            .starts_with("MeterOwnerStore(AmazonS3("),
        "{s3_built}"
    );
    let s3_raw: Arc<dyn ObjectStore> = Arc::new(
        object_store::aws::AmazonS3Builder::new()
            .with_bucket_name("bucket")
            .with_region("us-east-1")
            .with_access_key_id("k")
            .with_secret_access_key("s")
            .build()
            .expect("raw s3"),
    );
    let az_built = azure(&fake, &sink, &[("azure_storage_access_key", "a2V5")]);
    let az_raw: Arc<dyn ObjectStore> = Arc::new(
        object_store::azure::MicrosoftAzureBuilder::new()
            .with_account("acct")
            .with_container_name("container")
            .with_access_key("a2V5")
            .build()
            .expect("raw azure"),
    );
    let gcs_opts = ProviderStoreOptions::new()
        .with_config("google_service_account_key", GCS_KEY)
        .with_connector(Arc::new(fake.clone()))
        .with_sink(sink.clone());
    let gcs_built = provider_store("gs://bucket", gcs_opts).expect("gcs").0;
    let gcs_raw: Arc<dyn ObjectStore> = Arc::new(
        object_store::gcp::GoogleCloudStorageBuilder::new()
            .with_bucket_name("bucket")
            .with_service_account_key(GCS_KEY)
            .build()
            .expect("raw gcs"),
    );
    use crate::ObjectBackendKind as B;
    assert_eq!(detected(s3_built), detected(s3_raw));
    assert_eq!(detected(s3(&fake, &sink, false)), (B::S3, true));
    assert_eq!(detected(az_built), detected(az_raw));
    assert_eq!(
        detected(azure(&fake, &sink, &[("azure_storage_access_key", "a2V5")])),
        (B::Azure, true)
    );
    assert_eq!(detected(gcs_built.clone()), detected(gcs_raw));
    assert_eq!(detected(gcs_built), (B::Gcs, true));
}

const GCS_KEY: &str = r#"{"private_key": "private_key", "private_key_id": "id", "client_email": "a@b.c", "disable_oauth": true}"#;

/// Runs in both modes: the default lane (gate unset: recorded, never failed)
/// and the CI step that sets `PROXIMADB_METER_STRICT_UNSCOPED=1` (an unscoped
/// request fails and nothing is sent). The store reads the gate at build time.
#[tokio::test]
async fn strict_unscoped_env_gate_decides_whether_an_unscoped_request_fails() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let opts = ProviderStoreOptions::new()
        .with_config("aws_endpoint", S3_ENDPOINT)
        .with_config("aws_access_key_id", "k")
        .with_config("aws_secret_access_key", "s")
        .with_config("aws_virtual_hosted_style_request", "false")
        .with_config("allow_http", "true")
        .with_connector(Arc::new(fake.clone()))
        .with_sink(sink.clone());
    let store = provider_store("s3://bucket", opts).expect("store").0;
    let result = store
        .put(&Path::from("a"), PutPayload::from_static(b"x"))
        .await;
    if crate::provider_meter::strict_unscoped_from_env() {
        let err = result.expect_err("strict mode refuses an unscoped request");
        assert!(
            err.to_string()
                .contains(crate::provider_meter::STRICT_UNSCOPED_ENV),
            "{err}"
        );
        assert!(fake.received().is_empty(), "nothing was sent");
        assert_eq!(sink.count("_operator/unscoped", K::Put), 0);
    } else {
        result.expect("default mode records an unscoped request");
        assert_eq!(sink.count("_operator/unscoped", K::Put), 1);
    }
    owned(
        "t1",
        store.put(&Path::from("b"), PutPayload::from_static(b"x")),
    )
    .await
    .expect("scoped work passes in both modes");
    assert_eq!(sink.count("t1", K::Put), 1);
}

/// A data request misclassified as a credential lands on `_operator/auth` and
/// the tenant shows zero requests, so the metered authority must be exactly
/// what the built store addresses. Each case here is a real URL shape where
/// `object_store`'s `build` resolves an endpoint DIFFERENT from the obvious
/// one (a pre-build read of the builder's config), from the PR-1 review:
/// - Azure workspace Private Link (`{ws}.z??.dfs.fabric.microsoft.com`):
///   `parse_url` sets the endpoint to the URL host itself.
/// - S3 legacy global endpoint (`https://bucket.s3.amazonaws.com`) with a
///   configured region: `build` sends to `bucket.s3.{region}.amazonaws.com`.
/// - `aws_bucket` configured to another name + virtual-hosted style with an
///   `s3://bucket` URL: `build` re-parses the URL and its bucket wins.
#[tokio::test]
async fn fabric_workspace_private_link_data_goes_to_the_url_host() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let opts = ProviderStoreOptions::new()
        .with_config("azure_storage_access_key", "a2V5")
        .with_connector(Arc::new(fake.clone()))
        .with_sink(sink.clone());
    let store = provider_store("abfss://container@ws.z12.dfs.fabric.microsoft.com/", opts)
        .expect("fabric workspace store")
        .0;
    owned(
        "t1",
        store.put(&Path::from("a"), PutPayload::from_static(b"x")),
    )
    .await
    .expect("put");
    assert_eq!(sink.count("t1", K::Put), 1, "attributed to the owner");
    assert_eq!(
        sink.count("_operator/auth", K::Put),
        0,
        "no misclassification"
    );
    assert!(
        fake.received()
            .iter()
            .any(|r| r.authority.contains("ws.z12.dfs.fabric.microsoft.com")),
        "the request went to the URL host: {:?}",
        fake.received()
    );
}

#[tokio::test]
async fn s3_legacy_global_endpoint_with_region_config_matches_the_region_endpoint() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let opts = ProviderStoreOptions::new()
        .with_config("aws_region", "us-east-1")
        .with_config("aws_access_key_id", "k")
        .with_config("aws_secret_access_key", "s")
        .with_connector(Arc::new(fake.clone()))
        .with_sink(sink.clone());
    let store = provider_store("https://bucket.s3.amazonaws.com", opts)
        .expect("legacy global endpoint store")
        .0;
    owned(
        "t1",
        store.put(&Path::from("a"), PutPayload::from_static(b"x")),
    )
    .await
    .expect("put");
    assert_eq!(sink.count("t1", K::Put), 1);
    assert_eq!(sink.count("_operator/auth", K::Put), 0);
    assert!(
        fake.received()
            .iter()
            .any(|r| r.authority.contains("bucket.s3.us-east-1.amazonaws.com")),
        "the request went to the region endpoint: {:?}",
        fake.received()
    );
}

#[tokio::test]
async fn s3_url_bucket_wins_over_config_bucket_under_virtual_hosting() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let opts = ProviderStoreOptions::new()
        .with_config("aws_bucket", "other")
        .with_config("aws_virtual_hosted_style_request", "true")
        .with_config("aws_region", "us-east-1")
        .with_config("aws_access_key_id", "k")
        .with_config("aws_secret_access_key", "s")
        .with_connector(Arc::new(fake.clone()))
        .with_sink(sink.clone());
    let store = provider_store("s3://bucket", opts).expect("s3 store").0;
    owned(
        "t1",
        store.put(&Path::from("a"), PutPayload::from_static(b"x")),
    )
    .await
    .expect("put");
    assert_eq!(sink.count("t1", K::Put), 1);
    assert_eq!(sink.count("_operator/auth", K::Put), 0);
    assert!(
        fake.received()
            .iter()
            .any(|r| r.authority.contains("bucket.s3.us-east-1.amazonaws.com")),
        "the URL bucket's virtual-hosted endpoint: {:?}",
        fake.received()
    );
    assert!(
        !fake
            .received()
            .iter()
            .any(|r| r.authority.contains("other.s3.")),
        "the config bucket must not win: {:?}",
        fake.received()
    );
}

/// Pins the strict CI lane's signal: if the test-build read of the gate were
/// removed, `strict_unscoped_env_gate_decides_whether_an_unscoped_request_fails`
/// would silently take its default branch and the strict lane would stay green
/// while testing nothing. Trivially true in the default lane.
#[test]
fn strict_lane_actually_enables_strict_mode() {
    if std::env::var(crate::provider_meter::STRICT_UNSCOPED_ENV)
        .ok()
        .is_some_and(|v| {
            // Mirrors the gate's own flag parsing; the gate's reader is
            // `#[cfg(test)]`, so reading the variable here stays test-only.
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
        })
    {
        assert!(
            crate::provider_meter::strict_unscoped_from_env(),
            "the gate is set but strict mode is not active: the test-build read was removed"
        );
    }
}
