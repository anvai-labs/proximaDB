use super::*;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse, HttpService,
};
use proximadb_storage_filesystem_types::{
    FsResult, PinnedObject, PinnedRange, testing::SyncRecorder,
};

#[derive(Debug)]
struct TestFs {
    store: Arc<dyn ObjectStore>,
    inner: SyncRecorder,
}

proximadb_storage_filesystem_types::forward_filesystem_impl! {
    impl FileSystem for TestFs => inner;
    forward [as_any, filesystem_type, write, append, delete, exists, metadata, list,
             create_dir, create_dir_all, copy, move_file, sync, open_file];
    {
        async fn read(&self, _: &str) -> FsResult<Vec<u8>> {
            panic!("conditional GET fell back to a full read")
        }
        async fn read_pinned_range(&self, req: PinnedRange<'_>) -> FsResult<Bytes> {
            let key = req.pin().path().rsplit('/').next().unwrap();
            crate::conditional::get_range(self.store.as_ref(), &Path::from(key), req).await
        }
    }
}

#[tokio::test]
async fn conditional_get_requires_one_exact_response_per_attempt() {
    #[derive(Clone, Debug)]
    struct Reply(HttpClient);
    impl HttpConnector for Reply {
        fn connect(&self, _: &object_store::ClientOptions) -> object_store::Result<HttpClient> {
            Ok(HttpClient::new(self.clone()))
        }
    }
    #[async_trait::async_trait]
    impl HttpService for Reply {
        async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
            assert_eq!(req.method(), "GET");
            assert_eq!(req.headers()["if-match"], "\"e8\"");
            assert_eq!(req.headers()["range"], "bytes=2-4");
            let key = req.uri().path().rsplit('/').next().unwrap().to_owned();
            let mut res = self.0.execute(req).await?;
            match key.as_str() {
                "ok" => (),
                "stale" => {
                    res.headers_mut().insert("etag", "\"v2\"".parse().unwrap());
                }
                "missing" => {
                    res.headers_mut().remove("etag");
                }
                "duplicate" => {
                    res.headers_mut().append("etag", "\"e8\"".parse().unwrap());
                }
                "double" => {
                    res.headers_mut()
                        .append("content-range", "bytes 1-3/8".parse().unwrap());
                }
                "size" => {
                    res.headers_mut()
                        .insert("content-range", "bytes 2-4/9".parse().unwrap());
                }
                "span" => {
                    res.headers_mut()
                        .insert("content-range", "bytes 1-3/8".parse().unwrap());
                }
                "len" => {
                    res.headers_mut()
                        .insert("content-length", "4".parse().unwrap());
                }
                "whole" => *res.status_mut() = http::StatusCode::OK,
                "denied" => *res.status_mut() = http::StatusCode::FORBIDDEN,
                "failed" => *res.status_mut() = http::StatusCode::PRECONDITION_FAILED,
                _ => unreachable!(),
            }
            Ok(res)
        }
    }
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let cases = [
        "ok",
        "stale",
        "missing",
        "duplicate",
        "double",
        "size",
        "span",
        "len",
        "whole",
        "denied",
        "failed",
    ];
    for name in cases {
        fake.seed(&format!("/bucket/{name}"), Bytes::from_static(b"abcdefgh"));
    }
    let connector = Arc::new(Reply(fake.connect(&Default::default()).unwrap()));
    for opts in [
        s3_options(connector.clone())
            .with_sink(sink.clone())
            .with_strict(true),
        s3_options(connector).with_strict(false),
    ] {
        let fs = TestFs {
            store: provider_store("s3://bucket", opts).unwrap().0,
            inner: SyncRecorder::default(),
        };
        owned("conditional", async {
            for name in cases {
                let pin = PinnedObject::etag(&format!("s3://bucket/{name}"), 8, "\"e8\"").unwrap();
                let result = pin.read(&fs, 2..5).await;
                if name == "ok" {
                    assert_eq!(&result.unwrap()[..], b"cde");
                } else {
                    assert!(result.is_err(), "{name}");
                }
            }
        })
        .await;
    }
    fake.seed("/container/obj", Bytes::from_static(b"abcdefgh"));
    let fs = TestFs {
        store: azure(&fake, &sink, &[("azure_storage_access_key", "a2V5")]),
        inner: SyncRecorder::default(),
    };
    let pin = PinnedObject::etag("az://container/obj", 8, "\"e8\"").unwrap();
    assert_eq!(
        &owned("conditional", pin.read(&fs, 2..5)).await.unwrap()[..],
        b"cde"
    );
    assert_eq!(sink.count("conditional", K::GetRange), cases.len() + 1);
    assert_eq!(fake.received().len(), cases.len() * 2 + 1);
}

#[tokio::test]
async fn signed_get_never_follows_a_redirect_to_another_key() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    let service = tokio::spawn(async move {
        let mut requests = Vec::new();
        for i in 0..2 {
            let Ok(Ok((mut stream, _))) =
                tokio::time::timeout(std::time::Duration::from_secs(2), server.accept()).await
            else {
                break;
            };
            let mut lines = tokio::io::BufReader::new(&mut stream).lines();
            requests.push(lines.next_line().await.unwrap().unwrap());
            while let Some(line) = lines.next_line().await.unwrap() {
                if line.is_empty() {
                    break;
                }
            }
            let reply = if i == 0 {
                "HTTP/1.1 302 Found\r\nLocation: /bucket/other\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            } else {
                "HTTP/1.1 206 Partial Content\r\nContent-Length: 3\r\nContent-Range: bytes 2-4/8\r\nLast-Modified: Wed, 21 Oct 2015 07:28:00 GMT\r\nETag: \"e8\"\r\nConnection: close\r\n\r\nBAD"
            };
            stream.write_all(reply.as_bytes()).await.unwrap();
        }
        requests
    });
    let sink = Arc::new(TestSink::default());
    let opts = ProviderStoreOptions::new()
        .with_config("aws_endpoint_url_s3", &url)
        .with_config("aws_access_key_id", "k")
        .with_config("aws_secret_access_key", "s")
        .with_config("aws_region", "us-east-1")
        .with_config("aws_virtual_hosted_style_request", "false")
        .with_config("allow_http", "true")
        .with_sink(sink.clone());
    let fs = TestFs {
        store: provider_store("s3://bucket", opts).unwrap().0,
        inner: SyncRecorder::default(),
    };
    let pin = PinnedObject::etag("s3://bucket/part", 8, "\"e8\"").unwrap();
    let result = owned("redirect", pin.read(&fs, 2..5)).await;
    assert_eq!(service.await.unwrap(), ["GET /bucket/part HTTP/1.1"]);
    assert!(result.is_err());
    assert_eq!(sink.count("redirect", K::GetRange), 1);
}

#[tokio::test]
async fn virtual_host_aliases_preserve_strict_range_attribution() {
    let fake = FakeProvider::new();
    fake.seed("/part", Bytes::from_static(b"abcdefgh"));
    let sink = Arc::new(TestSink::default());
    let opts = ProviderStoreOptions::new()
        .with_config("aws_virtual_hosted_style_request", "1")
        .with_config("aws_access_key_id", "k")
        .with_config("aws_secret_access_key", "s")
        .with_config("aws_region", "us-east-1")
        .with_connector(Arc::new(fake.clone()))
        .with_sink(sink.clone())
        .with_strict(true);
    let fs = TestFs {
        store: provider_store("s3://bucket", opts).unwrap().0,
        inner: SyncRecorder::default(),
    };
    let pin = PinnedObject::etag("s3://bucket/part", 8, "\"e8\"").unwrap();
    assert_eq!(
        &owned("tenant", pin.read(&fs, 2..5)).await.unwrap()[..],
        b"cde"
    );
    assert_eq!(sink.requests(), [("tenant".into(), K::GetRange)]);
    assert!(pin.read(&fs, 2..5).await.is_err());
    assert_eq!(fake.received().len(), 1);
}

#[tokio::test]
async fn reject_mismatched_virtual_bucket_and_historical_endpoint_before_dispatch() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    let virtual_store = |endpoint: &str| {
        provider_store(
            "s3://bucket",
            s3_options(Arc::new(fake.clone()))
                .with_config("aws_endpoint_url_s3", endpoint)
                .with_config("aws_virtual_hosted_style_request", "true"),
        )
        .unwrap()
        .0
    };
    for (path, store) in [
        (
            "s3://bucket/part",
            virtual_store("http://other.fake-s3.local"),
        ),
        (
            "s3://bucket/part",
            virtual_store("https://bucket.extra.s3.us-east-1.amazonaws.com"),
        ),
        (
            "s3://bucket/part",
            provider_store(
                "s3://bucket",
                s3_options(Arc::new(fake.clone())).with_config(
                    "aws_endpoint_url_s3",
                    "https://other.s3.us-east-1.amazonaws.com",
                ),
            )
            .unwrap()
            .0,
        ),
        (
            "s3://bucket/part",
            provider_store(
                "s3://bucket",
                s3_options(Arc::new(fake.clone())).with_config(
                    "aws_endpoint_url_s3",
                    "https://other.s3.us-east-1.AMAZONAWS.COM",
                ),
            )
            .unwrap()
            .0,
        ),
        (
            "az://container/part",
            azure(
                &fake,
                &sink,
                &[
                    ("azure_storage_access_key", "a2V5"),
                    (
                        "azure_storage_endpoint",
                        "https://acct.blob.core.windows.net/other",
                    ),
                ],
            ),
        ),
        (
            "az://container/part",
            azure(
                &fake,
                &sink,
                &[
                    ("azure_storage_access_key", "a2V5"),
                    (
                        "azure_storage_endpoint",
                        "http://fake-azure.local:10000?versionid=old",
                    ),
                ],
            ),
        ),
    ] {
        let fs = TestFs {
            store,
            inner: SyncRecorder::default(),
        };
        let pin = PinnedObject::etag(path, 8, "\"e8\"").unwrap();
        assert!(pin.read(&fs, 2..5).await.is_err());
        assert!(fake.received().is_empty(), "{path}");
    }
    fake.seed("/part", Bytes::from_static(b"abcdefgh"));
    let fs = TestFs {
        store: virtual_store("https://bucket.s3.us-east-1.amazonaws.com"),
        inner: SyncRecorder::default(),
    };
    let pin = PinnedObject::etag("s3://bucket/part", 8, "\"e8\"").unwrap();
    assert_eq!(&pin.read(&fs, 2..5).await.unwrap()[..], b"cde");
}

#[tokio::test]
async fn never_dispatch_a_rewritten_object_key() {
    let fake = FakeProvider::new();
    let sink = Arc::new(TestSink::default());
    for (prefix, store) in [
        ("s3://bucket", s3(&fake, &sink, false)),
        (
            "az://container",
            azure(&fake, &sink, &[("azure_storage_access_key", "a2V5")]),
        ),
    ] {
        let fs = TestFs {
            store,
            inner: SyncRecorder::default(),
        };
        for key in ["part~1", "résumé", "file[0]"] {
            let pin = PinnedObject::etag(&format!("{prefix}/{key}"), 8, "\"e8\"").unwrap();
            assert!(pin.read(&fs, 2..5).await.is_err());
        }
    }
    assert!(fake.received().is_empty());
}
