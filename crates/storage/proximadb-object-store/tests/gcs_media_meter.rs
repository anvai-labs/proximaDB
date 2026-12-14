//! A separate process keeps this test's installed sink out of other suites.
use futures::future::BoxFuture;
use object_store::client::HttpRequestBody;
use proximadb_object_store::provider_meter::{
    CapturedOwner, MeterAttribution, MeteredProvider, ProviderMeterSink, ProviderRequestEntry,
    ProviderRequestKind, ProviderStatusClass, install_provider_meter_sink,
    metered_gcs_media_client,
};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

#[derive(Debug, Default)]
struct Ledger(Mutex<Vec<ProviderRequestEntry>>);

impl ProviderMeterSink for Ledger {
    fn capture(&self) -> Option<CapturedOwner> {
        Some(CapturedOwner::new(Arc::new(42_u64)))
    }

    fn record(&self, owner: &MeterAttribution, entry: &ProviderRequestEntry) {
        let MeterAttribution::Owner(owner) = owner else {
            panic!("lost caller")
        };
        assert_eq!(owner.downcast::<u64>().as_deref(), Some(&42));
        self.0.lock().unwrap().push(entry.clone());
    }

    fn scope<'a>(&self, _: CapturedOwner, fut: BoxFuture<'a, ()>) -> BoxFuture<'a, ()> {
        fut
    }
}

#[tokio::test]
async fn gcs_media_endpoint_cannot_supply_a_historical_selector() {
    for suffix in ["?generation=99", "#fragment"] {
        let endpoint = format!("http://127.0.0.1:5555/{suffix}");
        assert!(metered_gcs_media_client(reqwest::Client::new(), &endpoint).is_none());
    }
}

#[tokio::test]
async fn gcs_media_accounts_for_each_success_and_rejection_once() {
    let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", server.local_addr().unwrap());
    let service = tokio::spawn(async move {
        for (status, body) in [
            ("206 Partial Content", "cde"),
            ("412 Precondition Failed", ""),
        ] {
            let (mut stream, _) = server.accept().await.unwrap();
            let mut lines = tokio::io::BufReader::new(&mut stream).lines();
            while let Some(line) = lines.next_line().await.unwrap() {
                if line.is_empty() {
                    break;
                }
            }
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        }
    });
    let client = metered_gcs_media_client(
        reqwest::Client::builder().no_proxy().build().unwrap(),
        &endpoint,
    )
    .unwrap();
    let ledger = Arc::new(Ledger::default());
    install_provider_meter_sink(ledger.clone());
    for status in [206, 412] {
        let req = http::Request::get(format!(
            "{endpoint}/storage/v1/b/b/o/o?alt=media&ifGenerationMatch=42"
        ))
        .header("Range", "bytes=2-4")
        .body(HttpRequestBody::empty())
        .unwrap();
        let response = client.execute(req).await.unwrap();
        assert_eq!(response.status().as_u16(), status);
        response.into_body().bytes().await.unwrap();
    }
    service.await.unwrap();
    let entries = ledger.0.lock().unwrap();
    assert_eq!(entries.len(), 2);
    for (entry, (status, bytes)) in entries.iter().zip([(206, 3), (412, 0)]) {
        assert_eq!(entry.provider, MeteredProvider::Gcs);
        assert_eq!(entry.kind, ProviderRequestKind::GetRange);
        assert_eq!(entry.status, ProviderStatusClass::from_status(status));
        assert_eq!((entry.requests, entry.bytes_in), (1, bytes));
    }
}
