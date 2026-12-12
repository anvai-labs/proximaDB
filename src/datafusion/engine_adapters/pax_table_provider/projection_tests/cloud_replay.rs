//! Replay only against dedicated, local object-store emulators.
use super::*;

fn local_store() -> &'static str {
    let options = [
        ("PROXIMADB_S3_ENDPOINT", "s3://pax-growth"),
        ("AZURITE_BLOB_STORAGE_URL", "az://pax-growth"),
        ("PROXIMADB_GCS_ENDPOINT", "gs://pax-growth"),
    ];
    let selected: Vec<_> = options
        .into_iter()
        .filter_map(|(name, root)| std::env::var(name).ok().map(|url| (url, root)))
        .collect();
    assert_eq!(selected.len(), 1, "select one local emulator endpoint");
    let (endpoint, root) = &selected[0];
    let socket = endpoint
        .strip_prefix("http://")
        .and_then(|s| s.parse::<std::net::SocketAddr>().ok())
        .expect("local HTTP socket");
    assert!(socket.ip().is_loopback() && socket.port() != 0);
    if root.starts_with("az://") {
        assert_eq!(
            std::env::var("PROXIMADB_AZURE_EMULATOR").as_deref(),
            Ok("1")
        );
    }
    if root.starts_with("gs://") {
        assert_eq!(std::env::var("PROXIMADB_GCS_ANONYMOUS").as_deref(), Ok("1"));
    }
    root
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial_test::serial]
#[ignore = "requires a disposable local object-store emulator"]
async fn local_cloud_pax_read_sweep() {
    let _reset = ResetGate;
    let root = local_store();
    crate::services::record_store::init_segment_caches(
        proximadb_cache::CacheBudget::new(8 << 20, 4 << 20),
        None,
    );
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("payload.pax");
    write_payload(&path);
    set_pax_ranged_gate_for_tests(Some(false));
    let reference = provider(tmp.path().to_str().unwrap(), "t").await;
    let (expected, _, _) = measure(&reference, &[1]).await;
    assert_eq!(
        expected.iter().map(RecordBatch::num_rows).sum::<usize>(),
        256
    );
    let base = format!("{root}/payload-{}", std::process::id());
    let key = format!("{base}/payload.pax");
    let bytes = std::fs::read(&path).unwrap();
    reference
        .filesystem_factory
        .write(&key, &bytes, None)
        .await
        .unwrap();
    set_pax_ranged_gate_for_tests(Some(true));
    let table = provider(&base, "t")
        .await
        .with_text_projection_cache(1 << 20);
    let control = provider(&base, "t").await;
    assert_eq!(table.splits.len(), 1);
    assert_eq!(control.splits.len(), 1);
    for seq in 0..=22 {
        let (name, source) = match seq {
            0 => ("cold", &table),
            _ if matches!(seq % 4, 1 | 0) => ("full", &control),
            _ => ("warm", &table),
        };
        let start = std::time::Instant::now();
        let (actual, read, gets) = measure(source, &[1]).await;
        let us = start.elapsed().as_micros();
        assert_eq!(actual, expected);
        assert!(read > 0 && gets > 0);
        println!("REPLAY,{seq},{name},{gets},{read},{us}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires a local emulator and pax_windows fixture"]
async fn local_cloud_vectors() {
    use std::ops::Range;
    use std::time::Instant;
    let root = local_store();
    let fs = FilesystemFactory::create_default().await.unwrap();
    let bytes = std::fs::read("target/pax-cloud/vectors.f32").unwrap();
    let requests = std::fs::read_to_string("target/pax-cloud/shortlist.csv").unwrap();
    assert_eq!(bytes.len(), 100_000 * 512);
    let key = format!("{root}/f32-{}.bin", std::process::id());
    fs.write(&key, &bytes, None).await.unwrap();
    let dense = (0..100_000u64)
        .step_by(256)
        .map(|i| i * 512..(i + 248).min(100_000) * 512)
        .collect::<Vec<_>>();
    assert_eq!(requests.lines().count(), 32);
    for (q, line) in requests.lines().enumerate() {
        let sparse = line
            .split(',')
            .map(|s| {
                let i = s.parse::<u64>().unwrap();
                i * 512..(i + 1) * 512
            })
            .collect::<Vec<Range<u64>>>();
        assert_eq!(sparse.len(), 128);
        for (label, ranges) in [("ann", &sparse), ("exact", &dense)] {
            if label == "exact" && q % 8 != 0 {
                continue;
            }
            let (bufs, cost, us) = io_trace::scope(async {
                let start = Instant::now();
                let bufs = fs
                    .read_ranges_prefetch_resident(&key, ranges.clone())
                    .await
                    .unwrap();
                let us = start.elapsed().as_micros();
                (bufs, io_trace::snapshot().unwrap(), us)
            })
            .await;
            assert_eq!(bufs.len(), ranges.len());
            for (buf, range) in bufs.iter().zip(ranges) {
                assert_eq!(
                    buf.as_slice(),
                    &bytes[range.start as usize..range.end as usize]
                );
            }
            println!(
                "REPLAY,{q},{label},{},{},{us}",
                cost.range_gets, cost.bytes_read
            );
        }
    }
}
