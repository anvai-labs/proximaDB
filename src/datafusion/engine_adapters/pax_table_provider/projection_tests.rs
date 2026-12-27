use super::*;
use crate::datafusion::engine_adapters::pax_adapter::set_pax_ranged_gate_for_tests;
use crate::observability::io_trace;
use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use proximadb_block_format::{BlockCompression, BlockMode, ShredColumn, col_id};
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_records::{ProximaRecord, ProximaTreeNode};
use proximadb_storage_common::pax_block::PaxSegmentWriter;

#[cfg(feature = "cloud-full")]
mod cloud_replay_tests;

struct ResetGate;
impl Drop for ResetGate {
    fn drop(&mut self) {
        set_pax_ranged_gate_for_tests(None);
    }
}

const TITLE: i32 = col_id::USER_BASE;

async fn provider(base: &str, tenant: &str) -> PaxTableProvider {
    let schema = Arc::new(Schema::new(vec![
        Field::new("oid", DataType::Utf8, false),
        Field::new("title", DataType::Utf8, true),
        Field::new("missing", DataType::Utf8, true),
    ]));
    PaxTableProvider::new(
        schema,
        base,
        Arc::new(FilesystemFactory::create_default().await.unwrap()),
        HashMap::from([
            ("oid".into(), col_id::OID),
            ("title".into(), TITLE),
            ("missing".into(), TITLE + 1),
        ]),
        "docs".into(),
        Some(tenant.into()),
        None,
    )
    .await
    .unwrap()
}

// Execute through a fresh reader every time, as TableProvider::scan does.
async fn measure(table: &PaxTableProvider, projection: &[usize]) -> (Vec<RecordBatch>, u64, u64) {
    io_trace::scope(async {
        let stream = table
            .reader(vec![])
            .read_split(&table.splits[0], Some(projection), 8192)
            .await
            .unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let snapshot = io_trace::snapshot().unwrap();
        (batches, snapshot.bytes_read, snapshot.range_gets)
    })
    .await
}

fn write_payload(path: &std::path::Path) {
    let mut writer = PaxSegmentWriter::new(
        path,
        BlockMode::Pax,
        BlockCompression::Lz4,
        "docs",
        0,
        0,
        Some(64 << 10),
    )
    .with_shred_columns(vec![
        ShredColumn::typed("title", TITLE, ProximaType::String),
        ShredColumn::typed("missing", TITLE + 1, ProximaType::String),
    ])
    .with_lossless_scalar(true);
    for i in 0..256 {
        let mut record = ProximaRecord {
            oid: format!("doc-{i:04}"),
            tenant_id: "t".into(),
            created_at_ns: i + 1,
            updated_at_ns: i + 1,
            ..Default::default()
        };
        if i % 5 != 0 {
            record.props.insert(
                "title".into(),
                ProximaTreeNode::Value(ProximaValue::String(format!(
                    "title {i} {}",
                    "λ".repeat(48)
                ))),
            );
        }
        let body = (0..256)
            .map(|j| {
                format!(
                    "{:016x}",
                    proximadb_block_format::fnv1a_hash(&format!("body-{i}-{j}"))
                )
            })
            .collect::<String>();
        record.props.insert(
            "body".into(),
            ProximaTreeNode::Value(ProximaValue::String(body)),
        );
        writer.add_record(&record).unwrap();
    }
    writer.finish().unwrap();
}

#[tokio::test]
#[serial_test::serial]
async fn verified_payload_projection() {
    let _reset = ResetGate;
    crate::services::record_store::init_segment_caches(
        proximadb_cache::CacheBudget::new(8 << 20, 4 << 20),
        None,
    );
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().to_str().unwrap();
    let path = tmp.path().join("payload.pax");
    write_payload(&path);
    set_pax_ranged_gate_for_tests(Some(false));
    let table = provider(base, "t")
        .await
        .with_text_projection_cache(1 << 20);
    let (expected, _, _) = measure(&table, &[1]).await;
    assert!(expected.len() > 1);
    assert_eq!(
        expected.iter().map(RecordBatch::num_rows).sum::<usize>(),
        256
    );
    assert_eq!(
        expected
            .iter()
            .map(|b| b.column(0).null_count())
            .sum::<usize>(),
        52
    );

    set_pax_ranged_gate_for_tests(Some(true));
    let (cold, cold_bytes, cold_gets) = measure(&table, &[1]).await;
    let (warm, warm_bytes, warm_gets) = measure(&table, &[1]).await;
    let control = provider(base, "t").await;
    let (baseline, baseline_bytes, baseline_gets) = measure(&control, &[1]).await;
    eprintln!(
        "blocks={} cold={cold_bytes}B/{cold_gets} control={baseline_bytes}B/{baseline_gets} warm={warm_bytes}B/{warm_gets}",
        expected.len()
    );
    assert_eq!(cold, expected);
    assert_eq!(warm, expected);
    assert_eq!(baseline, expected);
    assert!(warm_bytes > 0 && warm_bytes <= baseline_bytes);
    // Pin the 75% byte gate to the default policy. Explicit gap merging can
    // deliberately trade more transferred body bytes for fewer requests.
    if std::env::var_os("PROXIMADB_FS_READ_RANGES_COALESCE_GAP").is_none() {
        assert!(warm_bytes * 4 <= baseline_bytes);
    }
    assert!(warm_gets > 0);
    // A physical filter must force the complete path even if it cannot be
    // translated into a pruning predicate.
    let filtered_bytes = io_trace::scope(async {
        let filter = datafusion::physical_expr::expressions::lit(true);
        let reader = table.reader(vec![filter]);
        let batches = reader
            .read_split(&table.splits[0], Some(&[1]), 8192)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batches, expected);
        io_trace::snapshot().unwrap().bytes_read
    })
    .await;
    assert_eq!(filtered_bytes, baseline_bytes);
    assert_eq!(table.text_cache.as_ref().unwrap().evict_all().await, 1);
    assert_eq!(measure(&table, &[1]).await.1, baseline_bytes);
    assert_eq!(measure(&table, &[1]).await.1, warm_bytes);
    let (empty, _, _) = measure(&table, &[2]).await;
    let (again, bytes, _) = measure(&table, &[2]).await;
    assert_eq!(again, empty);
    assert!(
        empty
            .iter()
            .all(|b| b.column(0).null_count() == b.num_rows())
    );
    assert_eq!(bytes, 0);
    let (_, wide_bytes, _) = measure(&table, &[0, 1]).await;
    assert_eq!(wide_bytes, baseline_bytes);
    let tiny = provider(base, "t").await.with_text_projection_cache(1);
    for _ in 0..2 {
        let (actual, bytes, _) = measure(&tiny, &[1]).await;
        assert_eq!(actual, expected);
        assert_eq!(bytes, baseline_bytes);
    }
    let other = provider(base, "other")
        .await
        .with_text_projection_cache(1 << 20);
    assert!(measure(&other, &[1]).await.0.is_empty());
    let mut timed = provider(base, "t")
        .await
        .with_text_projection_cache(1 << 20);
    timed.time_range = Some((500, 700));
    assert!(measure(&timed, &[1]).await.0.is_empty());
    let table = Arc::new(table);
    let ctx = SessionContext::new();
    ctx.register_table("docs", table.clone()).unwrap();
    let result = ctx
        .sql("SELECT title FROM docs")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let values = |batches: &[RecordBatch]| {
        batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .iter()
                    .map(|s| s.map(str::to_owned))
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(values(&result), values(&expected));
    let filtered = ctx
        .sql("SELECT title FROM docs WHERE title IS NULL")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(values(&filtered), vec![None; 52]);

    // Simulate a bit flip on a warm read, without changing the listed size.
    use proximadb_storage_common::pax_block::{PaxSegmentScanner, ScanPredicate};
    let mut bytes = std::fs::read(&path).unwrap();
    let mut scanner =
        PaxSegmentScanner::from_bytes(bytes.clone(), ScanPredicate::default()).unwrap();
    let block = scanner.try_next_block().unwrap().unwrap();
    let stripe = block.read_stripe_raw(TITLE).unwrap();
    let start = bytes
        .windows(stripe.len())
        .position(|w| w == stripe)
        .unwrap();
    bytes[start] ^= 1;
    std::fs::write(path, bytes).unwrap();
    let Err(error) = table
        .reader(vec![])
        .read_split(&table.splits[0], Some(&[1]), 8192)
        .await
    else {
        panic!("corrupted stripe must fail the scan");
    };
    assert!(
        error.to_string().contains("text stripe checksum mismatch"),
        "{error}"
    );
    for ranged in [true, false] {
        set_pax_ranged_gate_for_tests(Some(ranged));
        let Err(error) = control
            .reader(vec![])
            .read_split(&control.splits[0], Some(&[1]), 8192)
            .await
        else {
            panic!("corrupted block must fail even without a cached descriptor");
        };
        assert!(
            error.to_string().contains("block checksum mismatch"),
            "{error}"
        );
    }
}

#[tokio::test]
#[serial_test::serial]
async fn scoped_provider_rejects_mixed_blocks() {
    let _reset = ResetGate;
    let tmp = tempfile::tempdir().unwrap();
    let mut writer = PaxSegmentWriter::new(
        tmp.path().join("mixed.pax"),
        BlockMode::Pax,
        BlockCompression::None,
        "docs",
        0,
        0,
        None,
    );
    for tenant in ["a", "b"] {
        writer
            .add_record(&ProximaRecord {
                oid: format!("doc-{tenant}"),
                tenant_id: tenant.into(),
                ..Default::default()
            })
            .unwrap();
    }
    writer.finish().unwrap();
    let table = provider(tmp.path().to_str().unwrap(), "a")
        .await
        .with_text_projection_cache(1 << 20);
    for ranged in [false, true, true] {
        set_pax_ranged_gate_for_tests(Some(ranged));
        let Err(error) = table
            .reader(vec![])
            .read_split(&table.splits[0], Some(&[0]), 8192)
            .await
        else {
            panic!("a mixed block requires row-level filtering");
        };
        assert!(error.to_string().contains("ambiguous tenant"), "{error}");
    }
}
