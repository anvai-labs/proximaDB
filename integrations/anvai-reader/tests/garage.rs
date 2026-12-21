//! Run only with the local read-only Iceberg fixture from garage.py.
use arrow_array::{Array, Int64Array};
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, TryStreamExt, executor::block_on, stream};
use pgdatalake_core::{published_reader::ReadWindowGrowth, storage};
use proximadb_anvai_reader::{
    AnvaiReaderScan, NativeRun,
    reader::{
        catalog::run_input::{RunRecord, RunRequest},
        published_reader::{
            PublishedTable, PublishedTableConfig, S3RequestMeter, StorageCredentials,
            VisibleReadError,
            catalog_run::CatalogRunBinding,
            run::{RecordedRun, RunAccess},
        },
    },
};
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_execution_contracts::Pipeline;
use proximadb_relational_types::{BinaryOp, ColumnRef, Expr};
use std::sync::Arc;

#[derive(serde::Deserialize, Clone)]
struct Case {
    column: String,
    cut: i64,
    matched: usize,
    matched_sum: i64,
    request: String,
    record: String,
    table_uuid: String,
    root: String,
    catalog_port: u16,
    garage_port: u16,
    field_id: i32,
    rows: usize,
    sum: i64,
}

fn score_field(f: &Case) -> Field {
    Field::new(&f.column, DataType::Int64, true).with_metadata(std::collections::HashMap::from([(
        "PARQUET:field_id".to_string(),
        f.field_id.to_string(),
    )]))
}

fn published_table(f: &Case) -> PublishedTable {
    PublishedTable::new(
        PublishedTableConfig {
            table_uuid: f.table_uuid.clone(),
            storage_root: f.root.clone(),
            catalog_prefix: String::new(),
            signing_region: "garage".into(),
            catalog_endpoint: format!("http://127.0.0.1:{}", f.catalog_port),
            storage_endpoint: format!("http://127.0.0.1:{}", f.garage_port),
        },
        String::new(),
    )
    .unwrap()
}

/// The host-side open every trial shares: one exact-pin REST catalog binding,
/// the recorded assignment and a live grant check. No cache owner.
fn catalog_open(
    f: Case,
    table: PublishedTable,
    allowed: bool,
) -> impl FnOnce(&mut NativeRun) -> Result<(), VisibleReadError> + Send + 'static {
    move |host| {
        let request = RunRequest::decode(f.request.as_bytes()).unwrap();
        let record = RunRecord::decode(f.record.as_bytes()).unwrap();
        let binding = CatalogRunBinding {
            table: &table,
            namespace: &["benchmark"],
            table_name: "store_sales",
            installation: "trial",
            authority: "smoke",
            profile: "direct-rest-s3",
            binding_id: "sales",
            generation: 1,
            reference: "main",
        };
        let run = RecordedRun {
            request: &request,
            record: &record,
            run_id: "job",
            alias: "sales",
        };
        let credentials = StorageCredentials {
            access_key_id: std::env::var("AWS_ACCESS_KEY_ID").unwrap(),
            secret_access_key: std::env::var("AWS_SECRET_ACCESS_KEY").unwrap(),
        };
        host.catalog(&binding, run, credentials, || {
            if allowed {
                Ok(RunAccess::Direct { generation: 1 })
            } else {
                Err(VisibleReadError::PermissionDenied("test grant".into()))
            }
        })
    }
}

#[test]
#[ignore = "requires the local Garage fixture and read-only catalog stub"]
fn metered_published_s3_scan_in_native_pipeline() {
    let cfg = std::fs::read(std::env::var_os("NATIVE_GARAGE_CASE").unwrap()).unwrap();
    let cache = (std::env::var("NATIVE_CACHE_TRIAL").as_deref() == Ok("on"))
        .then(|| pgdatalake_core::ReaderCache::new(1 << 20, 0));
    let mut baseline_ranges = None;
    for mode in ["all", "residual", "pushed", "denied"] {
        let allowed = mode != "denied";
        let f: Case = serde_json::from_slice(&cfg).unwrap();
        let meter = S3RequestMeter::default();
        let table = published_table(&f).with_request_meter(meter.clone());
        let op = AnvaiReaderScan::new(
            Arc::new(Schema::new(vec![score_field(&f)])),
            1,
            64 << 20,
            catalog_open(f.clone(), table, allowed),
        )
        .unwrap();
        let filter = Expr::BinaryOp {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Column(ColumnRef {
                name: f.column.clone(),
                ordinal: 0,
                ty: ProximaType::Int64,
                nullable: true,
            })),
            right: Box::new(Expr::Literal {
                value: ProximaValue::Int64(f.cut),
                ty: ProximaType::Int64,
            }),
        };
        let op = if matches!(mode, "pushed" | "denied") {
            op.with_scan_filter(&filter)
        } else {
            op
        };
        let op = match &cache {
            Some(owner) => op.with_catalog_cache(owner),
            None => op,
        };
        let pipe = Pipeline::new(vec![Box::new(op)]);
        block_on(async {
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            if !allowed {
                assert!(out.try_next().await.is_err());
                assert!(out.next().await.is_none());
            } else {
                let (mut n, mut sum) = (0, 0);
                while let Some(b) = out.try_next().await.unwrap() {
                    let q = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                    if mode == "all" {
                        n += q.len();
                        sum += q.iter().flatten().sum::<i64>();
                    } else {
                        for v in q.iter().flatten().filter(|v| *v > f.cut) {
                            n += 1;
                            sum += v;
                        }
                    }
                }
                let expected = if mode == "all" {
                    (f.rows, f.sum)
                } else {
                    (f.matched, f.matched_sum)
                };
                assert_eq!((n, sum), expected);
                println!("{} {mode} rows {n} sum {sum}", f.column);
            }
        });
        let m = meter.snapshot();
        let calls = [m.whole_get, m.range_get, m.head, m.list, m.other].map(|v| v.attempts());
        if mode == "residual" {
            baseline_ranges = Some(calls[1]);
        }
        if mode == "pushed" && f.column == "ss_ticket_number" {
            assert!(
                calls[1] < baseline_ranges.unwrap(),
                "expected clustered SF1 fixture to prune"
            );
        }
        println!("{mode} S3 attempts [whole, range, head, list, other] {calls:?}");
        assert_eq!(calls.iter().sum::<u64>() > 0, allowed);
    }
}

/// The growth override must reach the embedded reader, not only the adapter's
/// own state. Each mode opens the same snapshot on a fresh table without a
/// cache owner, and the origin meter must show a different physical read
/// pattern for the modes that grow windows on this fixture, with identical
/// rows. tests/cache_loopback.py runs this against the in-memory origin and
/// opts in with NATIVE_WINDOW_GROWTH_TRIAL; the live Garage harness does not.
#[test]
#[ignore = "requires the local Garage fixture and read-only catalog stub"]
fn read_window_growth_reaches_the_embedded_reader() {
    if std::env::var_os("NATIVE_WINDOW_GROWTH_TRIAL").is_none() {
        println!("skipped: set NATIVE_WINDOW_GROWTH_TRIAL=1 with the loopback origin");
        return;
    }
    let cfg = std::fs::read(std::env::var_os("NATIVE_GARAGE_CASE").unwrap()).unwrap();
    let modes = [
        None,
        Some(ReadWindowGrowth::Off),
        Some(ReadWindowGrowth::On),
        Some(ReadWindowGrowth::Auto),
        Some(ReadWindowGrowth::Budgeted),
        Some(ReadWindowGrowth::Bulk),
    ];
    // head, whole, whole bytes, range, range bytes, stream, stream bytes
    let mut observed = Vec::new();
    for growth in modes {
        let f: Case = serde_json::from_slice(&cfg).unwrap();
        let table = published_table(&f);
        let mut op = AnvaiReaderScan::new(
            Arc::new(Schema::new(vec![score_field(&f)])),
            1,
            64 << 20,
            catalog_open(f.clone(), table, true),
        )
        .unwrap();
        if let Some(growth) = growth {
            op = op.with_read_window_growth(growth);
        }
        let pipe = Pipeline::new(vec![Box::new(op)]);
        let before = storage::origin_snapshot();
        let (rows, sum) = block_on(async {
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            let (mut n, mut sum) = (0, 0);
            while let Some(b) = out.try_next().await.unwrap() {
                let q = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                n += q.len();
                sum += q.iter().flatten().sum::<i64>();
            }
            (n, sum)
        });
        drop(pipe);
        let after = storage::origin_snapshot();
        let reads = [
            after.head_gets - before.head_gets,
            after.whole_gets - before.whole_gets,
            after.whole_bytes - before.whole_bytes,
            after.range_gets - before.range_gets,
            after.range_bytes - before.range_bytes,
            after.stream_gets - before.stream_gets,
            after.stream_bytes - before.stream_bytes,
        ];
        assert_eq!((rows, sum), (f.rows, f.sum), "growth changed the rows");
        println!(
            "{:?} origin reads [head, whole, whole bytes, range, range bytes, stream, stream bytes] {reads:?}",
            growth
        );
        observed.push((growth, reads));
    }
    let reads_of = |growth: Option<ReadWindowGrowth>| {
        observed
            .iter()
            .find(|(mode, _)| *mode == growth)
            .map(|(_, reads)| *reads)
            .unwrap()
    };
    let off = reads_of(Some(ReadWindowGrowth::Off));
    assert_eq!(
        reads_of(None),
        reads_of(Some(ReadWindowGrowth::default())),
        "unset growth must inherit the pinned reader policy"
    );
    // One projected chunk per file: on this fixture On, Auto and Budgeted
    // find nothing to coalesce and read like Off. Bulk also coalesces touching
    // pairs on the first file, so the two old.parquet ranges become one GET.
    assert_ne!(
        reads_of(Some(ReadWindowGrowth::Bulk)),
        off,
        "Bulk must change the physical reads: the override never reached the reader"
    );
}
