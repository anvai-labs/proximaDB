//! Run only with the local read-only Iceberg fixture from garage.py.
use arrow_array::{Array, Int64Array};
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, TryStreamExt, executor::block_on, stream};
use proximadb_anvai_reader::{
    AnvaiReaderScan,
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
use proximadb_execution_contracts::Pipeline;
use std::sync::Arc;

#[derive(serde::Deserialize)]
struct Case {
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
#[test]
#[ignore = "requires the local Garage fixture and read-only catalog stub"]
fn metered_published_s3_scan_in_native_pipeline() {
    let cfg = std::fs::read(std::env::var_os("NATIVE_GARAGE_CASE").unwrap()).unwrap();
    for allowed in [true, false] {
        let f: Case = serde_json::from_slice(&cfg).unwrap();
        let meter = S3RequestMeter::default();
        let table = PublishedTable::new(
            PublishedTableConfig {
                table_uuid: f.table_uuid,
                storage_root: f.root,
                catalog_prefix: String::new(),
                signing_region: "garage".into(),
                catalog_endpoint: format!("http://127.0.0.1:{}", f.catalog_port),
                storage_endpoint: format!("http://127.0.0.1:{}", f.garage_port),
            },
            String::new(),
        )
        .unwrap()
        .with_request_meter(meter.clone());
        let field = Field::new("ss_quantity", DataType::Int64, true).with_metadata(
            std::collections::HashMap::from([(
                "PARQUET:field_id".to_string(),
                f.field_id.to_string(),
            )]),
        );
        let op = AnvaiReaderScan::new(
            Arc::new(Schema::new(vec![field])),
            1,
            64 << 20,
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
            },
        )
        .unwrap();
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
                    n += q.len();
                    sum += q.iter().flatten().sum::<i64>();
                }
                assert_eq!((n, sum), (f.rows, f.sum));
                println!("visible rows {n} quantity sum {sum}");
            }
        });
        let m = meter.snapshot();
        let calls = [m.whole_get, m.range_get, m.head, m.list, m.other].map(|v| v.attempts());
        println!("allowed {allowed} S3 attempts [whole, range, head, list, other] {calls:?}");
        assert_eq!(calls.iter().sum::<u64>() > 0, allowed);
    }
}
