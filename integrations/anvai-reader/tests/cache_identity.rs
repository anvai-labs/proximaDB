//! Run via cache_identity.py against generated loopback REST/S3 fixtures.
use arrow_array::Int64Array;
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, TryStreamExt, executor::block_on, stream};
use proximadb_anvai_reader::AnvaiReaderScan;
use proximadb_anvai_reader::reader::{
    InventoryCache, ReaderCache, ValidationProbe,
    catalog::run_input::{RunRecord, RunRequest},
    published_reader::{
        PublishedTable, PublishedTableConfig, S3RequestMeter, StorageCredentials, VisibleReadError,
        catalog_run::CatalogRunBinding,
        run::{RecordedRun, RunAccess},
    },
};
use proximadb_execution_contracts::Pipeline;
use std::sync::Arc;

#[derive(serde::Deserialize)]
struct Attempt {
    name: String,
    inventory: String,
    catalog_port: u16,
    garage_port: u16,
    table_uuid: String,
    root: String,
    authority: String,
    binding_id: String,
    generation: i64,
    request: String,
    record: String,
    expected: Option<Vec<Option<i64>>>,
}

fn source(
    case: Attempt,
    cache: &ReaderCache,
    inventory: &InventoryCache,
    meter: S3RequestMeter,
) -> AnvaiReaderScan {
    let table = PublishedTable::new(
        PublishedTableConfig {
            table_uuid: case.table_uuid,
            storage_root: case.root,
            catalog_prefix: String::new(),
            signing_region: "garage".into(),
            catalog_endpoint: format!("http://127.0.0.1:{}", case.catalog_port),
            storage_endpoint: format!("http://127.0.0.1:{}", case.garage_port),
        },
        String::new(),
    )
    .unwrap()
    .with_request_meter(meter);
    let label = if case.name == "stale-schema" {
        "prior_score"
    } else {
        "score"
    };
    let field =
        Field::new(label, DataType::Int64, true).with_metadata(std::collections::HashMap::from([
            ("PARQUET:field_id".into(), "7".into()),
        ]));
    AnvaiReaderScan::new(
        Arc::new(Schema::new(vec![field])),
        1,
        1 << 20,
        move |host| {
            let request = RunRequest::decode(case.request.as_bytes()).unwrap();
            let record = RunRecord::decode(case.record.as_bytes()).unwrap();
            let binding = CatalogRunBinding {
                table: &table,
                namespace: &["benchmark"],
                table_name: "store_sales",
                installation: "trial",
                authority: &case.authority,
                profile: "direct-rest-s3",
                binding_id: &case.binding_id,
                generation: case.generation,
                reference: "main",
            };
            let run = RecordedRun {
                request: &request,
                record: &record,
                run_id: "job",
                alias: "sales",
            };
            let credentials = StorageCredentials {
                access_key_id: "fixture".into(),
                secret_access_key: "fixture-secret".into(),
            };
            host.catalog(&binding, run, credentials, || {
                if case.name == "grant-denied" {
                    return Err(VisibleReadError::PermissionDenied("fixture".into()));
                }
                Ok(RunAccess::Direct {
                    generation: binding.generation,
                })
            })
        },
    )
    .unwrap()
    .with_catalog_cache(cache)
    .with_inventory_cache(inventory)
}

#[test]
#[ignore = "requires cache_identity.py disposable fixture"]
fn independent_operators_revalidate_cached_files() {
    let bytes = std::fs::read(std::env::var_os("NATIVE_IDENTITY_CASES").unwrap()).unwrap();
    let cases: Vec<Attempt> = serde_json::from_slice(&bytes).unwrap();
    let cache = match std::env::var("NATIVE_IDENTITY_POLICY").unwrap().as_str() {
        "hot" | "wide-default" => ReaderCache::new(1 << 20, 0),
        "prefix" | "small-prefix" => {
            ReaderCache::new_with_probe(1 << 20, 0, ValidationProbe::Prefix2KiB)
        }
        "pressure" => ReaderCache::new(6 << 10, 0),
        "spill" => ReaderCache::new(6 << 10, 1 << 20),
        _ => panic!("unknown cache policy"),
    };
    let inventory = InventoryCache::new(1 << 20);
    for (i, case) in cases.into_iter().enumerate() {
        let meter = S3RequestMeter::default();
        let name = case.name.clone();
        let disposition = case.inventory.clone();
        let expected = case.expected.clone();
        let mark = inventory.stats();
        let pipe = Pipeline::new(vec![Box::new(source(
            case,
            &cache,
            &inventory,
            meter.clone(),
        ))]);
        block_on(async {
            let mut out = pipe.execute(stream::empty().boxed()).await.unwrap();
            if let Some(expected) = expected {
                let mut actual = Vec::new();
                while let Some(batch) = out.try_next().await.unwrap() {
                    let column = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    actual.extend(column.iter());
                }
                actual.sort_unstable();
                assert_eq!(actual, expected, "{name}");
                println!("{name} {actual:?}");
            } else {
                assert!(out.try_next().await.is_err(), "{name} yielded data or EOF");
                assert!(out.next().await.is_none(), "{name} did not terminate");
                println!("{name} declined before first batch");
            }
        });
        let m = meter.snapshot();
        let after = inventory.stats();
        let mut want = mark;
        match disposition.as_str() {
            "unchanged" => {}
            "fill" => {
                assert!(after.bytes > mark.bytes, "{name}");
                want.bytes = after.bytes;
                want.entries += 1;
                want.fills += 1;
            }
            "hit" => want.hits += 1,
            "invalidate" => {
                assert!(after.bytes < mark.bytes, "{name}");
                want.bytes = after.bytes;
                want.entries -= 1;
                want.invalidations += 1;
            }
            _ => panic!("unexpected disposition {disposition}"),
        }
        assert_eq!(after, want, "{name} inventory");
        let attempts: u64 = [m.whole_get, m.range_get, m.head, m.list, m.other]
            .iter()
            .map(|n| n.attempts())
            .sum();
        assert_eq!(attempts == 0, name == "grant-denied", "{name}");
        if attempts > 0 {
            println!(
                "meter,{i},{},{},{},{}",
                m.whole_get.attempts(),
                m.range_get.attempts(),
                m.head.attempts(),
                attempts
            );
        }
    }
}
