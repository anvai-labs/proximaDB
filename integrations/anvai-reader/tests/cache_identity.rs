//! Run via cache_identity.py against generated loopback REST/S3 fixtures.
#[path = "cache_identity/shared.rs"]
mod shared;

use arrow_array::Int64Array;
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, TryStreamExt, executor::block_on, stream};
use proximadb_anvai_reader::reader::{
    InventoryCache, InventoryPolicy, ReaderCache, ValidationProbe,
    catalog::run_input::{RunRecord, RunRequest},
    published_reader::{
        PublishedTable, PublishedTableConfig, ReaderAdmission, S3RequestMeter, StorageCredentials,
        VisibleReadError,
        catalog_run::CatalogRunBinding,
        run::{RecordedRun, RunAccess, RunEnrollment, S3DataValidatorLimits, S3DataValidators},
        s3_run::S3PublishedTable,
    },
};
use proximadb_anvai_reader::{AnvaiReaderScan, S3RunBinding};
use proximadb_execution_contracts::Pipeline;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Clone, serde::Deserialize)]
struct Proof {
    tags: std::collections::BTreeMap<String, String>,
    generation: i64,
    snapshot: i64,
    schema: i32,
    witness: String,
}

#[derive(Clone, serde::Deserialize)]
struct Attempt {
    name: String,
    owner: String,
    limits: Option<[usize; 2]>,
    no_origin: bool,
    proof: Option<Proof>,
    digest: Option<[u8; 32]>,
    profile: String,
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

fn validators(case: &Attempt, p: Proof) -> S3DataValidators {
    S3DataValidators {
        installation: "trial".into(),
        authority: case.authority.clone(),
        binding_id: case.binding_id.clone(),
        generation: p.generation,
        profile: case.profile.clone(),
        storage_endpoint: format!("http://127.0.0.1:{}", case.garage_port),
        signing_region: "garage".into(),
        table_uuid: case.table_uuid.parse().unwrap(),
        snapshot_id: p.snapshot,
        schema_id: p.schema,
        manifest_list_sha256: p.witness,
        files: p.tags,
    }
}

fn cases_file() -> std::path::PathBuf {
    std::env::var_os("NATIVE_IDENTITY_CASES").unwrap().into()
}

#[test]
#[ignore = "publisher process for cache_identity.py"]
fn publish_sidecar() {
    let path = cases_file();
    let mut case: Attempt = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let proof = case.proof.take().unwrap();
    let (bytes, digest) = validators(&case, proof)
        .encode_sidecar(S3DataValidatorLimits {
            max_files: 2,
            max_string_bytes: 4096,
        })
        .unwrap();
    std::fs::write(path.with_extension("validators"), bytes).unwrap();
    // Return the winner through the fixture host's private assignment file.
    std::fs::write(path, digest).unwrap();
}

fn source(
    mut case: Attempt,
    cache: Option<&ReaderCache>,
    inventory: &InventoryCache,
    meter: S3RequestMeter,
    grants: Arc<AtomicUsize>,
    resolutions: Arc<AtomicUsize>,
    mut control: Option<shared::Control>,
) -> AnvaiReaderScan {
    let direct = case.profile == "direct-s3";
    let endpoint = format!("http://127.0.0.1:{}", case.garage_port);
    let proof = case.proof.take().map(|p| validators(&case, p));
    let prune_all = matches!(case.name.as_str(), "missing-file" | "pruned");
    let label = if case.name == "stale-schema" {
        "prior_score"
    } else {
        "score"
    };
    let field =
        Field::new(label, DataType::Int64, true).with_metadata(std::collections::HashMap::from([
            ("PARQUET:field_id".into(), "7".into()),
        ]));
    let mut scan = AnvaiReaderScan::new(
        Arc::new(Schema::new(vec![field])),
        1,
        1 << 20,
        move |host| {
            let request = RunRequest::decode(case.request.as_bytes()).unwrap();
            let record = RunRecord::decode(case.record.as_bytes()).unwrap();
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
            let on_open = control.as_mut().and_then(|c| c.on_open.take());
            let grant = || {
                let n = grants.fetch_add(1, Ordering::Relaxed) + 1;
                if control
                    .as_ref()
                    .is_some_and(|c| !c.live.load(Ordering::Acquire))
                    || case.name == "grant-denied"
                    || (case.name == "grant-revoked" && n > 1)
                {
                    return Err(VisibleReadError::PermissionDenied("fixture".into()));
                }
                Ok(RunAccess::Direct {
                    generation: case.generation,
                })
            };
            if direct {
                let table = S3PublishedTable::new(case.root.clone(), &endpoint, "garage".into())?
                    .with_catalog_identity(&["benchmark", "store_sales"])
                    .with_request_meter(meter);
                let enrollment = RunEnrollment {
                    installation: "trial",
                    authority: &case.authority,
                    profile: &case.profile,
                    binding_id: &case.binding_id,
                    generation: case.generation,
                    reference: "main",
                    table_uuid: case.table_uuid.parse().unwrap(),
                };
                let result = host.s3(
                    S3RunBinding {
                        table: &table,
                        enrollment,
                    },
                    run,
                    credentials,
                    grant,
                    || {
                        resolutions.fetch_add(1, Ordering::Relaxed);
                        Ok(format!("{}/metadata/v1.metadata.json", case.root))
                    },
                    || {
                        if let Some(hook) = on_open {
                            hook();
                        }
                    },
                );
                if let Some(c) = control {
                    let _ = c.finished.send(shared::Outcome::classify(&result));
                }
                return result;
            }
            let table = PublishedTable::new(
                PublishedTableConfig {
                    table_uuid: case.table_uuid,
                    storage_root: case.root,
                    catalog_prefix: String::new(),
                    signing_region: "garage".into(),
                    catalog_endpoint: format!("http://127.0.0.1:{}", case.catalog_port),
                    storage_endpoint: endpoint,
                },
                String::new(),
            )?
            .with_request_meter(meter);
            let binding = CatalogRunBinding {
                table: &table,
                namespace: &["benchmark"],
                table_name: "store_sales",
                installation: "trial",
                authority: &case.authority,
                profile: &case.profile,
                binding_id: &case.binding_id,
                generation: case.generation,
                reference: "main",
            };
            host.catalog(&binding, run, credentials, grant)
        },
    )
    .unwrap();
    if case.inventory != "bypass" {
        scan = scan.with_inventory_cache(inventory);
    }
    if let Some(cache) = cache {
        scan = scan.with_catalog_cache(cache);
    }
    if prune_all {
        // Missing proof must fail even when the predicate can skip every file.
        use proximadb_data_model::{ProximaType, ProximaValue};
        use proximadb_relational_types::{BinaryOp, ColumnRef, Expr};
        scan = scan.with_scan_filter(&Expr::BinaryOp {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Column(ColumnRef {
                ordinal: 0,
                name: "score".into(),
                ty: ProximaType::Int64,
                nullable: true,
            })),
            right: Box::new(Expr::literal(ProximaValue::Int64(5000))),
        });
    }
    if let Some(digest) = case.digest {
        assert!(proof.is_none());
        let [max_files, max_string_bytes] = case.limits.unwrap();
        return scan
            .require_data_validators(S3DataValidatorLimits {
                max_files,
                max_string_bytes,
            })
            .unwrap()
            .recover_data_validators(
                digest,
                std::fs::File::open(cases_file().with_extension("validators")).unwrap(),
            )
            .unwrap();
    }
    // Exercise both builder orders on valid and oversized evidence.
    let mut after = case
        .limits
        .map(|[max_files, max_string_bytes]| S3DataValidatorLimits {
            max_files,
            max_string_bytes,
        });
    if direct && let Some(bounds) = after.take() {
        scan = scan.require_data_validators(bounds).unwrap();
    }
    if let Some(proof) = proof {
        scan = scan.with_data_validators(proof).unwrap();
    }
    if let Some(bounds) = after {
        scan = scan.require_data_validators(bounds).unwrap();
    }
    scan
}

#[test]
#[ignore = "requires cache_identity.py disposable fixture"]
fn independent_operators_revalidate_cached_files() {
    let bytes = std::fs::read(cases_file()).unwrap();
    let cases: Vec<Attempt> = serde_json::from_slice(&bytes).unwrap();
    let cache = match std::env::var("NATIVE_IDENTITY_POLICY").unwrap().as_str() {
        "hot" | "wide-default" | "pinned-rest" | "pinned-native" => ReaderCache::new(1 << 20, 0),
        "prefix" | "small-prefix" => {
            ReaderCache::new_with_probe(1 << 20, 0, ValidationProbe::Prefix2KiB)
        }
        "pressure" => ReaderCache::new(6 << 10, 0),
        "spill" => ReaderCache::new(6 << 10, 1 << 20),
        _ => panic!("unknown cache policy"),
    };
    let inventory = InventoryCache::from_policy(
        InventoryPolicy::default().with_overrides(None, Some(60_000), Some(1 << 20)),
        ValidationProbe::default(),
    );
    let pool = ReaderAdmission::new(1, 2, 1 << 20);
    let full = ReaderAdmission::new(0, 2, 1 << 20);
    let pressure = ReaderCache::new(6 << 10, 0);
    for (i, case) in cases.into_iter().enumerate() {
        let meter = S3RequestMeter::default();
        let grants = Arc::new(AtomicUsize::new(0));
        let resolutions = Arc::new(AtomicUsize::new(0));
        let direct = case.profile == "direct-s3";
        let no_origin = case.no_origin;
        let name = case.name.clone();
        let disposition = case.inventory.clone();
        let expected = case.expected.clone();
        let mark = inventory.stats();
        let owner = match case.owner.as_str() {
            "shared" => Some(cache.clone()),
            "pressure" => Some(pressure.clone()),
            "absent" => None,
            "fresh" => Some(ReaderCache::new(1 << 20, 0)),
            "disabled" => Some(ReaderCache::new(0, 0)),
            _ => panic!("invalid owner"),
        };
        let op = source(
            case,
            owner.as_ref(),
            &inventory,
            meter.clone(),
            grants.clone(),
            resolutions.clone(),
            None,
        )
        .with_reader_admission(if name == "busy" { &full } else { &pool });
        let completion = op.completion();
        let pipe = Pipeline::new(vec![Box::new(op)]);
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
                let completed = completion.get().unwrap();
                if name == "pruned" {
                    let filter = completed.filter.unwrap();
                    assert!(filter.bound);
                    assert_eq!((filter.files_considered, filter.files_selected), (2, 0));
                    assert_eq!(completed.scan.groups.considered, 0);
                } else {
                    assert!(completed.filter.is_none());
                }
                actual.sort_unstable();
                assert_eq!(actual, expected, "{name}");
                println!("{name} {actual:?}");
            } else {
                assert!(out.try_next().await.is_err(), "{name} yielded data or EOF");
                assert!(out.next().await.is_none(), "{name} did not terminate");
                assert!(completion.get().is_none());
                println!("{name} declined before first batch");
            }
        });
        let m = meter.snapshot();
        let after = inventory.stats();
        let mut want = mark;
        match disposition.as_str() {
            "unchanged" | "bypass" => {}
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
        assert_eq!(attempts == 0, no_origin, "{name}");
        assert_eq!(
            resolutions.load(Ordering::Relaxed),
            usize::from(direct && !no_origin),
            "{name} direct pointer resolutions"
        );
        if no_origin {
            let expected_checks = if matches!(name.as_str(), "grant-revoked" | "busy") {
                2
            } else {
                1
            };
            assert_eq!(grants.load(Ordering::Relaxed), expected_checks, "{name}");
        }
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
