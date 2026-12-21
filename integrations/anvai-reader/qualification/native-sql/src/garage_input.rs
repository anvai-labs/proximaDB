//! Disposable loopback qualification of signed S3 requests across real statements.
use super::{Enrollment, Grant};
use anyhow::{Result, ensure};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use proximadb::datafusion::native_tiles::{BoundInput, ScanExecution, ScanRequest};
use proximadb_anvai_reader::{
    AnvaiReaderScan, S3RunBinding,
    reader::{
        InventoryCache, InventoryPolicy, ReaderCache, ValidationProbe,
        catalog::run_input::{RunRecord, RunRequest},
        published_reader::{
            StorageCredentials, VisibleReadError,
            run::{RecordedRun, RunAccess, RunEnrollment, S3DataValidatorLimits, S3DataValidators},
            s3_run::S3PublishedTable,
        },
        storage::S3RequestMeter,
    },
};
use proximadb_execution_contracts::ExecutionOperator;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

// Limits for the two fixed Garage publications. Keep them independent
// of the counts, paths and tags recovered from an input file.
// Limits are fixed by the qualification host, never by a SQL client.
const COLD_SLOTS: usize = 4;
const COLD_BYTES: u64 = 1 << 20;
const MAX_ENCODED_BYTES: usize = 64 << 10;
const REQUIRED: S3DataValidatorLimits = S3DataValidatorLimits {
    max_files: 256,
    max_string_bytes: 32 << 10,
};

fn read_input(path: &Path) -> Result<Vec<u8>> {
    let mut raw = Vec::new();
    File::open(path)?
        .take(MAX_ENCODED_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    ensure!(raw.len() <= MAX_ENCODED_BYTES, "oversized Garage input");
    Ok(raw)
}

// A plain map decoder silently replaces a duplicate URI. Check the limit
// before inserting a new entry, even for a forged, smaller file count.
fn validators<'de, D: serde::Deserializer<'de>>(
    decoder: D,
) -> Result<BTreeMap<String, String>, D::Error> {
    use serde::de::{Error, MapAccess, Visitor};
    struct Validators;
    impl<'de> Visitor<'de> for Validators {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded map of distinct data URIs")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut files = BTreeMap::new();
            while let Some(uri) = map.next_key::<String>()? {
                if files.len() >= REQUIRED.max_files {
                    return Err(A::Error::custom("too many Garage data files"));
                }
                let std::collections::btree_map::Entry::Vacant(entry) = files.entry(uri) else {
                    return Err(A::Error::custom("duplicate Garage data URI"));
                };
                entry.insert(map.next_value()?);
            }
            Ok(files)
        }
    }
    decoder.deserialize_map(Validators)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    fixture: PathBuf,
    fixture_sha256: String,
    client: PathBuf,
    pin: i64,
    inventory: bool,
    inventory_ttl_ms: Option<u64>,
    inventory_max_bytes: Option<u64>,
    ranges: bool,
    #[serde(default)]
    coalesce: bool,
    #[serde(default)]
    cold_window: bool,
}

impl Spec {
    fn inventory_policy(&self) -> InventoryPolicy {
        let requested = InventoryPolicy::default().with_overrides(
            Some(self.inventory),
            self.inventory_ttl_ms,
            self.inventory_max_bytes,
        );
        // The qualification process reserves 32 MiB per inventory owner.
        requested.constrained_by(InventoryPolicy {
            max_bytes: 32 << 20,
            ..requested
        })
    }

    fn check_policy(&self, paired: bool, coverage: bool) -> Result<InventoryPolicy> {
        let policy = self.inventory_policy();
        ensure!(
            !self.cold_window || (policy.active() && self.ranges && !paired && coverage),
            "cold window comparison requires one subject, both caches and coverage"
        );
        ensure!(
            !self.coalesce || (policy.active() && self.ranges && paired && coverage),
            "shared misses require paired grants, coverage and both caches"
        );
        Ok(policy)
    }
}

#[derive(Deserialize)]
struct Client {
    endpoint: String,
    key: String,
    secret: String,
}
#[derive(Deserialize)]
struct Fixture {
    table_uuid: uuid::Uuid,
    root: String,
    metadata: String,
    storage_endpoint: String,
    files: usize,
    #[serde(deserialize_with = "validators")]
    data_validators: BTreeMap<String, String>,
    rows: usize,
    field: i32,
    layouts: Vec<Layout>,
}
#[derive(Deserialize)]
struct Layout {
    pin: i64,
    list_sha256: String,
}
#[derive(Clone)]
struct Input {
    schema: SchemaRef,
    fixture: Arc<Fixture>,
    client: Arc<Client>,
    grant: Grant,
    subject: &'static str,
    slot: usize,
    sequence: Arc<AtomicU64>,
    meters: Arc<Mutex<File>>,
    settings: super::ReadSettings,
    capture: Option<Arc<super::scan_proof::Capture>>,
    inventory: Option<InventoryCache>,
    cold_window: bool,
    ranges: Option<ReaderCache>,
    observe_waits: bool,
}

impl std::fmt::Debug for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Garage")
            .field("table", &self.fixture.table_uuid)
            .finish_non_exhaustive()
    }
}

pub(super) fn load(
    path: &Path,
    report: &Path,
    grant: Grant,
    capture: Option<&Arc<super::scan_proof::Capture>>,
) -> Result<BTreeMap<String, Enrollment>> {
    let settings = super::ReadSettings::load()?;
    let spec: Spec = serde_json::from_slice(&read_input(path)?)?;
    let policy = spec.check_policy(grant.peer.is_some(), capture.is_some())?;
    ensure!(
        spec.coalesce || !capture.is_some_and(|c| c.wait_group),
        "waiter trial requires shared ranges"
    );
    let client: Client = serde_json::from_slice(&read_input(&spec.client)?)?;
    let port = client
        .endpoint
        .strip_prefix("http://127.0.0.1:")
        .and_then(|p| p.parse::<u16>().ok());
    ensure!(port.is_some_and(|p| p != 0), "loopback Garage required");
    let raw = read_input(&spec.fixture)?;
    ensure!(
        format!("{:x}", Sha256::digest(&raw)) == spec.fixture_sha256,
        "publication changed"
    );
    let f: Fixture = serde_json::from_slice(&raw)?;
    ensure!(
        matches!(
            f.root.as_str(),
            "s3://published-inventory/scale-1a" | "s3://published-inventory/scale-10a"
        ) && f.metadata == format!("{}/metadata/table.metadata.json", f.root)
            && f.rows > 0
            && f.field == 10,
        "unexpected published inventory"
    );
    // This publisher assigns one dense, create-only key per data file.
    // The reader separately compares these keys with the live inventory.
    ensure!(
        f.storage_endpoint == client.endpoint
            && f.files > 0
            && f.files == f.data_validators.len()
            && f.data_validators
                .keys()
                .enumerate()
                .all(|(i, uri)| { *uri == format!("{}/data/{i:06}.parquet", f.root) }),
        "unexpected Garage data publication"
    );
    let slots = f
        .layouts
        .iter()
        .enumerate()
        .filter(|(_, l)| l.pin == spec.pin)
        .collect::<Vec<_>>();
    ensure!(spec.pin > 0 && slots.len() == 1, "ambiguous layout");
    let slot = slots[0].0;
    let digest = &slots[0].1.list_sha256;
    ensure!(
        digest.len() == 64 && digest.bytes().all(|v| v.is_ascii_hexdigit()),
        "missing list digest"
    );
    let field = Field::new("ss_ticket_number", DataType::Int64, true).with_metadata(
        std::collections::HashMap::from([("PARQUET:field_id".to_string(), f.field.to_string())]),
    );
    let probe = ValidationProbe::from_prefix(true);
    let root = f.root.clone();
    let metadata_uri = f.metadata.clone();
    let source = Arc::new(Input {
        schema: Arc::new(Schema::new(vec![field])),
        fixture: Arc::new(f),
        client: Arc::new(client),
        grant,
        subject: "postgres",
        slot,
        sequence: Arc::new(AtomicU64::new(0)),
        settings,
        capture: capture.cloned(),
        meters: Arc::new(Mutex::new(File::create_new(
            report.with_file_name("meters.jsonl"),
        )?)),
        cold_window: spec.cold_window,
        inventory: policy.active().then(|| {
            let cache = InventoryCache::from_policy(policy, probe).with_validation_concurrency(
                std::num::NonZeroUsize::new(4).expect("positive concurrency"),
            );
            if spec.cold_window {
                cache.with_cold_manifest_window(
                    std::num::NonZeroUsize::new(COLD_SLOTS).expect("positive window"),
                    COLD_BYTES,
                )
            } else {
                cache
            }
        }),
        observe_waits: spec.coalesce,
        ranges: spec.ranges.then(|| {
            let create = if spec.coalesce {
                ReaderCache::new_with_coalescing
            } else {
                ReaderCache::new_with_probe
            };
            create(256 << 20, 0, probe)
        }),
    });
    // Keep separate live grant checks. Both bindings use the same snapshot,
    // caches, run counter and meter sink, including on concurrent opens.
    let peer_source = source.grant.peer.as_ref().map(|_| {
        Arc::new(Input {
            subject: "reader_peer",
            ..(*source).clone()
        }) as Arc<dyn BoundInput>
    });
    Ok([(
        "sales".to_owned(),
        Enrollment {
            root,
            metadata_uri,
            source,
            peer_source,
        },
    )]
    .into())
}

impl BoundInput for Input {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn estimated_rows(&self) -> Option<usize> {
        Some(self.fixture.rows)
    }
    fn count_field(&self) -> Option<usize> {
        Some(0)
    }
    fn scan(&self, r: ScanRequest) -> Result<Box<dyn ExecutionOperator>, String> {
        self.scan_scoped(r, None)
    }

    fn scan_scoped(
        &self,
        r: ScanRequest,
        execution: Option<ScanExecution>,
    ) -> Result<Box<dyn ExecutionOperator>, String> {
        let scope = self
            .capture
            .as_ref()
            .map(|_| execution.ok_or("unscoped scan"))
            .transpose()?;
        if !self.grant.allows(self.subject) || r.projection != [0] || r.transport != self.schema {
            return Err("unexpected grant or projection".into());
        }
        let f = self.fixture.clone();
        let layout = &f.layouts[self.slot];
        let enrollment = RunEnrollment {
            installation: "trial",
            authority: "local",
            profile: "direct-s3",
            binding_id: "sales",
            generation: 1,
            reference: "main",
            table_uuid: f.table_uuid,
        };
        // This fixture has one fixed enrollment. Resolve its file evidence
        // solely from the frozen publication, independently of live replies.
        let proof = S3DataValidators {
            installation: enrollment.installation.into(),
            authority: enrollment.authority.into(),
            profile: enrollment.profile.into(),
            binding_id: enrollment.binding_id.into(),
            generation: enrollment.generation,
            storage_endpoint: f.storage_endpoint.clone(),
            signing_region: "garage".into(),
            table_uuid: f.table_uuid,
            snapshot_id: layout.pin,
            schema_id: 0,
            manifest_list_sha256: layout.list_sha256.clone(),
            files: f.data_validators.clone(),
        };
        let seq = self.sequence.fetch_add(1, Ordering::Relaxed) + 1;
        let run_id = format!("read-{seq}");
        let mut target = json!({
            "resolved_by":"catalog","authority":enrollment.authority,"profile":enrollment.profile,
            "binding_id":enrollment.binding_id,"generation":enrollment.generation,
            "table_uuid":f.table_uuid,"ref":enrollment.reference,
            "field_ids":[f.field],"snapshot_id":layout.pin.to_string()
        });
        let selection = json!({"kind":"exact"});
        let intent = json!({"version":1,"selection":selection,"inputs":{"sales":target}});
        let request =
            RunRequest::decode(intent.to_string().as_bytes()).map_err(|e| format!("{e:?}"))?;
        target["schema_id"] = json!(proof.schema_id);
        target["metadata_identity"] =
            json!({"kind":"manifest_list_sha256","value":layout.list_sha256});
        let doc = json!({"version":1,"installation":enrollment.installation,"run_id":run_id,
            "intent_sha256":request.intent_sha256(),"selection":selection,"inputs":{"sales":target}});
        let record = RunRecord::decode(doc.to_string().as_bytes()).map_err(|e| format!("{e:?}"))?;
        let grant = self.grant.clone();
        let subject = self.subject;
        let client = self.client.clone();
        let meters = self.meters.clone();
        let capture = self.capture.clone();
        let attempt = scope.map(|s| s.attempt_id);
        let inventory = self.inventory.clone();
        let cold_window = self.cold_window;
        let settings = self.settings;
        // Only the cache pool is shared between openings. Mint the meter
        // here, after the live grant check, and give this view to the scan.
        let observed = self
            .ranges
            .as_ref()
            .filter(|_| self.observe_waits)
            .map(ReaderCache::with_wait_meter);
        let (view, waits) = observed.unzip();
        let observer = waits
            .as_ref()
            .filter(|_| self.capture.as_ref().is_some_and(|c| c.wait_group))
            .cloned();
        let open = move |sink: &mut proximadb_anvai_reader::NativeRun| {
            if let Some(capture) = &capture {
                capture
                    .wait_for_release()
                    .map_err(|_| VisibleReadError::Unavailable("reader handoff timeout".into()))?;
            }
            let run = RecordedRun {
                request: &request,
                record: &record,
                run_id: &run_id,
                alias: "sales",
            };
            let generation = enrollment.generation;
            let meter = S3RequestMeter::default();
            let table =
                S3PublishedTable::new(f.root.clone(), &client.endpoint, "garage".to_string())?
                    .with_catalog_identity(&["fixture", "sales"])
                    .with_request_meter(meter.clone());
            let credential = StorageCredentials {
                access_key_id: client.key.clone(),
                secret_access_key: client.secret.clone(),
            };
            let mut grants = 0u64;
            let mut resolutions = 0u64;
            let mut admission = None;
            let start = std::time::Instant::now();
            let result = sink.s3(
                S3RunBinding {
                    table: &table,
                    enrollment,
                },
                run,
                credential,
                || {
                    grants += 1;
                    if grant.allows(subject) {
                        Ok(RunAccess::Direct { generation })
                    } else {
                        Err(VisibleReadError::PermissionDenied("grant revoked".into()))
                    }
                },
                || {
                    resolutions += 1;
                    Ok(f.metadata.clone())
                },
                || admission = Some((start.elapsed(), meter.snapshot())),
            );
            let (duration, before) = admission.unwrap_or_default();
            let stats = meter.snapshot();
            let whole = stats.whole_get.http_2xx;
            let ranges = stats.range_get.http_2xx;
            let bad = stats.head.attempts()
                + stats.list.attempts()
                + stats.other.attempts()
                + stats.range_get.attempts()
                + stats.whole_get.attempts()
                - whole
                - ranges;
            let retained = inventory
                .as_ref()
                .map_or_else(Default::default, InventoryCache::stats);
            let mut row = json!({"run":seq,"grants":grants,"resolutions":resolutions,"whole":whole,
                "open_us":duration.as_micros(),"open_whole":before.whole_get.http_2xx,
                "open_ranges":before.range_get.http_2xx,
                "ranges":ranges,"bad":bad,"range_4xx":stats.range_get.http_4xx,
                "hit":retained.hits,"fill":retained.fills,"ok":result.is_ok()});
            if let Some(growth) = settings.growth {
                row["read_settings"] = json!({"target_rows":settings.rows.get(),
                    "window_growth":format!("{growth:?}").to_ascii_lowercase()});
                // Cumulative diagnostics for isolated serial trials only.
                // Never charge this process-wide snapshot to a scan or tenant.
                if grant.peer.is_none() && capture.is_some() {
                    let origin = proximadb_anvai_reader::reader::storage::origin_snapshot();
                    row["process_bytes_at_finish"] = json!({
                        "whole":origin.whole_bytes,"range":origin.range_bytes,
                        "stream":origin.stream_bytes,"memory":origin.delivery.memory_bytes,
                        "disk":origin.delivery.disk_bytes,"handle":origin.delivery.handle_bytes,
                    });
                }
            }
            if cold_window {
                // Configuration evidence only. This is not an observed concurrency count.
                row["cold_manifest_window"] = json!({"slots": COLD_SLOTS, "bytes": COLD_BYTES});
            }
            // Keep the pinned reader diagnostic private. Never classify
            // arbitrary SQL text or change the public PGWire error here.
            if let Some(sample) = capture.as_ref().and_then(|probe| {
                probe.pressure_sample(matches!(
                    &result,
                    Err(VisibleReadError::Unavailable(reason))
                        if reason == "recorded reader stream limit reached"
                ))
            }) {
                row["pressure"] = sample;
            }
            if let Some(waits) = waits {
                let w = waits.stats();
                row["range_waits"] = json!({
                    "joined": w.joined, "pending": w.pending, "notified": w.notified,
                    "timed_out": w.timed_out, "abandoned": w.abandoned,
                    "elapsed_us": w.elapsed.as_micros(), "expired": w.expired,
                    "limited": w.limited, "recheck_hits": w.recheck_hits,
                    "recheck_misses": w.recheck_misses,
                });
            }
            if grant.peer.is_some() {
                row["slot"] = json!(u8::from(subject == "reader_peer"));
            }
            if let Some(id) = attempt {
                row["attempt_id"] = json!(id);
            }
            let failure = || VisibleReadError::Unavailable("meter write failed".into());
            let mut out = meters.lock().map_err(|_| failure())?;
            writeln!(out, "{row}")
                .and_then(|_| out.flush())
                .map_err(|_| failure())?;
            result
        };
        let mut source = AnvaiReaderScan::new(r.transport, 2, 128 << 20, open)
            .and_then(|scan| scan.require_data_validators(REQUIRED))
            .and_then(|scan| scan.with_data_validators(proof))
            .map_err(|e| e.to_string())?;
        if let Some(c) = &self.inventory {
            source = source.with_inventory_cache(c);
        }
        if let Some(c) = view.as_ref().or(self.ranges.as_ref()) {
            source = source.with_catalog_cache(c);
        }
        source = self.settings.apply(source);
        if let Some(hint) = r.pruning {
            source = source.with_scan_filter(&hint);
        }
        if let (Some(capture), Some(scope)) = (&self.capture, scope) {
            source = capture.attach(source, scope, Some(seq))?;
            if capture.wait_group {
                capture.observe(scope.attempt_id, observer.ok_or("missing wait meter")?)?;
            }
        }
        Ok(Box::new(source))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_settings_inherit_and_honor_the_host_cap() {
        let mut input = json!({"fixture":"f","fixture_sha256":"h","client":"c","pin":1,
                               "inventory":true,"ranges":true});
        let spec: Spec = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(spec.inventory_policy(), InventoryPolicy::default());
        input["inventory_ttl_ms"] = json!(30_000);
        input["inventory_max_bytes"] = json!(64 << 20);
        let spec: Spec = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(spec.inventory_policy().ttl_ms, 30_000);
        assert_eq!(spec.inventory_policy().max_bytes, 32 << 20);
        for field in ["inventory_ttl_ms", "inventory_max_bytes"] {
            let mut disabled = input.clone();
            disabled[field] = json!(0);
            disabled["coalesce"] = json!(true);
            let spec: Spec = serde_json::from_value(disabled).unwrap();
            assert!(!spec.inventory_policy().active());
            assert!(spec.check_policy(true, true).is_err());
        }
    }

    #[test]
    fn cold_window_only_accepts_explicit_serial_comparisons() {
        let mut input = json!({"fixture":"f","fixture_sha256":"h","client":"c","pin":1,
                               "inventory":true,"ranges":true});
        let original: Spec = serde_json::from_value(input.clone()).unwrap();
        assert!(!original.cold_window);
        assert!(original.check_policy(false, false).is_ok());
        input["cold_window"] = json!(1);
        assert!(serde_json::from_value::<Spec>(input.clone()).is_err());
        input["cold_window"] = json!(true);
        let mut spec: Spec = serde_json::from_value(input).unwrap();
        assert!(spec.check_policy(false, true).is_ok());
        assert!(spec.check_policy(false, false).is_err());
        assert!(spec.check_policy(true, true).is_err());
        spec.inventory = false;
        assert!(spec.check_policy(false, true).is_err());
        spec.inventory = true;
        spec.ranges = false;
        assert!(spec.check_policy(false, true).is_err());
    }

    #[test]
    fn sharing_requires_explicit_observable_paired_reads() {
        let mut input = json!({"fixture":"f","fixture_sha256":"h","client":"c","pin":1,
                               "inventory":true,"ranges":true});
        let original: Spec = serde_json::from_value(input.clone()).unwrap();
        assert!(!original.coalesce);
        assert!(original.check_policy(false, false).is_ok());
        input["coalesce"] = json!(1);
        assert!(serde_json::from_value::<Spec>(input.clone()).is_err());
        input["coalesce"] = json!(true);
        let mut spec: Spec = serde_json::from_value(input).unwrap();
        assert!(spec.check_policy(true, true).is_ok());
        assert!(spec.check_policy(false, true).is_err());
        assert!(spec.check_policy(true, false).is_err());
        spec.ranges = false;
        assert!(spec.check_policy(true, true).is_err());
        spec.ranges = true;
        spec.inventory = false;
        assert!(spec.check_policy(true, true).is_err());
    }
}
