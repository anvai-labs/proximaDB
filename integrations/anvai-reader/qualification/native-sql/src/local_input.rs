//! Enroll local benchmark snapshots. Every bound scan gets a fresh
//! AnvaiReader operator with the same identity and live grant checks.
use anyhow::{Context, Result, bail, ensure};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use proximadb::datafusion::native_tiles::{BoundInput, ScanExecution, ScanRequest};
use proximadb_anvai_reader::{
    AnvaiReaderScan,
    reader::{
        catalog::run_input::{RunRecord, RunRequest},
        published_reader::{
            VisibleReadError,
            local_run::LocalPublishedTable,
            run::{RecordedRun, RunAccess, RunEnrollment},
        },
    },
};
use proximadb_execution_contracts::ExecutionOperator;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use url::Url;
use uuid::Uuid;

#[derive(Debug, Deserialize)]
struct Column {
    id: i32,
    name: String,
    #[serde(rename = "type")]
    kind: String,
    required: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct Pin {
    root: PathBuf,
    pub(crate) published_root: String,
    pub(crate) metadata_uri: String,
    metadata_sha256: String,
    table_uuid: Uuid,
    snapshot_id: String,
    schema_id: i32,
    fields: Vec<Column>,
    rows: usize,
}

pub(crate) fn field_type(ty: &str) -> Result<DataType> {
    Ok(match ty {
        "long" => DataType::Int64,
        "int" => DataType::Int32,
        "date" => DataType::Date32,
        "string" => DataType::Utf8,
        other => {
            let Some((p, s)) = other
                .strip_prefix("decimal(")
                .and_then(|x| x.strip_suffix(')'))
                .and_then(|x| x.split_once(','))
            else {
                bail!("unsupported field type {other}");
            };
            let (p, s) = (p.trim().parse::<u8>()?, s.trim().parse::<i8>()?);
            ensure!(
                (1..=38).contains(&p) && s >= 0 && s as u8 <= p,
                "invalid decimal type {other}"
            );
            DataType::Decimal128(p, s)
        }
    })
}

impl Pin {
    pub(crate) fn schema(&self) -> Result<SchemaRef> {
        let local = |s: &str| -> Result<PathBuf> {
            let url = Url::parse(s)?;
            ensure!(
                url.query().is_none() && url.fragment().is_none(),
                "unexpected URI components"
            );
            url.to_file_path()
                .map_err(|()| anyhow::anyhow!("expected file URL"))
        };
        ensure!(
            local(&self.published_root)? == self.root,
            "published root mismatch"
        );
        let metadata = local(&self.metadata_uri)?;
        ensure!(
            metadata.parent() == Some(self.root.join("metadata").as_path()),
            "metadata outside enrolled directory"
        );
        ensure!(
            self.metadata_sha256.len() == 64
                && self.metadata_sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "missing metadata digest"
        );
        ensure!(
            self.snapshot_id.parse::<i64>()? > 0 && self.schema_id >= 0,
            "invalid snapshot identity"
        );
        ensure!(!self.fields.is_empty(), "missing projection");
        let mut ids = HashSet::new();
        let mut names = HashSet::new();
        let mut fields = vec![];
        for col in &self.fields {
            ensure!(
                col.id > 0 && ids.insert(col.id) && !col.name.is_empty() && names.insert(&col.name),
                "invalid or repeated field"
            );
            let id = HashMap::from([("PARQUET:field_id".into(), col.id.to_string())]);
            fields.push(
                Field::new(&col.name, field_type(&col.kind)?, !col.required).with_metadata(id),
            );
        }
        Ok(Arc::new(Schema::new(fields)))
    }
}

#[derive(Debug)]
pub(crate) struct Input {
    schema: SchemaRef,
    pub(crate) pin: Arc<Pin>,
    name: String,
    authorized: Arc<AtomicBool>,
    decode_batch_rows: super::DecodeBatchRows,
    capture: Option<Arc<super::scan_proof::Capture>>,
}

pub(crate) fn load(
    path: &Path,
    live: Arc<AtomicBool>,
    capture: Option<&Arc<super::scan_proof::Capture>>,
) -> Result<BTreeMap<String, Arc<Input>>> {
    let decode_batch_rows = super::server_batch_rows()?;
    let tables: BTreeMap<String, Pin> = serde_json::from_reader(File::open(path)?)?;
    ensure!(!tables.is_empty(), "empty enrollment");
    tables
        .into_iter()
        .map(|(name, pin)| {
            let schema = pin
                .schema()
                .with_context(|| format!("registering {name}"))?;
            Ok((
                name.clone(),
                Arc::new(Input {
                    schema,
                    name,
                    pin: Arc::new(pin),
                    authorized: live.clone(),
                    decode_batch_rows,
                    capture: capture.cloned(),
                }),
            ))
        })
        .collect()
}

impl BoundInput for Input {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn estimated_rows(&self) -> Option<usize> {
        Some(self.pin.rows)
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
        if !self.authorized.load(Ordering::Acquire) {
            return Err("local grant unavailable".into());
        }
        let pin = self.pin.clone();
        let live = self.authorized.clone();
        let binding = self.name.clone();
        let keys = r
            .transport
            .fields()
            .iter()
            .map(|f| {
                f.metadata()
                    .get("PARQUET:field_id")
                    .and_then(|id| id.parse::<i32>().ok())
                    .ok_or_else(|| "missing stable field ID".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut target = json!({
            "resolved_by":"static_metadata", "authority":"warehouse","profile":"linux-local",
            "binding_id":binding,"generation":1,"table_uuid":pin.table_uuid,"ref":"main",
            "field_ids":keys,"snapshot_id":pin.snapshot_id,
            "metadata_identity":{"kind":"sha256","value":pin.metadata_sha256}
        });
        let request =
            json!({"version":1,"selection":{"kind":"exact"},"inputs":{"table":target}}).to_string();
        target["schema_id"] = json!(pin.schema_id);
        let record = json!({
            "version":1,"installation":"trial","run_id":"job",
            "intent_sha256":format!("{:x}",Sha256::digest(request.as_bytes())),
            "selection":{"kind":"exact"},"inputs":{"table":target}
        })
        .to_string();
        let request =
            RunRequest::decode(request.as_bytes()).map_err(|e| format!("request: {e:?}"))?;
        let record = RunRecord::decode(record.as_bytes()).map_err(|e| format!("record: {e:?}"))?;
        let capture = self.capture.clone();
        let mut source = AnvaiReaderScan::new(r.transport, 2, 64 << 20, move |sink| {
            if let Some(capture) = capture {
                capture
                    .wait_for_release()
                    .map_err(|_| VisibleReadError::Unavailable("reader handoff timeout".into()))?;
            }
            let assigned = RecordedRun {
                request: &request,
                record: &record,
                run_id: "job",
                alias: "table",
            };
            let enrollment = RunEnrollment {
                installation: "trial",
                authority: "warehouse",
                profile: "linux-local",
                binding_id: &binding,
                generation: 1,
                reference: "main",
                table_uuid: pin.table_uuid,
            };
            sink.local(
                &enrollment,
                assigned,
                &pin.metadata_uri,
                &pin.metadata_sha256,
                || {
                    if live.load(Ordering::Acquire) {
                        Ok(RunAccess::Direct { generation: 1 })
                    } else {
                        Err(VisibleReadError::PermissionDenied("grant lost".into()))
                    }
                },
                || {
                    LocalPublishedTable::new(
                        File::open(&pin.root).map_err(|_| {
                            VisibleReadError::PermissionDenied("unavailable".into())
                        })?,
                        pin.published_root.clone(),
                    )
                },
            )
        })
        .map_err(|e| e.to_string())?;
        source = source.with_decode_batch_rows(self.decode_batch_rows);
        if let Some(hint) = r.pruning {
            source = source.with_scan_filter(&hint);
        }
        if let (Some(capture), Some(scope)) = (&self.capture, scope) {
            source = capture.attach(source, scope, None)?;
        }
        Ok(Box::new(source))
    }
}
