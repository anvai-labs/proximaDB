//! Local fixture host only. The caller enrolls the private root, seals the
//! immutable inventory and checks a direct grant lasting for this process.
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::Arc;

use arrow_array::Int64Array;
use arrow_schema::DataType;
use futures::TryStreamExt;
use object_store::{local::LocalFileSystem, path::Path};
use proximadb_execution_contracts::fact_groups::FactGroups;
use proximadb_iceberg_engine::{IcebergObjectStoreBridge, PinnedSplit, StaticWorker};
use proximadb_object_store::ProximaObjectStore;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    descriptor: String,
    content: BTreeMap<String, [u8; 32]>,
    build: Option<Build>,
    control: bool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Build {
    ticket: String,
    proof: [u8; 32],
    limit: usize,
    payload_budget: Option<usize>,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let expected = serde_json::from_str(&std::env::var("EXPECTED_WORKER_DIGEST")?)?;
    let worker = StaticWorker::decode(request.descriptor.as_bytes(), expected)?;
    let input = worker.as_run_input();
    let root = LocalFileSystem::new_with_prefix(std::env::args().nth(1).ok_or("fixture root")?)?;
    let bridge = IcebergObjectStoreBridge::new(ProximaObjectStore::new(Arc::new(root)))
        .with_root_url("file:///published/facts");
    let uri = format!(
        "file:///published/facts/metadata/{}.json",
        input.snapshot_id
    );
    let plan = bridge
        .open_assigned_splits(&Path::from(""), &uri, &input, usize::MAX, || Ok(()))
        .await?;
    let schema = plan.file_summary_schema()?;
    if schema.fields().len() != 2
        || schema
            .fields()
            .iter()
            .any(|f| f.data_type() != &DataType::Int64)
    {
        return Err("expected key and measure as Int64".into());
    }
    let resolve = |p: &Path| request.content.get(p.as_ref()).copied();
    if request.control {
        // Separate unaggregated oracle pass. Never counted as a summary hit.
        for ticket in plan.tickets() {
            let mut batches = plan.scan(&ticket, 2)?;
            while let Some(batch) = batches.try_next().await? {
                let column = |index| batch.column(index).as_any().downcast_ref::<Int64Array>();
                let keys = column(0).ok_or("expected key")?;
                let values = column(1).ok_or("expected measure")?;
                for pair in keys.iter().zip(values.iter()) {
                    println!("{}", serde_json::to_string(&pair)?);
                }
            }
        }
    } else if let Some(build) = request.build {
        let ticket: PinnedSplit = serde_json::from_str(&build.ticket)?;
        if plan.file_proof(&ticket, resolve)? != build.proof {
            return Err("file membership changed".into());
        }
        let mut state = match build.payload_budget {
            Some(bytes) => FactGroups::with_payload_budget(build.limit, bytes)?,
            None => FactGroups::new(build.limit)?,
        };
        let mut batches = plan.scan(&ticket, 2)?;
        while let Some(batch) = batches.try_next().await? {
            state.push(&batch)?;
        }
        io::stdout().write_all(&state.finish()?)?;
    } else {
        for ticket in plan.tickets() {
            let proof = plan.file_proof(&ticket, resolve)?;
            let opaque = serde_json::to_string(&ticket)?;
            println!("{}", serde_json::to_string(&(opaque, proof))?);
        }
    }
    Ok(())
}
