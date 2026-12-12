//! Local interoperability probe for a trusted test host. The fixture host checks
//! enrollment and the stored run before invoking this process on a private directory.
//! This is deliberately not a network protocol or a grant verifier.
use std::io::{self, Write};
use std::sync::Arc;

use arrow_array::Int64Array;
use futures::TryStreamExt;
use object_store::{local::LocalFileSystem, path::Path};
use proximadb_iceberg_engine::{IcebergObjectStoreBridge, PinnedSplit, StaticWorker};
use proximadb_object_store::ProximaObjectStore;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    descriptor: String,
    ticket: Option<String>,
    partial: bool,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let probe: Probe = serde_json::from_reader(io::stdin().lock())?;
    let local = LocalFileSystem::new_with_prefix(std::env::args().nth(1).ok_or("fixture root")?)?;
    let bridge = IcebergObjectStoreBridge::new(ProximaObjectStore::new(Arc::new(local)))
        .with_root_url("file:///published/splits");
    // Fixture-only side channel. Production hosts authenticate this digest.
    let expected: [u8; 32] = serde_json::from_str(&std::env::var("EXPECTED_WORKER_DIGEST")?)?;
    let worker = StaticWorker::decode(probe.descriptor.as_bytes(), expected)?;
    let input = worker.as_run_input();
    let plan = bridge
        .open_assigned_splits(
            &Path::from(""),
            "file:///published/splits/metadata/v3.metadata.json",
            &input,
            2,
            || Ok(()),
        )
        .await?;
    let Some(ticket) = probe.ticket else {
        // Return opaque UTF-8 ticket bytes. The host never needs to parse
        // or reserialize a native split to store it for a replacement process.
        let tickets = plan
            .tickets()
            .map(|ticket| serde_json::to_string(&ticket))
            .collect::<Result<Vec<_>, _>>()?;
        println!("{}", serde_json::to_string(&tickets)?);
        return Ok(());
    };
    let ticket: PinnedSplit = serde_json::from_str(&ticket)?;
    let mut batches = plan.scan(&ticket, if probe.partial { 1 } else { 16 })?;
    while let Some(batch) = batches.try_next().await? {
        let scores = batch
            .columns()
            .first()
            .and_then(|a| a.as_any().downcast_ref::<Int64Array>())
            .ok_or("expected score")?;
        println!(
            "{}",
            serde_json::to_string(&scores.iter().collect::<Vec<_>>())?
        );
        if probe.partial {
            io::stdout().flush()?;
            std::process::exit(23);
        }
    }
    Ok(())
}
