//! Local interoperability probe for a trusted test host. The fixture host checks
//! enrollment and the stored run before invoking this process on a private directory.
//! This is deliberately not a network protocol or a grant verifier.
use std::io::{self, Write};
use std::sync::Arc;

use arrow_array::Int64Array;
use futures::TryStreamExt;
use object_store::{local::LocalFileSystem, path::Path};
use proximadb_iceberg_engine::{IcebergObjectStoreBridge, PinnedSplit, StaticRunInput};
use proximadb_object_store::ProximaObjectStore;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    assignment_sha256: [u8; 32],
    metadata_sha256: [u8; 32],
    table_uuid: String,
    snapshot_id: String,
    schema_id: i32,
    field_ids: Vec<i32>,
    ticket: Option<PinnedSplit>,
    partial: bool,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let probe: Probe = serde_json::from_reader(io::stdin().lock())?;
    let local = LocalFileSystem::new_with_prefix(std::env::args().nth(1).ok_or("fixture root")?)?;
    let bridge = IcebergObjectStoreBridge::new(ProximaObjectStore::new(Arc::new(local)))
        .with_root_url("file:///published/splits");
    let input = StaticRunInput {
        assignment_sha256: probe.assignment_sha256,
        alias: "orders",
        table_uuid: probe.table_uuid.parse()?,
        snapshot_id: probe.snapshot_id.parse()?,
        schema_id: probe.schema_id,
        metadata_sha256: probe.metadata_sha256,
        field_ids: &probe.field_ids,
    };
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
        println!(
            "{}",
            serde_json::to_string(&plan.tickets().collect::<Vec<_>>())?
        );
        return Ok(());
    };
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
