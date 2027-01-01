//! A read by id answers the newest copy of a row: of the record API or of the background
//! embedding writer, unflushed or flushed (TD-EMBEDREAD-1).

use crate::proto::proximadb_v1::StorageEngine;
use crate::services::operations::vectors::fed_collection::{FedCollection, prop};
use crate::storage::persistence::write_ahead_log::set_global_catalog;

const ENGINES: [StorageEngine; 3] = [
    StorageEngine::Sst,
    StorageEngine::Nova,
    StorageEngine::Helix,
];

/// A collection of one engine, which a flush can find.
async fn rows_of(engine: StorageEngine) -> anyhow::Result<FedCollection> {
    let rows = FedCollection::of(engine).await?;
    // A flush reads the collection from the process's catalog, as the server sets it.
    set_global_catalog(rows.catalog.clone()).await;
    Ok(rows)
}

/// What a read by id and a scan answer for the row's `c`.
async fn read(rows: &FedCollection) -> anyhow::Result<[Option<String>; 2]> {
    let by_id = rows
        .service
        .vector(&rows.collection, "a", false, true)
        .await?;
    let scanned = rows.scanned("a").await.ok();
    Ok([by_id, scanned].map(|record| record.and_then(|record| prop(&record, "c"))))
}

fn new_twice() -> [Option<String>; 2] {
    [Some("new".to_string()), Some("new".to_string())]
}

#[tokio::test]
async fn an_unflushed_copy_is_read_over_an_older_flushed_one() -> anyhow::Result<()> {
    for engine in ENGINES {
        let rows = rows_of(engine).await?;
        rows.upsert("a", "old").await?;
        rows.service
            .force_flush_collection(&rows.collection)
            .await?;
        rows.upsert("a", "new").await?;
        assert_eq!(read(&rows).await?, new_twice(), "{engine:?} [by id, scan]");
    }
    Ok(())
}

/// The embedding writer meets a row that is already held, and replaces it.
#[tokio::test]
async fn the_embedding_writer_writes_over_a_row_it_finds() -> anyhow::Result<()> {
    let mut refused = Vec::new();
    for engine in ENGINES {
        let rows = rows_of(engine).await?;
        rows.upsert("a", "old").await?;
        if let Err(error) = rows.embed("a", "new").await {
            refused.push(format!("{engine:?}: {error:#}"));
        }
    }
    assert!(refused.is_empty(), "{refused:#?}");
    Ok(())
}

#[tokio::test]
async fn an_embedded_row_is_read_over_an_older_unflushed_copy() -> anyhow::Result<()> {
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let rows = rows_of(engine).await?;
        rows.upsert("a", "old").await?;
        let answered = match rows.embed("a", "new").await {
            Ok(()) => read(&rows).await?,
            Err(error) => {
                wrong.push(format!("{engine:?}: the embedded write failed: {error:#}"));
                continue;
            }
        };
        if answered != new_twice() {
            wrong.push(format!("{engine:?} [by id, scan] {answered:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    Ok(())
}

/// One request may name an id twice. The later row stands, as for any batch a flush takes.
#[tokio::test]
async fn an_embedded_batch_with_one_id_twice_keeps_the_later_row() -> anyhow::Result<()> {
    let rows = FedCollection::indexed().await?;
    rows.embed_batch(&[("a", "first"), ("a", "second")]).await?;
    assert_eq!(prop(&rows.row("a").await?, "c").as_deref(), Some("second"));
    Ok(())
}
