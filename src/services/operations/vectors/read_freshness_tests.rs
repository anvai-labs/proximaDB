//! A read by id answers the newest copy of a row: of the record API or of the background
//! embedding writer, unflushed or flushed (TD-EMBEDREAD-1).

use crate::proto::proximadb_v1::StorageEngine;
use crate::services::operations::vectors::fed_collection::{FedCollection, prop};

const ENGINES: [StorageEngine; 3] = [
    StorageEngine::Sst,
    StorageEngine::Nova,
    StorageEngine::Helix,
];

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
        let rows = FedCollection::of(engine).await?;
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
        let rows = FedCollection::of(engine).await?;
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
        let rows = FedCollection::of(engine).await?;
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

/// The log takes an embedded row of another precision than fp32, unflushed and flushed.
#[tokio::test]
async fn an_embedded_fp16_row_is_written_and_read() -> anyhow::Result<()> {
    use proximadb_records::EmbeddingScalarType::Fp16;

    for engine in ENGINES {
        let rows = FedCollection::of(engine).await?;
        rows.embed_batch_as(&[("a", "new")], Some(Fp16)).await?;
        let unflushed = rows
            .service
            .vector(&rows.collection, "a", true, true)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no row a"))?;
        assert_eq!(unflushed.embeddings[0].precision, Fp16, "{engine:?}");
        rows.service
            .force_flush_collection(&rows.collection)
            .await?;
        assert_eq!(read(&rows).await?, new_twice(), "{engine:?} [by id, scan]");
        let flushed = rows
            .service
            .vector(&rows.collection, "a", true, true)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no row a"))?;
        assert_eq!(
            flushed.embeddings[0].values.to_fp32_owned(),
            [1.0, 0.0, 0.0],
            "{engine:?}"
        );
    }
    Ok(())
}

/// A collection may hold fp32 rows, as an SQL write hands them over, beside fp16 rows.
#[tokio::test]
async fn rows_of_two_precisions_in_one_collection_are_read() -> anyhow::Result<()> {
    use proximadb_records::EmbeddingScalarType::{Fp16, Fp32};

    for engine in ENGINES {
        let rows = FedCollection::of(engine).await?;
        rows.embed_batch_as(&[("a", "sixteen")], Some(Fp16)).await?;
        rows.upsert("b", "thirty-two").await?;
        for when in ["unflushed", "flushed"] {
            if when == "flushed" {
                rows.service
                    .force_flush_collection(&rows.collection)
                    .await?;
            }
            for (id, precision) in [("a", Fp16), ("b", Fp32)] {
                let row = rows
                    .service
                    .vector(&rows.collection, id, true, true)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("no row {id}"))?;
                let cell = &row.embeddings[0];
                let values = cell.values.to_fp32_owned();
                assert_eq!(values.len(), 3, "{engine:?} {when} {id}");
                if when == "unflushed" {
                    assert_eq!(cell.precision, precision, "{engine:?} {id}");
                }
            }
            let mut found: Vec<String> = rows
                .service
                .unified_search(&rows.collection, vec![1.0, 0.0, 0.0], 10, None, None)
                .await?
                .into_iter()
                .map(|row| row.oid)
                .collect();
            found.sort();
            assert_eq!(found, ["a", "b"], "{engine:?} {when}");
        }
    }
    Ok(())
}
