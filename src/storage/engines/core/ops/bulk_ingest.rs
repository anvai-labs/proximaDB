//! Shared bulk-ingest plumbing for `ingest_sorted_segment` (redundancy
//! pass 3). The engine copies (SST/NOVA/RAPTOR) were
//! line-identical modulo the engine label, the fallback segment-id
//! prefix, and which flush seam they call — that seam stays at each call
//! site; everything else lives here.

use crate::proto::proximadb_v1::{Collection, StorageAssignment};
use crate::storage::traits::{FlushParameters, FlushResult, SegmentIngestResult};

/// The empty-ingest shortcut every engine starts with.
pub fn empty_segment_result(collection_id: &str) -> SegmentIngestResult {
    SegmentIngestResult {
        collection_id: collection_id.to_string(),
        record_count: 0,
        synthetic_segment_id: "empty".to_string(),
        used_engine_specific_path: true,
    }
}

/// Build the synthetic Collection + FlushParameters for a bulk ingest.
///
/// `config = None` lets dimension fall back to inspecting
/// `records[0].embeddings[0].dim` inside the flush path; `base_location`
/// is the only assignment field the flush reads for URL resolution.
/// `engine_label` names the engine in the numeric-catalog-id error (bulk
/// ingest requires a numeric collection id).
#[allow(clippy::too_many_arguments)]
pub fn build_bulk_flush_parameters(
    collection_id: &str,
    base_path: &str,
    records: Vec<proximadb_records::ProximaRecord>,
    engine_label: &str,
) -> anyhow::Result<FlushParameters> {
    let collection_config = Some(Collection {
        storage_class_status: None,
        id: collection_id.to_string(),
        config: None,
        stats: None,
        created_at: 0,
        updated_at: 0,
        storage_assignment: Some(StorageAssignment {
            primary_path: base_path.to_string(),
            backup_paths: vec![],
            engine: 0,
            engine_config: std::collections::HashMap::new(),
            base_location: base_path.to_string(),
            assigned_at: 0,
            ..Default::default()
        }),
    });

    Ok(FlushParameters {
        collection_id: Some(
            collection_id
                .parse::<u64>()
                .map_err(|error| {
                    anyhow::anyhow!(
                        "{engine_label} bulk ingest requires a numeric catalog object id, got {collection_id:?}: {error}"
                    )
                })?
                .to_string(),
        ),
        force: true,
        synchronous: true,
        hints: std::collections::HashMap::new(),
        timeout_ms: None,
        vector_records: proximadb_records::newest_copies(records),
        trigger_compaction: false,
        batch_ids: vec![],
        collection_config,
        collection_properties: None,
        estimated_size: 0,
    })
}

/// Map a flush result to the SegmentIngestResult contract: first flushed
/// file path as the synthetic id, else the `{prefix}-bulkload-{id}-{count}`
/// fallback.
///
/// Also reports the published bytes to the collection's at-rest counter. Bulk
/// ingest writes its segment through the engine's `ingest_sorted_segment`
/// override, outside the WAL flush funnel that reports every other flush, so
/// this mapper (which every override calls with its successful result) is the
/// one place that publishes them.
pub fn segment_result_from_flush(
    collection_id: &str,
    count: usize,
    flush_result: &FlushResult,
    fallback_prefix: &str,
) -> SegmentIngestResult {
    if flush_result.success
        && let (Ok(collection_object_id), Some(bytes)) =
            (collection_id.parse::<u64>(), flush_result.bytes_written)
    {
        crate::storage::at_rest::record_collection_bytes(
            collection_object_id,
            i64::try_from(bytes).unwrap_or(i64::MAX),
        );
    }

    let synthetic_segment_id = flush_result
        .file_paths
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{fallback_prefix}-bulkload-{collection_id}-{count}"));

    SegmentIngestResult {
        collection_id: collection_id.to_string(),
        record_count: count,
        synthetic_segment_id,
        used_engine_specific_path: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes at rest: bulk ingest publishes outside the WAL flush funnel, so its
    /// result mapper is what reports the bytes. A flush that did not succeed
    /// published nothing, and an id that is not a catalog object id has no
    /// collection to report for.
    #[test]
    #[serial_test::serial(at_rest_sink)]
    fn bulk_ingest_reports_the_bytes_it_published() {
        let sink = crate::storage::at_rest::test_support::AtRestSinkGuard::install();
        let flush = |success, bytes| FlushResult {
            success,
            bytes_written: bytes,
            ..Default::default()
        };

        segment_result_from_flush("42", 2, &flush(true, Some(77)), "test");
        segment_result_from_flush("42", 2, &flush(false, Some(9)), "test");
        segment_result_from_flush("legacy-uuid", 2, &flush(true, Some(9)), "test");

        assert_eq!(
            sink.take_deltas(&[42]),
            vec![(42, 77)],
            "the collection's bytes at rest grew by what bulk ingest published"
        );
    }

    /// TD-SST-2: of two rows with one id in a load, the newer is written, and of equals the last.
    #[test]
    fn a_bulk_load_writes_one_copy_of_a_row() {
        let row = |oid: &str, updated_at_ns, origin: &str| proximadb_records::ProximaRecord {
            oid: oid.into(),
            updated_at_ns,
            origin: Some(origin.into()),
            ..Default::default()
        };
        let rows = vec![
            row("a", 2, "newer"),
            row("b", 1, "first"),
            row("a", 1, "older"),
            row("b", 1, "last"),
        ];
        let params = build_bulk_flush_parameters("42", "/tmp", rows, "test").expect("parameters");
        let written: Vec<_> = params
            .vector_records
            .iter()
            .map(|row| (row.oid.as_str(), row.origin.as_deref()))
            .collect();
        assert_eq!(written, [("a", Some("newer")), ("b", Some("last"))]);
    }
}
