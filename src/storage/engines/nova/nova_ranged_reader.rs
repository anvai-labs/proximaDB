//! TD-040 — async, ranged parquet row-group reader for NOVA cold search.
//!
//! Reads ONLY the requested parquet row groups via object_store range GETs
//! (`ParquetObjectReader` + `ParquetRecordBatchStreamBuilder::with_row_groups`),
//! so vector-bounds pruning can physically skip row groups instead of pulling
//! the whole file (which `UnifiedParquetReader::read_all_records` does — it
//! `filesystem.read`s the entire object into memory).
//!
//! Batches are decoded with `ParquetReader::batch_to_records`, the SAME codec
//! the full-file path uses, so ranged-read records are byte-for-byte identical
//! to a full read (the recall-equality test depends on this).
//!
//! Returns `Ok(None)` when a ranged reader can't be built for the file's scheme
//! (unknown scheme, cloud feature/credentials absent, `head` failure) — the
//! caller falls back to a full read, so the search never fails for this reason.

use anyhow::Result;
use futures::StreamExt;
use object_store::ObjectStoreExt;
// arrow-rs 59.2 deprecated ParquetObjectReader (wants direct AsyncFileReader impls,
// apache/arrow-rs#10308). Contained here; the migration is a tracked follow-up.
#[allow(deprecated)]
use parquet::arrow::async_reader::{ParquetObjectReader, ParquetRecordBatchStreamBuilder};
use proximadb_records::ProximaRecord;
use url::Url;

use crate::storage::engines::core::formats::columnar::columnar_query_engine::{
    CacheStrategy, ParquetReader, QueryConfig,
};

/// Streaming batch size for the ranged read.
const RANGED_BATCH_SIZE: usize = 1024;

/// Keep a bounded set of recently warned endpoints. An unsupported
/// deployment can generate a distinct URL for every segment it writes.
const WARNING_ENDPOINTS: usize = 128;

fn first_warning(recent: &mut std::collections::VecDeque<u64>, url: &Url) -> bool {
    use std::hash::{Hash, Hasher};
    let mut key = std::hash::DefaultHasher::new();
    (url.scheme(), url.host_str(), url.port()).hash(&mut key);
    let key = key.finish();
    if recent.contains(&key) {
        return false;
    }
    if recent.len() == WARNING_ENDPOINTS {
        recent.pop_front();
    }
    recent.push_back(key);
    true
}

/// `stage` of a refused store: [`FACTORY_FALLBACK_STORE_BUILD`] for a ranged
/// reader that fell back to a full read, [`FACTORY_FALLBACK_SIDECAR_SKIP`] for
/// a flush that skipped the NOVA sidecar (no read is degraded yet; every later
/// read of that segment will be, and is counted where it happens).
pub(crate) const FACTORY_FALLBACK_STORE_BUILD: &str = "store_build";
pub(crate) const FACTORY_FALLBACK_SIDECAR_SKIP: &str = "sidecar_skip";

/// The metered store for `url`, or `None` after a refusal is counted (under
/// `stage`) and warned: the caller's full-read fallback (ADR-100 D1; the factory
/// refuses one shape today).
fn store_for_url_or_counted(
    url: &Url,
    stage: &str,
) -> Option<(
    std::sync::Arc<dyn object_store::ObjectStore>,
    object_store::path::Path,
)> {
    match proximadb_object_store::store_for_url(url.as_str()) {
        Ok(pair) => Some(pair),
        Err(_) => {
            record_factory_fallback(url, stage);
            None
        }
    }
}

fn record_factory_fallback(url: &Url, stage: &str) {
    static WARNED: std::sync::Mutex<std::collections::VecDeque<u64>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    if let Some(counter) =
        crate::metrics::operational_metrics::NOVA_RANGED_FACTORY_FALLBACKS_TOTAL.as_ref()
    {
        counter.with_label_values(&[stage]).inc();
    }
    if first_warning(&mut WARNED.lock().unwrap_or_else(|p| p.into_inner()), url) {
        tracing::warn!(
            scheme = url.scheme(),
            host = url.host_str(),
            "NOVA ranged reader could not build a metered store, falling back to full reads"
        );
    }
}

#[cfg(test)]
mod factory_fallback_tests {
    use super::*;

    /// ADR-100 (PR-2 review F8): every site that asks the factory for a store
    /// counts a refusal under its own stage — the two ranged readers that
    /// degrade to a full read, and the flush that skips the sidecar (the cause
    /// of every later full-read fallback for that segment). None is silent.
    #[tokio::test]
    async fn every_refused_store_is_counted_under_its_stage() {
        let family = crate::metrics::operational_metrics::NOVA_RANGED_FACTORY_FALLBACKS_TOTAL
            .as_ref()
            .expect("registered fallback metric");
        let build = family.with_label_values(&[FACTORY_FALLBACK_STORE_BUILD]);
        let sidecar = family.with_label_values(&[FACTORY_FALLBACK_SIDECAR_SKIP]);
        let (build_before, sidecar_before) = (build.get(), sidecar.get());
        let url = "unsupported-nova-test://b/x";
        assert!(read_selected_row_groups(url, &[0]).await.unwrap().is_none());
        assert!(read_version_keys(url).await.unwrap().is_none());
        assert_eq!(build.get() - build_before, 2);
        assert_eq!(sidecar.get(), sidecar_before);
        assert!(read_row_group_row_counts(url).await.unwrap().is_none());
        assert_eq!(
            build.get() - build_before,
            2,
            "the sidecar skip is not a degraded read"
        );
        assert_eq!(sidecar.get() - sidecar_before, 1);
    }

    #[test]
    fn warning_memory_is_bounded_and_shared_across_segment_paths() {
        let mut recent = std::collections::VecDeque::new();
        assert!(first_warning(
            &mut recent,
            &Url::parse("s3://b/first").unwrap()
        ));
        assert!(!first_warning(
            &mut recent,
            &Url::parse("s3://b/next").unwrap()
        ));
        for i in 0..WARNING_ENDPOINTS {
            assert!(first_warning(
                &mut recent,
                &Url::parse(&format!("s3://b{i}/x")).unwrap()
            ));
        }
        assert_eq!(recent.len(), WARNING_ENDPOINTS);
    }
}

/// Build a scheme-qualified URL for `file_path`. NOVA file paths are either
/// already-qualified (`file://…`, `s3://…`) or bare absolute local paths
/// (tests, local deployments); the latter become `file://` URLs.
fn to_object_url(file_path: &str) -> Option<Url> {
    if file_path.contains("://") {
        Url::parse(file_path).ok()
    } else {
        Url::from_file_path(file_path).ok()
    }
}

/// Read only `rg_indices` (parquet row-group indices) from `file_path`, decoding
/// to `ProximaRecord`s identical to a full read. `Ok(None)` ⇒ no ranged reader
/// is available for this scheme/file and the caller should fall back to a full
/// read. An empty `rg_indices` yields `Ok(Some(vec![]))`.
pub(crate) async fn read_selected_row_groups(
    file_path: &str,
    rg_indices: &[usize],
) -> Result<Option<Vec<ProximaRecord>>> {
    if rg_indices.is_empty() {
        return Ok(Some(Vec::new()));
    }

    let Some(url) = to_object_url(file_path) else {
        return Ok(None);
    };
    // ADR-100 D1: the one metered factory maps the scheme to a concrete store
    // (file:// + memory:// unmetered; cloud schemes metered).
    let Some((store, path)) = store_for_url_or_counted(&url, FACTORY_FALLBACK_STORE_BUILD) else {
        return Ok(None);
    };
    let file_size = match store.head(&path).await {
        Ok(meta) => meta.size,
        Err(e) => {
            tracing::debug!("NOVA ranged reader: head({path}) failed, full-read fallback: {e}");
            return Ok(None);
        }
    };

    // arrow-rs 59.2 deprecated ParquetObjectReader (wants direct AsyncFileReader impls,
    // apache/arrow-rs#10308). Contained here; the migration is a tracked follow-up.
    #[allow(deprecated)]
    let reader = ParquetObjectReader::new(store, path).with_file_size(file_size);
    let stream_builder = match ParquetRecordBatchStreamBuilder::new(reader).await {
        Ok(b) => b,
        Err(e) => {
            tracing::debug!("NOVA ranged reader: open failed, full-read fallback: {e}");
            return Ok(None);
        }
    };

    // `with_row_groups` makes the parquet reader fetch only the selected row
    // groups' column-chunk byte ranges (real ranged GETs), not the whole file.
    let mut stream = stream_builder
        .with_row_groups(rg_indices.to_vec())
        .with_batch_size(RANGED_BATCH_SIZE)
        .build()?;

    // Decode with the same codec as the full-file path so records match exactly.
    let decoder = ParquetReader::new(QueryConfig {
        enable_pushdown: false,
        enable_projection: false,
        enable_statistics: false,
        cache_strategy: CacheStrategy::None,
        limit: None,
        enable_parallel: false,
        parallel_workers: 1,
    });

    let mut records = Vec::new();
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        let read = decoder.batch_to_records(batch);
        records.extend(
            read.map_err(|error| crate::storage::engines::segment_error(file_path, error))?,
        );
    }
    Ok(Some(records))
}

/// Read the per-row-group row counts from `file_path`'s parquet footer (cheap —
/// metadata only, no column data). Used at flush time to align the TD-040 bounds
/// sidecar's row groups with the file's PHYSICAL parquet row groups. `Ok(None)`
/// ⇒ no ranged reader available for this scheme (caller skips the sidecar).
pub(crate) async fn read_row_group_row_counts(file_path: &str) -> Result<Option<Vec<usize>>> {
    let Some(url) = to_object_url(file_path) else {
        return Ok(None);
    };
    // ADR-100 (PR-2 review F8): the flush skips the sidecar when the metered
    // factory refuses the URL. That is the cause of every later full-read
    // fallback for the segment, so it is counted and warned here too, under
    // its own stage.
    let Some((store, path)) = store_for_url_or_counted(&url, FACTORY_FALLBACK_SIDECAR_SKIP) else {
        return Ok(None);
    };
    let file_size = match store.head(&path).await {
        Ok(meta) => meta.size,
        Err(_) => return Ok(None),
    };
    // arrow-rs 59.2 deprecated ParquetObjectReader (wants direct AsyncFileReader impls,
    // apache/arrow-rs#10308). Contained here; the migration is a tracked follow-up.
    #[allow(deprecated)]
    let reader = ParquetObjectReader::new(store, path).with_file_size(file_size);
    let builder = match ParquetRecordBatchStreamBuilder::new(reader).await {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };
    let counts = builder
        .metadata()
        .row_groups()
        .iter()
        .map(|rg| rg.num_rows().max(0) as usize)
        .collect();
    Ok(Some(counts))
}

/// Read ONLY the version-fact columns (`id`, `timestamp`, `updated_at`,
/// `version`, `expires_at`) of every row of `file_path`, through a parquet
/// column projection: ranged GETs of those small column chunks, never the
/// vectors. Returns `(id, VersionKey)` per row, the input to NOVA's
/// cross-file newest-copy index (TD-ENGINE-MVCC-1). `Ok(None)` means no ranged
/// reader is available for this scheme and the caller falls back to a full read.
pub(crate) async fn read_version_keys(
    file_path: &str,
) -> Result<Option<Vec<(String, proximadb_records::VersionKey)>>> {
    use crate::storage::engines::core::formats::columnar::columnar_query_engine::version_columns::VersionColumns;
    use proximadb_storage_common::{
        FIELD_EXPIRES_AT, FIELD_ID, FIELD_TIMESTAMP, FIELD_UPDATED_AT, FIELD_VERSION,
    };

    let Some(url) = to_object_url(file_path) else {
        return Ok(None);
    };
    let Some((store, path)) = store_for_url_or_counted(&url, FACTORY_FALLBACK_STORE_BUILD) else {
        return Ok(None);
    };
    let file_size = match store.head(&path).await {
        Ok(meta) => meta.size,
        Err(_) => return Ok(None),
    };
    // arrow-rs 59.2 deprecated ParquetObjectReader (apache/arrow-rs#10308);
    // contained here like the other readers in this module.
    #[allow(deprecated)]
    let reader = ParquetObjectReader::new(store, path).with_file_size(file_size);
    let builder = match ParquetRecordBatchStreamBuilder::new(reader).await {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };
    let wanted = [
        FIELD_ID,
        FIELD_TIMESTAMP,
        FIELD_UPDATED_AT,
        FIELD_VERSION,
        FIELD_EXPIRES_AT,
    ];
    let arrow_schema = builder.schema().clone();
    let indices: Vec<usize> = wanted
        .iter()
        .filter_map(|name| arrow_schema.index_of(name).ok())
        .collect();
    if arrow_schema.index_of(FIELD_ID).is_err() {
        // No id column: nothing to resolve against; let the caller full-read.
        return Ok(None);
    }
    let mask = parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), indices);
    let mut stream = builder
        .with_projection(mask)
        .with_batch_size(RANGED_BATCH_SIZE)
        .build()?;

    let mut keys = Vec::new();
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        let Some(ids) = batch
            .column_by_name(FIELD_ID)
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::StringArray>())
        else {
            return Ok(None);
        };
        let created = batch
            .column_by_name(FIELD_TIMESTAMP)
            .and_then(|c| c.as_any().downcast_ref::<arrow_array::Int64Array>());
        let cols = VersionColumns::from_batch(&batch);
        for row in 0..batch.num_rows() {
            // Same unit as the full-read builders: `timestamp` is ms.
            let created_at_ns = created
                .filter(|a| arrow_array::Array::is_valid(*a, row))
                .map_or(0, |a| a.value(row).saturating_mul(1_000_000));
            keys.push((ids.value(row).to_string(), cols.key(row, created_at_ns)));
        }
    }
    Ok(Some(keys))
}
