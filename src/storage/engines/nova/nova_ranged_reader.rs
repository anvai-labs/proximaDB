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

/// Build a scheme-qualified URL for `file_path`. NOVA file paths are either
/// already-qualified (`file://…`, `s3://…`) or bare absolute local paths
/// (tests, local deployments); the latter become `file://` URLs.
/// ADR-100 PR-1 review r2: the full-read fallback triggered by a store
/// CONSTRUCTION failure (not by a per-request head/open failure). Warned once
/// per URL and counted, so the cost is visible without per-request spam.
static FACTORY_FALLBACK_WARNED: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashSet<String>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashSet::new()));

fn record_factory_fallback(url: &str, error: &impl std::fmt::Display) {
    let mut warned = FACTORY_FALLBACK_WARNED
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(counter) =
        crate::metrics::operational_metrics::NOVA_RANGED_FACTORY_FALLBACKS_TOTAL.as_ref()
    {
        counter.with_label_values(&["store_build"]).inc();
    }
    if warned.insert(url.to_string()) {
        tracing::warn!(
            url,
            %error,
            "NOVA ranged reader: metered factory refused this URL; falling back to FULL reads              for it (counted at proximadb_nova_ranged_factory_fallbacks_total)"
        );
    }
}

#[cfg(test)]
mod factory_fallback_tests {
    use super::record_factory_fallback;

    /// ADR-100 PR-1 review r2: a construction-failure fallback is counted (the
    /// cost is a full read) and warned once per URL.
    #[test]
    fn construction_failure_fallback_is_counted_and_warned_once_per_url() {
        let before = crate::metrics::operational_metrics::NOVA_RANGED_FACTORY_FALLBACKS_TOTAL
            .as_ref()
            .map(|c| c.with_label_values(&["store_build"]).get())
            .unwrap_or_default();
        let err = "store build refused";
        record_factory_fallback("s3express://b/x", &err);
        record_factory_fallback("s3express://b/x", &err);
        record_factory_fallback("s3express://other/y", &err);
        let after = crate::metrics::operational_metrics::NOVA_RANGED_FACTORY_FALLBACKS_TOTAL
            .as_ref()
            .map(|c| c.with_label_values(&["store_build"]).get())
            .unwrap_or_default();
        assert_eq!(after - before, 3, "every fallback is counted");
    }
}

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
    let (store, path) = match proximadb_object_store::store_for_url(url.as_str()) {
        Ok(pair) => pair,
        Err(e) => {
            // ADR-100 PR-1 review r2: a construction failure is per-URL and
            // rare (today only an S3 Express zonal endpoint), so warn once per
            // URL and count it — the cost is now a full-object read on a path
            // planned for ranged reads. The head/open branches below stay
            // `debug!`: they fire per request and would spam.
            record_factory_fallback(url.as_str(), &e);
            return Ok(None);
        }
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
        records.extend(decoder.batch_to_records(batch)?);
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
    let (store, path) = match proximadb_object_store::store_for_url(url.as_str()) {
        Ok(pair) => pair,
        Err(_) => return Ok(None),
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
    let (store, path) = match proximadb_object_store::store_for_url(url.as_str()) {
        Ok(pair) => pair,
        Err(_) => return Ok(None),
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
