// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Shared I/O-cost harness for ANN quality evidence (TD-VECEVAL-1, TD-QTIER-1).
//!
//! One module that every producer of recall-and-I/O numbers goes through: the
//! SIFT recall ratchet in CI, the quantization matrix evals, and the
//! `proximadb-ann-bench io-cost` subcommand a user runs on their own data.
//! Wiring the user tool to a different parser, oracle or counter than the gate
//! uses is the drift this module exists to prevent.
//!
//! What lives here: the TEXMEX `.fvecs`/`.ivecs` parser, a Parquet corpus
//! loader, the exact (brute-force) oracle, the production flush and unified
//! search calls wrapped in an `io_trace` scope, and the JSON cell every
//! measurement is reported as. Recall probes may run in memory; a performance
//! claim is made only from a `measured` ledger entry produced through here.
//!
//! This is library code, not test code: it returns `Result` and never panics on
//! bad input.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use proximadb_codec::functions::rabitq::RaBitQCode;
use proximadb_data_model::ProximaValue;
use proximadb_filter_expression::{ComparisonOperator, FilterExpression};
use proximadb_search_types::results::OptimizedSearchRecord;
use rayon::prelude::*;
use serde::Serialize;

use crate::compute::distance_computation::DistanceMetric;
use crate::core::search::{BlockPruneConfig, BlockPruneMode, SearchMode, SearchParams};
use crate::core::{SstConfig, config::CompactionConfig};
use crate::observability::io_trace::{self, IoTraceSnapshot, PAX_TIER_COUNT, VectorAccessPath};
use crate::proto::proximadb_v1::{
    Collection, CollectionConfig, FilterableColumnSpec, SqlValue, StorageAssignment, StorageEngine,
    VectorRecord, sql_value,
};
use crate::storage::engines::sst::SstEngine;
use crate::storage::engines::sst::segment_format::CacheTier;
use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
use crate::storage::traits::{
    CompactionParameters, FlushParameters, StorageQueryContext, StorageQueryMetadata,
    UnifiedStorageEngine,
};
use proximadb_distance_kernel::engine::UnifiedDistanceCompute;

// ---------------------------------------------------------------------------
// Corpus loading
// ---------------------------------------------------------------------------

/// Read up to `limit` records from a TEXMEX `.fvecs` file (each record is
/// `[dim: i32][dim × f32]`, little-endian).
pub fn read_fvecs(path: &Path, limit: Option<usize>) -> Result<Vec<Vec<f32>>> {
    read_vec_records(path, limit, |bytes| {
        Ok(f32::from_le_bytes(bytes.try_into()?))
    })
}

/// Read up to `limit` records from a TEXMEX `.ivecs` file (each record is
/// `[dim: i32][dim × i32]`, little-endian).
pub fn read_ivecs(path: &Path, limit: Option<usize>) -> Result<Vec<Vec<u32>>> {
    read_vec_records(path, limit, |bytes| {
        Ok(u32::from_le_bytes(bytes.try_into()?))
    })
}

fn read_vec_records<T>(
    path: &Path,
    limit: Option<usize>,
    value: impl Fn(&[u8]) -> Result<T>,
) -> Result<Vec<Vec<T>>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let mut out: Vec<Vec<T>> = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let raw_dim = i32::from_le_bytes(bytes[pos..pos + 4].try_into()?);
        ensure!(
            raw_dim >= 0,
            "{}: negative record length {raw_dim}",
            path.display()
        );
        let dim = raw_dim as usize;
        pos += 4;
        let need = dim
            .checked_mul(4)
            .with_context(|| format!("{}: record length overflows", path.display()))?;
        if pos.checked_add(need).is_none_or(|end| end > bytes.len()) {
            break;
        }
        let mut values = Vec::with_capacity(dim);
        for index in 0..dim {
            let offset = pos + index * 4;
            values.push(value(&bytes[offset..offset + 4])?);
        }
        pos += need;
        out.push(values);
        if matches!(limit, Some(count) if out.len() >= count) {
            break;
        }
    }
    Ok(out)
}

/// A corpus read from a Parquet file: ids, vectors and an optional integer
/// column to filter on.
#[derive(Debug, Default)]
pub struct ParquetCorpus {
    pub ids: Vec<String>,
    pub vectors: Vec<Vec<f32>>,
    /// One entry per row; `None` when the row's filter column is null or absent.
    pub filter_values: Vec<Option<i64>>,
    /// Rows skipped because their vector was null or empty, or had another
    /// dimension than the first usable vector.
    pub skipped_rows: usize,
}

/// Read the first `limit` usable rows of a Parquet file: an id column, a vector
/// column (`FixedSizeList<Float32>` or `List<Float32>`) and an optional scalar
/// column to filter on. A row whose vector is null, empty, or of another
/// dimension than the first usable one is skipped and does not count against
/// `limit`. Row groups are read a few at a time until enough usable rows are
/// held, so a prefix of a large remote file is enough.
pub fn read_parquet_corpus(
    path: &Path,
    id_column: &str,
    vector_column: &str,
    filter_column: Option<&str>,
    limit: Option<usize>,
) -> Result<ParquetCorpus> {
    use crate::services::external_collection::source_reader::{
        arrow_cell_to_proxima_value, extract_vectors, parquet_row_group_row_counts,
        read_parquet_batches_strict,
    };
    use arrow_array::{Array, ArrayRef, UInt32Array, UInt64Array};

    let scalar_text = |array: &ArrayRef, row: usize| -> Option<String> {
        if array.is_null(row) {
            return None;
        }
        let any = array.as_any();
        if let Some(a) = any.downcast_ref::<UInt32Array>() {
            return Some(a.value(row).to_string());
        }
        if let Some(a) = any.downcast_ref::<UInt64Array>() {
            return Some(a.value(row).to_string());
        }
        match arrow_cell_to_proxima_value(array, row)? {
            ProximaValue::String(text) => Some(text.to_string()),
            ProximaValue::Int8(v) => Some(v.to_string()),
            ProximaValue::Int16(v) => Some(v.to_string()),
            ProximaValue::Int32(v) => Some(v.to_string()),
            ProximaValue::Int64(v) => Some(v.to_string()),
            ProximaValue::UInt32(v) => Some(v.to_string()),
            ProximaValue::UInt64(v) => Some(v.to_string()),
            _ => None,
        }
    };

    let mut columns = vec![id_column.to_string(), vector_column.to_string()];
    if let Some(name) = filter_column {
        columns.push(name.to_string());
    }
    // A null list decodes as an empty vector; rows of another dimension would
    // break the flush, so both are skipped rather than counted.
    let total_groups = parquet_row_group_row_counts(path)?.len();
    let mut corpus = ParquetCorpus::default();
    let mut dimension: Option<usize> = None;
    let mut first_group = 0usize;
    let mut groups = 1usize;
    while first_group < total_groups {
        let end = total_groups.min(first_group.saturating_add(groups));
        let batches = read_parquet_batches_strict(path, Some(&columns), first_group..end)?;
        for batch in &batches {
            let rows = batch.num_rows();
            if rows == 0 {
                continue;
            }
            let id_array = batch
                .column_by_name(id_column)
                .with_context(|| format!("id column '{id_column}' is absent"))?;
            let vector_array = batch
                .column_by_name(vector_column)
                .with_context(|| format!("vector column '{vector_column}' is absent"))?;
            let vectors = extract_vectors(vector_array, rows, vector_column)?;
            let filter_array = filter_column
                .map(|name| {
                    batch
                        .column_by_name(name)
                        .with_context(|| format!("filter column '{name}' is absent"))
                })
                .transpose()?;
            for (row, vector) in vectors.into_iter().enumerate() {
                if vector.is_empty() || dimension.is_some_and(|dim| vector.len() != dim) {
                    corpus.skipped_rows += 1;
                    continue;
                }
                dimension.get_or_insert(vector.len());
                let id = scalar_text(id_array, row).with_context(|| {
                    format!("id column '{id_column}' row {row} is not a scalar")
                })?;
                corpus.ids.push(id);
                corpus.vectors.push(vector);
                corpus.filter_values.push(filter_array.and_then(|array| {
                    match arrow_cell_to_proxima_value(array, row)? {
                        ProximaValue::Int8(v) => Some(i64::from(v)),
                        ProximaValue::Int16(v) => Some(i64::from(v)),
                        ProximaValue::Int32(v) => Some(i64::from(v)),
                        ProximaValue::Int64(v) => Some(v),
                        ProximaValue::UInt32(v) => Some(i64::from(v)),
                        ProximaValue::UInt64(v) => i64::try_from(v).ok(),
                        _ => None,
                    }
                }));
                if matches!(limit, Some(count) if corpus.vectors.len() >= count) {
                    return Ok(corpus);
                }
            }
        }
        first_group = end;
        groups = groups.saturating_mul(2);
    }
    Ok(corpus)
}

// ---------------------------------------------------------------------------
// Exact oracle
// ---------------------------------------------------------------------------

/// Squared L2 distance (order-preserving, so fine for ranking).
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Exact metric distance (lower = nearer). Cosine and inner product are ranked
/// exactly as the engine's exact path ranks them; a metric this oracle does not
/// implement is an error, never a silent fallback to L2.
pub fn exact_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> Result<f32> {
    match metric {
        DistanceMetric::Euclidean => Ok(l2_sq(a, b)),
        DistanceMetric::Cosine => {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            Ok(if norm_a > 0.0 && norm_b > 0.0 {
                1.0 - dot / (norm_a * norm_b)
            } else {
                1.0
            })
        }
        DistanceMetric::DotProduct => Ok(-a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()),
        other => bail!("the exact oracle does not implement {other:?}"),
    }
}

/// Exact top-`k` neighbours of `query` over `base` (nearest first), restricted
/// to the rows for which `allowed` holds.
pub fn brute_force_topk(
    base: &[Vec<f32>],
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
    allowed: impl Fn(usize) -> bool,
) -> Result<Vec<usize>> {
    let mut scored: Vec<(usize, f32)> = base
        .iter()
        .enumerate()
        .filter(|(index, _)| allowed(*index))
        .map(|(index, vector)| Ok((index, exact_distance(metric, query, vector)?)))
        .collect::<Result<Vec<_>>>()?;
    if scored.len() > k {
        scored.select_nth_unstable_by(k, |a, b| a.1.total_cmp(&b.1));
        scored.truncate(k);
    }
    scored.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    Ok(scored.into_iter().map(|(index, _)| index).collect())
}

/// Exact top-`k` id sets for `queries`. A provided ground-truth row is used
/// when it holds at least `k` ids inside the corpus; every other row falls back
/// to an exact brute-force selection. Returns the sets and the number of
/// brute-force rows.
///
/// A provided row is trusted to list a query's neighbours nearest-first, which
/// is how the TEXMEX neighbour files are written. Taking its first `k` ids
/// inside the corpus is the exact top-`k` only under that order; a file in
/// another order would be scored as if it were right.
pub fn exact_ground_truth(
    base: &[Vec<f32>],
    queries: &[Vec<f32>],
    provided: Option<&[Vec<u32>]>,
    k: usize,
    metric: DistanceMetric,
    id_prefix: &str,
) -> Result<(Vec<HashSet<String>>, usize)> {
    let fallbacks = AtomicUsize::new(0);
    let sets = queries
        .par_iter()
        .enumerate()
        .map(|(query_index, query)| -> Result<HashSet<String>> {
            let from_provided = provided.and_then(|rows| {
                let filtered: Vec<u32> = rows
                    .get(query_index)?
                    .iter()
                    .copied()
                    .filter(|id| (*id as usize) < base.len())
                    .take(k)
                    .collect();
                if filtered.len() == k {
                    Some(
                        filtered
                            .into_iter()
                            .map(|id| format!("{id_prefix}{id}"))
                            .collect::<HashSet<String>>(),
                    )
                } else {
                    None
                }
            });
            match from_provided {
                Some(set) => Ok(set),
                None => {
                    fallbacks.fetch_add(1, Ordering::Relaxed);
                    Ok(brute_force_topk(base, query, k, metric, |_| true)?
                        .into_iter()
                        .map(|index| format!("{id_prefix}{index}"))
                        .collect())
                }
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((sets, fallbacks.load(Ordering::Relaxed)))
}

/// Two distances this close are one distance: copies of a vector that were
/// embedded separately differ by a few units in the last place of an `f32`.
/// Relative to the distance, and absolute below 1.
const SAME_DISTANCE: f32 = 1e-6;

/// How many of the first `k` returned rows are no farther from `query` than the
/// farthest true neighbour, each row counted once. `returned` and `truth` are row
/// indices into `base`.
fn hits_within_kth_distance(
    base: &[Vec<f32>],
    query: &[f32],
    metric: DistanceMetric,
    truth: impl Iterator<Item = usize>,
    returned: impl Iterator<Item = usize>,
    k: usize,
) -> Result<u64> {
    let distance = |row: usize| exact_distance(metric, query, &base[row]);
    let mut kth = f32::NEG_INFINITY;
    for row in truth {
        kth = kth.max(distance(row)?);
    }
    let kth = kth + SAME_DISTANCE * kth.abs().max(1.0);
    let mut near = 0;
    for row in returned.take(k).collect::<HashSet<usize>>() {
        near += u64::from(distance(row)? <= kth);
    }
    Ok(near)
}

/// `percentile` of an ascending-sorted sample (0..=100); 0 when empty.
pub fn percentile_us(sorted: &[u64], percentile: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[(sorted.len() - 1) * percentile.min(100) / 100]
}

// ---------------------------------------------------------------------------
// Engine harness: the production flush and unified search, measured
// ---------------------------------------------------------------------------

/// An SST collection on the PAX vector path. `tags` select the layout arms
/// (for example `compaction:off`); `name` is also the collection id, as in the
/// CI ratchets, so compaction must be off or given a decimal id by the caller.
pub fn sst_collection(
    name: &str,
    dimension: usize,
    distance_metric: DistanceMetric,
    tags: Vec<String>,
    base_location: String,
) -> Collection {
    Collection {
        id: name.to_string(),
        config: Some(CollectionConfig {
            name: name.to_string(),
            dimension: u32::try_from(dimension).unwrap_or(u32::MAX),
            distance_metric: Some(distance_metric as i32),
            storage_engine: Some(StorageEngine::Sst as i32),
            tags,
            ..Default::default()
        }),
        storage_assignment: Some(StorageAssignment {
            base_location,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// One record for the harness: id, vector, and a timestamp that keeps insert
/// order (the engine orders by timestamp then id).
pub fn vector_record(id: String, vector: Vec<f32>, timestamp: i64) -> VectorRecord {
    VectorRecord {
        id,
        vector,
        metadata: HashMap::new(),
        version: Some(1),
        timestamp: Some(timestamp),
        updated_at: None,
        expires_at: None,
        source: None,
    }
}

/// One production flush (`do_flush`, synchronous, compaction not triggered).
/// Returns the number of entries written.
pub async fn flush_batch(
    engine: &SstEngine,
    collection: &Collection,
    batch: Vec<VectorRecord>,
) -> Result<usize> {
    let submitted = batch.len();
    // Everything not named is the type's default: no timeout, no batch ids, an
    // empty hint map, and compaction NOT triggered.
    let params = FlushParameters {
        collection_id: Some(collection.id.clone()),
        vector_records: batch.into_iter().map(Into::into).collect(),
        force: true,
        synchronous: true,
        collection_config: Some(collection.clone()),
        ..Default::default()
    };
    let result = engine
        .do_flush(&params)
        .await
        .with_context(|| format!("flush of {submitted} vectors into {}", collection.id))?;
    ensure!(
        result.success,
        "flush reported failure for {submitted} vectors into {}",
        collection.id
    );
    let written = usize::try_from(result.entries_flushed.unwrap_or(0)).unwrap_or(usize::MAX);
    ensure!(
        written > 0,
        "flush wrote no vectors for a batch of {submitted} into {}",
        collection.id
    );
    Ok(written)
}

/// Flush every record in batches of `batch_size` through [`flush_batch`],
/// returning the rows written and the wall time in seconds.
pub async fn flush_all(
    engine: &SstEngine,
    collection: &Collection,
    records: Vec<VectorRecord>,
    batch_size: usize,
) -> Result<(usize, f64)> {
    let started = Instant::now();
    let batch_size = batch_size.max(1);
    let mut pending = records;
    let mut written = 0usize;
    while !pending.is_empty() {
        let take = pending.len().min(batch_size);
        let batch: Vec<VectorRecord> = pending.drain(..take).collect();
        written += flush_batch(engine, collection, batch).await?;
    }
    Ok((written, started.elapsed().as_secs_f64()))
}

/// What to ask the engine for.
#[derive(Debug, Clone)]
pub struct QuerySpec {
    pub query: Vec<f32>,
    pub top_k: usize,
    pub metric: DistanceMetric,
    pub mode: SearchMode,
    pub filter: Option<FilterExpression>,
    /// The block-prune configuration to send. `None` means the pass-through
    /// one the CI ratchets use ([`pass_through_block_prune`]); it is NOT the
    /// engine's own default, which prunes.
    pub block_prune: Option<BlockPruneConfig>,
}

impl QuerySpec {
    pub fn new(query: Vec<f32>, top_k: usize, metric: DistanceMetric, mode: SearchMode) -> Self {
        Self {
            query,
            top_k,
            metric,
            mode,
            filter: None,
            block_prune: None,
        }
    }

    pub fn with_filter(mut self, filter: Option<FilterExpression>) -> Self {
        self.filter = filter;
        self
    }

    /// Send this block-prune configuration instead of the pass-through one.
    pub fn with_block_prune(mut self, block_prune: BlockPruneConfig) -> Self {
        self.block_prune = Some(block_prune);
        self
    }
}

/// The block-prune configuration the CI ratchets send: keep every block, so a
/// ratchet measures the full scan. The engine's own default prunes
/// (`Sqrt`, ratio 0.2); the two are not interchangeable.
pub fn pass_through_block_prune() -> BlockPruneConfig {
    BlockPruneConfig {
        radius_k: 0.0,
        force_exact: false,
        mode: BlockPruneMode::Ratio,
        ratio: 1.0,
        min_keep: 1,
        max_keep: 0,
        min_blocks_override: Some(0),
    }
}

/// The `StorageQueryContext` the CI ratchets build: one query vector, an
/// explicit metric and mode, a filter when the spec carries one, and the
/// block-prune configuration the spec names.
pub fn query_context(collection: &Collection, spec: QuerySpec) -> Result<StorageQueryContext> {
    let top_k = u16::try_from(spec.top_k).context("top_k exceeds the u16 request limit")?;
    let params = SearchParams {
        query_vectors: Some(vec![spec.query]),
        top_k: Some(top_k),
        distance_metric: Some(spec.metric),
        search_mode: spec.mode,
        filter_expression: spec.filter,
        block_prune: spec.block_prune.unwrap_or_else(pass_through_block_prune),
        ..Default::default()
    };
    let metadata = StorageQueryMetadata {
        collection_id: collection.id.clone(),
        ..Default::default()
    };
    Ok(StorageQueryContext {
        search_params: Arc::new(params),
        collection: Arc::new(collection.clone()),
        metadata,
        user_context: None,
        tenant_context: None,
    })
}

/// One returned row: its id and its rehydrated metadata.
#[derive(Debug, Clone)]
pub struct MeasuredHit {
    pub id: String,
    pub metadata: HashMap<String, ProximaValue>,
}

/// One unified search through the real dispatch, with its I/O trace snapshot.
#[derive(Debug)]
pub struct MeasuredSearch {
    pub hits: Vec<MeasuredHit>,
    pub elapsed_us: u64,
    pub snapshot: IoTraceSnapshot,
    /// Segments the cascade answered for this query: the engine adds one ANN
    /// proof per segment served, and one more when centroid pruning drops files,
    /// which the harness's pass-through pruning never does.
    pub cascades: u64,
}

impl MeasuredSearch {
    /// The physical path the engine reports for this query: `exact`, `ann`, or
    /// `none` when no vector access was recorded. The engine records one access
    /// per search and calls it `ann` as soon as one segment's cascade answered,
    /// so a segment that fell back to the exact scan does not show here; compare
    /// [`MeasuredSearch::cascades`] with the segment count for that.
    pub fn route(&self) -> &str {
        self.snapshot
            .vector_accesses
            .iter()
            .fold("none", |route, access| match (route, access.actual_path) {
                (_, VectorAccessPath::Exact) => "exact",
                ("none", VectorAccessPath::Ann) => "ann",
                (kept, _) => kept,
            })
    }
}

/// Run `search_vectors_unified` through the real dispatch, without opening an
/// `io_trace` scope.
pub async fn search(
    engine: &SstEngine,
    collection: &Collection,
    spec: QuerySpec,
) -> Result<Vec<MeasuredHit>> {
    let ctx = query_context(collection, spec)?;
    let results = engine
        .search_vectors_unified(&ctx)
        .await
        .with_context(|| format!("search on {}", collection.id))?;
    Ok(results.into_iter().map(MeasuredHit::from).collect())
}

/// Run `search_vectors_unified` inside an `io_trace` scope and return its hits
/// with the elapsed time and the scoped snapshot.
pub async fn measured_search(
    engine: &SstEngine,
    collection: &Collection,
    spec: QuerySpec,
) -> Result<MeasuredSearch> {
    let ctx = Arc::new(query_context(collection, spec)?);
    let started = Instant::now();
    let scoped = io_trace::scope(async {
        let results = engine
            .search_vectors_unified(&ctx)
            .await
            .with_context(|| format!("search on {}", collection.id))?;
        let snapshot =
            io_trace::snapshot().context("io_trace scope active during measured vector search")?;
        Ok::<_, anyhow::Error>((results, snapshot, io_trace::vector_ann_proof_count()))
    })
    .await?;
    Ok(MeasuredSearch {
        hits: scoped.0.into_iter().map(MeasuredHit::from).collect(),
        elapsed_us: started.elapsed().as_micros() as u64,
        snapshot: scoped.1,
        cascades: scoped.2,
    })
}

impl From<OptimizedSearchRecord> for MeasuredHit {
    fn from(record: OptimizedSearchRecord) -> Self {
        Self {
            id: record.id,
            metadata: record.metadata,
        }
    }
}

// ---------------------------------------------------------------------------
// One matrix cell: measurements in, JSON out
// ---------------------------------------------------------------------------

/// One cell of the evidence matrix, as JSON. Field names are the contract with
/// `proximadb-ann-bench io-cost` and with the ledger rows transcribed from it.
#[derive(Debug, Clone, Default, Serialize)]
pub struct IoCostCell {
    pub corpus: String,
    pub corpus_n: usize,
    pub dim: usize,
    pub metric: String,
    pub top_k: usize,
    pub nprobe: Option<usize>,
    pub budget_target_bytes: Option<u64>,
    pub recall_at_k: f64,
    /// Recall that accepts any row as near as the k-th true neighbour, see
    /// [`CellAccumulator::recall_by_distance`]. Above `recall_at_k` when the
    /// corpus holds copies of a vector.
    pub recall_by_distance: Option<f64>,
    pub queries: usize,
    pub gets_per_query: f64,
    pub range_gets_per_query: f64,
    pub bytes_per_query: f64,
    pub bytes_per_get: f64,
    pub compute_ms_per_query: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub tier1: String,
    pub rerank_tier: String,
    /// Survivors the cascade keeps from each segment, as the engine computes it
    /// ([`survivors_per_segment`]): its pool formula for a segment of the
    /// flushed size, or the value pinned with `PROXIMADB_PAX_RABITQ_POOL`; under
    /// a filter, for the rows of such a segment that the filter admits.
    pub pool_m: Option<usize>,
    pub route: String,
    pub filter_selectivity: Option<f64>,
    pub filter_violations: u64,
    pub flush_s: Option<f64>,
    pub compaction_s: Option<f64>,
    /// Cache state the queries were measured in (`cold`, `warm`), as declared
    /// by the caller, so arms compared with each other share one. `cold` is the
    /// first query after a flush. It is not an empty cache: the engine arms its
    /// warm-tier caches by default and the writer seeds a flushed segment's
    /// control metadata and code region into them, so that query already finds
    /// the code scan resident and pays for the survivor fetch, the filter pass
    /// and rehydration.
    pub cache: Option<String>,
    /// Whether the segments were written with the filter-column region
    /// (`PROXIMADB_PAX_WRITE_FILTER_REGION`, default off).
    pub filter_region: Option<bool>,
    /// Bytes read per query by cascade tier, from the engine's own per-tier GET
    /// attribution: where the bytes go. Tiers that read nothing are omitted.
    pub tier_bytes_per_query: BTreeMap<String, f64>,
    /// How many uncompacted L0 segments the corpus was flushed into. GETs per
    /// query depend on it, so cells are compared only at equal counts.
    pub l0_segments: Option<usize>,
    /// Whether the engine's survivor range cache was armed. See
    /// [`survivor_cache_armed`].
    pub survivor_cache: Option<bool>,
    /// Microseconds per query, by stage. `search` is the whole query as the
    /// harness timed it. The others are the engine's stage accumulators
    /// (TD-RDSTRAT-13), each summed over the per-segment cascades a query runs,
    /// several of them at a time: that is task time, it can exceed the query's
    /// wall time, and a stage's share of `search` is an upper bound. `cascade`
    /// is the engine's whole-cascade timer, `probe_rank` the coarse-probe rank,
    /// `region_b` Region B (the survivor ranges planned, fetched and re-ranked,
    /// the fetch included), `fetch_decode` the top-k row fetch and decode, and
    /// `rehydrate` rehydration. A stage that took no time is omitted. They show
    /// which stage a change moves; they are not a service-level figure.
    pub stage_us_per_query: BTreeMap<String, f64>,
    /// Returned hits among the top-k whose id is not a row of the corpus. A
    /// search must never return one; every leg asserts on it.
    pub hits_outside_corpus: u64,
}

/// The engine's cascade stage accumulators, in the order they are summed.
const STAGE_LABELS: [&str; 5] = [
    "cascade",
    "probe_rank",
    "region_b",
    "fetch_decode",
    "rehydrate",
];

/// Whether the engine's survivor range cache is armed in this process, as the
/// engine decides it: from `PROXIMADB_SURVIVOR_CACHE_BUDGET_MB`, armed when unset
/// or positive.
///
/// The cache is created once per process and serves a survivor range only to a
/// query that repeats it exactly. A harness that measures the same queries twice
/// therefore reads fewer survivor bytes the second time whenever the distinct
/// ranges of its query set fit the budget, and none fewer when they do not. That
/// is a property of the query set, not of the engine's read plan, so arms whose
/// survivor ranges differ (a shortlist sweep, the filter region off and on, the
/// rerank tiers) are compared only with the cache disarmed. [`cell_header`]
/// records the state in every cell.
pub fn survivor_cache_armed() -> bool {
    std::env::var("PROXIMADB_SURVIVOR_CACHE_BUDGET_MB")
        .ok()
        .and_then(|mb| mb.parse::<u64>().ok())
        .is_none_or(|mb| mb > 0)
}

/// Fail unless the engine's survivor range cache is in the state a leg needs.
/// The cache is created once per process, so this reads the gate the engine
/// read, not a setting of the caller: a budget calibrated with the cache armed
/// must not pass on a run where it was disarmed, nor one calibrated disarmed
/// pass with it armed.
pub fn require_survivor_cache(armed: bool) -> Result<()> {
    ensure!(
        survivor_cache_armed() == armed,
        "this leg needs the engine's survivor range cache {}: run it with PROXIMADB_SURVIVOR_CACHE_BUDGET_MB={}",
        if armed { "armed" } else { "disarmed" },
        if armed {
            "unset or a positive budget"
        } else {
            "0"
        },
    );
    Ok(())
}

/// The engine's cascade cache tiers in trace-index order, so a cell can name
/// the tier each byte belongs to. The length is pinned to the trace's own
/// constant: adding a tier on the engine side must fail here, not be folded
/// into another tier.
const PAX_TIER_LABELS: [CacheTier; PAX_TIER_COUNT] = [
    CacheTier::InvariantIndex,
    CacheTier::SearchControl,
    CacheTier::InvariantMeta,
    CacheTier::ProbeIndex,
    CacheTier::SurvivorPayload,
    CacheTier::ResultPayload,
    CacheTier::FilterRowAllow,
    CacheTier::Rehydrate,
    CacheTier::Polish,
];

impl IoCostCell {
    /// A single line a script can grep out of any log: `IO_COST_JSON {..}`.
    pub fn to_json_line(&self) -> Result<String> {
        Ok(format!(
            "IO_COST_JSON {}",
            serde_json::to_string(self).context("serialize I/O-cost cell")?
        ))
    }

    /// Print the JSON line to stdout.
    pub fn emit(&self) -> Result<()> {
        println!("{}", self.to_json_line()?);
        Ok(())
    }
}

/// Accumulates per-query measurements for one cell.
#[derive(Debug, Default)]
pub struct CellAccumulator {
    elapsed_us: Vec<u64>,
    gets: u64,
    range_gets: u64,
    bytes: u64,
    compute_ms: u64,
    hits: u64,
    gt_total: u64,
    filter_violations: u64,
    hits_outside_corpus: u64,
    /// Hits as near as the k-th neighbour, and the queries they were counted for.
    hits_by_distance: (u64, usize),
    routes: HashMap<String, usize>,
    fewest_cascades: Option<u64>,
    tier_bytes: [u64; PAX_TIER_COUNT],
    stage_us: [u64; STAGE_LABELS.len()],
}

impl CellAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes read so far in one cascade tier, summed over the recorded queries.
    pub fn tier_bytes(&self, tier: CacheTier) -> u64 {
        PAX_TIER_LABELS
            .iter()
            .position(|label| *label == tier)
            .and_then(|index| self.tier_bytes.get(index).copied())
            .unwrap_or(0)
    }

    /// Record one query. `passes_filter` is `None` for an unfiltered leg; when
    /// given, every returned hit that fails it counts as a violation. A returned
    /// hit whose id is not a key of `corpus_rows` counts as a hit outside the
    /// corpus, in the same pass as recall so the two cannot come apart.
    pub fn record(
        &mut self,
        measured: &MeasuredSearch,
        ground_truth: &HashSet<String>,
        k: usize,
        passes_filter: Option<&dyn Fn(&MeasuredHit) -> bool>,
        corpus_rows: &HashMap<&str, usize>,
    ) {
        self.elapsed_us.push(measured.elapsed_us);
        self.gets = self.gets.saturating_add(measured.snapshot.get_ops);
        self.range_gets = self.range_gets.saturating_add(measured.snapshot.range_gets);
        self.bytes = self.bytes.saturating_add(measured.snapshot.bytes_read);
        for (slot, read) in self
            .tier_bytes
            .iter_mut()
            .zip(measured.snapshot.tier_get_bytes.iter())
        {
            *slot = slot.saturating_add(*read);
        }
        self.compute_ms = self
            .compute_ms
            .saturating_add(measured.snapshot.total_compute_ms());
        for (slot, us) in self.stage_us.iter_mut().zip([
            measured.snapshot.cascade_total_us,
            measured.snapshot.ivf_probe_rank_us,
            measured.snapshot.region_b_rerank_us,
            measured.snapshot.region_d_fetch_decode_us,
            measured.snapshot.rehydrate_us,
        ]) {
            *slot = slot.saturating_add(us);
        }
        let mut found = HashSet::new();
        for hit in measured.hits.iter().take(k) {
            // A neighbour returned twice is one neighbour found.
            if ground_truth.contains(&hit.id) && found.insert(hit.id.as_str()) {
                self.hits += 1;
            }
            if passes_filter.is_some_and(|check| !check(hit)) {
                self.filter_violations += 1;
            }
            if !corpus_rows.contains_key(hit.id.as_str()) {
                self.hits_outside_corpus = self.hits_outside_corpus.saturating_add(1);
            }
        }
        self.gt_total += k as u64;
        *self.routes.entry(measured.route().to_string()).or_default() += 1;
        self.fewest_cascades = Some(
            self.fewest_cascades
                .map_or(measured.cascades, |fewest| fewest.min(measured.cascades)),
        );
    }

    pub fn queries(&self) -> usize {
        self.elapsed_us.len()
    }

    /// Hits in the ground truth divided by `k × queries`.
    pub fn recall_at_k(&self) -> f64 {
        if self.gt_total == 0 {
            0.0
        } else {
            self.hits as f64 / self.gt_total as f64
        }
    }

    /// Count one query's `near` hits, from [`hits_within_kth_distance`].
    fn record_by_distance(&mut self, near: u64) {
        self.hits_by_distance.0 = self.hits_by_distance.0.saturating_add(near);
        self.hits_by_distance.1 += 1;
    }

    /// Hits no farther than the k-th true neighbour, divided by `k × queries`.
    /// The truth set names `k` ids, so where several rows tie for the last
    /// places it holds an arbitrary few of them and [`Self::recall_at_k`] counts
    /// the others as misses. `None` unless every recorded query was counted.
    pub fn recall_by_distance(&self) -> Option<f64> {
        (self.gt_total > 0 && self.hits_by_distance.1 == self.elapsed_us.len())
            .then(|| self.hits_by_distance.0 as f64 / self.gt_total as f64)
    }

    pub fn filter_violations(&self) -> u64 {
        self.filter_violations
    }

    /// Returned hits among the top-k whose id is not a row of the corpus.
    pub fn hits_outside_corpus(&self) -> u64 {
        self.hits_outside_corpus
    }

    /// How many recorded queries took each route (`exact`/`ann`/`none`).
    pub fn route_counts(&self) -> &HashMap<String, usize> {
        &self.routes
    }

    /// The fewest segments the cascade answered for any recorded query. Below
    /// the segment count, some segment was scanned another way.
    pub fn fewest_cascades(&self) -> u64 {
        self.fewest_cascades.unwrap_or(0)
    }

    /// Physical GETs per recorded query.
    pub fn gets_per_query(&self) -> f64 {
        self.per_query(self.gets)
    }

    /// Bytes read per recorded query.
    pub fn bytes_per_query(&self) -> f64 {
        self.per_query(self.bytes)
    }

    /// The route most queries took (`exact`/`ann`/`none`).
    pub fn dominant_route(&self) -> &str {
        self.routes
            .iter()
            .max_by_key(|(_, count)| **count)
            .map(|(route, _)| route.as_str())
            .unwrap_or("none")
    }

    fn per_query(&self, total: u64) -> f64 {
        let queries = self.elapsed_us.len().max(1) as f64;
        total as f64 / queries
    }

    /// Turn the accumulated samples into a cell; the header fields describe the
    /// arm and are supplied by the caller.
    pub fn into_cell(self, header: CellHeader) -> IoCostCell {
        let mut sorted = self.elapsed_us.clone();
        sorted.sort_unstable();
        let gets_per_query = self.per_query(self.gets);
        let bytes_per_query = self.per_query(self.bytes);
        let search_us = self.elapsed_us.iter().sum();
        let stage_us_per_query: BTreeMap<String, f64> =
            std::iter::once(("search", self.per_query(search_us)))
                .chain(
                    STAGE_LABELS
                        .iter()
                        .zip(self.stage_us)
                        .filter(|(_, us)| *us > 0)
                        .map(|(label, us)| (*label, self.per_query(us))),
                )
                .map(|(label, us)| (label.to_string(), us))
                .collect();
        IoCostCell {
            corpus: header.corpus,
            corpus_n: header.corpus_n,
            dim: header.dim,
            metric: header.metric,
            top_k: header.top_k,
            nprobe: header.nprobe,
            budget_target_bytes: header.budget_target_bytes,
            recall_at_k: self.recall_at_k(),
            recall_by_distance: self.recall_by_distance(),
            queries: self.elapsed_us.len(),
            gets_per_query,
            range_gets_per_query: self.per_query(self.range_gets),
            bytes_per_query,
            bytes_per_get: if gets_per_query > 0.0 {
                bytes_per_query / gets_per_query
            } else {
                0.0
            },
            compute_ms_per_query: self.per_query(self.compute_ms),
            p50_us: percentile_us(&sorted, 50),
            p95_us: percentile_us(&sorted, 95),
            tier1: header.tier1,
            rerank_tier: header.rerank_tier,
            pool_m: header.pool_m,
            route: header
                .route
                .unwrap_or_else(|| self.dominant_route().to_string()),
            filter_selectivity: header.filter_selectivity,
            filter_violations: self.filter_violations,
            hits_outside_corpus: self.hits_outside_corpus,
            flush_s: header.flush_s,
            compaction_s: header.compaction_s,
            cache: header.cache,
            filter_region: header.filter_region,
            l0_segments: header.l0_segments,
            survivor_cache: header.survivor_cache,
            stage_us_per_query,
            tier_bytes_per_query: PAX_TIER_LABELS
                .iter()
                .enumerate()
                .filter(|(index, _)| self.tier_bytes[*index] > 0)
                .map(|(index, tier)| {
                    (
                        tier.label().to_string(),
                        self.per_query(self.tier_bytes[index]),
                    )
                })
                .collect(),
        }
    }
}

/// The arm a cell measures; everything except the measurements themselves.
#[derive(Debug, Clone, Default)]
pub struct CellHeader {
    pub corpus: String,
    pub corpus_n: usize,
    pub dim: usize,
    pub metric: String,
    pub top_k: usize,
    pub nprobe: Option<usize>,
    pub budget_target_bytes: Option<u64>,
    pub tier1: String,
    pub rerank_tier: String,
    /// Survivors kept from each segment. See [`IoCostCell::pool_m`].
    pub pool_m: Option<usize>,
    /// Force the reported route; `None` reports the route most queries took.
    pub route: Option<String>,
    pub filter_selectivity: Option<f64>,
    pub flush_s: Option<f64>,
    pub compaction_s: Option<f64>,
    /// `cold` or `warm`: whether the queries ran right after the flush, or
    /// after a [`warm_up`] pass. Every arm of a comparison must share it.
    pub cache: Option<String>,
    /// Whether the arm's segments were written with the filter-column region.
    pub filter_region: Option<bool>,
    /// How many uncompacted L0 segments the corpus was flushed into.
    pub l0_segments: Option<usize>,
    /// Whether the engine's survivor range cache is armed. See
    /// [`survivor_cache_armed`].
    pub survivor_cache: Option<bool>,
}

/// The query the harness sends for row `query_index` of `corpus`: approximate
/// mode, restricted to the query's own partition when the corpus is partitioned.
fn query_spec(
    corpus: &Corpus,
    query_index: usize,
    top_k: usize,
    metric: DistanceMetric,
) -> QuerySpec {
    let filter = corpus
        .partition_of(query_index)
        .map(|tag| FilterExpression::Comparison {
            field: PARTITION_FIELD.to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::json!(tag),
        });
    QuerySpec::new(
        corpus.queries[query_index].clone(),
        top_k,
        metric,
        SearchMode::Approximate { nprobe: None },
    )
    .with_filter(filter)
}

/// Run every query once and discard the results, so arms measured afterwards
/// all start from the same warm cache state.
pub async fn warm_up(
    flushed: &Flushed,
    corpus: &Corpus,
    top_k: usize,
    metric: DistanceMetric,
) -> Result<()> {
    for query_index in 0..corpus.queries.len() {
        let spec = query_spec(corpus, query_index, top_k, metric);
        measured_search(&flushed.engine, &flushed.collection, spec).await?;
    }
    Ok(())
}

/// Set or clear an engine gate for the arm about to run.
///
/// The engine reads some gates at flush time and others on every search, so a
/// harness changes them only between flushes or between query loops. Callers
/// must make sure no engine thread is reading the environment at that moment:
/// before the engine exists, or between legs in a single-process run.
///
/// # Safety
///
/// `std::env::set_var` and `remove_var` are not thread-safe against concurrent
/// readers of the environment. The caller guarantees there are none.
pub fn set_gate(name: &str, value: Option<&str>) {
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
}

/// A positive integer from the environment, or `default` when unset, unparsable
/// or zero.
pub fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

// ---------------------------------------------------------------------------
// A corpus, from loading to one measured cell
// ---------------------------------------------------------------------------

/// The metadata field the filtered legs partition on.
pub const PARTITION_FIELD: &str = "partition";

/// One corpus: the rows to insert, the queries, optional provided neighbours
/// (ids are row indices into `base`), and an optional partitioning for the
/// filtered legs.
#[derive(Clone, Debug, Default)]
pub struct Corpus {
    pub name: String,
    pub base: Vec<Vec<f32>>,
    /// Id of row `i`; `v{i}` for a TEXMEX corpus.
    pub ids: Vec<String>,
    pub queries: Vec<Vec<f32>>,
    pub provided: Option<Vec<Vec<u32>>>,
    pub partitions: Option<u32>,
    /// Metadata columns to declare filterable at flush. The flush shreds them,
    /// which is the precondition for the optional filter-column region.
    pub filterable: Vec<String>,
}

impl Corpus {
    /// SIFT from a TEXMEX directory: the first `rows` base vectors, up to
    /// `query_cap` queries, and the provided neighbours when the file exists.
    /// `dir = None`, or a directory without the base file, is `Ok(None)`.
    pub fn sift(
        dir: Option<&Path>,
        rows: usize,
        query_cap: usize,
        partitions: Option<u32>,
    ) -> Result<Option<Corpus>> {
        let Some(dir) = dir else {
            return Ok(None);
        };
        let base_path = dir.join("sift_base.fvecs");
        if !base_path.exists() {
            return Ok(None);
        }
        let base = read_fvecs(&base_path, Some(rows))
            .with_context(|| format!("read {}", base_path.display()))?;
        let queries = read_fvecs(&dir.join("sift_query.fvecs"), Some(query_cap))
            .context("read sift_query.fvecs")?;
        let gt_path = dir.join("sift_groundtruth.ivecs");
        let provided = if gt_path.exists() {
            Some(read_ivecs(&gt_path, Some(queries.len())).context("read sift_groundtruth.ivecs")?)
        } else {
            None
        };
        let ids = (0..base.len()).map(|index| format!("v{index}")).collect();
        Ok(Some(Corpus {
            name: "sift".into(),
            base,
            ids,
            queries,
            provided,
            partitions,
            filterable: Vec::new(),
        }))
    }

    /// A Parquet corpus: the first `rows` rows. The last `query_cap` rows are
    /// held out as queries, so a query is never its own nearest neighbour.
    pub fn parquet(
        path: &Path,
        id_column: &str,
        vector_column: &str,
        rows: usize,
        query_cap: usize,
        partitions: Option<u32>,
    ) -> Result<Corpus> {
        let loaded = read_parquet_corpus(path, id_column, vector_column, None, Some(rows))?;
        let held_out = loaded.vectors.len().saturating_sub(query_cap).max(1);
        let base = loaded.vectors[..held_out].to_vec();
        let queries = loaded.vectors[held_out..].to_vec();
        let ids = loaded.ids[..held_out].to_vec();
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "parquet".into());
        Ok(Corpus {
            name,
            base,
            ids,
            queries,
            provided: None,
            partitions,
            filterable: Vec::new(),
        })
    }

    pub fn dimension(&self) -> usize {
        self.base.first().map_or(0, Vec::len)
    }

    /// True when every id is `v{row}`, the TEXMEX convention the provided
    /// neighbour files index into.
    fn has_texmex_ids(&self) -> bool {
        self.ids.first().is_some_and(|id| id == "v0")
            && self
                .ids
                .last()
                .zip(self.base.len().checked_sub(1))
                .is_some_and(|(id, last)| id == &format!("v{last}"))
    }

    /// The partition of row `index` (`p{index % partitions}`), if partitioned.
    pub fn partition_of(&self, index: usize) -> Option<String> {
        self.partitions
            .map(|count| format!("p{}", index % count.max(1) as usize))
    }

    /// One record per row, with its partition in metadata when partitioned.
    pub fn records(&self) -> Vec<VectorRecord> {
        self.base
            .iter()
            .zip(&self.ids)
            .enumerate()
            .map(|(index, (vector, id))| {
                let mut record = vector_record(id.clone(), vector.clone(), index as i64);
                if let Some(tag) = self.partition_of(index) {
                    record.metadata.insert(
                        PARTITION_FIELD.to_string(),
                        SqlValue {
                            value: Some(sql_value::Value::StringValue(tag)),
                        },
                    );
                }
                record
            })
            .collect()
    }

    /// Exact top-`k` id sets. With partitions, each query's set is taken inside
    /// the partition of its own index: the filtered brute-force oracle.
    pub fn ground_truth(
        &self,
        top_k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<HashSet<String>>> {
        let ids = |rows: Vec<usize>| -> HashSet<String> {
            rows.into_iter()
                .map(|index| self.ids[index].clone())
                .collect()
        };
        if self.partitions.is_none() {
            // Provided neighbours are row indices, so they apply only to a
            // corpus whose ids are `v{row}` (TEXMEX); anything else is brute force.
            if self.provided.is_some() && self.has_texmex_ids() {
                return Ok(exact_ground_truth(
                    &self.base,
                    &self.queries,
                    self.provided.as_deref(),
                    top_k,
                    metric,
                    "v",
                )?
                .0);
            }
            return self
                .queries
                .par_iter()
                .map(|query| brute_force_topk(&self.base, query, top_k, metric, |_| true).map(ids))
                .collect();
        }
        self.queries
            .par_iter()
            .enumerate()
            .map(|(query_index, query)| {
                let wanted = self.partition_of(query_index);
                brute_force_topk(&self.base, query, top_k, metric, |index| {
                    self.partition_of(index) == wanted
                })
                .map(ids)
            })
            .collect()
    }

    /// Flush every row into a fresh `compaction:off` SST collection at
    /// `storage_base`, so every arm measures the same uncompacted L0 layout
    /// the CI ratchets measure. The caller owns the directory behind
    /// `storage_base` and must keep it alive while the corpus is searched.
    ///
    /// Batches are enlarged when needed so the corpus lands in at most
    /// [`MAX_L0_SEGMENTS`] segments: with compaction off the engine's L0
    /// admission stop (ten files, waiting for compaction) would otherwise reject
    /// the flush, and the stop is a safety mechanism, not something to override.
    pub async fn flush(
        &self,
        metric: DistanceMetric,
        storage_base: String,
        batch_size: usize,
    ) -> Result<Flushed> {
        let engine = SstEngine::new()
            .await
            .with_context(|| format!("start the SST engine for '{}'", self.name))?;
        self.flush_on(engine, &self.name, metric, storage_base, batch_size)
            .await
    }

    /// [`Corpus::flush`], then the operator's full compaction into `segments`
    /// segments of about the same size. A background compaction bounds its inputs by the memory free at that
    /// moment, so two arms can end in different layouts; this cannot.
    pub async fn flush_and_compact(
        &self,
        metric: DistanceMetric,
        storage_base: String,
        batch_size: usize,
        segments: usize,
    ) -> Result<Flushed> {
        ensure!(
            segments > 0,
            "a collection is compacted into at least one segment"
        );
        // A merge takes inputs until they reach the target size. A row holds
        // about 5.1 bytes per dimension; half an input less than an equal share
        // makes the last input of a share the one that reaches it.
        let flushed_segments = self
            .base
            .len()
            .div_ceil(segment_batch_size(self.base.len(), batch_size));
        let share =
            (flushed_segments as f64 / segments as f64 - 0.5).max(1.0) / flushed_segments as f64;
        let bytes = self.base.len() as f64 * self.dimension() as f64 * 5.1 * share;
        let target_mb = if segments == 1 {
            1 << 20
        } else {
            (bytes / 1_048_576.0) as u64
        };
        // Compaction accepts a decimal object id only.
        let engine = harness_engine(target_mb.max(1))
            .await
            .with_context(|| format!("start the SST engine for '{}'", self.name))?;
        let mut flushed = self
            .flush_on(engine, "1", metric, storage_base, batch_size)
            .await?;
        flushed.compact_to(segments).await?;
        Ok(flushed)
    }

    async fn flush_on(
        &self,
        engine: SstEngine,
        id: &str,
        metric: DistanceMetric,
        storage_base: String,
        batch_size: usize,
    ) -> Result<Flushed> {
        let dimension = self.dimension();
        ensure!(dimension > 0, "corpus '{}' has no rows", self.name);
        let mut collection = sst_collection(
            id,
            dimension,
            metric,
            vec!["compaction:off".to_string()],
            storage_base,
        );
        // Declared filterable columns are shredded at flush, which is what
        // lets the optional filter-column region be written for them.
        if !self.filterable.is_empty()
            && let Some(config) = collection.config.as_mut()
        {
            config.enable_proxima_record = Some(true);
            config.filterable_columns = self
                .filterable
                .iter()
                .map(|name| FilterableColumnSpec {
                    name: name.clone(),
                    ..Default::default()
                })
                .collect();
        }
        let rows = self.base.len();
        let batch = segment_batch_size(rows, batch_size);
        let (written, flush_s) = flush_all(&engine, &collection, self.records(), batch).await?;
        ensure!(
            written == rows,
            "flushed {written} of {rows} rows of '{}'",
            self.name
        );
        Ok(Flushed {
            engine,
            collection,
            flush_s,
            compaction_s: None,
            l0_segments: rows.div_ceil(batch),
        })
    }
}

/// The default engine, except that a compaction takes every segment it is given
/// up to `target_mb` in one pass. By default it admits what a share of the free memory allows and
/// stops a group at a target size, so what the merged segment is made of would
/// depend on the load of the machine and on the size of a row.
async fn harness_engine(target_mb: u64) -> Result<SstEngine> {
    let config = SstConfig {
        compaction_config: Some(CompactionConfig {
            memory_amplification_factor: 1.0,
            memory_budget_fraction: 1.0,
            available_memory_fraction: 1.0,
            consolidate_target_file_size_mb: Some(target_mb),
            ..Default::default()
        }),
        ..Default::default()
    };
    let filesystem = FilesystemFactory::create(FilesystemConfig::default()).await?;
    let distance = UnifiedDistanceCompute::default();
    SstEngine::new_with_config(config, Arc::new(filesystem), Arc::new(distance)).await
}

/// The most uncompacted L0 segments a harness flush will create: one below the
/// engine's L0 admission stop.
pub const MAX_L0_SEGMENTS: usize = 9;

/// The rows [`Corpus::flush`] puts in one batch for a corpus of `rows`: the
/// caller's `batch_size`, enlarged so the corpus lands in at most
/// [`MAX_L0_SEGMENTS`] segments.
pub fn segment_batch_size(rows: usize, batch_size: usize) -> usize {
    batch_size.max(1).max(rows.div_ceil(MAX_L0_SEGMENTS))
}

/// The survivors the cascade keeps from one segment, as the engine computes it.
///
/// This mirrors two expressions in `try_pax_cascade`
/// (`src/storage/engines/sst/segment_format.rs`, the `survivors` match at the head of the
/// Region-B stage), where the engine asks its `ShortlistPolicy`: `pool_for(k, allow.len().max(1))`
/// in the filtered arm and `pool_for(k, region.n_rows())` in the unfiltered one. The harness
/// names no shortlist multiplier, and `pool_for` is then `pax_rabitq_pool_for_top_k`, the
/// function called here. Change one and this must change with it: the engine exposes no accessor for the number it used, so a cell's
/// `pool_m` would drift silently and only its bytes would show it.
///
/// Unfiltered, it is the engine's pool formula for a segment of `segment_rows`
/// rows, at least `top_k`. Filtered, the engine sizes the pool from the rows
/// the filter admits, not the segment: the formula for `allowed_rows`, at least
/// `top_k` and at most those rows, so a selective filter keeps every admitted
/// row instead of a fixed floor. `PROXIMADB_PAX_RABITQ_POOL` overrides the
/// formula in both cases.
pub fn survivors_per_segment(
    top_k: usize,
    segment_rows: usize,
    allowed_rows: Option<usize>,
) -> usize {
    let (rows, cap) = match allowed_rows {
        Some(allowed) => (allowed.max(1), allowed.max(1)),
        None => (segment_rows.max(1), usize::MAX),
    };
    crate::storage::engines::sst::segment_format::pax_rabitq_pool_for_top_k(top_k, rows)
        .max(top_k)
        .min(cap)
}

/// The survivors the default cascade keeps from a corpus of `rows` in all, for
/// a top-`top_k` query with no filter: the per-segment pool times the number of
/// segments a harness flush creates. The in-memory probes take this as their
/// largest shortlist, so their "default" is the engine's default.
///
/// The segment count comes from [`segment_batch_size`] at the harness's own batch size
/// (20,000, what [`Corpus::flush`] is called with in this repository's evals). A caller
/// that flushes in different batches gets a different default, which is the point: the
/// engine sizes the pool per segment.
pub fn engine_default_shortlist(rows: usize, top_k: usize) -> usize {
    let batch = segment_batch_size(rows, 20_000);
    survivors_per_segment(top_k, batch, None) * rows.div_ceil(batch.max(1))
}

/// `<x̄, q̃>` estimated from the first `dims` coordinates of a RaBitQ code: the
/// codec's binary inner product restricted to a prefix. The `1/√D` stays that
/// of the whole dimension, because each code coordinate is `±1/√D`.
pub fn rabitq_prefix_ip(code: &RaBitQCode, q_rotated: &[f32], dims: usize) -> f32 {
    let inv_sqrt_d = 1.0 / (q_rotated.len() as f32).sqrt();
    let mut acc = 0.0f32;
    for index in 0..dims.min(q_rotated.len()) {
        let sign = if code.bits[index / 8] & (1u8 << (index % 8)) != 0 {
            1.0
        } else {
            -1.0
        };
        acc += sign * q_rotated[index];
    }
    acc * inv_sqrt_d * code.inv_factor
}

/// The cascade's stage-1 squared-L2 score for a code read on its first `dims`
/// coordinates (lower is nearer): the codec's estimator
/// (`RaBitQCode::l2_rank_score`) on the coordinates read. Read to the end of
/// the code it is that function. Cosine and inner product have no form here:
/// their tables need the region's centroid, so a probe takes them from the
/// engine (`proximadb_block_format::rank_lut`) instead of a second copy.
pub fn rabitq_stage1_l2_score(code: &RaBitQCode, q_rotated: &[f32], dims: usize) -> f32 {
    let r = code.dist_to_centroid;
    r * r - 2.0 * r * rabitq_prefix_ip(code, q_rotated, dims)
}

/// The shortlist sizes an in-memory probe evaluates, ascending and
/// deduplicated: 10, 50 and 100 times `top_k`, the 1,000 floor and the
/// engine's own default for a corpus of `rows` ([`engine_default_shortlist`]),
/// each kept within `[top_k, rows]`. The engine's default is last so that a
/// probe's "at the default shortlist" means what the cascade does.
pub fn probe_shortlist_sizes(top_k: usize, rows: usize) -> Vec<usize> {
    [10usize, 50, 100]
        .into_iter()
        .map(|mult| mult * top_k)
        .chain([1000, engine_default_shortlist(rows, top_k)])
        .filter(|size| *size >= top_k)
        .map(|size| size.min(rows))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Set while a leg holds the process ([`serial_leg`]).
static LEG_TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Holds this process's legs one at a time; see [`serial_leg`].
pub struct SerialLeg(());

/// Take the process-wide leg lock and hold it for the guard's life.
///
/// The engine reads some gates from the environment on every search, so a leg
/// may change them only while no other leg has a search in flight. nextest
/// gives each test a process of its own; under `cargo test` the legs of one
/// file share a process, and each takes this guard first. It is an owned
/// value, not a mutex guard, so it can be held across `.await`s.
pub fn serial_leg() -> SerialLeg {
    while LEG_TAKEN
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::thread::yield_now();
    }
    SerialLeg(())
}

impl Drop for SerialLeg {
    fn drop(&mut self) {
        LEG_TAKEN.store(false, Ordering::Release);
    }
}

/// A corpus after [`Corpus::flush`]: the engine and collection to search, the
/// measured flush time, and how many L0 segments the corpus landed in.
pub struct Flushed {
    pub engine: SstEngine,
    pub collection: Collection,
    pub flush_s: f64,
    /// Wall time of the compaction, when the harness ran one.
    pub compaction_s: Option<f64>,
    pub l0_segments: usize,
}

impl Flushed {
    /// Run the operator's full compaction and check that `segments` are left.
    pub async fn compact_to(&mut self, segments: usize) -> Result<()> {
        let started = Instant::now();
        let result = self
            .engine
            .do_compact(&CompactionParameters {
                collection_id: Some(self.collection.id.clone()),
                force: true,
                synchronous: true,
                timeout_ms: Some(1_800_000),
                collection_config: Some(self.collection.clone()),
                full: true,
                full_target_segments: Some(segments),
                ..Default::default()
            })
            .await
            .context("full compaction")?;
        let count = |name: &str| {
            result
                .engine_metrics
                .get(name)
                .and_then(|value| value.as_u64())
        };
        ensure!(
            result.success
                && count("segments_after") == Some(segments as u64)
                && (segments > 1 || count("passes") == Some(1)),
            "expected {segments} segments, a single one in one pass: {:?}",
            result.engine_metrics
        );
        self.compaction_s = Some(started.elapsed().as_secs_f64());
        self.l0_segments = segments;
        Ok(())
    }
}

/// Run every query of `corpus` against `flushed` through the real dispatch in
/// approximate mode and accumulate one cell, computing the exact ground truth
/// first. Sweep the same corpus with [`measure_cell_against`] so the oracle is
/// computed once.
pub async fn measure_cell(
    flushed: &Flushed,
    corpus: &Corpus,
    top_k: usize,
    metric: DistanceMetric,
) -> Result<CellAccumulator> {
    let ground_truth = corpus.ground_truth(top_k, metric)?;
    measure_cell_against(flushed, corpus, &ground_truth, top_k, metric).await
}

/// [`measure_cell`] against a ground truth the caller already holds. With
/// partitions, each query is filtered to the partition of its own index and
/// every hit must lie in it.
pub async fn measure_cell_against(
    flushed: &Flushed,
    corpus: &Corpus,
    ground_truth: &[HashSet<String>],
    top_k: usize,
    metric: DistanceMetric,
) -> Result<CellAccumulator> {
    measure_queries(
        flushed,
        corpus,
        ground_truth,
        top_k,
        metric,
        0..corpus.queries.len(),
    )
    .await
}

/// The first query only, measured as it finds the cache: the cold cell. Run it
/// before any [`warm_up`] or [`measure_cell_against`] on the same corpus, and
/// label the cell `cache = cold`.
pub async fn measure_first_query(
    flushed: &Flushed,
    corpus: &Corpus,
    ground_truth: &[HashSet<String>],
    top_k: usize,
    metric: DistanceMetric,
) -> Result<CellAccumulator> {
    measure_queries(flushed, corpus, ground_truth, top_k, metric, 0..1).await
}

async fn measure_queries(
    flushed: &Flushed,
    corpus: &Corpus,
    ground_truth: &[HashSet<String>],
    top_k: usize,
    metric: DistanceMetric,
    queries: std::ops::Range<usize>,
) -> Result<CellAccumulator> {
    ensure!(
        corpus.queries.len() >= queries.end,
        "the corpus has {} queries; asked for up to {}",
        corpus.queries.len(),
        queries.end
    );
    ensure!(
        ground_truth.len() >= queries.end,
        "ground truth has {} sets for {} queries",
        ground_truth.len(),
        queries.end
    );
    let row_of: Arc<HashMap<&str, usize>> = Arc::new(
        corpus
            .ids
            .iter()
            .enumerate()
            .map(|(index, id)| (id.as_str(), index))
            .collect(),
    );
    // The filter closure below takes one handle of the row map; the count of
    // hits outside the corpus, in `record`, takes the other.
    let corpus_rows = Arc::clone(&row_of);
    let mut accumulator = CellAccumulator::new();
    for query_index in queries {
        let wanted = corpus.partition_of(query_index);
        let spec = query_spec(corpus, query_index, top_k, metric);
        let measured = measured_search(&flushed.engine, &flushed.collection, spec).await?;
        let row_of = Arc::clone(&row_of);
        let passes = wanted.map(|tag| {
            move |hit: &MeasuredHit| {
                row_of
                    .get(hit.id.as_str())
                    .and_then(|index| corpus.partition_of(*index))
                    .is_some_and(|partition| partition == tag)
            }
        });
        let check = passes.as_ref().map(|f| f as &dyn Fn(&MeasuredHit) -> bool);
        accumulator.record(
            &measured,
            &ground_truth[query_index],
            top_k,
            check,
            &corpus_rows,
        );
        let row = |id: &str| corpus_rows.get(id).copied();
        let returned = measured.hits.iter().take(top_k);
        accumulator.record_by_distance(hits_within_kth_distance(
            &corpus.base,
            &corpus.queries[query_index],
            metric,
            ground_truth[query_index].iter().filter_map(|id| row(id)),
            returned
                .filter(|hit| passes.as_ref().is_none_or(|passes| passes(hit)))
                .filter_map(|hit| row(&hit.id)),
            top_k,
        )?);
    }
    Ok(accumulator)
}

/// The two cells every leg reports: the first query as it finds the cache
/// (`cold`), then, after an unmeasured [`warm_up`], every query (`warm`).
pub async fn cold_and_warm(
    flushed: &Flushed,
    corpus: &Corpus,
    ground_truth: &[HashSet<String>],
    top_k: usize,
    metric: DistanceMetric,
) -> Result<(CellAccumulator, CellAccumulator)> {
    let cold = measure_first_query(flushed, corpus, ground_truth, top_k, metric).await?;
    warm_up(flushed, corpus, top_k, metric).await?;
    let warm = measure_cell_against(flushed, corpus, ground_truth, top_k, metric).await?;
    Ok((cold, warm))
}

/// The warm cell of one arm of a sweep: an unmeasured pass in the arm's own
/// settings, a warm-up, then the measured pass, back to back. An arm measured
/// long after its warm-up reads what other arms evicted in between, so every
/// arm is warmed immediately before it is measured.
pub async fn measure_warm(
    flushed: &Flushed,
    corpus: &Corpus,
    ground_truth: &[HashSet<String>],
    top_k: usize,
    metric: DistanceMetric,
) -> Result<CellAccumulator> {
    measure_cell_against(flushed, corpus, ground_truth, top_k, metric).await?;
    warm_up(flushed, corpus, top_k, metric).await?;
    measure_cell_against(flushed, corpus, ground_truth, top_k, metric).await
}

/// The header of a cell measured on `corpus` after `flushed`: corpus, size,
/// dimension, metric, the pool the engine will use from each segment, and the
/// flush time.
///
/// The pool is [`survivors_per_segment`] for a segment of the flushed size. The
/// harness flushes equal batches, so one segment's rows are the corpus over the
/// segment count. A partitioned corpus restricts every query to one partition,
/// and partitions are assigned round-robin over the rows, so its filter admits
/// about one partition's share of a segment.
pub fn cell_header(
    corpus: &Corpus,
    flushed: &Flushed,
    top_k: usize,
    metric: DistanceMetric,
    cache: &str,
) -> CellHeader {
    let segment_rows = corpus.base.len().div_ceil(flushed.l0_segments.max(1));
    let allowed = corpus
        .partitions
        .map(|count| segment_rows.div_ceil(count.max(1) as usize));
    let pool = survivors_per_segment(top_k, segment_rows, allowed);
    CellHeader {
        corpus: corpus.name.clone(),
        corpus_n: corpus.base.len(),
        dim: corpus.dimension(),
        metric: format!("{metric:?}").to_lowercase(),
        top_k,
        pool_m: Some(pool),
        flush_s: Some(flushed.flush_s),
        compaction_s: flushed.compaction_s,
        cache: Some(cache.into()),
        l0_segments: Some(flushed.l0_segments),
        survivor_cache: Some(survivor_cache_armed()),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Tests (no dataset needed)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn write_vec_file(path: &Path, records: &[Vec<f32>]) -> Result<()> {
        let mut bytes = Vec::new();
        for record in records {
            bytes.extend_from_slice(&(record.len() as i32).to_le_bytes());
            for value in record {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        std::fs::write(path, bytes)?;
        Ok(())
    }

    #[test]
    fn fvecs_round_trip_honours_limit_and_dim() -> Result<()> {
        let dir = tempfile::TempDir::new()?;
        let path = dir.path().join("v.fvecs");
        write_vec_file(&path, &[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]])?;
        let all = read_fvecs(&path, None)?;
        assert_eq!(all, vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        let one = read_fvecs(&path, Some(1))?;
        assert_eq!(one, vec![vec![1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn brute_force_topk_respects_the_allowed_predicate() -> Result<()> {
        let base = vec![vec![0.0], vec![10.0], vec![1.0], vec![5.0]];
        let query = vec![0.0];
        assert_eq!(
            brute_force_topk(&base, &query, 2, DistanceMetric::Euclidean, |_| true)?,
            vec![0, 2]
        );
        assert_eq!(
            brute_force_topk(&base, &query, 2, DistanceMetric::Euclidean, |index| index
                % 2
                == 1)?,
            vec![3, 1]
        );
        // A metric the oracle does not implement is an error, not an L2 fallback.
        assert!(exact_distance(DistanceMetric::Hamming, &[0.0], &[1.0]).is_err());
        Ok(())
    }

    #[test]
    fn a_copy_of_the_last_neighbour_counts_by_distance_and_a_farther_row_does_not() -> Result<()> {
        // Rows 1 and 2 are copies; a truth of two rows can name only one of them.
        let base = vec![vec![0.0], vec![1.0], vec![1.0], vec![5.0]];
        let near = |returned: &[usize], k| {
            hits_within_kth_distance(
                &base,
                &[0.0],
                DistanceMetric::Euclidean,
                [0, 1].into_iter(),
                returned.iter().copied(),
                k,
            )
        };
        assert_eq!(near(&[0, 2], 2)?, 2);
        assert_eq!(near(&[0, 3], 2)?, 1);
        // A copy that differs in the last place of an f32 is a copy; one that
        // differs by far more is not.
        let moved = |by: f32| {
            hits_within_kth_distance(
                &[vec![0.0], vec![1.0], vec![1.0 + by]],
                &[0.0],
                DistanceMetric::Euclidean,
                [0, 1].into_iter(),
                [0, 2].into_iter(),
                2,
            )
        };
        assert_eq!(moved(f32::EPSILON)?, 2);
        assert_eq!(moved(1e-3)?, 1);
        // One row returned twice is one row, and only the first k count.
        assert_eq!(near(&[2, 2], 2)?, 1);
        assert_eq!(near(&[3, 0, 1], 2)?, 1);
        Ok(())
    }

    #[test]
    fn accumulator_recall_counts_hits_in_the_top_k() -> Result<()> {
        let hit = |id: &str| MeasuredHit {
            id: id.to_string(),
            metadata: HashMap::new(),
        };
        let measured = MeasuredSearch {
            hits: vec![hit("v1"), hit("v9"), hit("v2")],
            elapsed_us: 10,
            snapshot: IoTraceSnapshot::default(),
            cascades: 0,
        };
        let truth: HashSet<String> = ["v1", "v2", "v3"].map(String::from).into();
        let rows: HashMap<&str, usize> = [("v1", 0), ("v2", 1), ("v3", 2)].into_iter().collect();
        let mut accumulator = CellAccumulator::new();
        // top-2 is `v1` (a true neighbour) and `v9` (not one): 1 of 2.
        accumulator.record(&measured, &truth, 2, None, &rows);
        assert_eq!(accumulator.recall_at_k(), 0.5);
        assert_eq!(accumulator.queries(), 1);
        assert_eq!(accumulator.filter_violations(), 0);
        // A hit outside the filter is a violation even when it is a true neighbour.
        let only_v9 = |hit: &MeasuredHit| hit.id != "v1";
        accumulator.record(&measured, &truth, 2, Some(&only_v9), &rows);
        assert_eq!(accumulator.filter_violations(), 1);
        // A snapshot with no vector access reports the route `none`.
        assert_eq!(accumulator.route_counts().get("none"), Some(&2));
        let cell = accumulator.into_cell(CellHeader::default());
        assert_eq!(cell.recall_at_k, 0.5);
        assert!(cell.tier_bytes_per_query.is_empty());
        assert!(cell.to_json_line()?.starts_with("IO_COST_JSON {"));
        Ok(())
    }

    /// A corpus of two rows, `v1` and `v2`, both true neighbours of the query.
    fn two_rows_both_neighbours() -> (HashSet<String>, HashMap<&'static str, usize>) {
        (
            ["v1", "v2"].map(String::from).into(),
            [("v1", 0), ("v2", 1)].into_iter().collect(),
        )
    }

    /// The out-of-corpus counter, with its control: every leg asserts it is
    /// zero, which says nothing if nothing can make it non-zero.
    #[test]
    fn a_hit_that_is_not_a_row_of_the_corpus_is_counted_in_the_top_k() {
        let hit = |id: &str| MeasuredHit {
            id: id.to_string(),
            metadata: HashMap::new(),
        };
        let measured = MeasuredSearch {
            hits: vec![hit("v1"), hit("ghost"), hit("v2"), hit("ghost again")],
            elapsed_us: 10,
            snapshot: IoTraceSnapshot::default(),
            cascades: 0,
        };
        let (truth, rows) = two_rows_both_neighbours();
        let mut accumulator = CellAccumulator::new();
        // top-3 holds one id that is not a row.
        accumulator.record(&measured, &truth, 3, None, &rows);
        assert_eq!(accumulator.hits_outside_corpus(), 1);
        // top-4 holds a second, and the first is counted again for this query.
        accumulator.record(&measured, &truth, 4, None, &rows);
        assert_eq!(accumulator.hits_outside_corpus(), 3);
        // Against a corpus that has every id: nothing outside, recall untouched.
        let every_row: HashMap<&str, usize> = [("v1", 0), ("v2", 1), ("ghost", 2)]
            .into_iter()
            .chain([("ghost again", 3)])
            .collect();
        let mut accumulator = CellAccumulator::new();
        accumulator.record(&measured, &truth, 4, None, &every_row);
        assert_eq!(accumulator.hits_outside_corpus(), 0);
        assert_eq!(accumulator.recall_at_k(), 0.5);
    }

    /// The route rubric's second half, with its control: the engine calls a
    /// search `ann` when one segment's cascade answered, so the query with the
    /// fewest cascades decides whether every segment took it.
    #[test]
    fn one_query_with_a_segment_scanned_another_way_lowers_the_fewest_cascades() {
        let served = |cascades| MeasuredSearch {
            hits: Vec::new(),
            elapsed_us: 0,
            snapshot: IoTraceSnapshot::default(),
            cascades,
        };
        let (truth, rows) = (HashSet::new(), HashMap::new());
        let mut accumulator = CellAccumulator::new();
        assert_eq!(accumulator.fewest_cascades(), 0);
        for (cascades, fewest) in [(9, 9), (8, 8), (9, 8)] {
            accumulator.record(&served(cascades), &truth, 10, None, &rows);
            assert_eq!(accumulator.fewest_cascades(), fewest);
        }
    }

    /// Recall counts neighbours found, not rows returned.
    #[test]
    fn a_neighbour_returned_twice_counts_once() {
        let hit = || MeasuredHit {
            id: "v1".to_string(),
            metadata: HashMap::new(),
        };
        let measured = MeasuredSearch {
            hits: vec![hit(), hit()],
            elapsed_us: 0,
            snapshot: IoTraceSnapshot::default(),
            cascades: 1,
        };
        let (truth, rows) = two_rows_both_neighbours();
        let mut accumulator = CellAccumulator::new();
        accumulator.record(&measured, &truth, 2, None, &rows);
        assert_eq!(accumulator.recall_at_k(), 0.5);
    }

    /// The survivor-cache precondition refuses the state it was not asked for,
    /// whatever this process's gate says.
    #[test]
    fn the_survivor_cache_precondition_refuses_the_other_state() {
        let armed = survivor_cache_armed();
        assert!(require_survivor_cache(armed).is_ok());
        let refused = require_survivor_cache(!armed).unwrap_err().to_string();
        assert!(
            refused.starts_with("this leg needs the engine's survivor range cache"),
            "{refused}"
        );
    }

    #[test]
    fn stage1_l2_score_on_the_whole_code_is_the_codec_estimator() -> Result<()> {
        use proximadb_codec::functions::rabitq::{encode, fit_params, rotate_query};
        use proximadb_codec::functions::rotation::Rotation;
        let base = [vec![0.25, -1.0, 3.5, -0.125], vec![2.0, 2.0, -2.0, 1.0]];
        let refs: Vec<&[f32]> = base.iter().map(Vec::as_slice).collect();
        let seed = proximadb_block_format::coalesced_rabitq::RABITQ_SEED_BASE
            ^ proximadb_block_format::col_id::EMBED_BASE as u64;
        let params = fit_params(&refs, 4, seed);
        let rotation = Rotation::build(4, seed)?;
        let query = [1.0f32, 0.5, -0.25, 2.0];
        let q = rotate_query(&query, &params, &rotation)?;
        for vector in &base {
            let code = encode(vector, &params, &rotation);
            // The two estimators sum in a different order, so compare relatively.
            let ours = rabitq_stage1_l2_score(&code, &q, 4);
            let codec = code.l2_rank_score(&q);
            assert!((ours - codec).abs() <= 1e-4 * codec.abs().max(1.0));
            // A prefix reads a prefix and nothing else: the eighth of a 4-d code
            // is its first coordinate alone.
            let first = if code.bits[0] & 1 != 0 { 1.0 } else { -1.0 } * q[0];
            let expected = first * 0.5 * code.inv_factor;
            assert!((rabitq_prefix_ip(&code, &q, 1) - expected).abs() <= 1e-6);
        }
        Ok(())
    }

    #[test]
    fn survivors_per_segment_follows_the_engine() {
        // The engine's pool function reads its override gates, so these literals assume
        // they are unset (they are, in CI's unit lane). Exporting
        // PROXIMADB_PAX_RABITQ_POOL into the test environment is meant to break this
        // test, not to be silently ignored.
        // Unfiltered: the formula for the segment's rows, at least top_k.
        assert_eq!(survivors_per_segment(10, 20_000, None), 1000);
        assert_eq!(survivors_per_segment(10, 111_112, None), 1112);
        // ...and a top-k near the segment's rows keeps them all.
        assert_eq!(survivors_per_segment(5_000, 20_000, None), 20_000);
        // Filtered: sized from the admitted rows and capped by them, so a
        // selective filter keeps every admitted row instead of the floor.
        assert_eq!(survivors_per_segment(10, 10_000, Some(100)), 100);
        assert_eq!(survivors_per_segment(10, 20_000, Some(200)), 200);
        assert_eq!(survivors_per_segment(10, 111_112, Some(1_112)), 1000);
        assert_eq!(survivors_per_segment(10, 20_000, Some(2_500)), 1000);
    }

    #[test]
    fn probe_shortlist_sizes_end_at_the_engine_default() {
        // Same precondition as the test above: the pool gates are unset.
        // 100k rows land in five segments of 1,000 survivors: 5,000 in all.
        assert_eq!(
            probe_shortlist_sizes(10, 100_000),
            vec![100, 500, 1000, 5000]
        );
        // 1M rows land in nine segments of 1,112.
        assert_eq!(
            probe_shortlist_sizes(10, 1_000_000),
            vec![100, 500, 1000, 10_008]
        );
        // Never below top_k, never above the corpus, deduplicated.
        assert_eq!(probe_shortlist_sizes(600, 1_000), vec![1000]);
    }

    #[test]
    fn an_unconfigured_or_missing_corpus_is_a_skip() -> Result<()> {
        assert!(matches!(Corpus::sift(None, 10, 10, None), Ok(None)));
        let missing = std::path::Path::new("/nonexistent/quant-matrix");
        assert!(matches!(
            Corpus::sift(Some(missing), 10, 10, None),
            Ok(None)
        ));
        Ok(())
    }

    /// Through the real dispatch, on a collection that names a short shortlist:
    /// a cosine corpus whose vectors share a direction keeps its neighbours in
    /// it.
    #[tokio::test]
    async fn cosine_neighbours_survive_a_short_shortlist_when_the_corpus_shares_a_direction()
    -> Result<()> {
        use crate::proto::proximadb_v1::IndexPolicy;
        const DIM: usize = 128;
        const ROWS: usize = 4_000;
        const QUERIES: usize = 30;
        // A hash of the row and the coordinate: consecutive rows are not
        // neighbours by construction.
        let value = |row: usize, coordinate: usize| -> f32 {
            let hashed =
                ((row as f64) * 12.9898 + (coordinate as f64) * 78.233).sin() * 43_758.5453;
            ((hashed - hashed.trunc()) * 2.0 - 1.0) as f32
        };
        // A unit vector: a common direction and a private one of 0.65 times its
        // length, which leaves the mean of the corpus 0.84 long.
        let vector = |row: usize| -> Vec<f32> {
            let v: Vec<f32> = (0..DIM)
                .map(|coordinate| value(0, coordinate) + 0.65 * value(row + 1, coordinate))
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / norm).collect()
        };
        let corpus = Corpus {
            name: "shared-direction".into(),
            base: (0..ROWS).map(vector).collect(),
            ids: (0..ROWS).map(|row| format!("v{row}")).collect(),
            queries: (ROWS..ROWS + QUERIES).map(vector).collect(),
            ..Default::default()
        };
        let metric = DistanceMetric::Cosine;
        let truth = corpus.ground_truth(10, metric)?;
        let dir = tempfile::TempDir::new()?;
        let mut flushed = corpus
            .flush(metric, format!("file://{}", dir.path().display()), 20_000)
            .await?;
        // Ten survivors per neighbour.
        flushed
            .collection
            .config
            .as_mut()
            .context("a flushed collection has a config")?
            .index_policy = Some(IndexPolicy {
            shortlist_multiplier: 10,
            ..Default::default()
        });
        let warm = measure_warm(&flushed, &corpus, &truth, 10, metric).await?;
        eprintln!(
            "cosine through the dispatch: recall@10 {}",
            warm.recall_at_k()
        );
        assert!(
            warm.fewest_cascades() >= 1,
            "no segment took the cascade: {} cascades at fewest",
            warm.fewest_cascades()
        );
        assert!(
            warm.recall_at_k() >= 0.88,
            "cosine recall@10 on a collection that names ten survivors per neighbour, \
             {ROWS} rows: {}",
            warm.recall_at_k()
        );
        Ok(())
    }
}
