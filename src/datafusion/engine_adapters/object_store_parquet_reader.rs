//! Parquet-over-object_store TableProvider for the warehouse base tier.
//!
//! This is the DataFusion read leaf for Parquet/Iceberg publications. It uses
//! `IcebergObjectStoreBridge` for base-prefix discovery and Parquet's
//! `ParquetObjectReader` for range-based footer and row-group reads.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use arrow_schema::{Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::arrow::array::{
    Array, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeStringArray, StringArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::catalog::Session;
use datafusion::common::Statistics;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::prelude::SessionContext;
use futures::StreamExt;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::path::Path;
use parquet::arrow::ProjectionMask;
// arrow-rs 59.2 deprecated ParquetObjectReader (wants direct AsyncFileReader impls,
// apache/arrow-rs#10308). Contained here; the migration is a tracked follow-up.
use parquet::arrow::arrow_reader::ArrowReaderOptions;
#[allow(deprecated)]
use parquet::arrow::async_reader::{ParquetObjectReader, ParquetRecordBatchStreamBuilder};
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::PageIndexPolicy;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::statistics::Statistics as ParquetStatistics;
use proximadb_bloom::{BloomFilterBuilder, BloomFilterStrategy, CoreBloomFilterConfig};
use proximadb_iceberg_engine::IcebergObjectStoreBridge;
use proximadb_iceberg_engine::deletion_vector::PositionDeletes;
use proximadb_object_store::{
    ParquetDetect, has_parquet_extension, verify_parquet_footer_magic_bytes,
};
use proximadb_storage_common::format_splits::{
    ColumnBounds, FileSplit, ScalarPredicate, ScalarValue, SplitStatistics, SplitType,
};
use proximadb_storage_common::object_store_bridge::ObjectStoreBridge;
use proximadb_storage_common::parquet_page_prune::page_row_selection;

use super::super::physical_filter_translate::df_scalar_value;
use super::super::proxima_scan_exec::{ProximaScanExec, SplitReader};
use super::super::proxima_table_provider::EngineType;
use super::super::schema_inference::{
    df_stats_value_bounds_enabled, project_statistics, statistics_from_splits,
};
use super::manifest_plan_cache::{
    CachedSnapshot, FileManifestStats, ManifestPlanCache, manifest_cache_enabled,
    manifest_prune_enabled, statistics_from_manifest_files,
};
use crate::observability::object_store_trace::TracingObjectStore;

/// True iff `proj` selects every column in ascending order — a no-op projection
/// where pushing a mask (and reordering) buys nothing, so the reader reads all.
fn is_identity(proj: &[usize]) -> bool {
    proj.iter().enumerate().all(|(i, &c)| i == c)
}

fn project_schema(full: &SchemaRef, projection: Option<&[usize]>) -> SchemaRef {
    match projection {
        Some(proj) => {
            let fields: Vec<_> = proj
                .iter()
                .filter_map(|&i| full.fields().get(i))
                .map(|f| f.as_ref().clone())
                .collect();
            Arc::new(Schema::new(fields))
        }
        None => full.clone(),
    }
}

/// Footer prefetch size (bytes). Without a hint the parquet reader pulls a
/// whole-file suffix to find the footer on a small object — measured ~116 MB
/// "open" I/O per query at 1M ClickBench (TD-OLAP-4). 512 KiB covers a
/// wide-table (105-column) footer in one ranged read; a larger real footer just
/// costs one extra ranged read (rare). Overridable via
/// `PROXIMADB_PARQUET_FOOTER_HINT_KB` for tuning at very wide/large scales.
fn footer_size_hint() -> usize {
    std::env::var("PROXIMADB_PARQUET_FOOTER_HINT_KB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&kb| kb > 0)
        .map(|kb| kb * 1024)
        .unwrap_or(512 * 1024)
}

// arrow-rs 59.2 deprecated ParquetObjectReader (wants direct AsyncFileReader impls,
// apache/arrow-rs#10308). Contained here; the migration is a tracked follow-up.
#[allow(deprecated)]
fn parquet_reader(
    store: Arc<dyn ObjectStore>,
    path: Path,
    file_size: Option<u64>,
) -> ParquetObjectReader {
    let reader = ParquetObjectReader::new(store, path).with_footer_size_hint(footer_size_hint());
    match file_size {
        Some(size) => reader.with_file_size(size),
        None => reader,
    }
}

fn df_err(context: &str, err: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Execution(format!("{context}: {err}"))
}

/// Optional fail-closed magic-byte gate (`PROXIMADB_PARQUET_MAGIC_VERIFY=1`,
/// default OFF). Uses the FOOTER magic (last 4 bytes) — a parquet file ends
/// with the same `PAR1` it opens with, and this gate runs right after the
/// `head` the open performs anyway, so when enabled the probe is the only
/// extra GET. Default behavior is unchanged: extension evidence alone
/// dispatches the open.
async fn verify_parquet_magic_if_enabled(
    store: &dyn ObjectStore,
    path: &Path,
    size: u64,
    location: &str,
) -> DFResult<()> {
    if !ParquetDetect::from_env().verifies_magic_bytes() {
        return Ok(());
    }
    if !verify_parquet_footer_magic_bytes(store, path, size)
        .await
        .map_err(|e| df_err(&format!("parquet footer magic probe {path}"), e))?
    {
        return Err(df_err(
            "parquet magic verify",
            format!("{location} lacks the trailing PAR1 footer magic — not a parquet object"),
        ));
    }
    Ok(())
}

/// Build the per-query traced object store for `location` WITHOUT any discovery
/// I/O (no LIST/HEAD/footer). Used on a table-OPEN cache hit: the store must be
/// re-created per query because [`TracingObjectStore::wrap`] captures the
/// io-trace handle at construction, so a shared/cached store would misattribute
/// later queries' `bytes_read`. Mirrors the store creation inside
/// `open_direct_object` / `open_bridge_base`.
fn build_traced_store(location: &str) -> DFResult<Arc<dyn ObjectStore>> {
    if has_parquet_extension(location) {
        // Same resolution contract as `open_direct_object` (shared factory,
        // env-forwarded) so a cache hit builds the SAME store the miss built.
        // NOTE: deliberately NO magic-byte probe here — this path is
        // contractually zero-discovery-I/O (see doc above); verification
        // happens once, on the open (`open_direct_object`) path.
        let (store, _path) = proximadb_object_store::store_for_url(location)
            .map_err(|e| df_err(&format!("object-store url {location}"), e))?;
        let store: Arc<dyn ObjectStore> = TracingObjectStore::wrap(store);
        Ok(store)
    } else {
        let bridge = IcebergObjectStoreBridge::from_url(location)
            .map_err(|e| df_err(&format!("object-store bridge({location})"), e))?;
        Ok(TracingObjectStore::wrap(bridge.inner_store()))
    }
}

/// Runtime-filter (TD-OLAP-3) bloom semi-join gate. Default **ON** (ADR-056
/// MVP-1, 2026-07-08): measured 30–57% `bytes_read` reduction on TPC-DS star
/// joins where the fact table has no direct predicate and is reached only via
/// the dimension (evidence v5/v6 in the TD-OLAP-3 ledger). Correctness-neutral:
/// the bloom has no false negatives (a matching split key always reads present;
/// the `FilterExec` above re-checks exactly), so promotion is gated only on the
/// qa-gate `bytes_read` ratchet — a regression fails CI. Opt out with
/// `PROXIMADB_DF_BLOOM_SEMIJOIN=0`. `min_keys` is the in-list cardinality above
/// which min/max zone-maps collapse (a fact probe against thousands of
/// dimension keys) and reading a split's key column to bloom-test it pays for
/// itself (`PROXIMADB_DF_BLOOM_SEMIJOIN_MIN_KEYS`, default 256).
#[derive(Clone, Copy, Debug)]
struct SemijoinConfig {
    enabled: bool,
    min_keys: usize,
}

impl SemijoinConfig {
    const DEFAULT_MIN_KEYS: usize = 256;

    fn from_env() -> Self {
        let enabled = std::env::var("PROXIMADB_DF_BLOOM_SEMIJOIN")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let min_keys = std::env::var("PROXIMADB_DF_BLOOM_SEMIJOIN_MIN_KEYS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(Self::DEFAULT_MIN_KEYS);
        Self { enabled, min_keys }
    }
}

/// Parquet spec-structure pruning switches (both default ON; files without the
/// structure simply prune nothing; kill-switches per ENV_GATE_REGISTRY rule 3):
///
/// * page-index (`ColumnIndex`/`OffsetIndex`) row selection inside each
///   surviving row group, for static WHERE predicates and resolved join runtime
///   filters alike — off with `PROXIMADB_PARQUET_READ_PAGE_PRUNE_DISABLE=1`.
/// * persisted SBBF Bloom probes for equality / IN predicates of any size when
///   min/max cannot decide — off with `PROXIMADB_PARQUET_READ_BLOOM_DISABLE=1`
///   (the large-IN semi-join path keeps its own gate, `PROXIMADB_DF_BLOOM_SEMIJOIN`).
#[derive(Clone, Copy, Debug)]
struct SpecPruneConfig {
    page_prune: bool,
    bloom_read: bool,
}

impl SpecPruneConfig {
    fn from_env() -> Self {
        let disabled = |name: &str| {
            std::env::var(name).is_ok_and(|v| {
                v == "1"
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case("on")
                    || v.eq_ignore_ascii_case("yes")
            })
        };
        Self {
            page_prune: !disabled("PROXIMADB_PARQUET_READ_PAGE_PRUNE_DISABLE"),
            bloom_read: !disabled("PROXIMADB_PARQUET_READ_BLOOM_DISABLE"),
        }
    }
}

/// Conjunctive `(column, predicate)` pairs from pushed-down WHERE filters —
/// the engine-neutral vocabulary page-index pruning evaluates. OR trees and
/// unrecognized shapes contribute nothing (conservative).
fn conjunctive_predicates(filters: &[Expr]) -> Vec<(String, ScalarPredicate)> {
    fn walk(expr: &Expr, out: &mut Vec<(String, ScalarPredicate)>) {
        match expr {
            Expr::BinaryExpr(binary) if binary.op == Operator::And => {
                walk(&binary.left, out);
                walk(&binary.right, out);
            }
            Expr::BinaryExpr(binary) => {
                if let Some(pair) = comparison_predicate(&binary.left, binary.op, &binary.right) {
                    out.push(pair);
                }
            }
            Expr::InList(list) if !list.negated => {
                if let Some(column) = column_name(&list.expr) {
                    let values: Vec<ScalarValue> =
                        list.list.iter().filter_map(literal_value).collect();
                    if values.len() == list.list.len() && !values.is_empty() {
                        out.push((column, ScalarPredicate::In(values)));
                    }
                }
            }
            Expr::Between(between) if !between.negated => {
                if let (Some(column), Some(low), Some(high)) = (
                    column_name(&between.expr),
                    literal_value(&between.low),
                    literal_value(&between.high),
                ) {
                    out.push((column, ScalarPredicate::Between(low, high)));
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for filter in filters {
        walk(filter, &mut out);
    }
    out
}

/// Positive point probes — `col = literal` and `col IN (literals)` reachable
/// through AND/OR — that a persisted SBBF can answer. Duplicates are harmless.
fn collect_point_probes(expr: &Expr, out: &mut Vec<(String, Vec<ScalarValue>)>) {
    match expr {
        Expr::BinaryExpr(binary) if matches!(binary.op, Operator::And | Operator::Or) => {
            collect_point_probes(&binary.left, out);
            collect_point_probes(&binary.right, out);
        }
        Expr::BinaryExpr(binary) if binary.op == Operator::Eq => {
            if let Some((column, ScalarPredicate::Equal(value))) =
                comparison_predicate(&binary.left, binary.op, &binary.right)
            {
                out.push((column, vec![value]));
            }
        }
        Expr::InList(list) if !list.negated => {
            if let Some(column) = column_name(&list.expr) {
                let values: Vec<ScalarValue> = list.list.iter().filter_map(literal_value).collect();
                if values.len() == list.list.len() && !values.is_empty() {
                    out.push((column, values));
                }
            }
        }
        _ => {}
    }
}

/// Canonical key family a split's keys were encoded with. Stored so the in-list
/// bloom encodes its values into the *same* byte layout — a cross-family
/// encoding mismatch must never silently drop a matching key (a false-negative
/// prune = wrong results), so on mismatch [`bloom_prunes_split`] declines to
/// prune rather than guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyFamily {
    Int,
    Float,
    Str,
    Bool,
}

/// The distinct join-key values of one split (row group), encoded into the
/// canonical byte layout of the column's [`KeyFamily`]. Built lazily from a
/// projected read of just that column and cached per (file, row-group, column).
///
/// Semi-join direction (load-bearing): the bloom is built over the *in-list*
/// (dimension) keys and each *split* key is tested against it — not the reverse.
/// Testing thousands of in-list keys against a per-split bloom collapses to
/// "never prune" (≈`fpr` false positives per split keep it, and the target case
/// is thousands of keys); testing a split's bounded key set against a low-`fpr`
/// in-list bloom prunes reliably (`P(prune | disjoint) = (1-fpr)^K`). Both
/// directions are false-negative-free; only this one actually prunes.
#[derive(Clone, Debug)]
struct SplitKeys {
    family: KeyFamily,
    keys: Vec<Vec<u8>>,
}

/// A bloom over the probe-side in-list (dimension) keys for one column, plus the
/// key family its values were encoded with. Built once per query.
struct InlistBloom {
    family: KeyFamily,
    filter: Box<dyn BloomFilterStrategy>,
}

/// Native Parquet row-group bloom filter for one join-key column.
#[derive(Debug)]
struct RowGroupBloom {
    /// Arrow type of the column — selects the Parquet *physical* encoding the
    /// SBBF hashed (see [`sbbf_probe_bytes`]).
    data_type: DataType,
    filter: Sbbf,
}

/// Cap on distinct keys cached per split. Above it a split is not bloom-pruned
/// (cached as `None`): the memory no longer pays off and a very large key set
/// prunes with low probability anyway. min/max zone-maps still apply.
const MAX_SPLIT_DISTINCT_KEYS: usize = 1_000_000;

/// Bits per key for the in-list bloom → ≈6.6e-5 false-positive rate
/// (`0.6185^20`), low enough that testing a split's key set against it prunes
/// reliably rather than being defeated by a single false positive.
const INLIST_BLOOM_BITS_PER_KEY: u32 = 20;

/// Lazily-built per-split key sets, keyed by (file_path, row_group_index,
/// column). `None` records an attempted-but-unavailable build (error, nested
/// type, or over the distinct-key cap) so pruning falls back to min/max without
/// retrying.
type SplitKeyCache = HashMap<(String, usize, String), Option<Arc<SplitKeys>>>;

/// Lazily-read native Parquet row-group bloom filters keyed by
/// (file_path, row_group_index, column). `None` records an absent/unreadable
/// bloom filter and allows the older key-column fallback.
type RowGroupBloomCache = HashMap<(String, usize, String), Option<Arc<RowGroupBloom>>>;

/// Read-only view handed to the (synchronous) split-pruning pass once the async
/// prefetch has populated the split-key cache: the per-column in-list blooms
/// built from this query's predicates, plus the cached split key sets.
struct BloomPruneView<'a> {
    min_keys: usize,
    /// Probe persisted SBBFs for equality / IN of any size (`SpecPruneConfig`).
    point_bloom: bool,
    inlist_blooms: &'a HashMap<String, InlistBloom>,
    row_group_blooms: &'a RowGroupBloomCache,
    split_keys: &'a SplitKeyCache,
}

/// Map an Arrow key-column type to the canonical bloom key family, or `None`
/// for unsupported/nested types (the bloom is then skipped, min/max is used).
fn column_key_family(dt: &DataType) -> Option<KeyFamily> {
    match dt {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => Some(KeyFamily::Int),
        DataType::Float32 | DataType::Float64 => Some(KeyFamily::Float),
        DataType::Utf8 | DataType::LargeUtf8 => Some(KeyFamily::Str),
        DataType::Boolean => Some(KeyFamily::Bool),
        _ => None,
    }
}

/// Canonical key bytes for a build-side (split column) value at `row`, or
/// `None` for null / unsupported types. Integers widen to `i64` LE and floats
/// to `f64` LE so the encoding is stable across Arrow's fixed-width variants
/// and matches [`probe_key_bytes`].
fn array_key_bytes(array: &dyn Array, row: usize) -> Option<Vec<u8>> {
    if array.is_null(row) {
        return None;
    }
    let any = array.as_any();
    let i64_le = |v: i64| v.to_le_bytes().to_vec();
    let f64_le = |v: f64| v.to_le_bytes().to_vec();
    match array.data_type() {
        DataType::Int8 => any
            .downcast_ref::<Int8Array>()
            .map(|a| i64_le(a.value(row) as i64)),
        DataType::Int16 => any
            .downcast_ref::<Int16Array>()
            .map(|a| i64_le(a.value(row) as i64)),
        DataType::Int32 => any
            .downcast_ref::<Int32Array>()
            .map(|a| i64_le(a.value(row) as i64)),
        DataType::Int64 => any
            .downcast_ref::<Int64Array>()
            .map(|a| i64_le(a.value(row))),
        DataType::UInt8 => any
            .downcast_ref::<UInt8Array>()
            .map(|a| i64_le(a.value(row) as i64)),
        DataType::UInt16 => any
            .downcast_ref::<UInt16Array>()
            .map(|a| i64_le(a.value(row) as i64)),
        DataType::UInt32 => any
            .downcast_ref::<UInt32Array>()
            .map(|a| i64_le(a.value(row) as i64)),
        DataType::UInt64 => any
            .downcast_ref::<UInt64Array>()
            .map(|a| i64_le(a.value(row) as i64)),
        DataType::Float32 => any
            .downcast_ref::<Float32Array>()
            .map(|a| f64_le(a.value(row) as f64)),
        DataType::Float64 => any
            .downcast_ref::<Float64Array>()
            .map(|a| f64_le(a.value(row))),
        DataType::Utf8 => any
            .downcast_ref::<StringArray>()
            .map(|a| a.value(row).as_bytes().to_vec()),
        DataType::LargeUtf8 => any
            .downcast_ref::<LargeStringArray>()
            .map(|a| a.value(row).as_bytes().to_vec()),
        DataType::Boolean => any
            .downcast_ref::<BooleanArray>()
            .map(|a| vec![a.value(row) as u8]),
        _ => None,
    }
}

/// Canonical key bytes for a probe-side (in-list) value, encoded into the split
/// bloom's key family. Returns `None` when the value cannot be encoded into
/// that family — the caller then treats the value as *possibly present* (no
/// prune), never a false negative.
fn probe_key_bytes(family: KeyFamily, value: &ScalarValue) -> Option<Vec<u8>> {
    match (family, value) {
        (KeyFamily::Int, ScalarValue::Int64(i)) => Some(i.to_le_bytes().to_vec()),
        (KeyFamily::Float, ScalarValue::Float64(f)) => Some(f.to_le_bytes().to_vec()),
        // Int literal against a float key: SQL compares 5 == 5.0, so widen to
        // the column's f64 layout rather than miss the match.
        (KeyFamily::Float, ScalarValue::Int64(i)) => Some((*i as f64).to_le_bytes().to_vec()),
        (KeyFamily::Str, ScalarValue::String(s)) => Some(s.as_bytes().to_vec()),
        (KeyFamily::Bool, ScalarValue::Bool(b)) => Some(vec![*b as u8]),
        _ => None,
    }
}

/// Bytes a spec SBBF hashed for `value` in a column of Arrow type `dt`: the
/// Parquet spec hashes the *plain-encoded physical value* with XXH64 — 4-byte
/// LE for INT32-backed types (8/16/32-bit ints, unsigned ≤32-bit reinterpreted,
/// DATE), 8-byte LE for INT64-backed types, raw bytes for BYTE_ARRAY. Probing an
/// INT32 column with widened 8-byte keys would miss every value and wrongly
/// prune, so this must follow the physical type, unlike [`probe_key_bytes`].
/// Floats (±0 / NaN ambiguity), booleans, and out-of-range literals decline
/// (`None` → the split is kept).
fn sbbf_probe_bytes(dt: &DataType, value: &ScalarValue) -> Option<Vec<u8>> {
    match (dt, value) {
        (DataType::Int8, ScalarValue::Int64(i)) => i8::try_from(*i)
            .ok()
            .map(|v| (v as i32).to_le_bytes().to_vec()),
        (DataType::Int16, ScalarValue::Int64(i)) => i16::try_from(*i)
            .ok()
            .map(|v| (v as i32).to_le_bytes().to_vec()),
        (DataType::Int32 | DataType::Date32, ScalarValue::Int64(i)) => {
            i32::try_from(*i).ok().map(|v| v.to_le_bytes().to_vec())
        }
        (DataType::UInt8, ScalarValue::Int64(i)) => u8::try_from(*i)
            .ok()
            .map(|v| (v as i32).to_le_bytes().to_vec()),
        (DataType::UInt16, ScalarValue::Int64(i)) => u16::try_from(*i)
            .ok()
            .map(|v| (v as i32).to_le_bytes().to_vec()),
        (DataType::UInt32, ScalarValue::Int64(i)) => {
            u32::try_from(*i).ok().map(|v| v.to_le_bytes().to_vec())
        }
        (DataType::Int64 | DataType::Date64, ScalarValue::Int64(i)) => {
            Some(i.to_le_bytes().to_vec())
        }
        (DataType::UInt64, ScalarValue::Int64(i)) => {
            u64::try_from(*i).ok().map(|v| v.to_le_bytes().to_vec())
        }
        (DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View, ScalarValue::String(s)) => {
            Some(s.as_bytes().to_vec())
        }
        _ => None,
    }
}

/// Build a bloom over the probe-side in-list `values` for a column of the given
/// key `family`, sized for a low false-positive rate so split-key testing prunes
/// reliably. Values that cannot be encoded into the family are skipped (they
/// cannot match a key of that family anyway).
fn build_inlist_bloom(family: KeyFamily, values: &[ScalarValue]) -> InlistBloom {
    let config = CoreBloomFilterConfig {
        bits_per_key: INLIST_BLOOM_BITS_PER_KEY,
        expected_items: values.len().max(1),
        ..Default::default()
    };
    let mut builder = BloomFilterBuilder::new(config);
    for value in values {
        if let Some(bytes) = probe_key_bytes(family, value) {
            builder.add(&bytes);
        }
    }
    InlistBloom {
        family,
        filter: builder.build(),
    }
}

/// Prune a split iff *none* of its distinct keys can be in the probe-side
/// in-list — i.e. every split key misses the in-list bloom. The bloom has no
/// false negatives, so a split key that really is in the in-list always reports
/// `might_contain == true` and the split is kept (never a false-negative prune);
/// a false positive merely keeps a split the hash join then filters exactly.
fn bloom_prunes_split(inlist: &InlistBloom, split_keys: &SplitKeys) -> bool {
    // Families must match (both derive from the same column type); if not, stay
    // conservative and do not prune.
    if inlist.family != split_keys.family || split_keys.keys.is_empty() {
        return false;
    }
    split_keys
        .keys
        .iter()
        .all(|k| !inlist.filter.might_contain(k))
}

/// Prune using a native Parquet row-group bloom iff every probe-side in-list
/// key is definitely absent from the split's persisted key bloom. This is
/// false-negative-free: an unsupported value or a bloom hit keeps the split.
fn parquet_bloom_prunes_split(row_group_bloom: &RowGroupBloom, values: &[ScalarValue]) -> bool {
    let mut checked_any = false;
    for value in values {
        let Some(bytes) = sbbf_probe_bytes(&row_group_bloom.data_type, value) else {
            return false;
        };
        checked_any = true;
        if row_group_bloom.filter.check(&bytes) {
            return false;
        }
    }
    checked_any
}

fn row_group_index(split: &FileSplit) -> Option<usize> {
    match &split.split_type {
        SplitType::RowGroup {
            row_group_index, ..
        } => Some(*row_group_index),
        _ => None,
    }
}

/// Collect positive in-lists whose cardinality is at/above the semi-join
/// threshold, as (column, literal values) — the candidates for a per-split
/// bloom prefilter.
fn collect_semijoin_inlists(
    expr: &Expr,
    min_keys: usize,
    out: &mut Vec<(String, Vec<ScalarValue>)>,
) {
    match expr {
        Expr::BinaryExpr(binary) if matches!(binary.op, Operator::And | Operator::Or) => {
            collect_semijoin_inlists(&binary.left, min_keys, out);
            collect_semijoin_inlists(&binary.right, min_keys, out);
        }
        Expr::InList(list) if !list.negated && list.list.len() >= min_keys => {
            if let Some(column) = column_name(&list.expr) {
                let values = list
                    .list
                    .iter()
                    .filter_map(literal_value)
                    .collect::<Vec<_>>();
                if !values.is_empty() {
                    out.push((column, values));
                }
            }
        }
        _ => {}
    }
}

/// Reads a selected Parquet row group through object_store range requests.
#[derive(Debug)]
pub struct ObjectStoreParquetSplitReader {
    schema: SchemaRef,
    store: Arc<dyn ObjectStore>,
    file_sizes: HashMap<String, u64>,
    /// The snapshot's deletion vectors, keyed by the split's full file path.
    /// A split whose file appears here is read WITHOUT page pruning (page-level
    /// row elision would break the physical-position alignment the position
    /// filter needs) and every decoded batch is masked against the vector.
    deletions: HashMap<String, Arc<PositionDeletes>>,
    /// Conjunctive WHERE predicates pushed into this scan, evaluated against the
    /// page index of each row group read (empty = no page pruning).
    static_predicates: Vec<(String, ScalarPredicate)>,
    page_prune: bool,
}

#[async_trait]
impl SplitReader for ObjectStoreParquetSplitReader {
    async fn read_split(
        &self,
        split: &FileSplit,
        projection: Option<&[usize]>,
        batch_size: usize,
    ) -> DFResult<SendableRecordBatchStream> {
        self.read_split_with_predicates(split, projection, batch_size, &[])
            .await
    }

    /// Read one row group, decoding only the pages the page index cannot rule
    /// out under the static WHERE predicates plus `runtime` (resolved join
    /// runtime filters). Rows outside the selection are elided before decode;
    /// exact filtering still happens above the scan.
    async fn read_split_with_predicates(
        &self,
        split: &FileSplit,
        projection: Option<&[usize]>,
        batch_size: usize,
        runtime: &[(String, ScalarPredicate)],
    ) -> DFResult<SendableRecordBatchStream> {
        let row_group_index = match &split.split_type {
            SplitType::RowGroup {
                row_group_index, ..
            } => *row_group_index,
            other => {
                return Err(df_err(
                    "ObjectStoreParquetSplitReader expects RowGroup splits",
                    format!("{other:?}"),
                ));
            }
        };
        let path = Path::from(split.file_path.as_str());
        let file_size = self.file_sizes.get(&split.file_path).copied();
        let reader = parquet_reader(self.store.clone(), path, file_size);
        // Deletion-vector application (P2.4 slice 3b): this file's deleted
        // positions, decoded once at table open. When present, page pruning is
        // disabled for the split — eliding rows inside the Parquet reader would
        // break the physical-position alignment the position filter needs; the
        // exact predicate still filters above the scan.
        let deleted = self.deletions.get(&split.file_path).cloned();
        let predicates: Vec<(String, ScalarPredicate)> = if self.page_prune && deleted.is_none() {
            self.static_predicates
                .iter()
                .chain(runtime.iter())
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        // The page index sits just before the footer, so the footer-size hint
        // usually covers it — no extra dependent round-trip. `Optional`: files
        // written without one read exactly as before.
        let options = if predicates.is_empty() {
            ArrowReaderOptions::new()
        } else {
            ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional)
        };
        let mut builder = ParquetRecordBatchStreamBuilder::new_with_options(reader, options)
            .await
            .map_err(|e| df_err("parquet open", e))?;

        let out_schema = project_schema(&self.schema, projection);

        // Physical row offset of this row group within its file (0 for the
        // first): deletion-vector positions are FILE positions, not row-group
        // ones. Computed while the builder still owns its footer metadata.
        let deleted_base: Option<u64> = match &deleted {
            Some(_) => {
                let base: i64 = builder
                    .metadata()
                    .row_groups()
                    .iter()
                    .take(row_group_index)
                    .map(|g| g.num_rows())
                    .sum();
                u64::try_from(base).map(Some).map_err(|_| {
                    df_err(
                        "deletion vector",
                        format!("row offset underflow for {}", split.file_path),
                    )
                })?
            }
            None => None,
        };

        if !predicates.is_empty() {
            let file_schema = builder.schema().clone();
            let outcome = page_row_selection(
                builder.metadata(),
                &file_schema,
                row_group_index,
                &predicates,
            );
            crate::observability::io_trace::record_page_prune(
                outcome.pages_total,
                outcome.pages_pruned,
                outcome.rows_skipped,
            );
            if let Some(selection) = outcome.selection {
                if !selection.selects_any() {
                    return Ok(Box::pin(RecordBatchStreamAdapter::new(
                        out_schema,
                        futures::stream::empty(),
                    )));
                }
                builder = builder.with_row_selection(selection);
            }
        }

        // TRUE projection PUSHDOWN: fetch only the projected column chunks, not
        // all columns (TD-OLAP-4 co-design — a query touching 3 of 105 columns
        // was reading every column chunk, ~97% wasted bytes). The reader emits
        // the selected columns in ascending FILE order; `reorder` maps them back
        // to the requested projection order so the batch matches `out_schema`.
        // For a flat schema, root columns == leaf columns, so `roots` is exact.
        // Requested table columns resolved to THIS file's columns by name. A
        // published file may carry hidden system columns the planning schema
        // drops (`__proxima_oid`, P2.4 slice 2; see
        // `normalize_schema_for_planning`), so a read of every table column
        // still needs a mask, and the table's column `i` need not be the file's.
        let file_schema = builder.schema().clone();
        let requested: Vec<usize> = match projection {
            Some(proj) => proj.to_vec(),
            None => (0..self.schema.fields().len()).collect(),
        };
        let file_columns: Vec<usize> = requested
            .iter()
            .map(|&c| {
                let name = self.schema.field(c).name();
                file_schema.index_of(name).map_err(|_| {
                    df_err("projection", format!("column '{name}' is not in the file"))
                })
            })
            .collect::<DFResult<Vec<_>>>()?;
        let whole_file =
            file_columns.len() == file_schema.fields().len() && is_identity(&file_columns);
        let (builder, reorder) = if whole_file {
            // Every file column, in file order: no mask, no reorder.
            (builder, None)
        } else {
            let mask =
                ProjectionMask::roots(builder.parquet_schema(), file_columns.iter().copied());
            let mut file_order: Vec<usize> = file_columns.clone();
            file_order.sort_unstable();
            file_order.dedup();
            // Each requested column is in `file_order` by construction (it is
            // built from `file_columns`); map fallibly rather than panic.
            let reorder: Vec<usize> = file_columns
                .iter()
                .map(|c| {
                    file_order.iter().position(|x| x == c).ok_or_else(|| {
                        df_err("projection", "requested column missing from selected set")
                    })
                })
                .collect::<DFResult<Vec<_>>>()?;
            (builder.with_projection(mask), Some(reorder))
        };

        let mut stream = builder
            .with_row_groups(vec![row_group_index])
            .with_batch_size(batch_size)
            .build()
            .map_err(|e| df_err("parquet reader build", e))?;

        // Position filter state: the first physical row of the first decoded
        // batch is `deleted_base` (page pruning is off for deleted files, so
        // decoded rows map 1:1 onto physical positions in order).
        let mut next_position = deleted_base.unwrap_or(0);
        let mut batches = Vec::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.map_err(|e| df_err("parquet decode", e))?;
            let batch = match &reorder {
                Some(order) => {
                    let cols: Vec<_> = order.iter().map(|&i| batch.column(i).clone()).collect();
                    // `with_row_count` preserves the count for an EMPTY projection
                    // (e.g. `COUNT(*)`, which reads zero columns) — a 0-column
                    // batch is otherwise rejected without an explicit row count.
                    let opts = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
                    RecordBatch::try_new_with_options(out_schema.clone(), cols, &opts)
                        .map_err(|e| df_err("projection reorder", e))?
                }
                None => batch,
            };
            let batch = match &deleted {
                Some(deletes) => {
                    let start = next_position;
                    next_position = next_position
                        .checked_add(batch.num_rows() as u64)
                        .ok_or_else(|| {
                            df_err("deletion vector", "row position overflow mid-batch")
                        })?;
                    let mask: arrow_array::BooleanArray = (0..batch.num_rows())
                        .map(|r| !deletes.contains(start + r as u64))
                        .collect();
                    let kept = mask.true_count();
                    if batch.num_columns() == 0 {
                        // `filter_record_batch` rejects zero-column batches;
                        // carry the surviving row count explicitly.
                        let opts = RecordBatchOptions::new().with_row_count(Some(kept));
                        RecordBatch::try_new_with_options(out_schema.clone(), Vec::new(), &opts)
                            .map_err(|e| df_err("deletion vector filter", e))?
                    } else {
                        arrow::compute::filter_record_batch(&batch, &mask)
                            .map_err(|e| df_err("deletion vector filter", e))?
                    }
                }
                None => batch,
            };
            batches.push(Ok(batch));
        }
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            out_schema,
            futures::stream::iter(batches),
        )))
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn engine_type(&self) -> EngineType {
        EngineType::Nova
    }

    fn supports_projection_pushdown(&self) -> bool {
        true
    }
}

/// DataFusion table backed by one or more Parquet objects in object_store.
#[derive(Debug)]
pub struct ObjectStoreParquetTable {
    schema: SchemaRef,
    store: Arc<dyn ObjectStore>,
    splits: Vec<FileSplit>,
    file_sizes: HashMap<String, u64>,
    /// The snapshot's deletion vectors, decoded once at open (each is a small
    /// ranged read), keyed by the FULL object path of the data file they delete
    /// from — the same key form `splits` carry. Empty for tables whose published
    /// snapshot carries no vectors: those read exactly as before.
    deletions: HashMap<String, Arc<PositionDeletes>>,
    location: String,
    /// Registered table/collection name — keys the ADR-037 statistics
    /// registry for the NDV overlay in [`TableProvider::statistics`].
    table_name: Option<String>,
    /// TD-OLAP-3: lazily-built, cached per-split join-key sets for the high-NDV
    /// in-list semi-join case (see `prepare_split_keys`).
    split_key_cache: Arc<Mutex<SplitKeyCache>>,
    /// Native Parquet row-group bloom filters, preferred over query-time
    /// key-column materialization because they let pruning happen from metadata
    /// without reading the data column first.
    row_group_bloom_cache: Arc<Mutex<RowGroupBloomCache>>,
    /// ADR-058 D5/§9.A: trust level for this table's parquet footer stats.
    /// `Trusted` (default — ProximaDB wrote the footer) ⇒ `statistics_from_splits`
    /// may surface footer row_count/null_count/min-max as `Precision::Exact` for
    /// DataFusion's `AggregateStatistics` elision. `Untrusted` (external/federated)
    /// ⇒ stats are surfaced as `Precision::Absent` so COUNT/MIN/MAX scan.
    stats_trust: proximadb_data_model::StatsTrust,
    /// The Iceberg metadata version this table was opened at, when it was
    /// selected through the snapshot manifest; `None` for listed or
    /// table-OPEN-cached opens. The OLAP read merge compares it to the catalog
    /// layout's recorded version: only a base that IS the recorded publication
    /// may serve deletion vectors alongside a non-empty WAL delta.
    snapshot_version: Option<u64>,
    /// TD-SPINE-4: each manifest-selected data file's manifest bounds, keyed
    /// by full data-file path (empty for listed / cached / direct opens).
    /// Consulted before row-group pruning to drop whole files a pushed-down
    /// filter provably cannot match.
    manifest_file_stats: Arc<HashMap<String, Arc<FileManifestStats>>>,
    /// TD-SPINE-4 lazy footer discovery: for a manifest-selected open through
    /// [`open_object_store_parquet_location`], only the first file's footer
    /// (the schema source) is read at open; every other file's HEAD + footer
    /// is read by `scan()` once the pushed-down filters are known, and never
    /// for a file the manifest bounds prune. `None` = eager discovery
    /// (`splits` / `file_sizes` hold every file).
    lazy_footers: Option<Arc<LazyFooters>>,
}

/// Kill-switch for lazy footer discovery (unset = lazy on).
pub(crate) const LAZY_FOOTER_DISABLE_ENV: &str = "PROXIMADB_OLAP_LAZY_FOOTER_DISABLE";

fn lazy_footers_enabled() -> bool {
    !proximadb_iceberg_engine::retention::disable_flag(
        std::env::var(LAZY_FOOTER_DISABLE_ENV).ok().as_deref(),
    )
}

/// How many footers a scan resolves concurrently (bounded fan-out).
const LAZY_FOOTER_CONCURRENCY: usize = 8;

/// One data file's footer discovery: its object size and row-group splits.
#[derive(Debug)]
struct ResolvedFooter {
    size: u64,
    splits: Vec<FileSplit>,
}

/// Per-table lazy footer state (see `ObjectStoreParquetTable::lazy_footers`).
#[derive(Debug)]
struct LazyFooters {
    /// Every selected data file (full path), in the eager open's order.
    files: Vec<Path>,
    /// Footers resolved so far, keyed by full path.
    resolved: Mutex<HashMap<String, Arc<ResolvedFooter>>>,
    /// Serializes resolution so concurrent scans never fetch one footer twice.
    resolving: tokio::sync::Mutex<()>,
}

impl LazyFooters {
    fn resolved(&self) -> HashMap<String, Arc<ResolvedFooter>> {
        self.resolved
            .lock()
            .map(|m| m.clone())
            .unwrap_or_else(|p| p.into_inner().clone())
    }

    /// The resolved files' splits and sizes, in file order, skipping `skip`.
    fn assemble(&self, skip: &HashSet<String>) -> (Vec<FileSplit>, HashMap<String, u64>) {
        let resolved = self.resolved();
        let mut splits = Vec::new();
        let mut sizes = HashMap::new();
        for file in &self.files {
            if skip.contains(file.as_ref()) {
                continue;
            }
            if let Some(footer) = resolved.get(file.as_ref()) {
                splits.extend(footer.splits.iter().cloned());
                sizes.insert(file.as_ref().to_string(), footer.size);
            }
        }
        (splits, sizes)
    }

    fn complete(&self) -> bool {
        let resolved = self.resolved();
        self.files.iter().all(|f| resolved.contains_key(f.as_ref()))
    }
}

/// Read one data file's footer: its planning schema and row-group splits.
/// Validates that every deleted position lies inside the file.
async fn read_footer(
    store: &Arc<dyn ObjectStore>,
    path: &Path,
    size: Option<u64>,
    deletions: &HashMap<String, Arc<PositionDeletes>>,
) -> DFResult<(SchemaRef, Vec<FileSplit>)> {
    let reader = parquet_reader(store.clone(), path.clone(), size);
    let builder = ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .map_err(|e| df_err(&format!("parquet metadata {path}"), e))?;
    crate::observability::io_trace::record_parquet_footer_reads(1);
    if let Some(deleted) = deletions.get(path.as_ref()) {
        let rows = u64::try_from(builder.metadata().file_metadata().num_rows())
            .map_err(|e| df_err("negative parquet row count", e))?;
        if deleted.count_range(0, rows) != deleted.cardinality() {
            return Err(df_err("open deletion vector", "position outside data file"));
        }
    }
    let schema = builder.schema().clone();
    Ok((schema, row_group_splits(path.clone(), builder.metadata())))
}

/// Metadata subdirectory beneath the table base, matching the writer's
/// `format!("{prefix}/metadata")` in `materialize_table_to_parquet`.
const METADATA_SUBPREFIX: &str = "metadata";

/// The manifest-selected read of one location: its bridge, data files and the
/// decoded deletion vectors that apply to them (keyed by full data-file path).
struct ManifestSelection {
    /// The metadata version the selection was read at.
    version: u64,
    bridge: Arc<IcebergObjectStoreBridge>,
    paths: Vec<Path>,
    deletions: HashMap<String, Arc<PositionDeletes>>,
    /// Per-file manifest bounds (TD-SPINE-4), keyed by full data-file path.
    file_stats: HashMap<String, Arc<FileManifestStats>>,
}

/// The same selection as absolute URIs plus each file's deleted positions, for
/// readers that consume URIs (the DuckDB view applies the positions in SQL).
#[derive(Debug)]
pub struct ManifestReadSource {
    /// Absolute URIs of the data files in the selected snapshot.
    pub uris: Vec<String>,
    /// Absolute data-file URI and deleted physical positions for that file.
    pub deletions: Vec<(String, Vec<u64>)>,
}

impl ObjectStoreParquetTable {
    /// Open either a ProximaDB base-prefix location (`data/*.parquet`) or a
    /// direct external `.parquet` object.
    pub async fn open(location: &str) -> DFResult<Self> {
        Self::open_for_tenant(location, None).await
    }

    /// [`open`](Self::open) on behalf of `tenant`: the manifest cache
    /// (TD-SPINE-4) accounts the parsed snapshot to that tenant's fair share.
    pub async fn open_for_tenant(location: &str, tenant: Option<&str>) -> DFResult<Self> {
        Self::open_with(location, tenant, false).await
    }

    /// `lazy` = defer manifest-selected files' footers to `scan()` (TD-SPINE-4);
    /// only the registration path asks for it, because the sync accessors
    /// (`estimated_rows`, `aggregate_numeric_bounds`, …) answer only once
    /// every footer is known.
    async fn open_with(location: &str, tenant: Option<&str>, lazy: bool) -> DFResult<Self> {
        if has_parquet_extension(location) {
            return Self::open_direct_object(location).await;
        }
        Self::open_bridge_base(location, tenant, lazy).await
    }

    /// Derive the table base from a published data location.
    ///
    /// Publication writes parquet to `{base}/data/` and Iceberg metadata to the
    /// SIBLING `{base}/metadata/` (`materialize_table_to_parquet`), so the
    /// manifest is only reachable from the base, never from the data dir itself.
    /// `None` for anything that is not that shape — an external parquet
    /// directory has no manifest and must keep using the listing path.
    fn table_base_of(location: &str) -> Option<String> {
        let trimmed = location.trim_end_matches('/');
        trimmed
            .strip_suffix("/data")
            .map(|base| base.to_string())
            .filter(|base| !base.is_empty())
    }

    /// TD-USUB-10 slice 0 — select data files from the **snapshot manifest**
    /// rather than by listing the directory.
    ///
    /// Listing takes every `*.parquet` present, which is correct today only
    /// because publication writes ONE object at a FIXED name and overwrites it,
    /// so "every parquet present" and "the current snapshot" are the same set.
    /// Incremental publication breaks that identity in both directions:
    /// fresh-name writes accumulate generations, and a re-publish with fewer
    /// parts leaves a stale tail — and a listing reader would silently UNION
    /// them into one answer. Reading the manifest is what makes those schemes
    /// expressible at all.
    ///
    /// `Ok(None)` — list the directory — ONLY when there is no metadata log to
    /// consult: a non-published layout, or a table published before Iceberg
    /// metadata existed. Once a `v*.metadata.json` exists, failing to read it
    /// (or a snapshot naming no data files) is an `Err`: listing then could
    /// silently mix generations, so the open fails closed instead.
    ///
    /// Delete-aware (P2.4 slice 3b): the snapshot is read WITH its deletion
    /// vectors, and each vector is decoded here (one small ranged read per
    /// vector) into the table's `deletions` map. A snapshot whose vectors
    /// cannot be decoded is an `Err` — never a silent read of deleted rows.
    ///
    /// TD-SPINE-4: the LIST for the latest version runs on every call (so a
    /// new commit is seen by the next query); the parsed snapshot of that
    /// IMMUTABLE version — files, decoded vectors, manifest bounds — is served
    /// from the [`ManifestPlanCache`] keyed by the store base and the LISTed
    /// object revision.
    async fn manifest_selected_files(
        location: &str,
        tenant: Option<&str>,
    ) -> DFResult<Option<ManifestSelection>> {
        let Some(base) = Self::table_base_of(location) else {
            return Ok(None);
        };
        let manifest_err = |e: proximadb_kernel::error::StorageError| {
            df_err(&format!("read snapshot manifest under {base}"), e)
        };
        let bridge = Arc::new(IcebergObjectStoreBridge::from_url(&base).map_err(manifest_err)?);
        let Some((version, revision)) = bridge
            .latest_metadata_revision(METADATA_SUBPREFIX)
            .await
            .map_err(manifest_err)?
        else {
            return Ok(None);
        };
        let cache = manifest_cache_enabled().then(ManifestPlanCache::global);
        let key = ManifestPlanCache::key(tenant, &base, &revision);
        if let Some(cache) = cache
            && let Some(hit) = cache.get(&key).await
            && hit.version == version
        {
            crate::observability::io_trace::record_manifest_cache(true);
            return Ok(Some(ManifestSelection {
                version,
                bridge,
                paths: hit.paths.clone(),
                deletions: hit.deletions.clone(),
                file_stats: hit.file_stats.clone(),
            }));
        }
        let plan = bridge
            .read_iceberg_snapshot_plan(METADATA_SUBPREFIX, version)
            .await
            .map_err(manifest_err)?;
        let snapshot = plan.files;
        let mut paths: Vec<Path> = snapshot
            .data_files
            .into_iter()
            .filter(|p| has_parquet_extension(p.as_ref()))
            .collect();
        if paths.is_empty() {
            return Err(df_err(
                &format!("read snapshot manifest under {base}"),
                format!("metadata v{version} selects no parquet data files"),
            ));
        }
        paths.sort_by(|a, b| a.as_ref().cmp(b.as_ref()));
        let mut deletions = HashMap::with_capacity(snapshot.deletion_vectors.len());
        for vector in &snapshot.deletion_vectors {
            let decoded = bridge
                .read_deletion_vector(vector)
                .await
                .map_err(manifest_err)?;
            let full = bridge.full_object_path(&vector.data_file);
            deletions.insert(full.as_ref().to_string(), Arc::new(decoded));
        }
        let totals_by_path: HashMap<&str, proximadb_iceberg_engine::DataFileTotals> = plan
            .file_totals
            .iter()
            .map(|(path, totals)| (path.as_ref(), *totals))
            .collect();
        let file_stats: HashMap<String, Arc<FileManifestStats>> = plan
            .file_stats
            .iter()
            .map(|(path, stats)| {
                let totals = totals_by_path
                    .get(path.as_ref())
                    .copied()
                    .unwrap_or_default();
                (
                    bridge.full_object_path(path).as_ref().to_string(),
                    Arc::new(FileManifestStats::from_manifest_with_totals(
                        &plan.fields,
                        stats,
                        totals.record_count,
                        totals.file_size_in_bytes,
                    )),
                )
            })
            .collect();
        if let Some(cache) = cache {
            crate::observability::io_trace::record_manifest_cache(false);
            cache
                .insert(
                    key,
                    Arc::new(CachedSnapshot {
                        version,
                        paths: paths.clone(),
                        deletions: deletions.clone(),
                        file_stats: file_stats.clone(),
                    }),
                )
                .await;
        }
        Ok(Some(ManifestSelection {
            version,
            bridge,
            paths,
            deletions,
            file_stats,
        }))
    }

    /// The manifest-selected data files of `location` as absolute URIs, with the
    /// deleted positions of each (the DuckDB view applies them so every route
    /// reads the same post-delete snapshot). Same `Ok(None)`/`Err` contract as
    /// [`manifest_selected_files`](Self::manifest_selected_files).
    pub async fn manifest_selected_snapshot(
        location: &str,
    ) -> DFResult<Option<ManifestReadSource>> {
        let Some(selected) = Self::manifest_selected_files(location, None).await? else {
            return Ok(None);
        };
        // Bound expansion before allocating row IDs for DuckDB's SQL predicate.
        let total: u64 = selected.deletions.values().map(|d| d.cardinality()).sum();
        if total > 1_000_000 {
            return Err(df_err(
                "DuckDB snapshot",
                "deleted position count exceeds SQL predicate cap (1000000)",
            ));
        }
        Ok(Some(ManifestReadSource {
            uris: selected
                .paths
                .iter()
                .map(|p| selected.bridge.object_uri(p.as_ref()))
                .collect(),
            deletions: selected
                .paths
                .iter()
                .filter_map(|relative| {
                    let full = selected.bridge.full_object_path(relative);
                    selected.deletions.get(full.as_ref()).map(|deletes| {
                        (
                            selected.bridge.object_uri(relative.as_ref()),
                            deletes.positions(),
                        )
                    })
                })
                .collect(),
        }))
    }

    async fn open_bridge_base(location: &str, tenant: Option<&str>, lazy: bool) -> DFResult<Self> {
        // Manifest first; listing only when the table has no metadata log
        // (see `manifest_selected_files`).
        if let Some(selected) = Self::manifest_selected_files(location, tenant).await? {
            if lazy && lazy_footers_enabled() {
                return Self::open_manifest_lazy(selected, location).await;
            }
            let mut table = Self::open_relative(
                selected.bridge,
                selected.paths,
                selected.deletions,
                location,
                Some(selected.version),
            )
            .await?;
            table.manifest_file_stats = Arc::new(selected.file_stats);
            return Ok(table);
        }

        let bridge = Arc::new(
            IcebergObjectStoreBridge::from_url(location)
                .map_err(|e| df_err(&format!("object-store bridge({location})"), e))?,
        );
        // ADR-059 first-principles: scan the location's IMMEDIATE parquet files
        // (Hive/Unity/Polaris model — location = the directory where parquet is
        // immediate, skipping commit-style `_`/`.` files via the `.parquet`
        // extension filter). Mixed-read-safe fallback: if no immediate parquet,
        // try the legacy `data/` subpath (old materialized tables where location
        // = table base dir, parquet in `{location}/data/`).
        let mut parquet_paths = bridge
            .list_objects(&Path::from(""))
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|path| has_parquet_extension(path.as_ref()))
            .collect::<Vec<_>>();
        if parquet_paths.is_empty() {
            parquet_paths = bridge
                .list_objects(&Path::from("data"))
                .await
                .map_err(|e| df_err(&format!("list parquet data/ fallback {location}"), e))?
                .into_iter()
                .filter(|path| has_parquet_extension(path.as_ref()))
                .collect::<Vec<_>>();
        }
        parquet_paths.sort_by(|a, b| a.as_ref().cmp(b.as_ref()));
        if parquet_paths.is_empty() {
            return Err(df_err(
                "open object-store parquet base",
                format!("no parquet objects under {location} (immediate or data/)"),
            ));
        }

        Self::open_relative(bridge, parquet_paths, HashMap::new(), location, None).await
    }

    /// Resolve bridge-relative parquet paths to full keys and open them.
    ///
    /// Shared by the manifest and listing paths so both resolve identically —
    /// the only difference between them is WHICH files were chosen (and,
    /// manifest-only, the snapshot's deletion vectors).
    async fn open_relative(
        bridge: Arc<IcebergObjectStoreBridge>,
        parquet_paths: Vec<Path>,
        deletions: HashMap<String, Arc<PositionDeletes>>,
        location: &str,
        snapshot_version: Option<u64>,
    ) -> DFResult<Self> {
        // Wrap the store so footer + row-group reads land in the per-query
        // I/O trace (ADR-030/TD-158) — the DataFusion route's bytes-scanned
        // was previously invisible to the co-design cost model.
        let store = TracingObjectStore::wrap(bridge.inner_store());
        let mut files = Vec::with_capacity(parquet_paths.len());
        for relative in parquet_paths {
            let full = bridge.full_object_path(&relative);
            let size = store
                .head(&full)
                .await
                .map_err(|e| df_err(&format!("head {full}"), e))?
                .size;
            files.push((full, Some(size)));
        }
        let mut table = Self::open_files(store, files, deletions, location.to_string()).await?;
        table.snapshot_version = snapshot_version;
        Ok(table)
    }

    /// TD-SPINE-4 lazy open of a manifest selection: HEAD + footer of the
    /// FIRST file only — the schema source, the same file the eager open takes
    /// it from, so the planning schema is identical — and every other file
    /// recorded for `scan()` to resolve once the filters are known.
    async fn open_manifest_lazy(selected: ManifestSelection, location: &str) -> DFResult<Self> {
        let store = TracingObjectStore::wrap(selected.bridge.inner_store());
        let files: Vec<Path> = selected
            .paths
            .iter()
            .map(|relative| selected.bridge.full_object_path(relative))
            .collect();
        let first = files
            .first()
            .ok_or_else(|| df_err("open object-store parquet", "no parquet files"))?;
        let size = store
            .head(first)
            .await
            .map_err(|e| df_err(&format!("head {first}"), e))?
            .size;
        let (schema, splits) = read_footer(&store, first, Some(size), &selected.deletions).await?;
        let lazy = LazyFooters {
            resolved: Mutex::new(HashMap::from([(
                first.as_ref().to_string(),
                Arc::new(ResolvedFooter { size, splits }),
            )])),
            files,
            resolving: tokio::sync::Mutex::new(()),
        };
        Ok(Self {
            schema: Self::normalize_schema_for_planning(schema),
            store,
            splits: Vec::new(),
            file_sizes: HashMap::new(),
            deletions: selected.deletions,
            location: location.to_string(),
            table_name: None,
            split_key_cache: Arc::new(Mutex::new(HashMap::new())),
            row_group_bloom_cache: Arc::new(Mutex::new(HashMap::new())),
            stats_trust: proximadb_data_model::StatsTrust::Trusted,
            snapshot_version: Some(selected.version),
            manifest_file_stats: Arc::new(selected.file_stats),
            lazy_footers: Some(Arc::new(lazy)),
        })
    }

    /// The splits and file sizes a scan with `filters` reads from: every split
    /// for an eager table; for a lazy one, the footers of every file the
    /// manifest bounds do not prune are resolved first (bounded concurrency,
    /// each footer at most once per table), and only those files' splits are
    /// returned.
    async fn scan_inputs(
        &self,
        filters: &[Expr],
    ) -> DFResult<(
        std::borrow::Cow<'_, [FileSplit]>,
        std::borrow::Cow<'_, HashMap<String, u64>>,
    )> {
        use std::borrow::Cow;
        let Some(lazy) = &self.lazy_footers else {
            return Ok((Cow::Borrowed(&self.splits), Cow::Borrowed(&self.file_sizes)));
        };
        let pruned = self.manifest_pruned_files(filters);
        {
            let _serial = lazy.resolving.lock().await;
            let resolved = lazy.resolved();
            let missing: Vec<Path> = lazy
                .files
                .iter()
                .filter(|f| !pruned.contains(f.as_ref()) && !resolved.contains_key(f.as_ref()))
                .cloned()
                .collect();
            let store = self.store.clone();
            let deletions = &self.deletions;
            let mut footers = futures::stream::iter(missing.into_iter().map(|path| {
                let store = store.clone();
                async move {
                    let size = store
                        .head(&path)
                        .await
                        .map_err(|e| df_err(&format!("head {path}"), e))?
                        .size;
                    let (_, splits) = read_footer(&store, &path, Some(size), deletions).await?;
                    Ok::<_, DataFusionError>((path, ResolvedFooter { size, splits }))
                }
            }))
            .buffered(LAZY_FOOTER_CONCURRENCY);
            while let Some(footer) = footers.next().await {
                let (path, footer) = footer?;
                // Never drop a resolved footer (a missing one would silently
                // drop its file's rows): recover a poisoned map instead.
                lazy.resolved
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(path.as_ref().to_string(), Arc::new(footer));
            }
        }
        if lazy.complete() {
            // The shape stat the registration path records for eager tables
            // (zero extra I/O: every footer is now known).
            let (all, _) = lazy.assemble(&HashSet::new());
            crate::query::route_cost_model::record_table_shape_stat(
                &self.location,
                u32::try_from(all.len()).unwrap_or(u32::MAX),
                rows_of(&all),
            );
        }
        let resolved = lazy.resolved();
        if let Some(unresolved) = lazy
            .files
            .iter()
            .find(|f| !pruned.contains(f.as_ref()) && !resolved.contains_key(f.as_ref()))
        {
            // Fail closed: a kept file without splits would drop its rows.
            return Err(df_err(
                "lazy parquet footers",
                format!("{unresolved} unresolved"),
            ));
        }
        let (splits, sizes) = lazy.assemble(&pruned);
        Ok((Cow::Owned(splits), Cow::Owned(sizes)))
    }

    /// Whether every file's footer is known (always for an eager table). The
    /// sync statistics accessors answer only then: a partial view would
    /// understate rows and bounds.
    pub fn footers_complete(&self) -> bool {
        self.lazy_footers
            .as_ref()
            .is_none_or(|lazy| lazy.complete())
    }

    /// Every known split: all of them for an eager table, the resolved files'
    /// (in file order) for a lazy one.
    fn known_splits(&self) -> std::borrow::Cow<'_, [FileSplit]> {
        match &self.lazy_footers {
            None => std::borrow::Cow::Borrowed(&self.splits),
            Some(lazy) => std::borrow::Cow::Owned(lazy.assemble(&HashSet::new()).0),
        }
    }

    async fn open_direct_object(location: &str) -> DFResult<Self> {
        // Resolve through the shared factory rather than a bare `object_store::parse_url`:
        // the factory forwards the process environment (`AWS_*`/`AZURE_*`/`GOOGLE_*`
        // endpoint/credential keys) and normalizes the ProximaDB scheme aliases, which a
        // bare parse silently drops — a single-object `s3://` location against an
        // S3-compatible endpoint would otherwise ignore its endpoint/credentials.
        let (store, path) = proximadb_object_store::store_for_url(location)
            .map_err(|e| df_err(&format!("object-store url {location}"), e))?;
        let store: Arc<dyn ObjectStore> = TracingObjectStore::wrap(store);
        let size = store
            .head(&path)
            .await
            .map_err(|e| df_err(&format!("head {path}"), e))?
            .size;
        verify_parquet_magic_if_enabled(store.as_ref(), &path, size, location).await?;
        Self::open_files(
            store,
            vec![(path, Some(size))],
            HashMap::new(),
            location.to_string(),
        )
        .await
    }

    async fn open_files(
        store: Arc<dyn ObjectStore>,
        files: Vec<(Path, Option<u64>)>,
        deletions: HashMap<String, Arc<PositionDeletes>>,
        location: String,
    ) -> DFResult<Self> {
        let mut schema = None;
        let mut splits = Vec::new();
        let mut file_sizes = HashMap::new();
        for (path, size) in files {
            let (file_schema, file_splits) = read_footer(&store, &path, size, &deletions).await?;
            if schema.is_none() {
                schema = Some(Self::normalize_schema_for_planning(file_schema));
            }
            if let Some(size) = size {
                file_sizes.insert(path.as_ref().to_string(), size);
            }
            splits.extend(file_splits);
        }

        Ok(Self {
            schema: schema
                .ok_or_else(|| df_err("open object-store parquet", "no parquet files"))?,
            store,
            splits,
            file_sizes,
            deletions,
            location,
            table_name: None,
            split_key_cache: Arc::new(Mutex::new(HashMap::new())),
            row_group_bloom_cache: Arc::new(Mutex::new(HashMap::new())),
            stats_trust: proximadb_data_model::StatsTrust::Trusted,
            // Only the manifest path proves a version; `open_relative` stamps it.
            snapshot_version: None,
            manifest_file_stats: Arc::default(),
            lazy_footers: None,
        })
    }

    /// The immutable footer-derived discovery result (schema + splits + file
    /// sizes), for seeding the table-OPEN cache. The object store is not part of
    /// it — see [`table_open_cache`](super::table_open_cache).
    fn discovery(&self) -> super::table_open_cache::TableOpenDiscovery {
        super::table_open_cache::TableOpenDiscovery {
            schema: self.schema.clone(),
            splits: self.splits.clone(),
            file_sizes: self.file_sizes.clone(),
            deletions: self.deletions.clone(),
        }
    }

    /// TD-185a: strip per-field metadata from a footer-derived schema before it
    /// becomes the table's planning schema. The materializer bakes the catalog's
    /// field tags (`proxima_column_id`, `comment`) into the Parquet Arrow schema;
    /// nothing on the DataFusion route reads them, and DataFusion's recursive-CTE
    /// planning compares the recursive term's fields against the SQL-declared
    /// CTE schema INCLUDING metadata — a tagged scan field can never match a
    /// SQL-declared column, which failed every recursive CTE over materialized
    /// tables at planning time (`Cannot project plan column … field metadata
    /// differs`). Schema-level (file) metadata is kept: it does not participate
    /// in field comparison.
    ///
    /// It also drops hidden system columns (`__proxima_*`, e.g. the
    /// `__proxima_oid` a publication carries for incremental append, P2.4
    /// slice 2): user columns cannot take that prefix (catalog validation), so
    /// the filter hides only system columns, and a file with or without them
    /// plans to the same schema.
    fn normalize_schema_for_planning(schema: SchemaRef) -> SchemaRef {
        let fields: Vec<arrow_schema::Field> = schema
            .fields()
            .iter()
            .filter(|f| !proximadb_catalog::system_columns::is_reserved_column_name(f.name()))
            .map(|f| {
                let field = f.as_ref().clone();
                if field.metadata().is_empty() {
                    field
                } else {
                    field.with_metadata(arrow_schema::Metadata::new())
                }
            })
            .collect();
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
    }

    /// Assemble a table from a cached [`TableOpenDiscovery`](super::table_open_cache::TableOpenDiscovery)
    /// plus a freshly-built (per-query) traced store — the table-OPEN cache-hit
    /// path, which skips LIST + HEAD + footer discovery entirely.
    fn from_cached(
        disc: &super::table_open_cache::TableOpenDiscovery,
        location: &str,
    ) -> DFResult<Self> {
        let store = build_traced_store(location)?;
        Ok(Self {
            schema: disc.schema.clone(),
            store,
            splits: disc.splits.clone(),
            file_sizes: disc.file_sizes.clone(),
            deletions: disc.deletions.clone(),
            location: location.to_string(),
            table_name: None,
            split_key_cache: Arc::new(Mutex::new(HashMap::new())),
            // Per-query caches start empty (#742) — the table-OPEN cache reuses the
            // immutable footer discovery, not these query-time bloom/key caches.
            row_group_bloom_cache: Arc::new(Mutex::new(HashMap::new())),
            stats_trust: proximadb_data_model::StatsTrust::Trusted,
            // A cached discovery cannot prove which metadata version it read:
            // never eligible for the ordered-DV merge (fail-closed).
            snapshot_version: None,
            manifest_file_stats: Arc::default(),
            lazy_footers: None,
        })
    }

    /// Whether this pinned snapshot requires physical row-position deletes.
    pub fn has_deletion_vectors(&self) -> bool {
        !self.deletions.is_empty()
    }

    /// The Iceberg metadata version this table was opened at, when it was
    /// selected through the snapshot manifest (see the field).
    pub fn snapshot_version(&self) -> Option<u64> {
        self.snapshot_version
    }

    /// TD-OLAP-4 shadow probe: the raw inputs a native
    /// [`ParquetScanOperator`](crate::query::execution::native_parquet_scan::ParquetScanOperator)
    /// needs to read the SAME external parquet this DataFusion table reads — the
    /// traced object store, the distinct files (with footer byte sizes), and the
    /// file Arrow schema. Whole-file granularity (every row group); the native scan
    /// does not yet do row-group zone-map pruning, so a native sample built from
    /// this is an upper bound on selective-filter queries (documented caveat for
    /// the engine-dimension trace).
    /// Returns `None` when file-only native scans cannot preserve visibility.
    /// The native footer/count shortcut and scanner do not yet apply DVs.
    pub fn native_scan_inputs(
        &self,
    ) -> Option<(Arc<dyn ObjectStore>, Vec<(Path, Option<u64>)>, SchemaRef)> {
        if !self.deletions.is_empty() {
            return None;
        }
        if let Some(lazy) = &self.lazy_footers {
            // Every selected file, sized where its footer is already known.
            let resolved = lazy.resolved();
            let files = lazy
                .files
                .iter()
                .map(|f| (f.clone(), resolved.get(f.as_ref()).map(|r| r.size)))
                .collect();
            return Some((self.store.clone(), files, self.schema.clone()));
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut files: Vec<(Path, Option<u64>)> = Vec::new();
        for split in &self.splits {
            if seen.insert(split.file_path.clone()) {
                let size = self.file_sizes.get(&split.file_path).copied();
                files.push((Path::from(split.file_path.as_str()), size));
            }
        }
        Some((self.store.clone(), files, self.schema.clone()))
    }

    /// Attach the registered table name (keys the ADR-037 statistics registry
    /// so [`TableProvider::statistics`] can overlay the HLL NDV estimate).
    pub fn with_table_name(mut self, name: impl Into<String>) -> Self {
        self.table_name = Some(name.into());
        self
    }

    /// ADR-058 D5/§9.A: set this table's footer-stats trust level. Called at
    /// registration with the per-table trust derived from the catalog authority
    /// (`Trusted` for ProximaDB-generated parquet, `Untrusted` for
    /// external/federated). Controls whether `statistics_from_splits` may
    /// surface footer stats as `Precision::Exact` for AggregateStatistics elision.
    pub fn with_stats_trust(mut self, trust: proximadb_data_model::StatsTrust) -> Self {
        self.stats_trust = trust;
        self
    }

    /// Number of row-group splits before runtime filter pruning — of the
    /// files whose footers are known (all of them unless lazy; see
    /// [`footers_complete`](Self::footers_complete)).
    pub fn split_count(&self) -> usize {
        self.known_splits().len()
    }

    /// Total rows across all row-group splits (from Parquet footer statistics),
    /// or `None` when no split carries a row count. Footer-`fresh` — used by the
    /// read-route EXPLAIN to disclose the table's estimated scan cardinality.
    /// `None` while lazy footers are unresolved (a partial sum understates).
    pub fn estimated_rows(&self) -> Option<u64> {
        if !self.footers_complete() {
            return None;
        }
        rows_of(&self.known_splits())
    }

    /// Total on-disk bytes across all row-group splits (from Parquet footer
    /// statistics), or `None` when no split carries a byte size.
    /// `None` while lazy footers are unresolved.
    pub fn estimated_bytes(&self) -> Option<u64> {
        if !self.footers_complete() {
            return None;
        }
        let mut total = 0u64;
        let mut any = false;
        for split in self.known_splits().iter() {
            if let Some(bytes) = split.statistics.byte_size {
                total = total.saturating_add(bytes);
                any = true;
            }
        }
        any.then_some(total)
    }

    /// TD-OLAP-4 metadata elision: the footer-derived numeric `(min, max,
    /// null_count)` for a column, reduced (min-of-mins / max-of-maxes / Σ nulls)
    /// across ALL row-group splits — the input for eliding unfiltered
    /// `MIN`/`MAX`/`COUNT(col)` without a scan. Returns `None` unless EVERY split
    /// carries numeric bounds for the column (a partially-covered column would
    /// understate the range), or the bounds are non-numeric (truncated string
    /// stats → the caller scans, matching DataFusion's `Inexact` guard).
    /// `None` while lazy footers are unresolved (an unread file could hold
    /// the extreme).
    pub fn aggregate_numeric_bounds(&self, col: &str) -> Option<(f64, f64, u64)> {
        if !self.footers_complete() {
            return None;
        }
        let splits = self.known_splits();
        if splits.is_empty() {
            return None;
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut nulls: u64 = 0;
        for split in splits.iter() {
            let cb = split.statistics.column_stats.get(col)?;
            nulls = nulls.saturating_add(cb.null_count);
            let mn = cb.min.as_ref()?.as_f64()?;
            let mx = cb.max.as_ref()?.as_f64()?;
            lo = lo.min(mn);
            hi = hi.max(mx);
        }
        Some((lo, hi, nulls))
    }

    /// Count row-group splits that survive the given filters. Uses min/max
    /// zone-maps plus (bloom semi-join default-ON; disable with
    /// `PROXIMADB_DF_BLOOM_SEMIJOIN=0`) any split key
    /// sets already prefetched into the cache; it does not itself prefetch, so
    /// EXPLAIN-style callers see the min/max result unless `scan()` — or a
    /// test — has run the async prefetch first.
    pub fn pruned_split_count(&self, filters: &[Expr]) -> usize {
        self.prune_splits(filters, SemijoinConfig::from_env()).len()
    }

    /// P2.4 slice 3b: adjust footer-derived statistics for the snapshot's
    /// deletion vectors, restricted to the `surviving` splits. The footer
    /// counts EVERY physical row; the vectors hide
    /// some of them. `COUNT(*)` elides off `num_rows` (both the provider path
    /// and the scan-exec statistics the aggregate rewrite actually reads), so
    /// it must be the post-delete count; and a deleted row may have held a
    /// column's extreme value or its only NULL, so per-column EXACT
    /// null_count/min/max/distinct are demoted to inexact (the values remain
    /// bounds, just not guaranteed post-delete exact ones). No-op without
    /// deletions — a clean snapshot's statistics are untouched.
    /// `surviving` are the splits the statistics were computed over: the
    /// provider passes every split, the scan path passes its predicate-PRUNED
    /// set — subtracting a pruned file's deletions from statistics that no
    /// longer count its rows would under-count.
    fn apply_deletion_statistics(
        deletions: &HashMap<String, Arc<PositionDeletes>>,
        all_splits: &[FileSplit],
        surviving: &[FileSplit],
        stats: &mut Statistics,
    ) {
        use datafusion_common::stats::Precision;
        if deletions.is_empty() || surviving.is_empty() {
            return;
        }
        let kept: std::collections::HashSet<&str> =
            surviving.iter().map(|s| s.split_id.as_str()).collect();
        // open_files emits each file's row groups in physical order. Use all
        // groups to advance the physical offset, including predicate-pruned ones.
        let mut offsets: HashMap<&str, u64> = HashMap::new();
        let mut deleted = 0_u64;
        for split in all_splits {
            let Some(vector) = deletions.get(&split.file_path) else {
                continue;
            };
            let offset = offsets.entry(split.file_path.as_str()).or_default();
            let rows = split.statistics.row_count.unwrap_or(0);
            if kept.contains(split.split_id.as_str()) {
                deleted += vector.count_range(*offset, *offset + rows);
            }
            *offset += rows;
        }
        if deleted == 0 {
            return;
        }
        if let Precision::Exact(rows) = stats.num_rows {
            stats.num_rows = Precision::Exact(rows.saturating_sub(deleted as usize));
        }
        fn demote<T: std::fmt::Debug + Clone + Eq + PartialOrd>(p: &mut Precision<T>) {
            if let Precision::Exact(v) = p {
                *p = Precision::Inexact(v.clone());
            }
        }
        for cs in &mut stats.column_statistics {
            if let Precision::Exact(n) = cs.null_count {
                cs.null_count = Precision::Inexact(n);
            }
            demote(&mut cs.min_value);
            demote(&mut cs.max_value);
            demote(&mut cs.sum_value);
            if let Precision::Exact(n) = cs.distinct_count {
                cs.distinct_count = Precision::Inexact(n);
            }
        }
    }

    #[cfg(test)]
    fn reader(
        &self,
        filters: &[Expr],
        spec: SpecPruneConfig,
    ) -> Arc<ObjectStoreParquetSplitReader> {
        self.reader_over(filters, spec, &self.file_sizes)
    }

    fn reader_over(
        &self,
        filters: &[Expr],
        spec: SpecPruneConfig,
        file_sizes: &HashMap<String, u64>,
    ) -> Arc<ObjectStoreParquetSplitReader> {
        Arc::new(ObjectStoreParquetSplitReader {
            schema: self.schema.clone(),
            store: self.store.clone(),
            file_sizes: file_sizes.clone(),
            deletions: self.deletions.clone(),
            static_predicates: if spec.page_prune {
                conjunctive_predicates(filters)
            } else {
                Vec::new()
            },
            page_prune: spec.page_prune,
        })
    }

    fn prune_splits(&self, filters: &[Expr], cfg: SemijoinConfig) -> Vec<FileSplit> {
        self.prune_splits_with(filters, cfg, SpecPruneConfig::from_env())
            .0
    }

    /// Prune splits; also returns how many of the skips needed a Bloom filter
    /// (min/max alone would have kept them).
    /// TD-SPINE-4: the data files whose manifest bounds prove that the AND of
    /// `filters` matches none of their rows (full paths). Empty when the
    /// table was not opened through the manifest, there are no filters, or
    /// `PROXIMADB_OLAP_MANIFEST_PRUNE_DISABLE` is set.
    fn manifest_pruned_files(&self, filters: &[Expr]) -> HashSet<String> {
        if filters.is_empty() || self.manifest_file_stats.is_empty() || !manifest_prune_enabled() {
            return HashSet::new();
        }
        self.manifest_file_stats
            .iter()
            .filter(|(_, stats)| stats.prunes(filters))
            .map(|(file, _)| file.clone())
            .collect()
    }

    fn prune_splits_with(
        &self,
        filters: &[Expr],
        cfg: SemijoinConfig,
        spec: SpecPruneConfig,
    ) -> (Vec<FileSplit>, usize) {
        self.prune_splits_over(&self.known_splits(), filters, cfg, spec)
    }

    /// [`prune_splits_with`](Self::prune_splits_with) over `splits`.
    fn prune_splits_over(
        &self,
        splits: &[FileSplit],
        filters: &[Expr],
        cfg: SemijoinConfig,
        spec: SpecPruneConfig,
    ) -> (Vec<FileSplit>, usize) {
        let manifest_pruned = self.manifest_pruned_files(filters);
        // Build this query's per-column in-list blooms once (cheap; reused across
        // every split), then hold the split-key cache for the whole pass.
        let inlist_blooms = if cfg.enabled {
            self.build_inlist_blooms(filters, cfg)
        } else {
            HashMap::new()
        };
        let have_row_group_blooms = spec.bloom_read
            && self
                .row_group_bloom_cache
                .lock()
                .map(|c| c.values().any(Option::is_some))
                .unwrap_or(false);
        let guard = if inlist_blooms.is_empty() && !have_row_group_blooms {
            None
        } else {
            self.split_key_cache
                .lock()
                .ok()
                .zip(self.row_group_bloom_cache.lock().ok())
        };
        let view = guard
            .as_ref()
            .map(|(split_keys, row_group_blooms)| BloomPruneView {
                min_keys: cfg.min_keys,
                point_bloom: spec.bloom_read,
                inlist_blooms: &inlist_blooms,
                row_group_blooms,
                split_keys,
            });
        let mut bloom_pruned = 0usize;
        let kept = splits
            .iter()
            .filter(|split| {
                if manifest_pruned.contains(&split.file_path) {
                    return false;
                }
                let pruned = filters
                    .iter()
                    .any(|filter| filter_prunes_split(split, filter, view.as_ref()));
                if pruned
                    && view.is_some()
                    && !filters
                        .iter()
                        .any(|filter| filter_prunes_split(split, filter, None))
                {
                    bloom_pruned += 1;
                }
                !pruned
            })
            .cloned()
            .collect();
        (kept, bloom_pruned)
    }

    /// Resolve a column name to its canonical bloom key family via the table
    /// schema, or `None` for unsupported/nested types.
    fn column_family(&self, column: &str) -> Option<KeyFamily> {
        let index = self.schema.index_of(column).ok()?;
        column_key_family(self.schema.field(index).data_type())
    }

    /// Build one low-`fpr` bloom per high-NDV in-list column from this query's
    /// predicates (the probe-side/dimension key set the split keys are tested
    /// against). When a column carries more than one qualifying in-list, the
    /// bloom is built over the *union* of their values: a union bloom stays
    /// false-negative-free for every constituent predicate (it can only
    /// over-retain a split, never wrongly prune one).
    fn build_inlist_blooms(
        &self,
        filters: &[Expr],
        cfg: SemijoinConfig,
    ) -> HashMap<String, InlistBloom> {
        let mut inlists: Vec<(String, Vec<ScalarValue>)> = Vec::new();
        for filter in filters {
            collect_semijoin_inlists(filter, cfg.min_keys, &mut inlists);
        }
        let mut per_column: HashMap<String, Vec<ScalarValue>> = HashMap::new();
        for (column, values) in inlists {
            per_column.entry(column).or_default().extend(values);
        }
        let mut blooms = HashMap::new();
        for (column, values) in per_column {
            let Some(family) = self.column_family(&column) else {
                continue;
            };
            blooms.insert(column, build_inlist_bloom(family, &values));
        }
        blooms
    }

    /// TD-OLAP-3 bloom semi-join prefetch: for high-NDV positive in-lists whose
    /// min/max zone-maps fail to prune a split, prefer native Parquet row-group
    /// blooms; only files without those blooms fall back to materializing that
    /// split's distinct join-key set via a projected read of just that column.
    /// Splits the zone-map already prunes are skipped, so extra metadata/key
    /// reads are paid only where the bloom can actually help.
    #[cfg(test)]
    async fn prepare_split_keys(
        &self,
        filters: &[Expr],
        cfg: SemijoinConfig,
        spec: SpecPruneConfig,
    ) {
        self.prepare_split_keys_over(&self.known_splits(), &self.file_sizes, filters, cfg, spec)
            .await;
    }

    /// [`prepare_split_keys`](Self::prepare_split_keys) over `splits`.
    async fn prepare_split_keys_over(
        &self,
        splits: &[FileSplit],
        file_sizes: &HashMap<String, u64>,
        filters: &[Expr],
        cfg: SemijoinConfig,
        spec: SpecPruneConfig,
    ) {
        if spec.bloom_read {
            self.prefetch_point_probe_blooms(splits, file_sizes, filters)
                .await;
        }
        if !cfg.enabled {
            return;
        }
        let mut inlists: Vec<(String, Vec<ScalarValue>)> = Vec::new();
        for filter in filters {
            collect_semijoin_inlists(filter, cfg.min_keys, &mut inlists);
        }
        if inlists.is_empty() {
            return;
        }

        // Files the manifest bounds already exclude need no Bloom/key reads.
        let manifest_pruned = self.manifest_pruned_files(filters);
        let mut missing_native: HashMap<(String, String), Vec<usize>> = HashMap::new();
        for split in splits {
            if manifest_pruned.contains(&split.file_path) {
                continue;
            }
            let Some(rg) = row_group_index(split) else {
                continue;
            };
            for (column, values) in &inlists {
                // Where min/max already prunes, skip the read entirely.
                if split.can_prune_scalar(column, &ScalarPredicate::In(values.clone())) {
                    continue;
                }
                let key = (split.file_path.clone(), rg, column.clone());
                let known = self
                    .row_group_bloom_cache
                    .lock()
                    .ok()
                    .map(|cache| cache.contains_key(&key))
                    .unwrap_or(true);
                if !known {
                    missing_native
                        .entry((split.file_path.clone(), column.clone()))
                        .or_default()
                        .push(rg);
                }
            }
        }

        for ((file_path, column), mut row_groups) in missing_native {
            row_groups.sort_unstable();
            row_groups.dedup();
            let blooms = self
                .read_row_group_blooms(file_sizes, &file_path, &column, &row_groups)
                .await;
            if let Ok(mut cache) = self.row_group_bloom_cache.lock() {
                for (rg, bloom) in blooms {
                    cache.insert((file_path.clone(), rg, column.clone()), bloom);
                }
            }
        }

        for split in splits {
            let Some(rg) = row_group_index(split) else {
                continue;
            };
            for (column, values) in &inlists {
                if split.can_prune_scalar(column, &ScalarPredicate::In(values.clone())) {
                    continue;
                }
                let key = (split.file_path.clone(), rg, column.clone());
                let has_native = self
                    .row_group_bloom_cache
                    .lock()
                    .ok()
                    .and_then(|cache| cache.get(&key).cloned())
                    .flatten()
                    .is_some();
                if has_native {
                    continue;
                }
                let already = self
                    .split_key_cache
                    .lock()
                    .map(|cache| cache.contains_key(&key))
                    .unwrap_or(true);
                if already {
                    continue;
                }
                let keys = self
                    .build_split_keys(file_sizes, &split.file_path, rg, column)
                    .await;
                if let Ok(mut cache) = self.split_key_cache.lock() {
                    cache.insert(key, keys.map(Arc::new));
                }
            }
        }
    }

    /// Spec SBBF prefetch for point probes (`col = v`, `col IN (..)` of any
    /// size): for each split the min/max zone map cannot prune, load that
    /// column's persisted row-group Bloom filter into the cache so the
    /// synchronous pruning pass can test the probe values. Only columns whose
    /// chunk metadata advertises a Bloom filter are fetched.
    async fn prefetch_point_probe_blooms(
        &self,
        splits: &[FileSplit],
        file_sizes: &HashMap<String, u64>,
        filters: &[Expr],
    ) {
        let mut probes: Vec<(String, Vec<ScalarValue>)> = Vec::new();
        for filter in filters {
            collect_point_probes(filter, &mut probes);
        }
        if probes.is_empty() {
            return;
        }
        let mut wanted: HashMap<(String, String), Vec<usize>> = HashMap::new();
        for split in splits {
            let Some(rg) = row_group_index(split) else {
                continue;
            };
            for (column, values) in &probes {
                let predicate = if values.len() == 1 {
                    ScalarPredicate::Equal(values[0].clone())
                } else {
                    ScalarPredicate::In(values.clone())
                };
                if split.can_prune_scalar(column, &predicate) {
                    continue;
                }
                let key = (split.file_path.clone(), rg, column.clone());
                let known = self
                    .row_group_bloom_cache
                    .lock()
                    .map(|cache| cache.contains_key(&key))
                    .unwrap_or(true);
                if !known {
                    wanted
                        .entry((split.file_path.clone(), column.clone()))
                        .or_default()
                        .push(rg);
                }
            }
        }
        for ((file_path, column), mut row_groups) in wanted {
            row_groups.sort_unstable();
            row_groups.dedup();
            let blooms = self
                .read_row_group_blooms(file_sizes, &file_path, &column, &row_groups)
                .await;
            if let Ok(mut cache) = self.row_group_bloom_cache.lock() {
                for (rg, bloom) in blooms {
                    cache.insert((file_path.clone(), rg, column.clone()), bloom);
                }
            }
        }
    }

    /// Read native Parquet row-group bloom filters for one join-key column.
    /// This is the preferred semi-join pruning substrate: the bloom lives in
    /// row-group metadata, so the scan can skip a data row group without first
    /// materializing its key column.
    async fn read_row_group_blooms(
        &self,
        file_sizes: &HashMap<String, u64>,
        file_path: &str,
        column: &str,
        row_groups: &[usize],
    ) -> Vec<(usize, Option<Arc<RowGroupBloom>>)> {
        let Some(field_index) = self.schema.index_of(column).ok() else {
            return row_groups.iter().map(|&rg| (rg, None)).collect();
        };
        let data_type = self.schema.field(field_index).data_type().clone();
        let path = Path::from(file_path);
        let file_size = file_sizes.get(file_path).copied();
        let reader = parquet_reader(self.store.clone(), path, file_size);
        let Ok(mut stream_builder) = ParquetRecordBatchStreamBuilder::new(reader).await else {
            return row_groups.iter().map(|&rg| (rg, None)).collect();
        };
        let mut out = Vec::with_capacity(row_groups.len());
        let metadata = stream_builder.metadata().clone();
        for &rg_index in row_groups {
            let advertised = metadata
                .row_groups()
                .get(rg_index)
                .and_then(|rg| rg.columns().get(field_index))
                .is_some_and(|c| c.bloom_filter_offset().is_some());
            if !advertised {
                out.push((rg_index, None));
                continue;
            }
            let bloom = stream_builder
                .get_row_group_column_bloom_filter(rg_index, field_index)
                .await
                .ok()
                .flatten()
                .map(|filter| {
                    Arc::new(RowGroupBloom {
                        data_type: data_type.clone(),
                        filter,
                    })
                });
            out.push((rg_index, bloom));
        }
        out
    }

    /// Materialize the distinct key bytes of one join-key column of one row group
    /// via a projected object_store read (only that column's pages are fetched,
    /// and through the tracing store so its bytes land in the I/O trace). Returns
    /// `None` on any error, unsupported/nested key type, or when the distinct-key
    /// count exceeds [`MAX_SPLIT_DISTINCT_KEYS`] — the caller caches the `None`
    /// and falls back to min/max (never a false negative).
    async fn build_split_keys(
        &self,
        file_sizes: &HashMap<String, u64>,
        file_path: &str,
        rg_index: usize,
        column: &str,
    ) -> Option<SplitKeys> {
        let field_index = self.schema.index_of(column).ok()?;
        let family = column_key_family(self.schema.field(field_index).data_type())?;
        let path = Path::from(file_path);
        let file_size = file_sizes.get(file_path).copied();
        let reader = parquet_reader(self.store.clone(), path, file_size);
        let stream_builder = ParquetRecordBatchStreamBuilder::new(reader).await.ok()?;
        let mask = ProjectionMask::roots(stream_builder.parquet_schema(), [field_index]);
        let mut stream = stream_builder
            .with_row_groups(vec![rg_index])
            .with_projection(mask)
            .with_batch_size(8192)
            .build()
            .ok()?;
        let mut seen: HashSet<Vec<u8>> = HashSet::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.ok()?;
            // Projected to exactly the key column; refuse anything else so a
            // mask/index mismatch can never seed keys from the wrong column
            // (which would risk a false-negative prune).
            if batch.num_columns() != 1 || batch.schema().field(0).name() != column {
                return None;
            }
            let array = batch.column(0);
            for row in 0..array.len() {
                if let Some(bytes) = array_key_bytes(array.as_ref(), row) {
                    if seen.len() >= MAX_SPLIT_DISTINCT_KEYS && !seen.contains(&bytes) {
                        return None; // too many distinct keys — fall back to min/max
                    }
                    seen.insert(bytes);
                }
            }
        }
        Some(SplitKeys {
            family,
            keys: seen.into_iter().collect(),
        })
    }
}

#[async_trait]
impl TableProvider for ObjectStoreParquetTable {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DFResult<Vec<TableProviderFilterPushDown>> {
        // TD-OLAP-3 slice A: without this override DataFusion's optimizer
        // keeps every WHERE predicate in a FilterExec and hands `scan()` an
        // EMPTY filter list — the split-pruning machinery below never fires.
        // `Inexact` = predicates are passed to `scan()` for best-effort
        // row-group pruning AND the FilterExec stays above for exact
        // row-level filtering, so results cannot regress.
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }

    fn statistics(&self) -> Option<Statistics> {
        // ADR-058 D5/§9.A: fail closed for Untrusted (external/federated) tables
        // so untrusted footers or manifests are never trusted for CBO or
        // COUNT/MIN/MAX elision.
        if matches!(
            self.stats_trust,
            proximadb_data_model::StatsTrust::Untrusted
        ) {
            return None;
        }
        // ADR-050 D2 / TD-DFR-1 / TD-PLANSTATS-1:
        // * When every footer is already known (eager opens or lazy opens after
        //   all footers resolved), return the footer-derived statistics.
        // * When lazy footers are not yet complete, synthesize whole-table
        //   statistics synchronously from cached `FileManifestStats` with ZERO
        //   extra object-store I/O — failing closed (`None`) if manifest stats
        //   are unavailable or incomplete for any file in the table.
        if !self.footers_complete() {
            let lazy = self.lazy_footers.as_ref()?;
            return statistics_from_manifest_files(
                &lazy.files,
                &self.manifest_file_stats,
                &self.deletions,
                &self.schema,
                self.table_name.as_deref(),
                self.stats_trust,
            );
        }
        let splits = self.known_splits();
        if splits.is_empty() {
            return None;
        }
        let mut stats = statistics_from_splits(
            &splits,
            &self.schema,
            self.table_name.as_deref(),
            df_stats_value_bounds_enabled(),
            self.stats_trust,
        );
        Self::apply_deletion_statistics(&self.deletions, &splits, &splits, &mut stats);
        Some(stats)
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let target_partitions = state.config().target_partitions();
        let semijoin_cfg = SemijoinConfig::from_env();
        let spec_cfg = SpecPruneConfig::from_env();
        // TD-SPINE-4: a lazy table resolves the footers of the files the
        // manifest bounds keep, now that the filters are known; `splits` is
        // every candidate split (all of them for an eager table).
        let (splits, file_sizes) = self.scan_inputs(filters).await?;
        // TD-OLAP-3 bloom semi-join + spec SBBF point probes: prefetch per-split
        // Bloom filters (persisted) or join-key sets (fallback) so `prune_splits`
        // can skip splits whose min/max window cannot. No-op when absent.
        self.prepare_split_keys_over(&splits, &file_sizes, filters, semijoin_cfg, spec_cfg)
            .await;
        let (pruned, bloom_pruned) =
            self.prune_splits_over(&splits, filters, semijoin_cfg, spec_cfg);
        crate::observability::io_trace::record_bloom_splits_pruned(bloom_pruned as u64);
        crate::observability::io_trace::record_manifest_files_pruned(
            self.manifest_pruned_files(filters).len() as u64,
        );
        // Skip-ratio evidence for the runtime-filter promotion gate
        // (TD-OLAP-3/TD-OLAP-4): candidate vs pruned splits, per query.
        crate::observability::io_trace::record_splits(
            splits.len() as u64,
            (splits.len() - pruned.len()) as u64,
        );
        // Post-prune stats, narrowed to the projection: `partition_statistics`
        // requires the vector to match the exec's PROJECTED schema width.
        let mut scan_stats = project_statistics(
            &statistics_from_splits(
                &pruned,
                &self.schema,
                self.table_name.as_deref(),
                df_stats_value_bounds_enabled(),
                self.stats_trust,
            ),
            projection,
        );
        Self::apply_deletion_statistics(&self.deletions, &splits, &pruned, &mut scan_stats);
        let exec = ProximaScanExec::builder()
            .schema(self.schema.clone())
            .splits(pruned)
            .reader(self.reader_over(filters, spec_cfg, &file_sizes))
            .projection(projection.map(<[usize]>::to_vec))
            .filters(filters.to_vec())
            .limit(limit)
            .collection_name(self.location.clone())
            .batch_size(8192)
            .target_partitions(target_partitions)
            .statistics(scan_stats)
            .build()?;
        Ok(Arc::new(exec))
    }
}

/// Σ footer row counts, or `None` when no split carries one.
fn rows_of(splits: &[FileSplit]) -> Option<u64> {
    let mut total = 0u64;
    let mut any = false;
    for split in splits {
        if let Some(rows) = split.statistics.row_count {
            total = total.saturating_add(rows);
            any = true;
        }
    }
    any.then_some(total)
}

fn row_group_splits(path: Path, metadata: &ParquetMetaData) -> Vec<FileSplit> {
    let file_path = path.as_ref().to_string();
    let mut splits = Vec::with_capacity(metadata.num_row_groups());
    for i in 0..metadata.num_row_groups() {
        let rg = metadata.row_group(i);
        let mut split = FileSplit::new_row_group(
            file_path.clone(),
            i,
            0,
            rg.total_byte_size().max(0) as u64,
            rg.num_rows(),
        );
        split.statistics = row_group_statistics(metadata, i);
        splits.push(split);
    }
    splits
}

fn row_group_statistics(metadata: &ParquetMetaData, row_group_index: usize) -> SplitStatistics {
    let rg = metadata.row_group(row_group_index);
    let mut stats = SplitStatistics {
        row_count: Some(rg.num_rows().max(0) as u64),
        byte_size: Some(rg.total_byte_size().max(0) as u64),
        ..Default::default()
    };
    for column in rg.columns() {
        let Some(bounds) = column.statistics().and_then(column_bounds_from_parquet) else {
            continue;
        };
        stats
            .column_stats
            .insert(column.column_path().string(), bounds);
    }
    stats
}

fn column_bounds_from_parquet(stats: &ParquetStatistics) -> Option<ColumnBounds> {
    let (min, max) = match stats {
        ParquetStatistics::Boolean(s) => (
            s.min_opt().map(|v| serde_json::json!(*v)),
            s.max_opt().map(|v| serde_json::json!(*v)),
        ),
        ParquetStatistics::Int32(s) => (
            s.min_opt().map(|v| serde_json::json!(*v as i64)),
            s.max_opt().map(|v| serde_json::json!(*v as i64)),
        ),
        ParquetStatistics::Int64(s) => (
            s.min_opt().map(|v| serde_json::json!(*v)),
            s.max_opt().map(|v| serde_json::json!(*v)),
        ),
        ParquetStatistics::Float(s) => (
            s.min_opt().map(|v| serde_json::json!(*v as f64)),
            s.max_opt().map(|v| serde_json::json!(*v as f64)),
        ),
        ParquetStatistics::Double(s) => (
            s.min_opt().map(|v| serde_json::json!(*v)),
            s.max_opt().map(|v| serde_json::json!(*v)),
        ),
        ParquetStatistics::ByteArray(s) => (
            s.min_opt()
                .and_then(|v| v.as_utf8().ok())
                .map(|v| serde_json::json!(v)),
            s.max_opt()
                .and_then(|v| v.as_utf8().ok())
                .map(|v| serde_json::json!(v)),
        ),
        _ => return None,
    };
    Some(ColumnBounds {
        min,
        max,
        null_count: stats.null_count_opt().unwrap_or(0),
        distinct_count: stats.distinct_count_opt(),
    })
}

fn filter_prunes_split(split: &FileSplit, expr: &Expr, view: Option<&BloomPruneView>) -> bool {
    match expr {
        Expr::BinaryExpr(binary) => match binary.op {
            Operator::And => {
                filter_prunes_split(split, &binary.left, view)
                    || filter_prunes_split(split, &binary.right, view)
            }
            Operator::Or => {
                filter_prunes_split(split, &binary.left, view)
                    && filter_prunes_split(split, &binary.right, view)
            }
            _ => {
                let Some((column, predicate)) =
                    comparison_predicate(&binary.left, binary.op, &binary.right)
                else {
                    return false;
                };
                if split.can_prune_scalar(&column, &predicate) {
                    return true;
                }
                // Equality inside [min,max]: a persisted SBBF can still prove the
                // value absent from this row group.
                if let ScalarPredicate::Equal(value) = &predicate
                    && let Some(bloom) = persisted_bloom(split, &column, view)
                {
                    return parquet_bloom_prunes_split(bloom, std::slice::from_ref(value));
                }
                false
            }
        },
        Expr::IsNull(inner) => column_name(inner)
            .map(|column| split.can_prune_scalar(&column, &ScalarPredicate::IsNull))
            .unwrap_or(false),
        Expr::IsNotNull(inner) => column_name(inner)
            .map(|column| split.can_prune_scalar(&column, &ScalarPredicate::IsNotNull))
            .unwrap_or(false),
        Expr::InList(list) if !list.negated => {
            let Some(column) = column_name(&list.expr) else {
                return false;
            };
            let values = list
                .list
                .iter()
                .filter_map(literal_value)
                .collect::<Vec<_>>();
            if values.is_empty() {
                return false;
            }
            // Min/max zone-map first (cheap; exact for splits with a narrow key
            // range).
            if split.can_prune_scalar(&column, &ScalarPredicate::In(values.clone())) {
                return true;
            }
            // Spec SBBF point probe (any list size): prune iff every value is
            // definitely absent from the row group's persisted Bloom filter.
            if let Some(bloom) = persisted_bloom(split, &column, view)
                && parquet_bloom_prunes_split(bloom, &values)
            {
                return true;
            }
            // High-NDV semi-join fallback (TD-OLAP-3): the zone-map collapses
            // when the key set spans the split's [min,max]. Test the split's
            // distinct keys against the low-fpr in-list bloom and prune only when
            // *none* can be present; the FilterExec above re-checks exactly.
            if let Some(view) = view
                && values.len() >= view.min_keys
                && let (Some(inlist), Some(rg)) =
                    (view.inlist_blooms.get(&column), row_group_index(split))
            {
                let key = (split.file_path.clone(), rg, column.clone());
                if let Some(Some(row_group_bloom)) = view.row_group_blooms.get(&key) {
                    return parquet_bloom_prunes_split(row_group_bloom, &values);
                }
                if let Some(Some(split_keys)) = view.split_keys.get(&key) {
                    return bloom_prunes_split(inlist, split_keys);
                }
            }
            false
        }
        Expr::Between(between) if !between.negated => {
            let Some(column) = column_name(&between.expr) else {
                return false;
            };
            match (literal_value(&between.low), literal_value(&between.high)) {
                (Some(low), Some(high)) => {
                    split.can_prune_scalar(&column, &ScalarPredicate::Between(low, high))
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// The persisted row-group SBBF for `column` of this split, when the view
/// enables point-bloom probing and the prefetch loaded one.
fn persisted_bloom<'a>(
    split: &FileSplit,
    column: &str,
    view: Option<&'a BloomPruneView<'a>>,
) -> Option<&'a RowGroupBloom> {
    let view = view?;
    if !view.point_bloom {
        return None;
    }
    let rg = row_group_index(split)?;
    view.row_group_blooms
        .get(&(split.file_path.clone(), rg, column.to_string()))?
        .as_deref()
}

fn comparison_predicate(
    left: &Expr,
    op: Operator,
    right: &Expr,
) -> Option<(String, ScalarPredicate)> {
    if let (Some(column), Some(value)) = (column_name(left), literal_value(right)) {
        return scalar_predicate(op, value).map(|predicate| (column, predicate));
    }
    if let (Some(value), Some(column)) = (literal_value(left), column_name(right)) {
        return scalar_predicate(reverse_operator(op), value).map(|predicate| (column, predicate));
    }
    None
}

fn scalar_predicate(op: Operator, value: ScalarValue) -> Option<ScalarPredicate> {
    match op {
        Operator::Eq => Some(ScalarPredicate::Equal(value)),
        Operator::NotEq => Some(ScalarPredicate::NotEqual(value)),
        Operator::Lt => Some(ScalarPredicate::LessThan(value)),
        Operator::LtEq => Some(ScalarPredicate::LessThanOrEqual(value)),
        Operator::Gt => Some(ScalarPredicate::GreaterThan(value)),
        Operator::GtEq => Some(ScalarPredicate::GreaterThanOrEqual(value)),
        _ => None,
    }
}

fn reverse_operator(op: Operator) -> Operator {
    match op {
        Operator::Lt => Operator::Gt,
        Operator::LtEq => Operator::GtEq,
        Operator::Gt => Operator::Lt,
        Operator::GtEq => Operator::LtEq,
        other => other,
    }
}

fn column_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Column(column) => Some(column.name.clone()),
        Expr::Cast(cast) => column_name(&cast.expr),
        Expr::TryCast(cast) => column_name(&cast.expr),
        _ => None,
    }
}

fn literal_value(expr: &Expr) -> Option<ScalarValue> {
    match expr {
        Expr::Literal(value, _) => df_scalar_value(value),
        Expr::Cast(cast) => literal_value(&cast.expr),
        Expr::TryCast(cast) => literal_value(&cast.expr),
        _ => None,
    }
}

/// Register an object_store-backed Parquet location as a DataFusion table.
pub async fn register_object_store_parquet_location(
    ctx: &SessionContext,
    name: &str,
    location: &str,
    tenant: Option<&str>,
    stats_trust: proximadb_data_model::StatsTrust,
) -> DFResult<Arc<ObjectStoreParquetTable>> {
    let table = open_object_store_parquet_location(name, location, tenant, stats_trust).await?;
    ctx.register_table(name, table.clone())?;
    Ok(table)
}

/// Open the Parquet table at `location` without registering it — for a
/// provider that wraps it (the ADR-025 read-merge).
pub async fn open_object_store_parquet_location(
    name: &str,
    location: &str,
    tenant: Option<&str>,
    stats_trust: proximadb_data_model::StatsTrust,
) -> DFResult<Arc<ObjectStoreParquetTable>> {
    // Table-OPEN cache (TD-OLAP-4): on a hit, skip LIST + HEAD + footer discovery
    // and rebuild the table from cached metadata + a fresh per-query traced store.
    // Gated default-OFF; the cache is a pure function of the immutable snapshot,
    // invalidated on re-MATERIALIZE.
    // Statistics are looked up under the tenant-qualified key MATERIALIZE
    // publishes them under.
    let stats_key = crate::core::statistics::table_statistics_key(tenant, name);
    // A location-only key cannot pin an Iceberg snapshot: another writer can
    // publish a DV without changing any data path or calling local invalidation.
    // Bypass this optional cache for every potentially manifest-managed base,
    // including one that gains its first metadata after an earlier open.
    let cacheable = ObjectStoreParquetTable::table_base_of(location).is_none();
    if let Some(disc) = cacheable
        .then(|| super::table_open_cache::get(tenant, location))
        .flatten()
    {
        let table = Arc::new(
            ObjectStoreParquetTable::from_cached(&disc, location)?
                .with_table_name(stats_key.clone())
                .with_stats_trust(stats_trust),
        );
        crate::observability::io_trace::record_table_open(true);
        return Ok(table);
    }

    // TD-SPINE-4: the registration path defers manifest-selected footers to
    // `scan()` (kill-switch `PROXIMADB_OLAP_LAZY_FOOTER_DISABLE`).
    let table = Arc::new(
        ObjectStoreParquetTable::open_with(location, tenant, true)
            .await?
            .with_table_name(stats_key)
            .with_stats_trust(stats_trust),
    );
    if cacheable {
        super::table_open_cache::insert(tenant, location, table.discovery());
    }
    crate::observability::io_trace::record_table_open(false);
    Ok(table)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::common::{Column, ScalarValue as DfScalarValue};
    use datafusion::logical_expr::BinaryExpr;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    use parquet::schema::types::ColumnPath;

    fn write_two_row_group_parquet(path: &std::path::Path) -> SchemaRef {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8, false),
            Field::new("x", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "a", "b", "b"])),
                Arc::new(Int64Array::from(vec![1_i64, 2, 100, 101])),
            ],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .build();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        schema
    }

    fn write_kx_parquet(path: &std::path::Path, ks: &[&str], xs: &[i64]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8, false),
            Field::new("x", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ks.to_vec())),
                Arc::new(Int64Array::from(xs.to_vec())),
            ],
        )
        .unwrap();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    /// Publish every parquet under `{root}/data` as the next metadata version.
    async fn publish_listed(root: &std::path::Path, snapshot_id: i64) -> String {
        use proximadb_storage_common::object_store_bridge::{
            IcebergSnapshotField, ObjectStoreBridge,
        };
        let base_url = format!("file://{}", root.display());
        let bridge = IcebergObjectStoreBridge::from_url(&base_url).unwrap();
        let field = |id, name: &str, ty: &str| IcebergSnapshotField {
            id,
            name: name.into(),
            type_name: ty.into(),
            required: true,
        };
        bridge
            .publish_iceberg_table(
                &Path::from("data"),
                METADATA_SUBPREFIX,
                "00000000-0000-0000-0000-000000000002",
                &format!("{base_url}/data"),
                &[field(1, "k", "string"), field(2, "x", "long")],
                snapshot_id,
                snapshot_id,
                true,
            )
            .await
            .expect("publish snapshot");
        base_url
    }

    async fn count_where(table: ObjectStoreParquetTable, predicate: &str) -> i64 {
        let ctx = SessionContext::new();
        ctx.register_table("t", Arc::new(table)).unwrap();
        let batches = ctx
            .sql(&format!("SELECT COUNT(*) FROM t WHERE {predicate}"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0)
    }

    /// TD-SPINE-4: manifest bounds drop whole files before row-group pruning,
    /// and never a file holding a matching row (boundary values included).
    #[tokio::test]
    async fn manifest_bounds_prune_files_but_never_a_matching_one() {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        std::fs::create_dir(&data).unwrap();
        write_kx_parquet(&data.join("a.parquet"), &["apple", "berry"], &[1, 2]);
        write_kx_parquet(&data.join("b.parquet"), &["melon", "peach"], &[100, 101]);
        let base = publish_listed(tmp.path(), 1).await;
        let location = format!("{base}/data");
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        assert_eq!(table.manifest_file_stats.len(), 2, "bounds for both files");
        let file_of = |name: &str| {
            table
                .manifest_file_stats
                .keys()
                .find(|k| k.ends_with(name))
                .cloned()
                .unwrap()
        };
        let (a, b) = (file_of("a.parquet"), file_of("b.parquet"));
        // Boundary values keep exactly the file that holds them.
        assert_eq!(
            table.manifest_pruned_files(&[eq_i64("x", 2)]),
            HashSet::from([b.clone()])
        );
        assert_eq!(
            table.manifest_pruned_files(&[eq_i64("x", 100)]),
            HashSet::from([a.clone()])
        );
        assert_eq!(table.manifest_pruned_files(&[gt_filter("x", 101)]).len(), 2);
        assert!(table.manifest_pruned_files(&[gt_filter("x", 1)]).len() <= 1);
        // End to end the counts are unchanged by pruning.
        for (predicate, expected) in [
            ("x = 2", 1),
            ("x = 100", 1),
            ("x >= 101", 1),
            ("x <= 1", 1),
            ("x > 101", 0),
            ("k = 'peach'", 1),
            ("k >= 'berry'", 3),
            ("k IS NULL", 0),
        ] {
            let table = ObjectStoreParquetTable::open(&location).await.unwrap();
            assert_eq!(count_where(table, predicate).await, expected, "{predicate}");
        }
    }

    /// TD-SPINE-4: the second open of an unchanged version is served from the
    /// manifest cache (proved by deleting the manifest list it would read),
    /// and a NEW commit is seen by the next open (the LIST still runs).
    #[tokio::test]
    async fn manifest_cache_hit_is_identical_and_a_new_commit_is_seen() {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        std::fs::create_dir(&data).unwrap();
        write_kx_parquet(&data.join("a.parquet"), &["apple", "berry"], &[1, 2]);
        let base = publish_listed(tmp.path(), 1).await;
        let location = format!("{base}/data");
        let first = ObjectStoreParquetTable::open_for_tenant(&location, Some("t1"))
            .await
            .unwrap();
        let first_splits: Vec<String> = first.splits.iter().map(|s| s.split_id.clone()).collect();
        // Remove v0's manifest list: only a cache hit can still open v0.
        let metadata_dir = tmp.path().join(METADATA_SUBPREFIX);
        let mut removed = 0;
        for entry in std::fs::read_dir(&metadata_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.to_string_lossy().ends_with("-list.avro") {
                std::fs::remove_file(&path).unwrap();
                removed += 1;
            }
        }
        assert_eq!(removed, 1);
        let second = ObjectStoreParquetTable::open_for_tenant(&location, Some("t1"))
            .await
            .expect("served from the manifest cache");
        let second_splits: Vec<String> = second.splits.iter().map(|s| s.split_id.clone()).collect();
        assert_eq!(
            first_splits, second_splits,
            "a hit returns the same selection"
        );
        assert_eq!(second.manifest_file_stats.len(), 1);
        assert_eq!(count_where(second, "x > 0").await, 2);
        // A new commit (v1 adds b.parquet) is visible on the very next open.
        write_kx_parquet(&data.join("b.parquet"), &["melon"], &[100]);
        publish_listed(tmp.path(), 2).await;
        let third = ObjectStoreParquetTable::open_for_tenant(&location, Some("t1"))
            .await
            .unwrap();
        assert_eq!(third.snapshot_version(), Some(1));
        assert_eq!(count_where(third, "x > 0").await, 3);
    }

    /// TD-SPINE-4 lazy footers: through the registration path, a filter
    /// whose manifest bounds prune K of N files reads N−K footers (the first
    /// file, the schema source, is read at open and counts once); a filter
    /// matching every file reads N (negative control); the kill-switch
    /// restores the eager N. Answers are identical in every mode, and the
    /// whole-table statistics wait for every footer.
    #[tokio::test]
    async fn lazy_footers_skip_files_the_manifest_prunes() {
        use crate::observability::io_trace;
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        std::fs::create_dir(&data).unwrap();
        write_kx_parquet(&data.join("a.parquet"), &["apple", "berry"], &[1, 2]);
        write_kx_parquet(&data.join("b.parquet"), &["melon", "peach"], &[100, 101]);
        write_kx_parquet(&data.join("c.parquet"), &["plum", "quince"], &[200, 201]);
        write_kx_parquet(&data.join("d.parquet"), &["sloe", "ugli"], &[300, 301]);
        let base = publish_listed(tmp.path(), 1).await;
        let location = format!("{base}/data");

        async fn measure(location: &str, lazy: bool, predicate: &str) -> (i64, u64, u64) {
            // SAFETY: nextest runs each test in its own process; the switch is
            // read per open, single-threaded here.
            unsafe {
                if lazy {
                    std::env::remove_var(LAZY_FOOTER_DISABLE_ENV);
                } else {
                    std::env::set_var(LAZY_FOOTER_DISABLE_ENV, "1");
                }
            }
            let predicate = predicate.to_string();
            let location = location.to_string();
            io_trace::scope(async move {
                let ctx = SessionContext::new();
                register_object_store_parquet_location(
                    &ctx,
                    "t",
                    &location,
                    None,
                    proximadb_data_model::StatsTrust::Trusted,
                )
                .await
                .unwrap();
                let batches = ctx
                    .sql(&format!("SELECT COUNT(*) FROM t WHERE {predicate}"))
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                let count = batches[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .value(0);
                let snap = io_trace::snapshot().expect("snapshot inside scope");
                (count, snap.parquet_footer_reads, snap.manifest_files_pruned)
            })
            .await
        }

        // (predicate, rows, footers read lazily, files pruned)
        for (predicate, rows, lazy_footers, pruned) in [
            // Keeps only the first file: K = 3 pruned, N − K = 1 footer.
            ("x <= 2", 2, 1, 3),
            // Keeps only the last: its footer plus the schema source.
            ("x >= 300", 2, 2, 3),
            ("x > 150", 4, 3, 2),
            // Negative control: every file matches.
            ("x > 0", 8, 4, 0),
        ] {
            let (lazy_rows, lazy_reads, lazy_pruned) = measure(&location, true, predicate).await;
            let (eager_rows, eager_reads, eager_pruned) =
                measure(&location, false, predicate).await;
            assert_eq!(lazy_rows, rows, "{predicate}: lazy answer");
            assert_eq!(eager_rows, rows, "{predicate}: eager answer");
            assert_eq!(lazy_reads, lazy_footers, "{predicate}: lazy footer reads");
            assert_eq!(
                eager_reads, 4,
                "{predicate}: the kill-switch reads every footer"
            );
            assert_eq!(lazy_pruned, pruned, "{predicate}");
            assert_eq!(eager_pruned, pruned, "{predicate}");
        }

        // TD-PLANSTATS-1: lazy tables synthesize whole-table `statistics()`
        // immediately from cached `FileManifestStats` with ZERO extra footer
        // reads, while `estimated_rows`/`aggregate_numeric_bounds` wait for
        // footers; once all footers resolve, `statistics()` matches eager.
        unsafe { std::env::remove_var(LAZY_FOOTER_DISABLE_ENV) };
        let lazy = ObjectStoreParquetTable::open_with(&location, None, true)
            .await
            .unwrap();
        let eager = ObjectStoreParquetTable::open(&location).await.unwrap();
        assert!(!lazy.footers_complete());
        assert_eq!(lazy.estimated_rows(), None);
        assert_eq!(lazy.aggregate_numeric_bounds("x"), None);
        let manifest_stats = lazy
            .statistics()
            .expect("TD-PLANSTATS-1: lazy table exposes manifest-backed statistics at open");
        assert_eq!(
            manifest_stats.num_rows,
            datafusion_common::stats::Precision::Exact(8)
        );
        assert_eq!(lazy.schema(), eager.schema(), "same planning schema");
        let lazy = Arc::new(lazy);
        let ctx = SessionContext::new();
        ctx.register_table("t", lazy.clone()).unwrap();
        ctx.sql("SELECT COUNT(*) FROM t")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert!(lazy.footers_complete());
        assert_eq!(lazy.estimated_rows(), eager.estimated_rows());
        assert_eq!(lazy.split_count(), eager.split_count());
        assert_eq!(
            lazy.aggregate_numeric_bounds("x"),
            eager.aggregate_numeric_bounds("x")
        );
        assert_eq!(lazy.statistics(), eager.statistics());
    }

    fn gt_filter(column: &str, value: i64) -> Expr {
        Expr::BinaryExpr(BinaryExpr::new(
            Box::new(Expr::Column(Column::from_name(column))),
            Operator::Gt,
            Box::new(Expr::Literal(DfScalarValue::Int64(Some(value)), None)),
        ))
    }

    #[test]
    fn normalize_schema_for_planning_strips_field_metadata_only() {
        let mut field_meta = std::collections::HashMap::new();
        field_meta.insert("proxima_column_id".to_string(), "2".to_string());
        let mut file_meta = std::collections::HashMap::new();
        file_meta.insert("format".to_string(), "proximadb".to_string());
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, true).with_metadata(field_meta),
                Field::new("name", DataType::Utf8, false),
            ],
            file_meta.clone(),
        ));

        let normalized = ObjectStoreParquetTable::normalize_schema_for_planning(schema);
        // Field metadata (the catalog's proxima_column_id / comment tags) is
        // stripped — it can never match a SQL-declared CTE column in DataFusion's
        // recursive-CTE field comparison.
        assert!(normalized.field(0).metadata().is_empty());
        assert!(normalized.field(1).metadata().is_empty());
        // Names / types / nullability are preserved.
        assert_eq!(normalized.field(0).name(), "id");
        assert_eq!(normalized.field(0).data_type(), &DataType::Int64);
        assert!(normalized.field(0).is_nullable());
        assert_eq!(normalized.field(1).name(), "name");
        // Schema-level (file) metadata is kept.
        assert_eq!(normalized.metadata(), &file_meta);
    }

    async fn open_two_row_group_table() -> (tempfile::TempDir, ObjectStoreParquetTable) {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        (tmp, table)
    }

    #[tokio::test]
    async fn opens_bridge_base_prefix_and_discovers_data_parquet() {
        let (_tmp, table) = open_two_row_group_table().await;
        assert_eq!(table.split_count(), 2);
        assert_eq!(table.schema().fields().len(), 2);
    }

    /// TD-USUB-10 slice 0 — **the decisive test.** When a snapshot manifest
    /// exists, file selection comes from the manifest, so a parquet object that
    /// is present on disk but NOT in the snapshot is excluded.
    ///
    /// Directory listing would union it. That is exactly the failure incremental
    /// publication would otherwise introduce: fresh-name writes accumulate
    /// generations, and a re-publish with fewer parts leaves a stale tail — and a
    /// listing reader silently merges them into one wrong answer. Nothing errors;
    /// the row set is simply from several generations at once.
    #[tokio::test]
    async fn manifest_selection_excludes_a_parquet_not_in_the_snapshot() {
        let tmp = tempfile::tempdir().unwrap();
        let base_url = publish_snapshot_then_add_stale_part(tmp.path()).await;

        let location = format!("{base_url}/data");
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();

        // 2 row groups from part-0 ONLY. Listing would have produced 4.
        assert_eq!(
            table.split_count(),
            2,
            "manifest-driven selection must exclude the unreferenced parquet; \
             a listing reader would union it and return two generations of rows"
        );
    }

    /// A published table whose `data/` holds `part-0.parquet` (named by the
    /// snapshot) plus `part-9-stale.parquet` (written after it, unreferenced).
    /// Returns the table base URL. Shared with the DuckDB view test so both
    /// routes are checked against the same layout.
    pub(crate) async fn publish_snapshot_then_add_stale_part(root: &std::path::Path) -> String {
        use proximadb_storage_common::object_store_bridge::{
            IcebergSnapshotField, ObjectStoreBridge,
        };

        let data_dir = root.join("data");
        std::fs::create_dir(&data_dir).unwrap();
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));

        // Publish a snapshot while ONLY part-0 exists, so the manifest names it alone.
        let base_url = format!("file://{}", root.display());
        let bridge = IcebergObjectStoreBridge::from_url(&base_url).unwrap();
        let fields = vec![
            IcebergSnapshotField {
                id: 1,
                name: "k".into(),
                type_name: "string".into(),
                required: true,
            },
            IcebergSnapshotField {
                id: 2,
                name: "x".into(),
                type_name: "long".into(),
                required: true,
            },
        ];
        bridge
            .publish_iceberg_table(
                &Path::from("data"),
                METADATA_SUBPREFIX,
                "00000000-0000-0000-0000-000000000001",
                &format!("{base_url}/data"),
                &fields,
                1,
                1,
                true,
            )
            .await
            .expect("publish snapshot");

        // NOW add a stray object the snapshot does not reference — a stale part
        // from an earlier/later generation.
        write_two_row_group_parquet(&data_dir.join("part-9-stale.parquet"));
        base_url
    }

    /// Publish a snapshot carrying one deletion vector over `part-0.parquet`
    /// (4 rows in 2 row groups) deleting file positions 0 (`a,1`) and 3
    /// (`b,101`). Returns the table's base URL. Shared by the DataFusion-leaf
    /// and DuckDB-view delete tests so both routes prove the same snapshot.
    pub(crate) async fn publish_snapshot_with_deletion_vector(root: &std::path::Path) -> String {
        publish_snapshot_with_positions(root, &[0, 3]).await
    }

    async fn publish_snapshot_with_positions(root: &std::path::Path, positions: &[u64]) -> String {
        use proximadb_iceberg_engine::deletion_vector::PositionDeletes;
        use proximadb_iceberg_engine::iceberg;

        let data_dir = root.join("data");
        std::fs::create_dir(&data_dir).unwrap();
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));

        let base_url = format!("file://{}", root.display());
        let bridge = IcebergObjectStoreBridge::from_url(&base_url).unwrap();
        let data_file = Path::from("data/part-0.parquet");
        let mut dv = PositionDeletes::new();
        for &position in positions {
            dv.insert(position);
        }
        let metas = bridge
            .write_deletion_vectors(&Path::from("data/dv-0.puffin"), &[(data_file.clone(), &dv)])
            .await
            .expect("write deletion vector");
        let fields = vec![
            iceberg::IcebergField {
                id: 1,
                name: "k".into(),
                type_name: "string".into(),
                required: true,
            },
            iceberg::IcebergField {
                id: 2,
                name: "x".into(),
                type_name: "long".into(),
                required: true,
            },
        ];
        bridge
            .publish_iceberg_files_with_deletes(
                &[data_file],
                &metas,
                None,
                METADATA_SUBPREFIX,
                "00000000-0000-0000-0000-000000000002",
                &format!("{base_url}/data"),
                &fields,
                1,
                1,
            )
            .await
            .expect("publish snapshot with deletes");
        base_url
    }

    #[test]
    fn deletion_statistics_subtract_only_surviving_row_groups() {
        use datafusion_common::stats::Precision;
        let all = vec![
            FileSplit::new_row_group("a.parquet".into(), 0, 0, 100, 5),
            FileSplit::new_row_group("a.parquet".into(), 1, 100, 100, 5),
            FileSplit::new_row_group("b.parquet".into(), 0, 0, 100, 5),
        ];
        let mut a = PositionDeletes::new();
        for pos in [0, 1, 6] {
            a.insert(pos);
        }
        let mut b = PositionDeletes::new();
        b.insert(0);
        let deletions = HashMap::from([
            ("a.parquet".into(), Arc::new(a)),
            ("b.parquet".into(), Arc::new(b)),
        ]);
        for (surviving, physical, expected) in [
            (all.as_slice(), 15, 11),
            (&all[1..2], 5, 4),
            (&all[2..], 5, 4),
            (&all[0..0], 0, 0),
        ] {
            let mut stats = Statistics::new_unknown(&Schema::empty());
            stats.num_rows = Precision::Exact(physical);
            ObjectStoreParquetTable::apply_deletion_statistics(
                &deletions, &all, surviving, &mut stats,
            );
            assert_eq!(stats.num_rows, Precision::Exact(expected));
        }
    }

    /// P2.4 slice 3b: the snapshot's deletion vectors are applied on the
    /// DataFusion route — deleted rows are invisible to the scan, both with and
    /// without a WHERE predicate (the predicate path disables page pruning for
    /// deleted files so positions stay aligned), and COUNT(*) sees the
    /// post-delete row count.
    #[tokio::test]
    async fn deletion_vectors_hide_their_rows_from_the_scan() {
        let tmp = tempfile::tempdir().unwrap();
        let base_url = publish_snapshot_with_deletion_vector(tmp.path()).await;

        let ctx = SessionContext::new();
        register_object_store_parquet_location(
            &ctx,
            "t",
            &format!("{base_url}/data"),
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .await
        .expect("register");

        let all = ctx
            .sql("SELECT k, x FROM t ORDER BY x")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let rows: Vec<(String, i64)> = all
            .iter()
            .flat_map(|b| {
                (0..b.num_rows()).map(move |r| {
                    (
                        b.column(0)
                            .as_any()
                            .downcast_ref::<StringArray>()
                            .unwrap()
                            .value(r)
                            .to_string(),
                        b.column(1)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .value(r),
                    )
                })
            })
            .collect();
        // positions 0 (a,1) and 3 (b,101) deleted by the vector.
        assert_eq!(rows, vec![("a".into(), 2), ("b".into(), 100)]);

        let filtered = ctx
            .sql("SELECT x FROM t WHERE x > 50")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let xs: Vec<i64> = filtered
            .iter()
            .flat_map(|b| {
                (0..b.num_rows()).map(move |r| {
                    b.column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(r)
                })
            })
            .collect();
        assert_eq!(xs, vec![100], "deleted 101 stays invisible under a filter");

        let count = ctx
            .sql("SELECT COUNT(*) FROM t")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let n: i64 = count[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(n, 2, "COUNT(*) sees the post-delete row count");

        // The footer-derived statistics are delete-adjusted on BOTH the
        // provider path and the scan-exec path the aggregate rewrite reads:
        // num_rows is the post-delete count, and per-column EXACT stats are
        // demoted (a deleted row may have held the extreme or the only NULL).
        let table = ObjectStoreParquetTable::open(&format!("{base_url}/data"))
            .await
            .unwrap();
        assert!(
            table.native_scan_inputs().is_none(),
            "native file-only scan must decline a DV snapshot"
        );
        let stats = datafusion::catalog::TableProvider::statistics(&table)
            .expect("footer-backed statistics");
        use datafusion_common::stats::Precision;
        assert_eq!(stats.num_rows, Precision::Exact(2), "post-delete num_rows");
        assert_eq!(
            stats.column_statistics[0].null_count,
            Precision::Inexact(0),
            "exact null_count demoted under deletions"
        );
    }

    #[tokio::test]
    async fn deletion_vector_positions_must_belong_to_the_data_file() {
        let tmp = tempfile::tempdir().unwrap();
        let base = publish_snapshot_with_positions(tmp.path(), &[4]).await;
        let error = ObjectStoreParquetTable::open(&format!("{base}/data"))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("position outside data file"));
    }

    #[tokio::test]
    async fn deletion_vectors_preserve_counts_for_empty_projections_and_all_deleted_files() {
        for (positions, expected) in [(vec![0, 3], 2), (vec![0, 1, 2, 3], 0)] {
            let tmp = tempfile::tempdir().unwrap();
            let base = publish_snapshot_with_positions(tmp.path(), &positions).await;
            let table = ObjectStoreParquetTable::open(&format!("{base}/data"))
                .await
                .unwrap();
            let reader = table.reader(
                &[],
                SpecPruneConfig {
                    page_prune: true,
                    bloom_read: true,
                },
            );
            let mut rows = 0;
            for split in &table.splits {
                let mut batches = reader.read_split(split, Some(&[]), 1).await.unwrap();
                while let Some(batch) = batches.next().await {
                    let batch = batch.unwrap();
                    assert_eq!(batch.num_columns(), 0);
                    rows += batch.num_rows();
                }
            }
            assert_eq!(rows, expected);
        }
    }

    #[tokio::test]
    async fn manifest_tables_ignore_a_stale_path_only_cache_entry() {
        let tmp = tempfile::tempdir().unwrap();
        let base = publish_snapshot_with_deletion_vector(tmp.path()).await;
        let location = format!("{base}/data");
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        let mut stale = table.discovery();
        stale.deletions.clear();
        // With PROXIMADB_OLAP_TABLE_CACHE=1 this simulates a pre-DV cached open.
        super::super::table_open_cache::insert(None, &location, stale);
        let reopened = open_object_store_parquet_location(
            "t",
            &location,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .await
        .unwrap();
        assert_eq!(reopened.deletions.len(), 1);
        let selected = ObjectStoreParquetTable::manifest_selected_snapshot(&location)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            selected.deletions[0].0, selected.uris[0],
            "DuckDB DV URI must match the data URI"
        );
    }

    /// Fail closed: once a metadata log exists, an unreadable `metadata.json`
    /// must fail the open. Falling back to listing here would read the stale
    /// part beside the current one and return two generations of rows.
    #[tokio::test]
    async fn unreadable_manifest_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let base_url = publish_snapshot_then_add_stale_part(tmp.path()).await;
        let metadata_dir = tmp.path().join(METADATA_SUBPREFIX);
        let mut garbled = 0;
        for entry in std::fs::read_dir(&metadata_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.to_string_lossy().ends_with(".metadata.json") {
                std::fs::write(&path, b"{ not json").unwrap();
                garbled += 1;
            }
        }
        assert_eq!(garbled, 1, "fixture publishes exactly one metadata version");

        let location = format!("{base_url}/data");
        let err = ObjectStoreParquetTable::open(&location)
            .await
            .expect_err("an unreadable manifest must not fall back to listing");
        assert!(
            err.to_string().contains("snapshot manifest"),
            "unexpected error: {err}"
        );
        let err = ObjectStoreParquetTable::manifest_selected_snapshot(&location)
            .await
            .expect_err("the shared selection helper fails closed too");
        assert!(err.to_string().contains("snapshot manifest"), "{err}");
    }

    /// Control: with no metadata present, selection falls back to listing —
    /// today's behaviour, and what keeps this mixed-read-safe for external
    /// parquet directories and for tables published before manifests existed.
    #[tokio::test]
    async fn without_a_manifest_selection_falls_back_to_listing() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));
        write_two_row_group_parquet(&data_dir.join("part-1.parquet"));

        let location = format!("file://{}/data", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        assert_eq!(
            table.split_count(),
            4,
            "no manifest ⇒ list the directory, which sees both objects"
        );
    }

    /// Only the published `{base}/data` shape can reach a sibling `metadata/`
    /// directory, so anything else must not attempt manifest selection.
    #[test]
    fn table_base_is_derived_only_from_a_data_location() {
        assert_eq!(
            ObjectStoreParquetTable::table_base_of("file:///w/t/data"),
            Some("file:///w/t".to_string())
        );
        assert_eq!(
            ObjectStoreParquetTable::table_base_of("file:///w/t/data/"),
            Some("file:///w/t".to_string())
        );
        // Not a published data dir — external parquet directory.
        assert_eq!(ObjectStoreParquetTable::table_base_of("file:///w/t"), None);
        assert_eq!(
            ObjectStoreParquetTable::table_base_of("file:///w/t/other"),
            None
        );
    }

    #[tokio::test]
    async fn aggregate_numeric_bounds_reduces_min_max_across_row_groups() {
        // Two row groups: x = [1,2] and [100,101]. Footer elision must reduce to
        // min-of-mins=1, max-of-maxes=101 across BOTH splits (not just the first).
        let (_tmp, table) = open_two_row_group_table().await;
        assert_eq!(table.split_count(), 2, "two row groups");

        let (min, max, nulls) = table.aggregate_numeric_bounds("x").expect("numeric bounds");
        assert_eq!(min, 1.0, "min-of-mins across both row groups");
        assert_eq!(max, 101.0, "max-of-maxes across both row groups");
        assert_eq!(nulls, 0);
        // A truncated-stats / string column reduces to numeric `None` (→ scan).
        assert!(
            table.aggregate_numeric_bounds("k").is_none()
                || table.aggregate_numeric_bounds("k").unwrap().0.is_nan(),
            "string column has no numeric bounds"
        );
        // A missing column → None (never a wrong bound).
        assert!(table.aggregate_numeric_bounds("nope").is_none());
    }

    #[tokio::test]
    async fn native_scan_inputs_yields_distinct_files_with_sizes_and_schema() {
        // Two row groups live in ONE file → the native scan (whole-file) must see a
        // single distinct file, with a footer byte size and the full 2-column schema.
        let (_tmp, table) = open_two_row_group_table().await;
        assert_eq!(table.split_count(), 2, "two row groups");

        let (_store, files, schema) = table
            .native_scan_inputs()
            .expect("delete-free native input");
        assert_eq!(
            files.len(),
            1,
            "two row groups collapse to one distinct file"
        );
        assert!(files[0].0.as_ref().ends_with("part-0.parquet"));
        assert!(
            files[0].1.is_some_and(|sz| sz > 0),
            "footer byte size present"
        );
        assert_eq!(schema.fields().len(), 2, "full file schema (k, x)");
    }

    #[tokio::test]
    async fn estimated_rows_and_bytes_sum_row_group_footer_stats() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        // Two row groups of 2 rows each → 4 rows total.
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        assert_eq!(table.split_count(), 2);
        assert_eq!(table.estimated_rows(), Some(4));
        assert!(
            table.estimated_bytes().unwrap_or(0) > 0,
            "row-group byte sizes are present in the footer"
        );
    }

    #[tokio::test]
    async fn table_provider_statistics_projects_footer_bounds() {
        use datafusion_common::stats::Precision;

        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();

        // Provider path — value bounds are gated default-OFF
        // (`df_stats_value_bounds_enabled`), but rows/bytes/nulls always flow.
        let stats = TableProvider::statistics(&table).expect("footer-backed statistics");
        assert_eq!(stats.num_rows, Precision::Exact(4));
        // Schema-width contract: one entry per table column.
        assert_eq!(stats.column_statistics.len(), 2);
        // `null_count` is exact footer metadata → `Exact` (gate-independent; enables
        // `COUNT(col)` elision).
        assert_eq!(stats.column_statistics[1].null_count, Precision::Exact(0));
        assert_eq!(
            stats.column_statistics[1].min_value,
            Precision::Absent,
            "value bounds stay Absent while the gate is off (default)"
        );

        // With bounds enabled: min-of-mins / max-of-maxes across row groups.
        let full = statistics_from_splits(
            &table.splits,
            &table.schema,
            None,
            true,
            proximadb_data_model::StatsTrust::Trusted,
        );
        let k = &full.column_statistics[0];
        assert_eq!(
            k.min_value,
            Precision::Inexact(DfScalarValue::Utf8(Some("a".to_string())))
        );
        assert_eq!(
            k.max_value,
            Precision::Inexact(DfScalarValue::Utf8(Some("b".to_string())))
        );
        // Numeric column: parquet min/max are exact → `Exact` (elidable MIN/MAX);
        // null_count exact for every type. (The string column `k` above stays
        // Inexact — parquet truncates BYTE_ARRAY stats.)
        let x = &full.column_statistics[1];
        assert_eq!(x.min_value, Precision::Exact(DfScalarValue::Int64(Some(1))));
        assert_eq!(
            x.max_value,
            Precision::Exact(DfScalarValue::Int64(Some(101)))
        );
        assert_eq!(x.null_count, Precision::Exact(0));
    }

    /// TD-OLAP-3 slice A: with `supports_filters_pushdown` (Inexact), a WHERE
    /// predicate planned through a real DataFusion session reaches `scan()`
    /// and prunes row-group splits — previously the optimizer kept it in a
    /// FilterExec and `scan()` saw an empty filter list (dormant pruning).
    #[tokio::test]
    async fn where_predicate_reaches_scan_and_prunes_splits() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));

        let location = format!("file://{}", tmp.path().display());
        let ctx = SessionContext::new();
        register_object_store_parquet_location(
            &ctx,
            "t",
            &location,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .await
        .unwrap();

        // Row group 1 holds x ∈ {1,2}; row group 2 holds x ∈ {100,101}.
        let df = ctx.sql("SELECT x FROM t WHERE x > 50").await.unwrap();
        let plan = df.create_physical_plan().await.unwrap();

        fn find_scan(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
            if let Some(scan) = plan.downcast_ref::<ProximaScanExec>() {
                return Some(scan.total_split_count());
            }
            plan.children().iter().find_map(|c| find_scan(c))
        }
        let splits = find_scan(&plan).expect("plan contains a ProximaScanExec");
        assert_eq!(
            splits, 1,
            "the WHERE predicate must reach scan() and prune the disjoint row group"
        );

        // Correctness: the FilterExec above still applies exact semantics.
        let rows = ctx
            .sql("SELECT x FROM t WHERE x > 50")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let total: usize = rows.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 2, "exactly the two rows with x > 50");
    }

    #[tokio::test]
    async fn prunes_row_groups_from_parquet_min_max_statistics() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        write_two_row_group_parquet(&data_dir.join("part-0.parquet"));

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        let filters = vec![gt_filter("x", 50)];

        assert_eq!(table.split_count(), 2);
        assert_eq!(table.pruned_split_count(&filters), 1);
    }

    // ---- TD-OLAP-3 bloom semi-join --------------------------------------

    /// Two row groups, one Int64 key column, contents controlled per group via
    /// an explicit `flush()` between the two write batches.
    fn write_int_key_parquet(path: &std::path::Path, rg0: &[i64], rg1: &[i64]) -> SchemaRef {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();
        let b0 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(rg0.to_vec()))],
        )
        .unwrap();
        writer.write(&b0).unwrap();
        writer.flush().unwrap(); // seal row group 0
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(rg1.to_vec()))],
        )
        .unwrap();
        writer.write(&b1).unwrap();
        writer.close().unwrap();
        schema
    }

    fn in_list_i64(column: &str, values: &[i64]) -> Expr {
        Expr::InList(datafusion::logical_expr::expr::InList::new(
            Box::new(Expr::Column(Column::from_name(column))),
            values
                .iter()
                .map(|&v| Expr::Literal(DfScalarValue::Int64(Some(v)), None))
                .collect(),
            false,
        ))
    }

    /// The headline case: an in-list whose min/max window overlaps a row group
    /// but whose keys are all absent from it. Min/max cannot prune; the bloom
    /// can. Proves the bloom prunes strictly more than the zone-map here.
    #[tokio::test]
    async fn bloom_semijoin_prunes_where_minmax_collapses() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        // rg0 = a few odds spanning [1,199]; rg1 = 1000..=1099.
        let odds: Vec<i64> = vec![1, 51, 99, 149, 199];
        let far: Vec<i64> = (1000..=1099).collect();
        write_int_key_parquet(&data_dir.join("part-0.parquet"), &odds, &far);

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        assert_eq!(table.split_count(), 2);

        // Even keys 2..=300: each ∈ [1,199] for rg0 (min/max cannot prune) but
        // none is actually present (rg0 holds only odds); all < 1000 for rg1.
        let evens: Vec<i64> = (2..=300).step_by(2).collect();
        let filters = vec![in_list_i64("k", &evens)];
        let on = SemijoinConfig {
            enabled: true,
            min_keys: 4,
        };
        let off = SemijoinConfig {
            enabled: false,
            min_keys: 4,
        };

        // Baseline (min/max only): rg1 pruned, rg0 survives.
        assert_eq!(table.prune_splits(&filters, off).len(), 1);

        // With split keys prefetched: rg0 is also pruned — each of its odd keys
        // misses the even-keyed in-list bloom.
        table
            .prepare_split_keys(&filters, on, SpecPruneConfig::from_env())
            .await;
        assert_eq!(
            table.prune_splits(&filters, on).len(),
            0,
            "bloom prunes the row group whose collapsed min/max window could not"
        );
    }

    /// Correctness invariant (mandate #2/#8): a split that DOES contain a probe
    /// key must never be pruned. A false-negative prune would drop real rows.
    #[tokio::test]
    async fn bloom_semijoin_never_prunes_split_with_a_match() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        let odds: Vec<i64> = (1..=199).step_by(2).collect();
        let far: Vec<i64> = (1000..=1099).collect();
        write_int_key_parquet(&data_dir.join("part-0.parquet"), &odds, &far);

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();

        // In-list of odd keys that ARE present in rg0 (plus some absent evens).
        let mut present: Vec<i64> = (1..=197).step_by(2).collect();
        present.extend([2_i64, 4, 6, 8]);
        let filters = vec![in_list_i64("k", &present)];
        let on = SemijoinConfig {
            enabled: true,
            min_keys: 4,
        };
        table
            .prepare_split_keys(&filters, on, SpecPruneConfig::from_env())
            .await;
        let survivors = table.prune_splits(&filters, on);
        assert_eq!(survivors.len(), 1, "rg0 contains matches and must survive");
        assert_eq!(
            row_group_index(&survivors[0]),
            Some(0),
            "the surviving split is the one holding the matching keys"
        );
    }

    /// No-false-negative at the bloom layer: every in-list key must report
    /// `might_contain == true` through the same encoding the split side uses —
    /// so a split key that really is in the in-list can never be pruned away.
    #[test]
    fn inlist_bloom_has_no_false_negative() {
        let values: Vec<ScalarValue> = (1..=500).map(ScalarValue::Int64).collect();
        let bloom = build_inlist_bloom(KeyFamily::Int, &values);
        assert_eq!(bloom.family, KeyFamily::Int);
        for v in &values {
            let bytes = probe_key_bytes(KeyFamily::Int, v).unwrap();
            assert!(
                bloom.filter.might_contain(&bytes),
                "in-list key {v:?} must not be a bloom false negative"
            );
        }
    }

    /// `build_split_keys` reads exactly the distinct values of the key column.
    #[tokio::test]
    async fn build_split_keys_reads_distinct_column_values() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        // rg0 has a duplicate (7 appears twice) → 3 distinct keys.
        write_int_key_parquet(&data_dir.join("part-0.parquet"), &[7, 7, 9, 11], &[1000]);

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        let sk = table
            .build_split_keys(&table.file_sizes, &table.splits[0].file_path, 0, "k")
            .await
            .expect("keys read for the Int64 column");
        assert_eq!(sk.family, KeyFamily::Int);
        let mut got: Vec<i64> = sk
            .keys
            .iter()
            .map(|b| i64::from_le_bytes(b.as_slice().try_into().unwrap()))
            .collect();
        got.sort_unstable();
        assert_eq!(got, vec![7, 9, 11]);
    }

    /// `bloom_prunes_split`: prunes on a disjoint key set, keeps on any overlap.
    #[test]
    fn bloom_prunes_split_only_when_disjoint() {
        let evens: Vec<ScalarValue> = (2..=200).step_by(2).map(ScalarValue::Int64).collect();
        let inlist = build_inlist_bloom(KeyFamily::Int, &evens);

        let enc = |vs: &[i64]| SplitKeys {
            family: KeyFamily::Int,
            keys: vs.iter().map(|v| v.to_le_bytes().to_vec()).collect(),
        };
        // All odd → disjoint from the even in-list → prune.
        assert!(bloom_prunes_split(&inlist, &enc(&[1, 51, 99, 149, 199])));
        // Contains an even key (in the in-list) → must NOT prune.
        assert!(!bloom_prunes_split(&inlist, &enc(&[1, 51, 100, 149])));
        // Family mismatch → never prune.
        let str_keys = SplitKeys {
            family: KeyFamily::Str,
            keys: vec![b"x".to_vec()],
        };
        assert!(!bloom_prunes_split(&inlist, &str_keys));
    }

    /// Two different high-NDV in-lists on the SAME column: the per-column bloom
    /// is the union of their values, so a split whose keys match one in-list is
    /// never pruned by the other's bloom. (Keying by column with first-wins
    /// would false-negative-prune here.)
    #[tokio::test]
    async fn bloom_semijoin_union_over_multiple_inlists_is_safe() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        let odds: Vec<i64> = vec![1, 51, 99, 149, 199];
        let far: Vec<i64> = (1000..=1099).collect();
        write_int_key_parquet(&data_dir.join("part-0.parquet"), &odds, &far);

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();

        // `k IN (evens…) AND k IN (rg0 keys…)` — rg0 has rows matching the
        // second list, so it must survive despite missing the first.
        let evens: Vec<i64> = (2..=300).step_by(2).collect();
        let filters = vec![in_list_i64("k", &evens).and(in_list_i64("k", &odds))];
        let on = SemijoinConfig {
            enabled: true,
            min_keys: 4,
        };
        table
            .prepare_split_keys(&filters, on, SpecPruneConfig::from_env())
            .await;
        let survivors = table.prune_splits(&filters, on);
        assert_eq!(
            survivors.len(),
            1,
            "rg0 matches the second in-list; keep it"
        );
        assert_eq!(row_group_index(&survivors[0]), Some(0));
    }

    /// Below the cardinality threshold the bloom is neither built nor consulted;
    /// pruning falls back to min/max exactly as before.
    #[tokio::test]
    async fn bloom_semijoin_gated_out_below_threshold() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        let odds: Vec<i64> = vec![1, 51, 99, 149, 199];
        let far: Vec<i64> = (1000..=1099).collect();
        write_int_key_parquet(&data_dir.join("part-0.parquet"), &odds, &far);

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        let evens: Vec<i64> = (2..=300).step_by(2).collect(); // 150 keys
        let filters = vec![in_list_i64("k", &evens)];
        let cfg = SemijoinConfig {
            enabled: true,
            min_keys: 1000, // above the 150-key list → gated out
        };
        table
            .prepare_split_keys(&filters, cfg, SpecPruneConfig::from_env())
            .await;
        assert_eq!(
            table.prune_splits(&filters, cfg).len(),
            1,
            "rg0 survives via min/max; the bloom path is gated out"
        );
    }

    /// Build-side and probe-side encodings must agree byte-for-byte, and a
    /// cross-family probe must fail to encode (→ conservative keep, never a
    /// false negative).
    #[test]
    fn probe_and_array_key_bytes_agree() {
        let ints = Int64Array::from(vec![5_i64, 42]);
        assert_eq!(
            array_key_bytes(&ints, 0),
            Some(5_i64.to_le_bytes().to_vec())
        );
        assert_eq!(
            probe_key_bytes(KeyFamily::Int, &ScalarValue::Int64(5)),
            array_key_bytes(&ints, 0)
        );

        let strs = StringArray::from(vec!["x", "y"]);
        assert_eq!(
            probe_key_bytes(KeyFamily::Str, &ScalarValue::String("x".to_string())),
            array_key_bytes(&strs, 0)
        );

        // Cross-family probe (int against a string key) cannot encode.
        assert_eq!(
            probe_key_bytes(KeyFamily::Str, &ScalarValue::Int64(5)),
            None
        );
    }

    /// Wide fact table: one Int64 key column + 12 Float64 payload columns, one
    /// row group per `groups` entry (sealed with `flush()`).
    fn write_wide_fact_parquet(path: &std::path::Path, groups: &[Vec<i64>]) -> SchemaRef {
        let mut fields = vec![Field::new("k", DataType::Int64, false)];
        for j in 0..12 {
            fields.push(Field::new(format!("p{j}"), DataType::Float64, false));
        }
        let schema = Arc::new(Schema::new(fields));
        let props = WriterProperties::builder()
            .set_column_bloom_filter_enabled(ColumnPath::from("k"), true)
            .set_column_bloom_filter_fpp(ColumnPath::from("k"), 0.000_001)
            .set_column_bloom_filter_max_ndv(ColumnPath::from("k"), 256)
            .build();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();
        for (gi, ks) in groups.iter().enumerate() {
            let n = ks.len();
            let mut cols: Vec<arrow_array::ArrayRef> = vec![Arc::new(Int64Array::from(ks.clone()))];
            for j in 0..12 {
                // Distinct-ish floats so the payload does not trivially compress
                // away (we need the payload read to dominate the key-column read).
                let vals: Vec<f64> = (0..n)
                    .map(|i| (i as f64) * 1.000_001 + (j as f64) * 7.0 + gi as f64)
                    .collect();
                cols.push(Arc::new(arrow_array::Float64Array::from(vals)));
            }
            let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
            writer.write(&batch).unwrap();
            writer.flush().unwrap(); // seal this row group
        }
        writer.close().unwrap();
        schema
    }

    /// Native Parquet row-group blooms are the profitable path: they let the
    /// scan decide whether a row group can match without first reading the key
    /// column from that same row group. The older key-column fallback remains
    /// for files that do not carry native blooms, but must not run when native
    /// blooms are available.
    #[tokio::test]
    async fn bloom_semijoin_prefers_native_parquet_bloom_over_key_scan() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        let rg0: Vec<i64> = (0..300).map(|i| 1 + 2 * (i % 100)).collect();
        let rg1: Vec<i64> = (0..300).map(|i| 1000 + (i % 100)).collect();
        let rg2: Vec<i64> = (0..300).map(|i| 2 + 2 * (i % 10)).collect();
        write_wide_fact_parquet(&data_dir.join("part-0.parquet"), &[rg0, rg1, rg2]);

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        let evens: Vec<i64> = (2..=300).step_by(2).collect();
        let filters = vec![in_list_i64("k", &evens)];
        let cfg = SemijoinConfig {
            enabled: true,
            min_keys: 4,
        };

        table
            .prepare_split_keys(&filters, cfg, SpecPruneConfig::from_env())
            .await;
        let survivors = table.prune_splits(&filters, cfg);
        assert_eq!(
            survivors.len(),
            1,
            "native row-group bloom prunes rg0; min/max prunes rg1; rg2 survives"
        );
        assert_eq!(row_group_index(&survivors[0]), Some(2));
        assert!(
            table
                .row_group_bloom_cache
                .lock()
                .unwrap()
                .values()
                .any(|entry| entry.is_some()),
            "native Parquet row-group blooms were read"
        );
        assert!(
            table.split_key_cache.lock().unwrap().is_empty(),
            "native blooms must avoid query-time key-column materialization"
        );
    }

    /// TD-OLAP-4 evidence: on a high-NDV `IN`-list semi-join, the bloom prunes a
    /// wide fact split whose collapsed min/max window cannot — a *metered*
    /// bytes-scanned reduction (io_trace `bytes_read`), same rows. Drives the
    /// real `scan()` path; the store is wrapped inside the io_trace scope so
    /// spawned-partition reads are attributed (TD-OLAP-3 handle capture).
    #[tokio::test]
    async fn bloom_semijoin_reduces_metered_bytes_scanned() {
        use crate::observability::io_trace;

        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        // rg0: odds spanning [1,199] (min/max cannot prune vs an even in-list,
        // but the keys are all absent → the bloom can). rg1: 1000..1099 (min/max
        // prunes). rg2: evens 2..20 (present in the in-list → the survivor).
        let rg0: Vec<i64> = (0..300).map(|i| 1 + 2 * (i % 100)).collect();
        let rg1: Vec<i64> = (0..300).map(|i| 1000 + (i % 100)).collect();
        let rg2: Vec<i64> = (0..300).map(|i| 2 + 2 * (i % 10)).collect();
        write_wide_fact_parquet(&data_dir.join("part-0.parquet"), &[rg0, rg1, rg2]);

        let location = format!("file://{}", tmp.path().display());
        // Wide projection so a pruned row group saves a large payload read; the
        // bloom prefetch only reads the narrow key column.
        let evens: Vec<i64> = (2..=300).step_by(2).collect();
        let in_list = evens
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let query =
            format!("SELECT p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11 FROM t WHERE k IN ({in_list})");

        async fn measure(
            location: &str,
            semijoin: bool,
            spec_bloom: bool,
            query: &str,
        ) -> (usize, u64, u64) {
            // SAFETY: nextest runs each test in its own process; this test is the
            // only code in it and toggles the flags single-threaded.
            unsafe {
                if semijoin {
                    std::env::set_var("PROXIMADB_DF_BLOOM_SEMIJOIN", "1");
                    std::env::set_var("PROXIMADB_DF_BLOOM_SEMIJOIN_MIN_KEYS", "4");
                } else {
                    // Explicit opt-out: the gate defaults ON (ADR-056 MVP-1), so
                    // the "off" arm must set `=0`, not merely remove the var.
                    std::env::set_var("PROXIMADB_DF_BLOOM_SEMIJOIN", "0");
                }
                // The spec SBBF point probe also reads the persisted `k` blooms
                // (default on); the min/max baseline must switch it off too.
                if spec_bloom {
                    std::env::remove_var("PROXIMADB_PARQUET_READ_BLOOM_DISABLE");
                } else {
                    std::env::set_var("PROXIMADB_PARQUET_READ_BLOOM_DISABLE", "1");
                }
            }
            io_trace::scope(async move {
                let ctx = SessionContext::new();
                // Register (wraps the store) INSIDE the scope so the io_trace
                // handle is captured for spawned-partition reads.
                register_object_store_parquet_location(
                    &ctx,
                    "t",
                    location,
                    None,
                    proximadb_data_model::StatsTrust::Trusted,
                )
                .await
                .unwrap();
                let batches = ctx.sql(query).await.unwrap().collect().await.unwrap();
                let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                let snap = io_trace::snapshot().expect("snapshot inside scope");
                (rows, snap.bytes_read, snap.splits_pruned)
            })
            .await
        }

        let (rows_off, bytes_off, pruned_off) = measure(&location, false, false, &query).await;
        let (rows_on, bytes_on, pruned_on) = measure(&location, true, false, &query).await;
        let (rows_spec, bytes_spec, pruned_spec) = measure(&location, false, true, &query).await;
        unsafe {
            std::env::remove_var("PROXIMADB_DF_BLOOM_SEMIJOIN");
            std::env::remove_var("PROXIMADB_DF_BLOOM_SEMIJOIN_MIN_KEYS");
            std::env::remove_var("PROXIMADB_PARQUET_READ_BLOOM_DISABLE");
        }

        let reduction = 100.0 * (bytes_off.saturating_sub(bytes_on)) as f64 / bytes_off as f64;
        eprintln!(
            "TD-OLAP-4 bloom-semijoin evidence: rows off/on = {rows_off}/{rows_on}; \
             bytes_read off/on = {bytes_off}/{bytes_on} ({reduction:.1}% reduction); \
             splits_pruned off/on = {pruned_off}/{pruned_on}"
        );

        // Correctness: identical results with and without the prefilter.
        assert_eq!(rows_off, rows_on, "bloom prefilter must not change results");
        assert_eq!(
            rows_on, 300,
            "only rg2's 300 even-keyed rows match the in-list"
        );
        // The bloom prunes one extra split (rg0) that min/max could not …
        assert!(
            pruned_on > pruned_off,
            "bloom prunes an extra split (off={pruned_off} on={pruned_on})"
        );
        // … and pruning that wide split is a metered bytes-scanned reduction.
        assert!(
            bytes_on < bytes_off,
            "bloom must reduce metered bytes_read (off={bytes_off} on={bytes_on})"
        );
        // The spec SBBF point probe alone (semi-join gate off) reaches the same
        // prune from the same persisted blooms, with the same rows.
        assert_eq!(
            rows_spec, rows_off,
            "spec bloom probe must not change results"
        );
        assert_eq!(
            pruned_spec, pruned_on,
            "spec SBBF probe prunes rg0 like the semi-join path"
        );
        assert!(
            bytes_spec < bytes_off,
            "spec bloom must reduce metered bytes_read (off={bytes_off} spec={bytes_spec})"
        );
    }

    fn eq_i64(column: &str, value: i64) -> Expr {
        Expr::BinaryExpr(BinaryExpr::new(
            Box::new(Expr::Column(Column::from_name(column))),
            Operator::Eq,
            Box::new(Expr::Literal(DfScalarValue::Int64(Some(value)), None)),
        ))
    }

    /// Two INT32 row groups with identical [0,199] min/max: rg0 holds the even
    /// keys, rg1 the odd keys, each with a persisted spec SBBF. A point probe
    /// for an odd key must prune rg0 via its Bloom filter and KEEP rg1 — which
    /// only holds if the probe hashes the 4-byte INT32 physical value (probing
    /// with widened 8-byte keys misses every value and would wrongly prune
    /// both: the encoding regression this guards).
    #[tokio::test]
    async fn sbbf_point_probe_prunes_int32_row_group_and_keeps_match() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
        let props = WriterProperties::builder()
            .set_column_bloom_filter_enabled(ColumnPath::from("k"), true)
            .set_column_bloom_filter_fpp(ColumnPath::from("k"), 0.000_001)
            .set_column_bloom_filter_max_ndv(ColumnPath::from("k"), 128)
            .build();
        let file = std::fs::File::create(data_dir.join("part-0.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();
        for parity in [0, 1] {
            let mut keys: Vec<i32> = (0..100).map(|i| 2 * i + parity).collect();
            // Pin both row groups to the same [0,199] window.
            keys.push(if parity == 0 { 198 } else { 0 });
            keys.push(if parity == 0 { 0 } else { 199 });
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::Int32Array::from(keys))],
            )
            .unwrap();
            writer.write(&batch).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();

        let location = format!("file://{}", tmp.path().display());
        let table = ObjectStoreParquetTable::open(&location).await.unwrap();
        let spec = SpecPruneConfig {
            page_prune: false,
            bloom_read: true,
        };
        let off = SemijoinConfig {
            enabled: false,
            min_keys: 256,
        };
        for filters in [vec![eq_i64("k", 51)], vec![in_list_i64("k", &[3, 51, 77])]] {
            table.prepare_split_keys(&filters, off, spec).await;
            let (survivors, bloom_pruned) = table.prune_splits_with(&filters, off, spec);
            assert_eq!(survivors.len(), 1, "even-key row group pruned by its SBBF");
            assert_eq!(
                row_group_index(&survivors[0]),
                Some(1),
                "odd-key row group kept"
            );
            assert_eq!(
                bloom_pruned, 1,
                "the skip is attributed to the Bloom filter"
            );
        }

        // With the probe disabled, min/max alone cannot prune either group.
        let disabled = SpecPruneConfig {
            page_prune: false,
            bloom_read: false,
        };
        let (survivors, bloom_pruned) = table.prune_splits_with(&[eq_i64("k", 51)], off, disabled);
        assert_eq!(survivors.len(), 2);
        assert_eq!(bloom_pruned, 0);
    }

    /// End-to-end page-index pruning through `scan()`: a file written by the
    /// warehouse write policy (one 20k-row group, 1k-row pages, sorted key)
    /// answers a narrow range query by decoding only the overlapping pages —
    /// correct result, ≥ 18k rows elided before decode.
    #[tokio::test]
    async fn page_index_prunes_rows_inside_a_surviving_row_group() {
        use proximadb_storage_common::parquet_write_policy::{
            ParquetLayoutHints, ParquetWritePolicy,
        };
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        std::fs::create_dir(&data_dir).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let k: Vec<i64> = (0..20_000).collect();
        let v: Vec<i64> = (0..20_000).map(|i| i % 7).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(k)), Arc::new(Int64Array::from(v))],
        )
        .unwrap();
        let policy = ParquetWritePolicy {
            row_group_rows: 20_000,
            data_page_rows: 1_000,
            ..ParquetWritePolicy::default()
        };
        let hints = ParquetLayoutHints {
            sort_columns: vec!["k".to_string()],
        };
        let props = policy.writer_properties(&batch, &hints);
        let file = std::fs::File::create(data_dir.join("part-0.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let location = format!("file://{}", tmp.path().display());
        let (sum, skipped, pages_pruned) = crate::observability::io_trace::scope(async move {
            let ctx = SessionContext::new();
            register_object_store_parquet_location(
                &ctx,
                "t",
                &location,
                None,
                proximadb_data_model::StatsTrust::Trusted,
            )
            .await
            .unwrap();
            let batches = ctx
                .sql("SELECT sum(v) AS s FROM t WHERE k >= 5100 AND k < 5600")
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            let col = batches[0].column(0);
            let sum = col
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(|a| a.value(0))
                .unwrap();
            let snap = crate::observability::io_trace::snapshot().expect("in scope");
            (sum, snap.page_rows_skipped, snap.pages_pruned)
        })
        .await;
        let expected: i64 = (5_100..5_600).map(|i: i64| i % 7).sum();
        assert_eq!(sum, expected, "page pruning must not change results");
        assert!(
            skipped >= 19_000,
            "only the [5000,6000) page is decoded; skipped={skipped}"
        );
        assert!(pages_pruned >= 19, "pages_pruned={pages_pruned}");
    }

    /// TD-PLANSTATS-1: a lazily opened, manifest-managed table synthesizes
    /// whole-table `statistics()` synchronously from cached `FileManifestStats`
    /// with ZERO extra object-store / footer reads; `StatsTrust::Untrusted`
    /// fails closed (`None`); and `AbacTableProvider` wrapping it STILL returns
    /// `None` so unfiltered stats never leak.
    #[tokio::test]
    async fn td_planstats_1_lazy_manifest_statistics_trust_and_abac() {
        use super::super::abac_table_provider::AbacTableProvider;
        use crate::core::search::{ComparisonOperator, FilterExpression};
        use crate::observability::io_trace;
        use crate::query::execution::engine::ParquetTableAbacPolicy;
        use datafusion_common::stats::Precision;

        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        std::fs::create_dir(&data).unwrap();
        write_kx_parquet(&data.join("a.parquet"), &["apple", "berry"], &[10, 20]);
        write_kx_parquet(&data.join("b.parquet"), &["melon", "peach"], &[100, 200]);
        write_kx_parquet(&data.join("c.parquet"), &["plum", "quince"], &[300, 400]);
        let base = publish_listed(tmp.path(), 1).await;
        let location = format!("{base}/data");

        unsafe { std::env::remove_var(LAZY_FOOTER_DISABLE_ENV) };
        let lazy = ObjectStoreParquetTable::open_with(&location, None, true)
            .await
            .unwrap();
        assert!(
            !lazy.footers_complete(),
            "lazy open resolves only the first file's footer"
        );

        // Calling `statistics()` MUST perform zero object-store / footer I/O.
        let (stats, reads_during_stats, bytes_during_stats) = io_trace::scope(async {
            let stats = TableProvider::statistics(&lazy);
            let snap = io_trace::snapshot().expect("snapshot inside scope");
            (stats, snap.parquet_footer_reads, snap.bytes_read)
        })
        .await;
        assert_eq!(
            reads_during_stats, 0,
            "statistics() must not read any parquet footers"
        );
        assert_eq!(
            bytes_during_stats, 0,
            "statistics() must not issue any object-store I/O"
        );

        let stats = stats.expect("Trusted lazy manifest table exposes plan statistics");
        assert_eq!(stats.num_rows, Precision::Exact(6));
        assert!(
            matches!(stats.total_byte_size, Precision::Exact(b) if b > 0),
            "expected positive exact total_byte_size, got {:?}",
            stats.total_byte_size
        );
        assert_eq!(stats.column_statistics.len(), 2);
        // Column 0: k (Utf8), Column 1: x (Int64)
        assert_eq!(stats.column_statistics[0].null_count, Precision::Inexact(0));
        assert_eq!(
            stats.column_statistics[0].min_value,
            Precision::Inexact(DfScalarValue::Utf8(Some("apple".to_string())))
        );
        assert_eq!(
            stats.column_statistics[0].max_value,
            Precision::Inexact(DfScalarValue::Utf8(Some("quince".to_string())))
        );
        assert_eq!(stats.column_statistics[1].null_count, Precision::Inexact(0));
        assert_eq!(
            stats.column_statistics[1].min_value,
            Precision::Inexact(DfScalarValue::Int64(Some(10)))
        );
        assert_eq!(
            stats.column_statistics[1].max_value,
            Precision::Inexact(DfScalarValue::Int64(Some(400)))
        );

        // ABAC wrapping a Trusted table MUST STILL return None (never leak unfiltered stats).
        let lazy_arc: Arc<dyn TableProvider> = Arc::new(lazy);
        let restricted_filter = FilterExpression::Comparison {
            field: "x".to_string(),
            operator: ComparisonOperator::GreaterThan,
            value: serde_json::json!(50),
        };
        let abac_restricted = AbacTableProvider::wrap(
            lazy_arc.clone(),
            &ParquetTableAbacPolicy::Restricted(restricted_filter),
        )
        .expect("wrap restricted");
        assert!(
            abac_restricted.statistics().is_none(),
            "AbacTableProvider (Restricted) must never leak unfiltered manifest stats"
        );
        let abac_denied = AbacTableProvider::wrap(lazy_arc, &ParquetTableAbacPolicy::Denied)
            .expect("wrap denied");
        assert!(
            abac_denied.statistics().is_none(),
            "AbacTableProvider (Denied) must never leak unfiltered manifest stats"
        );

        // Untrusted (lazy AND eager) MUST fail closed -> None.
        let untrusted_lazy = ObjectStoreParquetTable::open_with(&location, None, true)
            .await
            .unwrap()
            .with_stats_trust(proximadb_data_model::StatsTrust::Untrusted);
        assert!(
            TableProvider::statistics(&untrusted_lazy).is_none(),
            "Untrusted lazy table must fail closed (None)"
        );
        let untrusted_eager = ObjectStoreParquetTable::open(&location)
            .await
            .unwrap()
            .with_stats_trust(proximadb_data_model::StatsTrust::Untrusted);
        assert!(
            TableProvider::statistics(&untrusted_eager).is_none(),
            "Untrusted eager table must fail closed (None)"
        );
    }
}
