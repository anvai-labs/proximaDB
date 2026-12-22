//! The exact final polish (ADR-104 D7, mode 3).
//!
//! The cascade ranks each segment's survivors from the SQ8 tier, and that rerank is
//! where the default path loses recall. At the engine's pool the shortlist holds every
//! true neighbour; re-ranked from SQ8 it keeps 0.988 of them (SIFT, 1M rows), re-ranked
//! from the exact tier 0.999 (TD-QTIER-1, gate G1). Nearly all of the difference sits
//! within the top `2k` rows of the SQ8 order: re-scoring those from the exact tier keeps
//! 0.999 (TD-QTIER-4).
//!
//! Euclidean and cosine queries opt in with the collection tag `pax_rerank_polish:<c>`. The deferred cascade then
//! returns its best `c·k` rows per segment, the cross-segment merge keeps `c·k`, and
//! before the winners are rehydrated those rows are re-scored from Region C — the exact
//! tier, which the default flush already writes and no search reads — and cut to `k`.
//! The cost is one exact row (`4·dim` bytes) per re-scored candidate, read in one wave per
//! segment and recorded under [`CacheTier::Polish`].
//!
//! A row is re-scored only where an exact row exists: a segment without Region C, and a
//! row whose validity bit is clear, keep the SQ8 score.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, anyhow, ensure};
use proximadb_distance_kernel::DistanceMetric;
use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
use proximadb_storage_common::pax_block::{
    EXACT_REGION_PREFIX, decode_exact_region_prefix, decode_exact_region_row,
    exact_region_header_len, exact_region_len, exact_region_row_extent,
    exact_region_row_is_present, exact_region_validity_offset,
};
use proximadb_storage_common::segment_layout::{SegmentFooterIndex, SegmentHeaderPrefix};

use crate::core::search::results::OptimizedSearchRecord;
use crate::storage::engines::sst::segment_format::{
    CacheTier, RowFetch, SegmentInvariantsCache, default_probe_range_policy,
    estimate_coalesced_byte_ranges, get_trace_on, plan_coalesced_row_ranges,
    read_ranges_wave_or_serial, record_get_physical, resolve_adaptive_range_policy, segment_layout,
};

/// The collection tag that opts a collection into the polish: `pax_rerank_polish:<c>`,
/// `c` at least 1 and at most [`MAX_POLISH_FACTOR`]; the last such tag wins. `c` is how
/// many times `k` rows the merge keeps and the polish re-scores.
pub(crate) const POLISH_TAG_PREFIX: &str = "pax_rerank_polish:";

/// The largest `c` a collection may name. The bound keeps a typo from turning
/// every query into a scan.
pub(crate) const MAX_POLISH_FACTOR: u32 = 64;

/// Bound each query's exact rows and the retained physical response buffers.
const MAX_POLISH_ROWS: usize = 4096;
const MAX_POLISH_ROW_BYTES: usize = 32 * 1024 * 1024;
pub(super) const MAX_POLISH_READ_BYTES: u64 = 64 * 1024 * 1024;

pub(super) fn fits_query(k: usize, factor: u32, dimension: usize) -> bool {
    let rows = k.saturating_mul(factor as usize);
    rows <= MAX_POLISH_ROWS
        && rows.saturating_mul(dimension).saturating_mul(4) <= MAX_POLISH_ROW_BYTES
}

/// The `c` a collection names with its tags, or `None` when it names none or names one
/// this build refuses (zero, over the cap, not a number).
pub(crate) fn factor_from_tags(tags: &[String]) -> Option<u32> {
    tags.iter()
        .filter_map(|tag| tag.strip_prefix(POLISH_TAG_PREFIX))
        .fold(None, |latest, text| match text.trim().parse::<u32>() {
            Ok(factor) if (1..=MAX_POLISH_FACTOR).contains(&factor) => Some(factor),
            _ => latest,
        })
}

/// The `c` a collection names with its tags, or `None` when it names none.
pub(crate) fn factor_for_collection(
    collection: &crate::proto::proximadb_v1::Collection,
) -> Option<u32> {
    collection
        .config
        .as_ref()
        .and_then(|config| factor_from_tags(&config.tags))
}

/// One query's polish: what is re-scored, and with what.
pub(crate) struct ExactPolish {
    factor: u32,
    /// Rows the search returns; the polished order is cut to this.
    k: usize,
    query: Vec<f32>,
    metric: DistanceMetric,
    compute: UnifiedDistanceCompute,
}

impl std::fmt::Debug for ExactPolish {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExactPolish")
            .field("factor", &self.factor)
            .field("k", &self.k)
            .field("dim", &self.query.len())
            .finish_non_exhaustive()
    }
}

impl ExactPolish {
    pub(crate) fn new(factor: u32, k: usize, query: &[f32], metric: DistanceMetric) -> Self {
        Self {
            factor,
            k,
            query: query.to_vec(),
            compute: UnifiedDistanceCompute::new(metric),
            metric,
        }
    }

    pub(crate) fn factor(&self) -> u32 {
        self.factor
    }

    /// How many rows the cross-segment merge keeps: `k`, or `c·k` under a polish.
    pub(crate) fn merge_capacity(k: usize, factor: Option<u32>) -> usize {
        k.saturating_mul(factor.unwrap_or(1) as usize)
    }

    /// Rows the search returns.
    pub(crate) fn k(&self) -> usize {
        self.k
    }

    /// The canonical metric distance from the query to an exact row: rooted for L2,
    /// `1 − cos` for cosine, the inner product for dot — the value a cascade hit carries.
    /// A row with the wrong dimension or a NaN distance keeps its SQ8 score.
    /// Cosine uses positive infinity for zero vectors, which scores zero.
    fn distance(&self, row: &[f32]) -> Option<f32> {
        if row.len() != self.query.len() {
            return None;
        }
        let distance = self
            .compute
            .distance_with_metric(&self.query, row, &self.metric);
        (!distance.is_nan()).then_some(distance)
    }

    /// The record score of an exact row — what the merge orders by — from its
    /// canonical distance, as a cascade hit's score is made.
    pub(crate) fn score(&self, row: &[f32]) -> Option<(f32, f32)> {
        let distance = self.distance(row)?;
        let similarity =
            OptimizedSearchRecord::standardized_distance_to_similarity(distance, &self.metric);
        Some((similarity, distance))
    }
}

/// Where `offset` falls among `fetches`: the fetch's index and the offset within it.
fn offset_in(fetches: &[RowFetch], offset: u64) -> Option<(usize, usize)> {
    let index = fetches
        .binary_search_by(|fetch| {
            if offset < fetch.start {
                std::cmp::Ordering::Greater
            } else if offset >= fetch.end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .ok()?;
    let within = usize::try_from(offset - fetches[index].start).ok()?;
    Some((index, within))
}

/// Region C of this segment as a ranged reader addresses it: `(rows, dimension)`, or
/// `None` when the segment has no hoisted exact tier for exactly one embedding column.
/// A tier whose length is not `header + rows·dim·4` is an error: the reader would
/// address rows it cannot locate.
fn exact_tier_shape(
    header: &SegmentHeaderPrefix,
    footer: &SegmentFooterIndex,
) -> Result<Option<(usize, u32)>> {
    if header.c_off == 0 || header.c_len == 0 || footer.embed_count != 1 {
        return Ok(None);
    }
    let rows = usize::try_from(footer.row_count)
        .map_err(|_| anyhow!("Region C declares {} rows", footer.row_count))?;
    let dim = footer.embed_dim;
    if rows == 0 || dim == 0 {
        return Ok(None);
    }
    let expected = exact_region_len(rows, dim)
        .ok_or_else(|| anyhow!("Region C of {rows} rows × {dim} dimensions overflows u64"))?;
    if expected != header.c_len {
        return Err(anyhow!(
            "Region C is {} bytes for {rows} rows × {dim} dimensions; the layout needs {expected}",
            header.c_len
        ));
    }
    ensure!(
        header
            .c_off
            .checked_add(header.c_len)
            .is_some_and(|end| end <= header.footer_off),
        "Region C extent is outside the segment body"
    );
    ensure!(
        footer.c_len == 0 || (header.c_off, header.c_len) == (footer.c_off, footer.c_len),
        "Region C extent disagrees with footer"
    );
    Ok(Some((rows, dim)))
}

/// The exact-tier (Region C) rows at `positions` of the coalesced segment `path`,
/// index-aligned with `positions`: `None` for a position out of range, a segment without
/// a hoisted exact tier, or a row whose validity bit is clear.
///
/// One wave of ranged GETs per call — the validity bytes and the rows' payloads, each
/// coalesced by the backend's range policy — recorded under [`CacheTier::Polish`].
pub(crate) async fn read_exact_rows_by_positions(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    path: &str,
    positions: &[u32],
    cache: Option<&SegmentInvariantsCache>,
    remaining_bytes: Option<&AtomicU64>,
) -> Result<Vec<Option<Vec<f32>>>> {
    let mut out: Vec<Option<Vec<f32>>> = vec![None; positions.len()];
    if positions.is_empty() {
        return Ok(out);
    }
    let (header, footer) = segment_layout(fs, path, cache, CacheTier::Polish, "polish").await?;
    let Some((n_rows, dim)) = exact_tier_shape(&header, &footer)? else {
        return Ok(out);
    };
    let stride = usize::try_from(u64::from(dim) * 4)?;
    let payload_base = header.c_off + exact_region_header_len(n_rows);

    // (output slot, row), by row; and each distinct row once, ascending.
    let mut wanted: Vec<(usize, usize)> = positions
        .iter()
        .enumerate()
        .filter_map(|(slot, position)| {
            let row = *position as usize;
            (row < n_rows).then_some((slot, row))
        })
        .collect();
    wanted.sort_unstable_by_key(|&(_, row)| row);
    let mut rows: Vec<usize> = wanted.iter().map(|&(_, row)| row).collect();
    rows.dedup();
    if rows.is_empty() {
        return Ok(out);
    }
    let row_offset = |row: usize| payload_base + (row as u64) * stride as u64;
    let policy = resolve_adaptive_range_policy(
        path,
        "region_c",
        "PROXIMADB_PAX_COALESCE_GAP",
        "PROXIMADB_PAX_COALESCE_RANGE",
        default_probe_range_policy(path),
        |candidate| {
            estimate_coalesced_byte_ranges(
                rows.iter()
                    .map(|&row| (row_offset(row), row_offset(row) + stride as u64)),
                candidate,
            )
        },
    );
    let row_fetches = plan_coalesced_row_ranges(&rows, stride, payload_base, &policy);
    // The prefix and selected bitmap bytes share the same wave and range policy.
    let mut control_offsets: Vec<usize> = (0..EXACT_REGION_PREFIX)
        .chain(
            rows.iter()
                .filter_map(|&row| exact_region_validity_offset(n_rows, row)),
        )
        .collect();
    control_offsets.dedup();
    let validity_fetches = plan_coalesced_row_ranges(&control_offsets, 1, header.c_off, &policy);

    let ranges: Vec<std::ops::Range<u64>> = validity_fetches
        .iter()
        .chain(row_fetches.iter())
        .map(|fetch| fetch.start..fetch.end)
        .collect();
    if let Some(remaining) = remaining_bytes {
        let bytes = ranges.iter().fold(0u64, |total, range| {
            total.saturating_add(range.end - range.start)
        });
        ensure!(
            remaining
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| left
                    .checked_sub(bytes))
                .is_ok(),
            "polish exact rows {path}: cross-segment byte budget exceeded"
        );
    }
    let buffers = read_ranges_wave_or_serial(fs, path, &ranges, "polish exact rows").await?;
    crate::observability::io_trace::drain_and_forward_read_ranges_metrics();
    ensure!(
        buffers.len() == ranges.len(),
        "polish exact rows {path}: expected {} buffers, got {}",
        ranges.len(),
        buffers.len()
    );
    let trace_on = get_trace_on();
    for (range, buffer) in ranges.iter().zip(&buffers) {
        let len = buffer.len() as u64;
        record_get_physical(path, CacheTier::Polish, len, trace_on);
        ensure!(
            len == range.end - range.start,
            "polish exact rows {path}: short read at offset {}",
            range.start
        );
    }
    let (validity, payloads) = buffers.split_at(validity_fetches.len());
    let mut prefix = [0; EXACT_REGION_PREFIX];
    for (offset, byte) in prefix.iter_mut().enumerate() {
        *byte = offset_in(&validity_fetches, header.c_off + offset as u64)
            .and_then(|(index, within)| validity[index].get(within).copied())
            .ok_or_else(|| anyhow!("Region C prefix byte {offset} missing"))?;
    }
    ensure!(
        decode_exact_region_prefix(&prefix)? == (n_rows, dim),
        "Region C prefix disagrees with footer"
    );

    for (slot, row) in wanted {
        // Offsets within Region C are relative to its start, as `c_off` is to the file's.
        let present = exact_region_validity_offset(n_rows, row)
            .and_then(|offset| offset_in(&validity_fetches, header.c_off + offset as u64))
            .and_then(|(index, within)| validity[index].get(within).copied())
            .is_some_and(|byte| exact_region_row_is_present(byte, row));
        if !present {
            continue;
        }
        let Some(extent) = exact_region_row_extent(n_rows, dim, row) else {
            continue;
        };
        // The extent is relative to Region C's start, as `c_off` is to the file's.
        let read = offset_in(&row_fetches, header.c_off + extent.start as u64)
            .and_then(|(index, within)| payloads[index].get(within..within + stride));
        if let Some(payload) = read {
            out[slot] = decode_exact_region_row(dim, payload);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn a_collection_names_its_polish_with_one_tag_and_the_last_one_wins() {
        assert_eq!(factor_from_tags(&tags(&[])), None);
        assert_eq!(factor_from_tags(&tags(&["pax_f32_tier:on"])), None);
        assert_eq!(
            factor_from_tags(&tags(&["pax_rerank_polish:4", "pax_f32_tier:on"])),
            Some(4)
        );
        assert_eq!(factor_from_tags(&tags(&["pax_rerank_polish: 2"])), Some(2));
        assert_eq!(
            factor_from_tags(&tags(&["pax_rerank_polish:2", "pax_rerank_polish:8"])),
            Some(8)
        );
    }

    #[test]
    fn a_tag_this_build_refuses_names_nothing() {
        for refused in [
            "pax_rerank_polish:0",
            "rerank_polish:4",
            "pax_rerank_polish",
        ] {
            assert_eq!(factor_from_tags(&tags(&[refused])), None, "{refused}");
        }
        let over = format!("pax_rerank_polish:{}", MAX_POLISH_FACTOR + 1);
        assert_eq!(factor_from_tags(&tags(&[&over])), None);
        assert_eq!(
            factor_from_tags(&tags(&[&over, "pax_rerank_polish:2"])),
            Some(2),
            "a refused tag leaves an earlier one standing"
        );
    }

    #[test]
    fn exact_candidate_budget_bounds_rows_and_coordinates() {
        assert!(fits_query(100, 4, 1536));
        assert!(!fits_query(10_000, 64, 128));
        assert!(!fits_query(64, 64, 4096));
    }

    #[test]
    fn the_merge_keeps_c_times_k_rows_under_a_polish_and_k_without() {
        assert_eq!(ExactPolish::merge_capacity(10, None), 10);
        assert_eq!(ExactPolish::merge_capacity(10, Some(4)), 40);
        assert_eq!(ExactPolish::merge_capacity(1, Some(1)), 1);
    }

    #[test]
    fn cosine_polish_rescores_a_zero_vector_as_zero_similarity() {
        let query = [1.0, 0.0];
        let polish = ExactPolish::new(2, 10, &query, DistanceMetric::Cosine);
        // The vector kernel reports an undefined cosine distance as +inf.
        assert_eq!(polish.distance(&[0.0, 0.0]), Some(f32::INFINITY));
        assert_eq!(polish.score(&[0.0, 0.0]), Some((0.0, f32::INFINITY)));
        assert!(
            polish
                .score(&[-1.0, 1.0])
                .is_some_and(|(score, _)| score > 0.0)
        );
    }

    /// The polish must score a row with the value a cascade hit carries
    /// (`canonical_score_from_rank_score`), or the two orders would not compare.
    #[test]
    fn an_exact_distance_is_the_canonical_metric_distance() {
        let q = [3.0f32, 4.0];
        let far = [0.0f32, 0.0];
        let l2 = ExactPolish::new(2, 10, &q, DistanceMetric::Euclidean);
        assert!((l2.distance(&far).unwrap() - 5.0).abs() < 1e-5);
        // Cosine as a distance: orthogonal rows are 1 apart, parallel rows 0.
        let cosine = ExactPolish::new(2, 10, &[1.0, 0.0], DistanceMetric::Cosine);
        assert!((cosine.distance(&[0.0, 1.0]).unwrap() - 1.0).abs() < 1e-6);
        assert!(cosine.distance(&[2.0, 0.0]).unwrap().abs() < 1e-6);
        let dot = ExactPolish::new(2, 10, &[1.0, 2.0], DistanceMetric::DotProduct);
        assert!((dot.distance(&[3.0, 4.0]).unwrap() - 11.0).abs() < 1e-5);
        assert_eq!(dot.distance(&[1.0, 2.0, 3.0]), None, "another dimension");
    }
}
