// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! PAX block reader with block-level predicate pruning.
//!
//! `PaxBlockReader` parses the block footer and column metadata without
//! reading stripe data, enabling cheap block-skip decisions:
//!
//! * tenant_id_hash mismatch → skip entire block (engine-level RLS)
//! * time range outside [min_ts, max_ts] → skip block (temporal pruning)
//! * column stats exclude predicate value → skip stripe (predicate pushdown)
//!
//! When a block passes all pruning tests, individual column stripes are read
//! on demand. For full-row access (OLTP path), the row directory is used to
//! locate a row by its id_hash and retrieve its row_index; then all column
//! stripes are read at that index position.

use std::borrow::Cow;

use anyhow::{Result, bail};
use crc32fast::Hasher as Crc32;
use proximadb_codec::{ProximaScheme, TypeId, functions};

use crate::{
    header::{BlockHeader, HEADER_SIZE, fnv1a_hash},
    row_dir::{ROW_ENTRY_SIZE, RowDirectory},
    rowgroup::RowGroupBlock,
    stripe::{COLUMN_META_SIZE, ColumnMeta},
    vparam::{
        QUANT_FP16, QUANT_RABITQ, QUANT_RAW_F32, QUANT_SQ8, RaBitQColumn,
        TRANSFORM_CLUSTERED_FOR_U8, VectorParamBlock, VectorTransformColumn,
    },
    writer::{BLOCK_FOOTER_SIZE, BlockFooter},
};
use proximadb_codec::functions::{rabitq, sq8};
use proximadb_codec::{RaBitQCode, RaBitQParams};

mod verified_text;
pub use verified_text::VerifiedTextStripe;

/// A parsed but not yet decoded PAX block.
///
/// Holds the header, footer, and column metadata. Stripe bytes are sliced
/// from the underlying `data` buffer only when `read_stripe()` is called.
pub struct PaxBlockReader<'a> {
    data: &'a [u8],
    header: BlockHeader,
    footer: BlockFooter,
    columns: Vec<ColumnMeta>,
    /// Per-vector-column quantization params (dim, quant_kind, SQ8 scale/offset).
    vparams: VectorParamBlock,
    /// Row-group sub-index for finer-than-block pruning (empty if absent).
    rowgroups: RowGroupBlock,
}

/// Metric for the PAX cascade's ranking stages. Kept local to this crate to
/// avoid pulling `DistanceMetric` (proximadb-distance-kernel) into the low-level
/// block-format crate; the SST engine maps `DistanceMetric` → `RankMetric` at the
/// dispatch seam. Both stage-1 (RaBitQ prefilter) and stage-2 (SQ8 rerank) key
/// off this.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RankMetric {
    /// Squared L2 distance (lower = nearer) — the validated default (recall 0.932).
    L2,
    /// Cosine: stage-1 ranks by the cosine each code estimates ([`rank_lut`]);
    /// stage-2 computes the exact cosine distance `1 − cos_sim` on SQ8-decoded
    /// vectors.
    Cosine,
    /// DotProduct (max inner product): stage-1 ranks by the inner product each
    /// code estimates ([`rank_lut`]); stage-2 scores negated inner product
    /// (lower = nearer).
    DotProduct,
}

/// Decode one rerank-column row (SQ8 or FP16) into `scratch` and score it against
/// `query` under `metric` — the per-row core of [`PaxBlockReader::rerank_rows`],
/// extracted so the **ranged** Stage-2 reader (ADR-057 / TD-RDSTRAT-3) can score
/// only the candidate rows it fetches via `BlockLayout::vector_row_range`, using
/// the SAME math (byte-identical results). `row_bytes` is the row's stripe slice
/// (SQ8: `dim` bytes; FP16: `2·dim`). Returns the metric distance (lower = nearer).
///
/// SQ8 rows on the rerank path are scored by the fused [`score_sq8_row_fused`]
/// (no decoded `Vec<f32>` per candidate); this function stays the scalar
/// reference for it and the path for FP16 rows.
pub fn score_rerank_row(
    quant_kind: u8,
    params: &proximadb_codec::Sq8Params,
    row_bytes: &[u8],
    query: &[f32],
    metric: RankMetric,
    scratch: &mut Vec<f32>,
) -> f32 {
    scratch.clear();
    if quant_kind == QUANT_FP16 {
        for chunk in row_bytes.as_chunks::<2>().0 {
            scratch.push(half::f16::from_le_bytes(*chunk).to_f32());
        }
    } else {
        sq8::decode_into(row_bytes, params, scratch);
    }
    match metric {
        // Squared L2 (lower = nearer).
        RankMetric::L2 => scratch
            .iter()
            .zip(query)
            .map(|(x, q)| (x - q) * (x - q))
            .sum::<f32>(),
        // Cosine distance 1 − cos_sim (∈ [0, 2]; lower = nearer).
        RankMetric::Cosine => {
            let dot = scratch.iter().zip(query).map(|(x, q)| x * q).sum::<f32>();
            let norm_x = scratch.iter().map(|x| x * x).sum::<f32>().sqrt();
            let norm_q = query.iter().map(|q| q * q).sum::<f32>().sqrt();
            if norm_x > 0.0 && norm_q > 0.0 {
                1.0 - (dot / (norm_x * norm_q))
            } else {
                1.0 // zero vector: maximally dissimilar
            }
        }
        // DotProduct (max inner product): negated inner product (lower = nearer).
        // Handles non-normalized vectors — no write-time normalization needed.
        RankMetric::DotProduct => -scratch.iter().zip(query).map(|(x, q)| x * q).sum::<f32>(),
    }
}

/// Score one SQ8 rerank row through the codec's fused kernels — the same
/// kernels the coalesced cascade's rerank uses — so no decoded `Vec<f32>` is
/// materialized per candidate. [`score_rerank_row`] is the scalar reference for
/// this function (the tests compare them) and still serves FP16 rows. Fails
/// closed when the query is not exactly as wide as the stored codes, instead of
/// silently scoring a prefix of either.
fn score_sq8_row_fused(
    codes: &[u8],
    query: &[f32],
    params: &proximadb_codec::Sq8Params,
    query_norm: f32,
    metric: RankMetric,
) -> Result<f32> {
    let width_mismatch = || {
        anyhow::anyhow!(
            "SQ8 rerank row width {} does not match the query width {}",
            codes.len(),
            query.len()
        )
    };
    Ok(match metric {
        RankMetric::L2 => sq8::l2_squared(codes, query, params).ok_or_else(width_mismatch)?,
        RankMetric::DotProduct => sq8::dot_product(codes, query, params)
            .map(|dot| -dot)
            .ok_or_else(width_mismatch)?,
        RankMetric::Cosine => sq8::dot_and_norm_squared(codes, query, params)
            .map(|(dot, norm_squared)| {
                let norm_x = norm_squared.sqrt();
                if norm_x > 0.0 && query_norm > 0.0 {
                    1.0 - (dot / (norm_x * query_norm))
                } else {
                    1.0 // zero vector: maximally dissimilar
                }
            })
            .ok_or_else(width_mismatch)?,
    })
}

pub(crate) fn score_rerank_rows_from_stripe(
    entry: &crate::vparam::VectorParamEntry,
    transform: Option<&VectorTransformColumn>,
    stripe: &[u8],
    row_count: usize,
    query: &[f32],
    rows: &[usize],
    metric: RankMetric,
) -> Result<Vec<(usize, f32)>> {
    if entry.quant_kind != QUANT_SQ8 && entry.quant_kind != QUANT_FP16 {
        bail!("rerank stripe is neither SQ8 nor FP16");
    }
    let bitmap_len = row_count.div_ceil(8);
    if stripe.len() < bitmap_len {
        bail!("rerank stripe shorter than validity bitmap");
    }
    let bitmap = &stripe[..bitmap_len];
    let stored_payload = &stripe[bitmap_len..];
    let valid_rows: Vec<usize> = rows
        .iter()
        .copied()
        .filter(|&row| row < row_count && bitmap[row / 8] & (1u8 << (row % 8)) != 0)
        .collect();
    let transformed_rows = match transform {
        None => None,
        Some(transform) if transform.transform_kind == TRANSFORM_CLUSTERED_FOR_U8 => {
            if entry.quant_kind != QUANT_SQ8 {
                bail!("clustered u8 transform declared for non-SQ8 rerank stripe");
            }
            Some(functions::clustered_for_bitpack::decode_u8_rows_selected(
                stored_payload,
                &valid_rows,
            )?)
        }
        Some(transform) => bail!(
            "unknown vector transform kind 0x{:02x}",
            transform.transform_kind
        ),
    };

    let dim = entry.dim as usize;
    // Check the query width here, once, rather than relying on the SQ8 kernels to
    // report it: FP16 rows are scored by the scalar reference, which zips the row
    // against the query and would score a prefix of a wider row as if it were the
    // whole one, returning a plausible distance for a comparison that never happened.
    // The SQ8 kernels already refuse both directions; the shared check holds FP16
    // to the same rule.
    if query.len() != dim {
        bail!(
            "rerank width {dim} does not match the query width {}",
            query.len()
        );
    }
    let stride = if entry.quant_kind == QUANT_FP16 {
        dim * 2
    } else {
        dim
    };
    let mut scored = Vec::with_capacity(valid_rows.len());
    let mut scratch = Vec::with_capacity(dim);
    // The query's norm is identical for every row, so cosine computes it once.
    let query_norm = if metric == RankMetric::Cosine {
        query.iter().map(|value| value * value).sum::<f32>().sqrt()
    } else {
        0.0
    };
    for (selected_index, &row) in valid_rows.iter().enumerate() {
        let row_bytes = if let Some(decoded) = &transformed_rows {
            decoded
                .get(selected_index)
                .map(Vec::as_slice)
                .ok_or_else(|| anyhow::anyhow!("decoded rerank row missing"))?
        } else {
            let start = row
                .checked_mul(stride)
                .ok_or_else(|| anyhow::anyhow!("rerank row offset overflow"))?;
            let end = start
                .checked_add(stride)
                .ok_or_else(|| anyhow::anyhow!("rerank row end overflow"))?;
            stored_payload
                .get(start..end)
                .ok_or_else(|| anyhow::anyhow!("rerank row exceeds stripe payload"))?
        };
        if row_bytes.len() != stride {
            bail!("rerank row has wrong decoded stride");
        }
        let distance = if entry.quant_kind == QUANT_SQ8 {
            score_sq8_row_fused(row_bytes, query, &entry.params, query_norm, metric)?
        } else {
            score_rerank_row(
                entry.quant_kind,
                &entry.params,
                row_bytes,
                query,
                metric,
                &mut scratch,
            )
        };
        scored.push((row, distance));
    }
    scored.sort_by(|a, b| a.1.total_cmp(&b.1));
    Ok(scored)
}

/// Stage-1 ranking of decoded RaBitQ codes: rotate `query` with the column's
/// rotation and rank by the estimator. The one implementation, shared by the
/// whole-block reader and the ranged layout reader (so the two cannot drift).
/// Fails when the seed names a rotation this build does not apply, or when the
/// query is shorter than the column.
pub(crate) fn rank_codes(
    params: &RaBitQParams,
    codes: &[Option<RaBitQCode>],
    query: &[f32],
    pool: usize,
    metric: RankMetric,
) -> Result<Vec<usize>> {
    let rotation = rabitq::build_rotation_cached(params.dim, params.seed)?;
    let lut = rank_lut(query, params, &rotation, metric)?;
    Ok(match metric {
        RankMetric::L2 => rabitq::rank_candidates_lut(&lut, codes, pool),
        RankMetric::Cosine | RankMetric::DotProduct => {
            rabitq::rank_candidates_ip_lut(&lut, codes, pool)
        }
    })
}

/// Stage-1 ranking tables for `query` against the codes of one region, whose
/// header is `params` (centroid and seed). The metric decides what is ranked:
///
/// * Squared L2 ranks the residual against the centred query,
///   `R · (query − centroid)`.
/// * Inner product ranks it against the query itself, `R · query`:
///   `⟨vector, query⟩` is `⟨centroid, query⟩` plus the residual's part, and the
///   first term is the same for every row.
/// * Cosine is that inner product over the vector's norm, which the same code
///   estimates against the rotated centroid.
///
/// The two inner-product metrics cannot share the centred query: it ranks two
/// residuals against each other, so a row is set back by `⟨vector, centroid⟩`,
/// which differs between rows (TD-QTIER-9).
///
/// Fails when the query is not of the codes' dimension, whatever the metric.
pub fn rank_lut(
    query: &[f32],
    params: &RaBitQParams,
    rotation: &proximadb_codec::functions::rotation::Rotation,
    metric: RankMetric,
) -> Result<rabitq::QueryLut> {
    use proximadb_codec::functions::rabitq::QueryLut;
    if query.len() != params.dim {
        bail!(
            "query dimension {} does not match the codes' dimension {}",
            query.len(),
            params.dim
        );
    }
    match metric {
        RankMetric::L2 => Ok(QueryLut::build(&rabitq::rotate_query(
            query, params, rotation,
        )?)),
        RankMetric::DotProduct => QueryLut::build_inner_product(query, rotation),
        RankMetric::Cosine => QueryLut::build_cosine(query, params, rotation),
    }
}

impl<'a> PaxBlockReader<'a> {
    /// Parse the block header and footer from `data`.
    ///
    /// Does NOT read stripe data — safe for block-level pruning decisions.
    pub fn open(data: &'a [u8]) -> Result<Self> {
        if data.len() < HEADER_SIZE + BLOCK_FOOTER_SIZE {
            bail!("block too small: {} bytes", data.len());
        }
        let header = BlockHeader::from_bytes(&data[..HEADER_SIZE])?;

        // Verify block integrity before interpreting any footer offsets. The
        // writer stamps crc32(body) where body = bytes [HEADER_SIZE..block_size]
        // (everything after the 64-byte header); a mismatch means the block was
        // silently corrupted on disk or in flight, so we fail closed rather than
        // decode garbage. This guards the whole-block read path (compaction,
        // local reads, OLTP full-row reads); the footer-first ranged path
        // (`ranged.rs`) fetches partial byte ranges and cannot run this
        // whole-block check — extending integrity to per-stripe/per-range CRCs
        // for the ranged reader is a known follow-up.
        verify_block_checksum(data, &header)?;

        // Read block footer (last BLOCK_FOOTER_SIZE bytes)
        let footer_start = data.len() - BLOCK_FOOTER_SIZE;
        let footer = BlockFooter::from_bytes(&data[footer_start..])?;

        // Read column metadata from footer section
        let col_footer_start = footer.col_footer_offset as usize;
        let col_footer_end = col_footer_start + footer.n_columns as usize * COLUMN_META_SIZE;
        if col_footer_end > footer_start {
            bail!("column footer overlaps block footer");
        }
        let mut columns = Vec::with_capacity(footer.n_columns as usize);
        for i in 0..footer.n_columns as usize {
            let off = col_footer_start + i * COLUMN_META_SIZE;
            columns.push(ColumnMeta::from_bytes(&data[off..])?);
        }

        // Parse the VectorParamBlock side region (footer-first read path).
        let vparams = if footer.vparam_offset != 0 && footer.vparam_len != 0 {
            let start = footer.vparam_offset as usize;
            let end = start
                .checked_add(footer.vparam_len as usize)
                .ok_or_else(|| anyhow::anyhow!("vparam offset/len overflow"))?;
            if end > footer_start {
                bail!("vector param block overlaps block footer");
            }
            VectorParamBlock::from_bytes(&data[start..end])?
        } else {
            VectorParamBlock::default()
        };

        // Parse the RowGroupBlock side region (finer-grained pruning).
        let rowgroups = if footer.rgdir_offset != 0 {
            let start = footer.rgdir_offset as usize;
            if start >= footer_start {
                bail!("row-group index overlaps block footer");
            }
            RowGroupBlock::from_bytes(&data[start..footer_start])?
        } else {
            RowGroupBlock::default()
        };

        Ok(Self {
            data,
            header,
            footer,
            columns,
            vparams,
            rowgroups,
        })
    }

    pub fn header(&self) -> &BlockHeader {
        &self.header
    }

    pub fn row_count(&self) -> u32 {
        self.footer.n_rows
    }

    pub fn column_metas(&self) -> &[ColumnMeta] {
        &self.columns
    }

    // ---- Block-level pruning ----

    /// Returns `false` if this block provably cannot contain rows for `tenant_hash`.
    pub fn tenant_matches(&self, tenant_hash: u64) -> bool {
        self.header.tenant_matches(tenant_hash)
    }

    /// Returns `false` if this block has no rows in the time range `[from_ns, to_ns]`.
    pub fn time_overlaps(&self, from_ns: i64, to_ns: i64) -> bool {
        self.header.time_overlaps(from_ns, to_ns)
    }

    /// Returns `false` if the column with `column_id` provably excludes `value`
    /// based on its min/max statistics.
    pub fn column_may_contain_i64(&self, column_id: i32, value: i64) -> bool {
        self.columns
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.i64_in_range(value))
            .unwrap_or(true) // unknown column → cannot prune
    }

    /// Returns `false` if this block provably has no rows with `column_id` in
    /// the inclusive range `[lo, hi]`, based on the column's min/max zone map —
    /// the range-predicate complement to [`column_may_contain_i64`] (a point
    /// `== value` check). Lets a scan skip whole blocks for `BETWEEN` / `<` /
    /// `<=` / `>` / `>=` predicates. An unknown column (or one without
    /// statistics) conservatively returns `true` (cannot prune).
    pub fn column_range_overlaps_i64(&self, column_id: i32, lo: i64, hi: i64) -> bool {
        self.columns
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.i64_range_overlaps(lo, hi))
            .unwrap_or(true) // unknown column → cannot prune
    }

    /// Returns `false` if this block provably has no rows with `column_id` in the
    /// inclusive f64 range `[lo, hi]`, based on the column's min/max zone map —
    /// the f64 analog of [`column_range_overlaps_i64`], for f64 range predicates.
    /// An unknown column (or one without statistics) conservatively returns
    /// `true` (cannot prune).
    pub fn column_range_overlaps_f64(&self, column_id: i32, lo: f64, hi: f64) -> bool {
        self.columns
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.f64_range_overlaps(lo, hi))
            .unwrap_or(true) // unknown column → cannot prune
    }

    /// Returns `false` if string hash bounds or bloom metadata exclude `value`.
    pub fn column_may_contain_str(&self, column_id: i32, value: &str) -> bool {
        let Some(meta) = self.columns.iter().find(|m| m.column_id == column_id) else {
            return true;
        };
        let hash = fnv1a_hash(value);
        if !meta.hash64_in_range(hash) {
            return false;
        }
        self.read_bloom_raw(meta)
            .map(|bloom| bloom_may_contain_hash(bloom, hash))
            .unwrap_or(true)
    }

    // ---- Row directory access (OLTP/PAX path) ----

    /// Load the row directory (OLTP/PAX blocks only).
    ///
    /// Returns `None` for OLAP blocks (no row directory).
    pub fn row_directory(&self) -> Result<Option<RowDirectory>> {
        if !self.header.block_mode.has_row_directory() {
            return Ok(None);
        }
        let start = self.footer.row_dir_offset as usize;
        let len = self.footer.n_rows as usize * ROW_ENTRY_SIZE;
        let end = start + len;
        if end > self.data.len() {
            bail!("row directory out of bounds");
        }
        Ok(Some(RowDirectory::from_bytes(&self.data[start..end])?))
    }

    // ---- Column stripe access (OLAP/PAX path) ----

    /// Return the raw encoded bytes for column `column_id`.
    ///
    /// Returns `None` if the column is not in this block.
    pub fn read_stripe_raw(&self, column_id: i32) -> Option<&[u8]> {
        self.columns
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| {
                let start = m.stripe_offset as usize;
                let end = start + m.stripe_len as usize;
                &self.data[start..end]
            })
    }

    /// Return footer-resident bloom bytes for a column, if present.
    pub fn read_bloom_raw(&self, meta: &ColumnMeta) -> Option<&[u8]> {
        if !meta.has_bloom || meta.bloom_len == 0 {
            return None;
        }
        let footer_start = self.footer.col_footer_offset as usize;
        let block_footer_start = self.data.len().checked_sub(BLOCK_FOOTER_SIZE)?;
        let start = footer_start.checked_add(meta.bloom_offset as usize)?;
        let end = start.checked_add(meta.bloom_len as usize)?;
        if end > block_footer_start {
            return None;
        }
        Some(&self.data[start..end])
    }

    /// The block's self-describing P-Shred directory: `(col_id, prop_key)` for
    /// every `USER_BASE`+ stripe the writer promoted (TD-USUB-6 slice 2a).
    ///
    /// `None` for any block written before the directory existed — every v2 block
    /// on disk today — which is exactly why the caller-supplied key list remains
    /// the documented fallback rather than being removed.
    ///
    /// The payload rides the footer-extras region addressed by the `ColumnMeta`
    /// pointer pair; it deliberately does NOT set `has_bloom`, so it is resolved
    /// here rather than through [`Self::read_bloom_raw`].
    pub fn shred_directory(&self) -> Option<Vec<crate::writer::ShredDirectoryEntry>> {
        let meta = self
            .columns
            .iter()
            .find(|m| m.column_id == crate::col_id::SHRED_DIRECTORY)?;
        if meta.bloom_len == 0 {
            return None;
        }
        let footer_start = self.footer.col_footer_offset as usize;
        let block_footer_start = self.data.len().checked_sub(BLOCK_FOOTER_SIZE)?;
        let start = footer_start.checked_add(meta.bloom_offset as usize)?;
        let end = start.checked_add(meta.bloom_len as usize)?;
        if end > block_footer_start {
            return None;
        }
        // A malformed directory degrades to `None` (fall back to caller keys)
        // rather than failing the whole block read: it is naming metadata, and
        // the tail still carries every value in v2.
        rmp_serde::from_slice(&self.data[start..end]).ok()
    }

    /// Decode all i64 values from a timestamp/temporal column stripe.
    ///
    /// Returns `None` if the column is absent; returns null sentinel `i64::MIN`
    /// for null entries.
    pub fn decode_i64_stripe(&self, column_id: i32) -> Option<Vec<Option<i64>>> {
        let raw = self.read_stripe_raw(column_id)?;
        let meta = self.columns.iter().find(|m| m.column_id == column_id)?;
        let n = self.row_count() as usize;
        if meta.stripe_len == 0 && meta.null_count as usize == n {
            return Some(vec![None; n]);
        }
        let payload = decode_scalar_payload(meta, raw).ok()?;
        let decoded = decode_i64_with_encoding(&payload, meta.encoding_id, n).ok()?;
        Some(
            decoded
                .into_iter()
                .map(|v| if v == i64::MIN { None } else { Some(v) })
                .collect(),
        )
    }

    /// Decode a non-null, fixed-width `u64` stripe.
    ///
    /// An absent column returns `Ok(None)` for mixed-read compatibility. A
    /// present but malformed column fails closed: MVCC authority must never be
    /// silently downgraded to a legacy version because bytes are corrupt.
    pub fn decode_u64_stripe(&self, column_id: i32) -> Result<Option<Vec<u64>>> {
        let Some(meta) = self.columns.iter().find(|m| m.column_id == column_id) else {
            return Ok(None);
        };
        let raw = self
            .read_stripe_raw(column_id)
            .ok_or_else(|| anyhow::anyhow!("PAX u64 column {column_id} has no stripe payload"))?;
        if meta.data_type_id != TypeId::U64.to_u8()
            || scheme_from_encoding_id(meta.encoding_id) != Some(ProximaScheme::Raw)
        {
            bail!(
                "PAX u64 column {column_id} has type {} and encoding {}",
                meta.data_type_id,
                meta.encoding_id
            );
        }
        let payload = decode_scalar_payload(meta, raw)?;
        let expected = (self.row_count() as usize)
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| anyhow::anyhow!("PAX u64 column {column_id} size overflow"))?;
        if payload.len() != expected {
            bail!(
                "PAX u64 column {column_id} has {} payload bytes, expected {expected}",
                payload.len()
            );
        }
        let mut values = Vec::with_capacity(self.row_count() as usize);
        for chunk in payload.as_chunks::<8>().0 {
            values.push(u64::from_le_bytes(*chunk));
        }
        Ok(Some(values))
    }

    /// Decode all string values from a variable-length string column stripe.
    pub fn decode_str_stripe(&self, column_id: i32) -> Option<Vec<Option<String>>> {
        self.decode_str_stripe_checked(column_id).ok().flatten()
    }

    /// Checked counterpart to [`Self::decode_str_stripe`].
    ///
    /// An absent column is `Ok(None)` for mixed-read compatibility. A present
    /// but malformed stripe is an error so identity-bearing read paths never
    /// silently turn corruption into missing values.
    pub fn decode_str_stripe_checked(&self, column_id: i32) -> Result<Option<Vec<Option<String>>>> {
        let Some(meta) = self.columns.iter().find(|m| m.column_id == column_id) else {
            return Ok(None);
        };
        let raw = self.read_stripe_raw(column_id).ok_or_else(|| {
            anyhow::anyhow!("PAX string column {column_id} has no stripe payload")
        })?;
        let n = self.row_count() as usize;
        if meta.stripe_len == 0 && meta.null_count as usize == n {
            return Ok(Some(vec![None; n]));
        }
        let payload = decode_scalar_payload(meta, raw)?;
        Ok(Some(decode_str_with_encoding(
            &payload,
            meta.encoding_id,
            n,
        )?))
    }

    /// Decode all f64 values from a scalar double column stripe.
    pub fn decode_f64_stripe(&self, column_id: i32) -> Option<Vec<Option<f64>>> {
        let raw = self.read_stripe_raw(column_id)?;
        let meta = self.columns.iter().find(|m| m.column_id == column_id)?;
        let n = self.row_count() as usize;
        if meta.stripe_len == 0 && meta.null_count as usize == n {
            return Some(vec![None; n]);
        }
        let payload = decode_scalar_payload(meta, raw).ok()?;
        let decoded = decode_f64_with_encoding(&payload, meta.encoding_id, n).ok()?;
        Some(
            decoded
                .into_iter()
                .map(|v| if v.is_nan() { None } else { Some(v) })
                .collect(),
        )
    }

    /// The parsed vector-param side region (dim/quant_kind/SQ8 params per column).
    pub fn vector_params(&self) -> &VectorParamBlock {
        &self.vparams
    }

    /// The parsed row-group sub-index (empty if the block has none).
    pub fn row_groups(&self) -> &RowGroupBlock {
        &self.rowgroups
    }

    /// Decode f32 vector values from an embedding stripe.
    ///
    /// v2 vector stripes are fixed-stride (`[validity bitmap][payload]`); the
    /// dimension, quant kind, and SQ8 params come from the block's
    /// [`VectorParamBlock`]. SQ8 stripes reconstruct lossily (within `scale/2`).
    ///
    /// `None` means the column is absent OR present and not decodable. A caller
    /// that writes what it reads must use [`Self::decode_f32_vec_stripe_strict`],
    /// which tells the two apart.
    pub fn decode_f32_vec_stripe(&self, column_id: i32) -> Option<Vec<Option<Vec<f32>>>> {
        self.decode_f32_vec_stripe_strict(column_id).ok().flatten()
    }

    /// [`Self::decode_f32_vec_stripe`] with `None` meaning exactly "this column
    /// is absent": a stripe that is present and cannot be decoded is an error.
    ///
    /// The record-rebuild path reads its rows through this, and compaction
    /// writes what it rebuilds. Reading an undecodable stripe as absent there
    /// would persist rows whose embeddings were never read. A RaBitQ stripe
    /// written with a rotation this build cannot reproduce is such a stripe:
    /// the error carries the re-ingest instruction.
    pub fn decode_f32_vec_stripe_strict(
        &self,
        column_id: i32,
    ) -> Result<Option<Vec<Option<Vec<f32>>>>> {
        let Some(raw) = self.read_stripe_raw(column_id) else {
            return Ok(None);
        };
        let n = self.row_count() as usize;
        let Some(entry) = self.vparams.get(column_id) else {
            return Ok(None);
        };
        let decoded = if entry.quant_kind == QUANT_RABITQ {
            // RaBitQ is a search representation; reconstruction is coarse (direction
            // preserved, magnitude approximate). Exact rerank uses a full-f32 tier.
            let col = self.vparams.rabitq_column(column_id).ok_or_else(|| {
                anyhow::anyhow!(
                    "vector column {column_id} is RaBitQ-encoded but declares no RaBitQ column"
                )
            })?;
            decode_rabitq_reconstruct(raw, n, entry, col)
        } else {
            decode_f32_vec_v2(raw, n, entry, self.vparams.transform(column_id))
        };
        decoded.map(Some).map_err(|cause| {
            // The whole chain, in the message an operator reads: the cause is
            // the re-ingest instruction for a seed this build cannot reproduce.
            anyhow::anyhow!("vector column {column_id} cannot be decoded: {cause:#}")
        })
    }

    /// Return the per-row RaBitQ codes for a binary-quantized vector column,
    /// together with the [`RaBitQParams`] needed to rotate a query and run the
    /// distance estimator. `None` if the column is absent or not RaBitQ-encoded.
    /// This is the candidate-scan path (rank by codes, then rerank full vectors).
    pub fn decode_rabitq_codes(
        &self,
        column_id: i32,
    ) -> Option<(RaBitQParams, Vec<Option<RaBitQCode>>)> {
        let entry = self.vparams.get(column_id)?;
        if entry.quant_kind != QUANT_RABITQ {
            return None;
        }
        let col = self.vparams.rabitq_column(column_id)?;
        let raw = self.read_stripe_raw(column_id)?;
        let n = self.row_count() as usize;
        let codes = parse_rabitq_codes(raw, n, entry.dim as usize).ok()?;
        let params = RaBitQParams {
            dim: entry.dim as usize,
            seed: col.seed,
            centroid: col.centroid.clone(),
        };
        Some((params, codes))
    }

    /// Stage-1 RaBitQ candidate ranking for this block's `EMBED_BASE` column: decode the
    /// codes, rotate the query once, and return up to `pool` row indices ordered
    /// nearest-first (the approximate prefilter). Returns `Ok(None)` if the column isn't
    /// RaBitQ-quantized. Errors when the stripe's seed names a rotation this build does
    /// not apply: such a block must be re-ingested, not ranked. The caller reranks the
    /// returned rows against the full-precision source (decoupled rerank) before taking
    /// the final top-k — this is the seam Phase C wires into the cold scan.
    pub fn rabitq_rank(
        &self,
        query: &[f32],
        pool: usize,
        metric: RankMetric,
    ) -> Result<Option<Vec<usize>>> {
        let Some((params, codes)) = self.decode_rabitq_codes(crate::col_id::EMBED_BASE) else {
            return Ok(None);
        };
        Ok(Some(rank_codes(&params, &codes, query, pool, metric)?))
    }

    /// Stage-2 of the cascade: rerank a RaBitQ candidate `rows` set for embedding
    /// `emb_idx` against the co-located SQ8 rerank column (`RERANK_BASE + emb_idx`),
    /// returning `(row, l2_distance)` sorted nearest-first. SQ8 is decoded for
    /// ONLY the candidate rows (4× footprint, no GET to an external f32 tier), so
    /// the precise pass is cheap. Null and out-of-range rows are skipped. Returns
    /// `None` if the rerank column is absent or not SQ8/FP16-encoded, or if the
    /// query is not exactly as wide as the stored row (for either tier, neither is
    /// ever scored from a prefix) — the caller then falls back to the RaBitQ-coarse
    /// order (or a full-f32 tier, when present).
    pub fn rerank_rows(
        &self,
        emb_idx: usize,
        query: &[f32],
        rows: &[usize],
        metric: RankMetric,
    ) -> Option<Vec<(usize, f32)>> {
        let column_id = crate::col_id::RERANK_BASE + emb_idx as i32;
        let entry = self.vparams.get(column_id)?;
        // Accept SQ8 (default tier-2) or FP16 (near-lossless tier-2). Other
        // quant kinds → return None (caller falls back to RaBitQ-coarse order).
        if entry.quant_kind != QUANT_SQ8 && entry.quant_kind != QUANT_FP16 {
            return None;
        }
        score_rerank_rows_from_stripe(
            entry,
            self.vparams.transform(column_id),
            self.read_stripe_raw(column_id)?,
            self.row_count() as usize,
            query,
            rows,
            metric,
        )
        .ok()
    }

    /// Stage-2.5 EXACT rerank: like [`rerank_rows`] but reads the OPTIONAL exact-f32
    /// tier (`col_id::F32_TIER_BASE + emb_idx`, `QUANT_RAW_F32`) instead of the SQ8
    /// column, and decodes the candidate rows' raw f32 directly (no quantization
    /// error) — so the metric distance is exact and the cascade's final top-k is
    /// exact among the candidate pool (recall ≈ 1.0). Returns `None` when no f32-tier
    /// column is present; the caller then falls back to [`rerank_rows`] (SQ8), then
    /// the RaBitQ-coarse order.
    pub fn rerank_rows_f32_exact(
        &self,
        emb_idx: usize,
        query: &[f32],
        rows: &[usize],
        metric: RankMetric,
    ) -> Option<Vec<(usize, f32)>> {
        let column_id = crate::col_id::F32_TIER_BASE + emb_idx as i32;
        let entry = self.vparams.get(column_id)?;
        if entry.quant_kind != QUANT_RAW_F32 {
            return None;
        }
        let raw = self.read_stripe_raw(column_id)?;
        let n = self.row_count() as usize;
        let dim = entry.dim as usize;
        let bm_len = n.div_ceil(8);
        if raw.len() < bm_len {
            return None;
        }
        let bitmap = &raw[..bm_len];
        let payload = &raw[bm_len..];
        let is_present = |i: usize| bitmap[i / 8] & (1u8 << (i % 8)) != 0;
        let stride = dim * 4; // one little-endian f32 per dimension

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(rows.len());
        let mut decoded: Vec<f32> = Vec::with_capacity(dim);
        for &row in rows {
            if row >= n || !is_present(row) {
                continue;
            }
            let off = row * stride;
            let end = off + stride;
            if end > payload.len() {
                continue;
            }
            decoded.clear();
            for chunk in payload[off..end].as_chunks::<4>().0 {
                decoded.push(f32::from_le_bytes(*chunk));
            }
            let dist = match metric {
                // Squared L2 (lower = nearer).
                RankMetric::L2 => decoded
                    .iter()
                    .zip(query)
                    .map(|(x, q)| (x - q) * (x - q))
                    .sum::<f32>(),
                // Cosine distance 1 − cos_sim (∈ [0, 2]; lower = nearer). Exact on
                // the raw f32 vector + query (handles non-normalized data).
                RankMetric::Cosine => {
                    let dot = decoded.iter().zip(query).map(|(x, q)| x * q).sum::<f32>();
                    let norm_x = decoded.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let norm_q = query.iter().map(|q| q * q).sum::<f32>().sqrt();
                    if norm_x > 0.0 && norm_q > 0.0 {
                        1.0 - (dot / (norm_x * norm_q))
                    } else {
                        1.0 // zero vector: maximally dissimilar
                    }
                }
                // DotProduct (max inner product): negated inner product (lower = nearer).
                RankMetric::DotProduct => {
                    -decoded.iter().zip(query).map(|(x, q)| x * q).sum::<f32>()
                }
            };
            scored.push((row, dist));
        }
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        Some(scored)
    }

    /// Decode the exact-f32 tier vectors for a specific set of `rows` (the
    /// cascade's top-k), reading ONLY those rows' bytes from the `F32_TIER_BASE`
    /// stripe — not the whole column (keeps the cascade's read budget tight).
    /// Returns `None` if no f32-tier column is present; per-row `None` for
    /// null/out-of-range rows. This is the `include_vectors` materialization path.
    pub fn decode_f32_tier_rows(
        &self,
        emb_idx: usize,
        rows: &[usize],
    ) -> Option<Vec<Option<Vec<f32>>>> {
        let column_id = crate::col_id::F32_TIER_BASE + emb_idx as i32;
        let entry = self.vparams.get(column_id)?;
        if entry.quant_kind != QUANT_RAW_F32 {
            return None;
        }
        let raw = self.read_stripe_raw(column_id)?;
        let n = self.row_count() as usize;
        let dim = entry.dim as usize;
        let bm_len = n.div_ceil(8);
        if raw.len() < bm_len {
            return None;
        }
        let bitmap = &raw[..bm_len];
        let payload = &raw[bm_len..];
        let is_present = |i: usize| bitmap[i / 8] & (1u8 << (i % 8)) != 0;
        let stride = dim * 4; // one little-endian f32 per dimension
        let mut out = Vec::with_capacity(rows.len());
        for &row in rows {
            if row >= n || !is_present(row) {
                out.push(None);
                continue;
            }
            let off = row * stride;
            let end = off + stride;
            if end > payload.len() {
                out.push(None);
                continue;
            }
            let v: Vec<f32> = payload[off..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            out.push(Some(v));
        }
        Some(out)
    }

    /// Whether every non-null logical embedding row in this block has an
    /// authoritative f32 representation. Raw `EMBED_BASE` is exact itself;
    /// lossy base encodings require a matching raw `F32_TIER_BASE` row.
    /// Decode/shape failures fail closed.
    pub fn has_exact_vector_authority(&self) -> bool {
        let base_entries: Vec<_> = self
            .vparams
            .entries
            .iter()
            .filter(|entry| {
                entry.column_id >= crate::col_id::EMBED_BASE
                    && entry.column_id < crate::col_id::USER_BASE
            })
            .copied()
            .collect();
        // Coalesced blocks intentionally hoist lossy base/rerank columns to
        // Region B, but keep an optional exact tier block-local. An empty base
        // set is authoritative only when at least one raw-f32 tier is present
        // and complete; zero vector columns must never succeed vacuously.
        if base_entries.is_empty() {
            let exact_entries: Vec<_> = self
                .vparams
                .entries
                .iter()
                .filter(|entry| entry.column_id >= crate::col_id::F32_TIER_BASE)
                .copied()
                .collect();
            return !exact_entries.is_empty()
                && exact_entries.iter().all(|entry| {
                    entry.quant_kind == QUANT_RAW_F32
                        && self
                            .decode_f32_vec_stripe(entry.column_id)
                            .is_some_and(|rows| {
                                rows.len() == self.row_count() as usize
                                    && rows.iter().all(Option::is_some)
                            })
                });
        }
        for base_entry in base_entries {
            let Some(base_rows) = self.decode_f32_vec_stripe(base_entry.column_id) else {
                return false;
            };
            if base_entry.quant_kind == QUANT_RAW_F32 {
                continue;
            }
            let embedding_index = base_entry.column_id - crate::col_id::EMBED_BASE;
            let exact_column = crate::col_id::F32_TIER_BASE + embedding_index;
            if self
                .vparams
                .get(exact_column)
                .is_none_or(|entry| entry.quant_kind != QUANT_RAW_F32)
            {
                return false;
            }
            let Some(exact_rows) = self.decode_f32_vec_stripe(exact_column) else {
                return false;
            };
            if exact_rows.len() != base_rows.len()
                || base_rows
                    .iter()
                    .zip(&exact_rows)
                    .any(|(base, exact)| base.is_some() && exact.is_none())
            {
                return false;
            }
        }
        true
    }

    /// Decode opaque byte blobs from a raw length-prefixed binary stripe — the
    /// inverse of the writer's `build_bytes_stripe` (used for the msgpack `PROPS`
    /// and `LABELS` columns). Each value is a 4-byte little-endian length prefix
    /// followed by that many bytes; a `0xFFFF_FFFF` prefix marks a null.
    ///
    /// Returns `None` if the column is absent or the layout is truncated.
    pub fn decode_bytes_stripe(&self, column_id: i32) -> Option<Vec<Option<Vec<u8>>>> {
        let raw = self.read_stripe_raw(column_id)?;
        let n = self.row_count() as usize;
        let meta = self.columns.iter().find(|m| m.column_id == column_id)?;
        if meta.stripe_len == 0 && meta.null_count as usize == n {
            return Some(vec![None; n]);
        }
        let payload = decode_scalar_payload(meta, raw).ok()?;
        let raw = payload.as_ref();
        let mut out = Vec::with_capacity(n);
        let mut pos = 0usize;
        for _ in 0..n {
            let len_end = pos.checked_add(4)?;
            if len_end > raw.len() {
                return None;
            }
            let len = u32::from_le_bytes(raw[pos..len_end].try_into().ok()?);
            pos = len_end;
            if len == u32::MAX {
                out.push(None);
                continue;
            }
            let val_end = pos.checked_add(len as usize)?;
            if val_end > raw.len() {
                return None;
            }
            out.push(Some(raw[pos..val_end].to_vec()));
            pos = val_end;
        }
        Some(out)
    }
}

fn decode_scalar_payload<'a>(meta: &ColumnMeta, raw: &'a [u8]) -> Result<Cow<'a, [u8]>> {
    if meta.is_lz4_compressed {
        Ok(Cow::Owned(functions::lossless_compression::decompress_lz4(
            raw,
        )?))
    } else {
        Ok(Cow::Borrowed(raw))
    }
}

/// Recompute and check the block's CRC32 against the value stamped in its
/// header. `body` is `data[HEADER_SIZE..block_size]` — exactly the bytes the
/// writer hashed (see `PaxBlockWriter::flush`). Returns an error on a truncated
/// buffer or a checksum mismatch (silent corruption), so the reader never
/// decodes bytes it cannot vouch for.
fn verify_block_checksum(data: &[u8], header: &BlockHeader) -> Result<()> {
    let block_size = header.block_size as usize;
    if block_size < HEADER_SIZE || block_size > data.len() {
        bail!(
            "block size {block_size} inconsistent with buffer {} bytes (truncated or corrupt)",
            data.len()
        );
    }
    let mut hasher = Crc32::new();
    hasher.update(&data[HEADER_SIZE..block_size]);
    let actual = hasher.finalize();
    if actual != header.checksum {
        bail!(
            "block checksum mismatch: header {:#010x} != computed {:#010x} (corruption)",
            header.checksum,
            actual
        );
    }
    Ok(())
}

fn scheme_from_encoding_id(encoding_id: u8) -> Option<ProximaScheme> {
    match encoding_id {
        0 => Some(ProximaScheme::Raw),
        id => ProximaScheme::from_marker(id).ok(),
    }
}

fn i64_scheme_from_encoding_id(encoding_id: u8) -> Option<ProximaScheme> {
    match encoding_id {
        3 => Some(ProximaScheme::Raw), // Legacy writer stored raw i64 bytes with id 3.
        id => scheme_from_encoding_id(id),
    }
}

pub(crate) fn decode_i64_with_encoding(
    data: &[u8],
    encoding_id: u8,
    count: usize,
) -> Result<Vec<i64>> {
    let scheme = i64_scheme_from_encoding_id(encoding_id)
        .ok_or_else(|| anyhow::anyhow!("unknown PAX i64 encoding id: {encoding_id}"))?;
    match scheme {
        ProximaScheme::Raw => functions::raw::decode_i64(data),
        ProximaScheme::Delta { .. } => functions::delta::decode_i64(data, count),
        ProximaScheme::BitPacked { bits } => functions::bitpack::decode_i64(data, bits, count),
        ProximaScheme::FrameOfReference { .. } => functions::frame_of_ref::decode_i64(data, count),
        ProximaScheme::PForDelta { .. } => functions::pfor_delta::decode_i64(data, count),
        ProximaScheme::Zigzag { bits } => functions::zigzag::decode_i64(data, count)
            .or_else(|_| functions::bitpack::decode_i64(data, bits, count)),
        ProximaScheme::Simple8b => functions::simple8b::decode_i64(data, count),
        ProximaScheme::VByte => functions::vbyte::decode_i64(data, count),
        ProximaScheme::DoubleDelta { .. } => functions::double_delta::decode_i64(data, count),
        ProximaScheme::PForDoubleDelta { .. } => {
            functions::pfor_double_delta::decode_i64(data, count)
        }
        ProximaScheme::Gorilla => functions::gorilla::decode_i64(data, count),
        ProximaScheme::SparseBitmap => functions::sparse_bitmap::decode_i64(data, count),
        ProximaScheme::SparseCOO => functions::sparse_coo::decode_i64(data, count),
        ProximaScheme::Dictionary => functions::dictionary::decode_i64(data, count),
        ProximaScheme::RunLength => {
            let values = functions::run_length::decode_i64(data)?;
            if values.len() == count {
                Ok(values)
            } else {
                bail!(
                    "RunLength decoded {} i64 values, expected {}",
                    values.len(),
                    count
                )
            }
        }
        ProximaScheme::Sq8 | ProximaScheme::RaBitQ => {
            bail!("quantized vector scheme not valid for i64 columns")
        }
        ProximaScheme::Adaptive => functions::adaptive::decode_i64(data, count),
    }
}

fn decode_f64_with_encoding(data: &[u8], encoding_id: u8, count: usize) -> Result<Vec<f64>> {
    let scheme = scheme_from_encoding_id(encoding_id)
        .ok_or_else(|| anyhow::anyhow!("unknown PAX f64 encoding id: {encoding_id}"))?;
    match scheme {
        ProximaScheme::Raw => functions::raw::decode_f64(data),
        ProximaScheme::Gorilla => functions::gorilla::decode_f64(data, count),
        other => bail!("unsupported PAX f64 encoding: {}", other.name()),
    }
}

/// TD-PAXRG-1: decode a variable-length string stripe payload fetched as a
/// STANDALONE chunk (the v4 Region D OID-chunk top-k fetch — the footer's
/// RG-stats payload addresses the chunk and carries the stripe's flags, so
/// the OID strings decode without opening the whole row group).
pub fn decode_str_chunk(
    bytes: &[u8],
    encoding_id: u8,
    is_lz4: bool,
    n_rows: usize,
) -> Option<Vec<Option<String>>> {
    decode_str_chunk_checked(bytes, encoding_id, is_lz4, n_rows).ok()
}

/// Checked counterpart to [`decode_str_chunk`].
///
/// Callers that use the decoded strings as identities should use this form so
/// malformed chunks fail closed instead of becoming an empty result.
pub fn decode_str_chunk_checked(
    bytes: &[u8],
    encoding_id: u8,
    is_lz4: bool,
    n_rows: usize,
) -> Result<Vec<Option<String>>> {
    let meta = ColumnMeta {
        column_id: crate::col_id::OID,
        role: crate::stripe::ColumnRole::Identity,
        data_type_id: 0xff,
        encoding_id,
        nullable: false,
        has_bloom: false,
        is_sorted: false,
        is_lz4_compressed: is_lz4,
        stripe_offset: 0,
        stripe_len: bytes.len() as u32,
        null_count: 0,
        distinct_hint: 0,
        min_val: [0; 16],
        max_val: [0; 16],
        bloom_offset: 0,
        bloom_len: 0,
    };
    let payload = decode_scalar_payload(&meta, bytes)?;
    decode_str_with_encoding(&payload, encoding_id, n_rows)
}

pub(crate) fn decode_str_with_encoding(
    data: &[u8],
    encoding_id: u8,
    count: usize,
) -> Result<Vec<Option<String>>> {
    let scheme = scheme_from_encoding_id(encoding_id)
        .ok_or_else(|| anyhow::anyhow!("unknown PAX string encoding id: {encoding_id}"))?;
    match scheme {
        ProximaScheme::Raw => decode_raw_str_col(data, count),
        ProximaScheme::Dictionary => decode_dictionary_str_col(data, count),
        other => bail!("unsupported PAX string encoding: {}", other.name()),
    }
}

fn decode_raw_str_col(data: &[u8], count: usize) -> Result<Vec<Option<String>>> {
    let mut values = Vec::with_capacity(count);
    let mut pos = 0;
    for _ in 0..count {
        if pos + 4 > data.len() {
            bail!("raw string stripe ended before {count} values");
        }
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into()?);
        pos += 4;
        if len == u32::MAX {
            values.push(None);
        } else {
            let end = pos + len as usize;
            if end > data.len() {
                bail!("raw string stripe value exceeds stripe length");
            }
            values.push(Some(String::from_utf8(data[pos..end].to_vec())?));
            pos = end;
        }
    }
    Ok(values)
}

fn decode_dictionary_str_col(data: &[u8], count: usize) -> Result<Vec<Option<String>>> {
    if data.len() < 4 {
        bail!("dictionary string stripe missing dictionary length");
    }

    let dict_len = u32::from_le_bytes(data[0..4].try_into()?) as usize;
    let mut pos = 4;
    let mut dictionary = Vec::with_capacity(dict_len);
    for _ in 0..dict_len {
        if pos + 4 > data.len() {
            bail!("dictionary string stripe ended inside dictionary");
        }
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into()?) as usize;
        pos += 4;
        let end = pos + len;
        if end > data.len() {
            bail!("dictionary string value exceeds stripe length");
        }
        dictionary.push(String::from_utf8(data[pos..end].to_vec())?);
        pos = end;
    }

    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > data.len() {
            bail!("dictionary string stripe ended before {count} codes");
        }
        let code = u32::from_le_bytes(data[pos..pos + 4].try_into()?);
        pos += 4;
        if code == u32::MAX {
            values.push(None);
        } else {
            values.push(Some(
                dictionary
                    .get(code as usize)
                    .ok_or_else(|| anyhow::anyhow!("dictionary string code out of range"))?
                    .clone(),
            ));
        }
    }

    Ok(values)
}

/// Decode a v2 fixed-stride f32 vector stripe (`[validity bitmap][payload]`).
///
/// `entry` supplies the dimension, the quant kind, and (for SQ8) the affine
/// params. Each present row is a fixed-size slice at `i * stride`; absent rows
/// (validity bit clear) are returned as `None` regardless of their zeroed slot.
/// Parse the per-row RaBitQ codes from an in-block stripe, which holds the sign
/// plane alone (validity bitmap + per row `[dist f32][inv_factor f32]
/// [bits ceil(dim/8)]`). Absent rows → `None`.
pub(crate) fn parse_rabitq_codes(
    data: &[u8],
    count: usize,
    dim: usize,
) -> Result<Vec<Option<RaBitQCode>>> {
    parse_rabitq_rows(data, count, dim.div_ceil(8))
}

/// [`parse_rabitq_codes`] for rows of `bits_len` packed bytes.
pub(crate) fn parse_rabitq_rows(
    data: &[u8],
    count: usize,
    bits_len: usize,
) -> Result<Vec<Option<RaBitQCode>>> {
    let stride = 8 + bits_len;
    let bm_len = count.div_ceil(8);
    if data.len() < bm_len {
        bail!("RaBitQ stripe shorter than validity bitmap");
    }
    let bitmap = &data[..bm_len];
    let payload = &data[bm_len..];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        if bitmap[i / 8] & (1u8 << (i % 8)) == 0 {
            out.push(None);
            continue;
        }
        let off = i * stride;
        if off + stride > payload.len() {
            bail!("RaBitQ row {i} exceeds stripe length");
        }
        let dist = f32::from_le_bytes(payload[off..off + 4].try_into()?);
        let inv = f32::from_le_bytes(payload[off + 4..off + 8].try_into()?);
        let bits = payload[off + 8..off + stride].to_vec();
        out.push(Some(RaBitQCode {
            bits,
            dist_to_centroid: dist,
            inv_factor: inv,
        }));
    }
    Ok(out)
}

/// Decode a RaBitQ stripe to coarse reconstructed f32 vectors (lossy; for the
/// uniform decode API). Rebuilds the rotation from the column seed once.
fn decode_rabitq_reconstruct(
    data: &[u8],
    count: usize,
    entry: &crate::vparam::VectorParamEntry,
    col: &RaBitQColumn,
) -> Result<Vec<Option<Vec<f32>>>> {
    let dim = entry.dim as usize;
    let codes = parse_rabitq_codes(data, count, dim)?;
    let params = RaBitQParams {
        dim,
        seed: col.seed,
        centroid: col.centroid.clone(),
    };
    let rotation = rabitq::build_rotation(dim, col.seed)?;
    codes
        .into_iter()
        .map(|c| {
            c.map(|code| rabitq::reconstruct(&code, &params, &rotation))
                .transpose()
        })
        .collect()
}

pub(crate) fn decode_f32_vec_v2(
    data: &[u8],
    count: usize,
    entry: &crate::vparam::VectorParamEntry,
    transform: Option<&VectorTransformColumn>,
) -> Result<Vec<Option<Vec<f32>>>> {
    let dim = entry.dim as usize;
    let (bitmap, payload) = decode_vector_payload(data, count, transform)?;
    let is_present = |i: usize| bitmap[i / 8] & (1u8 << (i % 8)) != 0;

    let mut out = Vec::with_capacity(count);
    match entry.quant_kind {
        QUANT_SQ8 => {
            let stride = dim; // one u8 code per dimension
            for i in 0..count {
                if !is_present(i) {
                    out.push(None);
                    continue;
                }
                let off = i * stride;
                let end = off + stride;
                if end > payload.len() {
                    bail!("SQ8 vector row {i} exceeds stripe length");
                }
                out.push(Some(sq8::decode(&payload[off..end], &entry.params)));
            }
        }
        QUANT_RAW_F32 => {
            let stride = dim * 4; // 4 bytes per f32 dimension
            for i in 0..count {
                if !is_present(i) {
                    out.push(None);
                    continue;
                }
                let off = i * stride;
                let end = off + stride;
                if end > payload.len() {
                    bail!("raw f32 vector row {i} exceeds stripe length");
                }
                let mut floats = Vec::with_capacity(dim);
                for c in payload[off..end].as_chunks::<4>().0 {
                    floats.push(f32::from_le_bytes(*c));
                }
                out.push(Some(floats));
            }
        }
        other => bail!("unknown vector quant_kind: {other}"),
    }
    Ok(out)
}

pub(crate) fn decode_vector_payload<'a>(
    data: &'a [u8],
    count: usize,
    transform: Option<&VectorTransformColumn>,
) -> Result<(&'a [u8], Cow<'a, [u8]>)> {
    let bitmap_len = count.div_ceil(8);
    if data.len() < bitmap_len {
        bail!("vector stripe shorter than validity bitmap");
    }
    let bitmap = &data[..bitmap_len];
    let stored_payload = &data[bitmap_len..];
    let payload = match transform {
        None => Cow::Borrowed(stored_payload),
        Some(transform) if transform.transform_kind == TRANSFORM_CLUSTERED_FOR_U8 => Cow::Owned(
            functions::clustered_for_bitpack::decode_u8_rows(stored_payload)?,
        ),
        Some(transform) => bail!(
            "unknown vector transform kind 0x{:02x}",
            transform.transform_kind
        ),
    };
    Ok((bitmap, payload))
}

const PAX_BLOOM_SALTS: [u64; 3] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
];

/// Whether a PAX string bloom may contain `hash` (no false negatives; an empty
/// bloom always answers `true`). The inverse of [`crate::writer::bloom_insert_hash`].
pub fn bloom_may_contain_hash(bloom: &[u8], hash: u64) -> bool {
    if bloom.is_empty() {
        return true;
    }
    let bit_count = bloom.len() * 8;
    PAX_BLOOM_SALTS.iter().all(|salt| {
        let bit = (mix_hash64(hash ^ salt) as usize) % bit_count;
        bloom[bit / 8] & (1 << (bit % 8)) != 0
    })
}

fn mix_hash64(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        header::{BlockCompression, BlockMode, fnv1a_hash},
        record::{col_id, encode_str_col},
        stripe::BlockStats,
        writer::PaxBlockWriter,
    };
    use proximadb_codec::{ProximaScheme, functions};
    use proximadb_records::{EdgeShape, EmbeddingCell, ProximaRecord};

    /// A record carrying an edge with a concrete f64 weight, so the EDGE_WEIGHT
    /// f64 column gets a populated zone map for range-pruning tests.
    fn make_edge_record(oid: &str, weight: f64) -> ProximaRecord {
        ProximaRecord {
            oid: oid.into(),
            tenant_id: "tenant_a".into(),
            created_at_ns: 1,
            updated_at_ns: 1,
            edge: Some(EdgeShape {
                source_id: "a".into(),
                target_id: "b".into(),
                edge_type: "knows".into(),
                weight: Some(weight),
            }),
            ..Default::default()
        }
    }

    fn make_record(oid: &str, tenant: &str, ts: i64) -> ProximaRecord {
        ProximaRecord {
            oid: oid.into(),
            tenant_id: tenant.into(),
            created_at_ns: ts,
            updated_at_ns: ts,
            ..Default::default()
        }
    }

    fn make_record_with_embedding(
        oid: &str,
        tenant: &str,
        ts: i64,
        values: Vec<f32>,
    ) -> ProximaRecord {
        let dim = values.len() as u32;
        let mut record = make_record(oid, tenant, ts);
        record.embeddings = vec![EmbeddingCell::new_fp32(
            "text-embed-v1",
            "dense",
            dim,
            values,
        )];
        record
    }

    #[test]
    fn lossless_scalar_pages_compress_in_place_and_round_trip() -> Result<()> {
        const ROWS: usize = 1024;
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 0)
            .with_lossless_scalar(true);
        for row in 0..ROWS {
            writer.add_record(&make_record(
                &format!("record-{row:08}"),
                "tenant",
                1_000 + row as i64,
            ))?;
        }
        let block = writer.flush()?;
        let reader = PaxBlockReader::open(&block)?;

        let oid_meta = reader
            .column_metas()
            .iter()
            .find(|meta| meta.column_id == col_id::OID)
            .ok_or_else(|| anyhow::anyhow!("OID metadata missing"))?;
        assert!(oid_meta.is_lz4_compressed);
        let actor_meta = reader
            .column_metas()
            .iter()
            .find(|meta| meta.column_id == col_id::ACTOR)
            .ok_or_else(|| anyhow::anyhow!("actor metadata missing"))?;
        assert_eq!(actor_meta.null_count as usize, ROWS);
        assert_eq!(actor_meta.stripe_len, 0);

        let oids = reader
            .decode_str_stripe(col_id::OID)
            .ok_or_else(|| anyhow::anyhow!("compressed OID decode failed"))?;
        assert_eq!(
            oids.first().and_then(Option::as_deref),
            Some("record-00000000")
        );
        assert_eq!(
            oids.last().and_then(Option::as_deref),
            Some("record-00001023")
        );
        assert_eq!(
            reader.decode_str_stripe(col_id::ACTOR),
            Some(vec![None; ROWS])
        );
        assert_eq!(
            reader.decode_i64_stripe(col_id::VALID_FROM),
            Some(vec![None; ROWS])
        );
        assert_eq!(
            reader.decode_f64_stripe(col_id::EDGE_WEIGHT),
            Some(vec![None; ROWS])
        );
        assert_eq!(
            reader.decode_bytes_stripe(col_id::PROPS),
            Some(vec![None; ROWS])
        );
        Ok(())
    }

    #[test]
    fn reader_pruning() {
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 0);
        writer
            .add_record(&make_record("r1", "tenant_a", 1000))
            .unwrap();
        writer
            .add_record(&make_record("r2", "tenant_a", 3000))
            .unwrap();
        let block = writer.flush().unwrap();

        let reader = PaxBlockReader::open(&block).unwrap();
        assert_eq!(reader.row_count(), 2);

        // Tenant pruning
        assert!(reader.tenant_matches(fnv1a_hash("tenant_a")));
        assert!(!reader.tenant_matches(fnv1a_hash("tenant_b")));

        // Time pruning
        assert!(reader.time_overlaps(500, 1500));
        assert!(reader.time_overlaps(2500, 4000));
        assert!(!reader.time_overlaps(0, 999));
        assert!(!reader.time_overlaps(3001, 9999));

        // Column-stat pruning (point `== value`)
        assert!(reader.column_may_contain_i64(col_id::CREATED_AT, 1000));
        assert!(!reader.column_may_contain_i64(col_id::CREATED_AT, 4000));
        assert!(reader.column_may_contain_str(col_id::TENANT_ID, "tenant_a"));
        assert!(!reader.column_may_contain_str(col_id::TENANT_ID, "tenant_b"));

        // Column-stat RANGE pruning (zone-map overlap for BETWEEN / < / >).
        // The CREATED_AT zone map is [1000, 3000] (the two written records).
        assert!(reader.column_range_overlaps_i64(col_id::CREATED_AT, 500, 1500)); // straddles min
        assert!(reader.column_range_overlaps_i64(col_id::CREATED_AT, 2500, 4000)); // straddles max
        assert!(reader.column_range_overlaps_i64(col_id::CREATED_AT, 1500, 2500)); // inside [min,max]
        assert!(!reader.column_range_overlaps_i64(col_id::CREATED_AT, 0, 999)); // below min → skip
        assert!(!reader.column_range_overlaps_i64(col_id::CREATED_AT, 3001, 9999)); // above max → skip
        assert!(!reader.column_range_overlaps_i64(col_id::CREATED_AT, 2000, 1000)); // empty range → skip
        assert!(reader.column_range_overlaps_i64(987654, 0, 10)); // unknown column → cannot prune

        // f64 zone-map RANGE pruning on the EDGE_WEIGHT column.
        // Write a separate block with edge weights {1.0, 3.0} → zone map [1.0,3.0].
        let mut fw = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 0);
        fw.add_record(&make_edge_record("e1", 1.0)).unwrap();
        fw.add_record(&make_edge_record("e2", 3.0)).unwrap();
        let fblock = fw.flush().unwrap();
        let freader = PaxBlockReader::open(&fblock).unwrap();
        assert!(freader.column_range_overlaps_f64(col_id::EDGE_WEIGHT, 0.5, 1.5)); // straddles min
        assert!(freader.column_range_overlaps_f64(col_id::EDGE_WEIGHT, 2.5, 4.0)); // straddles max
        assert!(freader.column_range_overlaps_f64(col_id::EDGE_WEIGHT, 1.5, 2.5)); // inside [min,max]
        assert!(!freader.column_range_overlaps_f64(col_id::EDGE_WEIGHT, 0.0, 0.9)); // below min → skip
        assert!(!freader.column_range_overlaps_f64(col_id::EDGE_WEIGHT, 3.1, 9.9)); // above max → skip
        assert!(!freader.column_range_overlaps_f64(col_id::EDGE_WEIGHT, 2.0, 1.0)); // empty range → skip
        assert!(freader.column_range_overlaps_f64(54321, 0.0, 1.0)); // unknown column → cannot prune

        let stats = BlockStats::from_metas(
            reader.row_count(),
            reader.header().block_size,
            reader.header().min_timestamp_ns,
            reader.header().max_timestamp_ns,
            reader.column_metas(),
        );
        assert_eq!(stats.distinct_counts.get(&col_id::TENANT_ID), Some(&1));
        assert_eq!(stats.lower_bounds.get(&col_id::CREATED_AT), Some(&1000));
        assert_eq!(stats.upper_bounds.get(&col_id::CREATED_AT), Some(&3000));
        assert!(stats.hash_lower_bounds.contains_key(&col_id::TENANT_ID));
        assert!(stats.bloom_filter_bytes.contains_key(&col_id::TENANT_ID));
    }

    #[test]
    fn open_rejects_corrupted_block() {
        // A block whose body is mutated after the writer stamped its CRC must be
        // rejected by `open` — silent corruption is caught, not decoded.
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 0);
        writer.add_record(&make_record("r1", "t", 1000)).unwrap();
        writer.add_record(&make_record("r2", "t", 2000)).unwrap();
        let block = writer.flush().unwrap();

        // Sanity: the pristine block opens.
        assert!(PaxBlockReader::open(&block).is_ok());

        // Flip one body byte (past the 64-byte header) → checksum must fail.
        // (`PaxBlockReader` has no Debug impl, so we can't use `unwrap_err`.)
        let mut corrupt = block.clone();
        corrupt[HEADER_SIZE + 1] ^= 0xff;
        let err = match PaxBlockReader::open(&corrupt) {
            Ok(_) => panic!("expected corrupted block to be rejected"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("checksum mismatch"),
            "expected checksum rejection, got: {err}"
        );

        // A buffer whose declared block_size exceeds its length is rejected as
        // truncated before any offset is interpreted.
        let truncated = &block[..block.len() - 1];
        let err = match PaxBlockReader::open(truncated) {
            Ok(_) => panic!("expected truncated block to be rejected"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("truncated")
                || err.to_string().contains("checksum")
                || err.to_string().contains("too small"),
            "expected truncation/checksum rejection, got: {err}"
        );
    }

    #[test]
    fn reader_decode_str_stripe() {
        let mut writer = PaxBlockWriter::new(BlockMode::Olap, BlockCompression::None, "col", 0, 0);
        writer.add_record(&make_record("id_one", "t", 1)).unwrap();
        writer.add_record(&make_record("id_two", "t", 2)).unwrap();
        let block = writer.flush().unwrap();

        let reader = PaxBlockReader::open(&block).unwrap();
        let oids = reader.decode_str_stripe(col_id::OID).unwrap();
        assert_eq!(oids[0], Some("id_one".into()));
        assert_eq!(oids[1], Some("id_two".into()));

        let tenant_meta = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == col_id::TENANT_ID)
            .unwrap();
        assert_eq!(
            tenant_meta.encoding_id,
            ProximaScheme::Dictionary.to_marker()
        );
        assert_eq!(tenant_meta.distinct_hint, 1);
        assert!(tenant_meta.has_bloom);
        assert!(tenant_meta.bloom_len > 0);
        let tenants = reader.decode_str_stripe(col_id::TENANT_ID).unwrap();
        assert_eq!(tenants, vec![Some("t".into()), Some("t".into())]);

        let (legacy_raw, _) = encode_str_col(&[Some("legacy"), None]);
        assert_eq!(
            decode_str_with_encoding(&legacy_raw, 0, 2).unwrap(),
            vec![Some("legacy".into()), None]
        );
    }

    #[test]
    fn reader_i64_stats_prune_zero_timestamp() {
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 0);
        writer.add_record(&make_record("r1", "t", 0)).unwrap();
        writer.add_record(&make_record("r2", "t", 0)).unwrap();
        let block = writer.flush().unwrap();

        let reader = PaxBlockReader::open(&block).unwrap();
        assert!(reader.column_may_contain_i64(col_id::CREATED_AT, 0));
        assert!(!reader.column_may_contain_i64(col_id::CREATED_AT, 1));
    }

    #[test]
    fn reader_decode_codec_encoded_i64_stripe() {
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 0);
        writer.add_record(&make_record("r1", "t", 1000)).unwrap();
        writer.add_record(&make_record("r2", "t", 1001)).unwrap();
        writer.add_record(&make_record("r3", "t", 1002)).unwrap();
        let block = writer.flush().unwrap();

        let reader = PaxBlockReader::open(&block).unwrap();
        let created_meta = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == col_id::CREATED_AT)
            .unwrap();
        assert_eq!(
            created_meta.encoding_id,
            ProximaScheme::DoubleDelta {
                first_value: 0,
                first_delta: 1,
            }
            .to_marker()
        );

        let created = reader.decode_i64_stripe(col_id::CREATED_AT).unwrap();
        assert_eq!(created, vec![Some(1000), Some(1001), Some(1002)]);
    }

    #[test]
    fn reader_decode_legacy_raw_i64_encoding_ids() {
        let values = vec![1, i64::MIN, 3];
        let raw = functions::raw::encode_i64(&values).unwrap();

        assert_eq!(
            decode_i64_with_encoding(&raw, 0, values.len()).unwrap(),
            values
        );
        assert_eq!(
            decode_i64_with_encoding(&raw, 3, values.len()).unwrap(),
            values
        );
    }

    #[test]
    fn sq8_vector_stripe_write_read() {
        // Default v2 path: vectors are SQ8-quantized and reconstruct within the
        // per-column error bound (scale/2). The stripe carries an SQ8 marker and
        // a VectorParamBlock entry with the correct dim.
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1);
        writer
            .add_record(&make_record_with_embedding(
                "r1",
                "t",
                1000,
                vec![0.1, 0.2, 0.3],
            ))
            .unwrap();
        writer
            .add_record(&make_record_with_embedding(
                "r2",
                "t",
                1001,
                vec![0.4, 0.5, 0.6],
            ))
            .unwrap();
        let block = writer.flush().unwrap();

        let reader = PaxBlockReader::open(&block).unwrap();
        let embed_meta = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == col_id::EMBED_BASE)
            .unwrap();
        assert_eq!(embed_meta.encoding_id, ProximaScheme::Sq8.to_marker());

        let entry = reader.vector_params().get(col_id::EMBED_BASE).unwrap();
        assert_eq!(entry.dim, 3);
        assert_eq!(entry.quant_kind, crate::vparam::QUANT_SQ8);
        let bound = entry.params.max_abs_error();

        let embeddings = reader.decode_f32_vec_stripe(col_id::EMBED_BASE).unwrap();
        let originals = [[0.1f32, 0.2, 0.3], [0.4, 0.5, 0.6]];
        for (row, orig) in embeddings.iter().zip(originals.iter()) {
            let got = row.as_ref().expect("present row");
            for (g, o) in got.iter().zip(orig.iter()) {
                assert!((g - o).abs() <= bound + 1e-6, "got {g}, orig {o}");
            }
        }
    }

    #[test]
    fn clustered_sq8_transform_is_exact_smaller_and_metadata_driven() -> Result<()> {
        const ROWS_PER_CLUSTER: usize = 256;
        const DIM: usize = 32;

        let mut flat = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
            .with_quant(crate::writer::VectorQuant::Sq8);
        let mut clustered =
            PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
                .with_quant(crate::writer::VectorQuant::Sq8)
                .with_clustered_sq8_lossless(true);

        for row in 0..(ROWS_PER_CLUSTER * 2) {
            if row == ROWS_PER_CLUSTER {
                clustered.start_cluster_run();
            }
            let center = if row < ROWS_PER_CLUSTER { -10.0 } else { 10.0 };
            let embedding: Vec<f32> = (0..DIM)
                .map(|lane| center + ((row + lane) % 3) as f32 * 0.01)
                .collect();
            let record =
                make_record_with_embedding(&format!("r{row}"), "t", 1_000 + row as i64, embedding);
            flat.add_record(&record)?;
            clustered.add_record(&record)?;
        }

        let flat_block = flat.flush()?;
        let clustered_block = clustered.flush()?;
        let flat_reader = PaxBlockReader::open(&flat_block)?;
        let clustered_reader = PaxBlockReader::open(&clustered_block)?;
        let flat_meta = flat_reader
            .column_metas()
            .iter()
            .find(|meta| meta.column_id == col_id::EMBED_BASE)
            .ok_or_else(|| anyhow::anyhow!("flat SQ8 stripe metadata missing"))?;
        let clustered_meta = clustered_reader
            .column_metas()
            .iter()
            .find(|meta| meta.column_id == col_id::EMBED_BASE)
            .ok_or_else(|| anyhow::anyhow!("clustered SQ8 stripe metadata missing"))?;

        assert!(
            clustered_meta.stripe_len < flat_meta.stripe_len,
            "clustered {} bytes is not smaller than flat {} bytes",
            clustered_meta.stripe_len,
            flat_meta.stripe_len
        );
        assert!(
            flat_reader
                .vector_params()
                .transform(col_id::EMBED_BASE)
                .is_none()
        );
        assert_eq!(
            clustered_reader
                .vector_params()
                .transform(col_id::EMBED_BASE)
                .map(|transform| transform.transform_kind),
            Some(crate::vparam::TRANSFORM_CLUSTERED_FOR_U8)
        );
        assert_eq!(
            clustered_reader.decode_f32_vec_stripe(col_id::EMBED_BASE),
            flat_reader.decode_f32_vec_stripe(col_id::EMBED_BASE)
        );
        Ok(())
    }

    #[test]
    fn clustered_sq8_transform_falls_back_when_not_smaller() -> Result<()> {
        const DIM: usize = 16;
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
            .with_quant(crate::writer::VectorQuant::Sq8)
            .with_clustered_sq8_lossless(true);
        let mut state = 0x9e37_79b9u32;
        for row in 0..8usize {
            let embedding: Vec<f32> = (0..DIM)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state & 0xff) as f32
                })
                .collect();
            writer.add_record(&make_record_with_embedding(
                &format!("r{row}"),
                "t",
                1_000 + row as i64,
                embedding,
            ))?;
        }

        let block = writer.flush()?;
        let reader = PaxBlockReader::open(&block)?;
        assert!(
            reader
                .vector_params()
                .transform(col_id::EMBED_BASE)
                .is_none()
        );
        let meta = reader
            .column_metas()
            .iter()
            .find(|meta| meta.column_id == col_id::EMBED_BASE)
            .ok_or_else(|| anyhow::anyhow!("SQ8 stripe metadata missing"))?;
        assert_eq!(meta.stripe_len as usize, 1 + 8 * DIM);
        Ok(())
    }

    /// XOR-shift noise source — deterministic, no rng dependency.
    fn sq8_xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    /// Assert that a fused rerank and the scalar reference describe the same
    /// ranking: every score within the decode-then-score tolerance, the same
    /// top-10 set, and no neighbouring inversion larger than that tolerance
    /// (closer neighbours may swap on float noise — that is not a ranking
    /// change). Both inputs are in nearest-first order.
    fn assert_same_sq8_ranking(
        fused: &[(usize, f32)],
        oracle: &[(usize, f32)],
        label: &str,
    ) -> Result<()> {
        assert_eq!(fused.len(), oracle.len(), "{label}: candidate count");
        let oracle_score: std::collections::HashMap<usize, f32> = oracle.iter().copied().collect();
        // Same tolerance as the codec's fused-versus-decode oracle: the SIMD
        // lanes accumulate in a different order, so only the low bits differ.
        let tolerance = |value: f32| f64::from(value.abs().max(1.0)) * 1e-5;
        for (row, score) in fused {
            let expected = oracle_score
                .get(row)
                .ok_or_else(|| anyhow::anyhow!("{label}: fused row {row} is not a candidate"))?;
            assert!(
                (f64::from(*score) - f64::from(*expected)).abs() <= tolerance(*expected),
                "{label}: row {row} fused {score} vs scalar {expected}"
            );
        }
        let top_set = |scores: &[(usize, f32)]| {
            let mut top: Vec<usize> = scores.iter().take(10).map(|(row, _)| *row).collect();
            top.sort_unstable();
            top
        };
        assert_eq!(top_set(fused), top_set(oracle), "{label}: top-10 set");
        for pair in fused.windows(2) {
            let (left, right) = (pair[0].0, pair[1].0);
            // Positive only when the two disagree about the order.
            let inversion = f64::from(oracle_score[&left]) - f64::from(oracle_score[&right]);
            assert!(
                inversion <= tolerance(oracle_score[&right].max(oracle_score[&left])),
                "{label}: fused puts {left} before {right} although the scalar ranking \
                 disagrees by {inversion}"
            );
        }
        Ok(())
    }

    /// SQ8 rows are scored through the codec's fused kernels; the scalar
    /// `score_rerank_row` is the reference. Covers null rows, out-of-range
    /// requests and widths that leave a SIMD tail.
    #[test]
    fn sq8_rerank_rows_match_scalar_oracle_for_every_metric() -> Result<()> {
        let params = proximadb_codec::Sq8Params {
            scale: 0.02,
            offset: -2.5,
            vmin: -2.5,
            vmax: 2.58,
        };
        let mut state = 0x9e37_79b9u32;
        for (dim, rows) in [(7usize, 40usize), (128, 300), (384, 300)] {
            let null_rows = [3usize, rows - 2];
            let mut bitmap = vec![0xffu8; rows.div_ceil(8)];
            for null_row in null_rows {
                bitmap[null_row / 8] &= !(1 << (null_row % 8));
            }
            let codes: Vec<Vec<u8>> = (0..rows)
                .map(|_| (0..dim).map(|_| sq8_xorshift(&mut state) as u8).collect())
                .collect();
            let mut stripe = bitmap;
            for row in &codes {
                stripe.extend_from_slice(row);
            }
            let entry = crate::vparam::VectorParamEntry {
                column_id: col_id::RERANK_BASE,
                dim: dim as u32,
                quant_kind: QUANT_SQ8,
                params,
            };
            // Query components stay in [-0.5, 0.5): with a query orders of
            // magnitude larger than the codes, squared distances overflow the
            // resolution of f32 and the ranking degenerates into float noise.
            let query: Vec<f32> = (0..dim)
                .map(|_| (sq8_xorshift(&mut state) % 1001) as f32 / 1000.0 - 0.5)
                .collect();
            // Two out-of-range requests must be skipped, not scored.
            let requested: Vec<usize> = (0..rows + 2).collect();
            for metric in [RankMetric::L2, RankMetric::Cosine, RankMetric::DotProduct] {
                let fused = score_rerank_rows_from_stripe(
                    &entry, None, &stripe, rows, &query, &requested, metric,
                )?;
                let mut scratch = Vec::with_capacity(dim);
                let mut oracle: Vec<(usize, f32)> = Vec::with_capacity(rows);
                for (row, code_row) in codes.iter().enumerate() {
                    if null_rows.contains(&row) {
                        continue;
                    }
                    oracle.push((
                        row,
                        score_rerank_row(
                            QUANT_SQ8,
                            &params,
                            code_row,
                            &query,
                            metric,
                            &mut scratch,
                        ),
                    ));
                }
                oracle.sort_by(|a, b| a.1.total_cmp(&b.1));
                let label = format!("{metric:?} dim {dim}");
                assert_same_sq8_ranking(&fused, &oracle, &label)?;
            }
        }
        Ok(())
    }

    /// Score three rows of an eight-row `stripe` with a query one lane narrower
    /// than the stored width, then one lane wider, under every metric, and require
    /// the shared scorer to refuse: a narrow query must never be scored against a
    /// truncated row, nor a wide one with its extra lanes ignored.
    fn assert_mismatched_query_is_refused(entry: &crate::vparam::VectorParamEntry, stripe: &[u8]) {
        let rows = [0usize, 3, 7];
        for width in [entry.dim as usize - 1, entry.dim as usize + 1] {
            let query = vec![0.5; width];
            for metric in [RankMetric::L2, RankMetric::Cosine, RankMetric::DotProduct] {
                let error =
                    score_rerank_rows_from_stripe(entry, None, stripe, 8, &query, &rows, metric)
                        .expect_err("a query not as wide as the stored width must not be scored");
                assert!(
                    error.to_string().contains("does not match the query width"),
                    "{metric:?}, query width {width}: unexpected error: {error}"
                );
            }
        }
    }

    /// A query narrower than the stored dimension used to be scored against a
    /// silently truncated row, and a wider one against the same truncated row by
    /// the kernels' own check. Both must fail closed.
    #[test]
    fn sq8_rerank_row_width_mismatch_fails_closed() -> Result<()> {
        const DIM: usize = 16;
        let params = proximadb_codec::Sq8Params {
            scale: 0.02,
            offset: -2.5,
            vmin: -2.5,
            vmax: 2.58,
        };
        let mut stripe = vec![0xffu8; 1];
        for row in 0..8usize {
            stripe.extend((0..DIM).map(|lane| (row * 7 + lane) as u8));
        }
        let entry = crate::vparam::VectorParamEntry {
            column_id: col_id::RERANK_BASE,
            dim: DIM as u32,
            quant_kind: QUANT_SQ8,
            params,
        };
        assert_mismatched_query_is_refused(&entry, &stripe);
        Ok(())
    }

    /// The fused cosine path's zero guard, with its control. A zero row — every
    /// code at the offset — and a zero query have no direction, so their cosine
    /// distance is 1.0 (maximally dissimilar), exactly what the scalar reference
    /// answers. Without the guard both score `0/0`: NaN, which is no distance.
    #[test]
    fn sq8_rerank_cosine_zero_row_and_zero_query_are_not_nan() -> Result<()> {
        const DIM: usize = 16;
        // value = code − 128, so a code of 128 is exactly zero on every kernel.
        let params = proximadb_codec::Sq8Params {
            scale: 1.0,
            offset: -128.0,
            vmin: -128.0,
            vmax: 127.0,
        };
        let rows = 4usize;
        let codes: Vec<Vec<u8>> = (0..rows)
            .map(|row| {
                if row == 0 {
                    return vec![128u8; DIM];
                }
                (0..DIM)
                    .map(|lane| if (row + lane) % 2 == 0 { 100 } else { 156 })
                    .collect()
            })
            .collect();
        let mut stripe = vec![0xffu8; rows.div_ceil(8)];
        for code_row in &codes {
            stripe.extend_from_slice(code_row);
        }
        let entry = crate::vparam::VectorParamEntry {
            column_id: col_id::RERANK_BASE,
            dim: DIM as u32,
            quant_kind: QUANT_SQ8,
            params,
        };
        let requested: Vec<usize> = (0..rows).collect();
        let zero_query = vec![0.0; DIM];
        let query = vec![0.25; DIM];
        for (label, query, undirected) in [
            ("zero row", &query, vec![0usize]),
            ("zero query", &zero_query, requested.clone()),
        ] {
            let fused = score_rerank_rows_from_stripe(
                &entry,
                None,
                &stripe,
                rows,
                query,
                &requested,
                RankMetric::Cosine,
            )?;
            assert_eq!(fused.len(), rows, "{label}: every row is scored");
            for row in &undirected {
                let fused_distance = fused
                    .iter()
                    .find(|(scored, _)| scored == row)
                    .map(|(_, distance)| *distance)
                    .ok_or_else(|| anyhow::anyhow!("{label}: row {row} was not scored"))?;
                let scalar_distance = score_rerank_row(
                    QUANT_SQ8,
                    &params,
                    &codes[*row],
                    query,
                    RankMetric::Cosine,
                    &mut Vec::with_capacity(DIM),
                );
                assert_eq!(fused_distance, 1.0, "{label}: row {row}, fused");
                assert_eq!(scalar_distance, 1.0, "{label}: row {row}, scalar");
            }
        }
        Ok(())
    }

    /// The same fail-closed rule for the other rerank tier. The FP16 path goes
    /// through the scalar reference, which zips the row against the query: it
    /// would score `dim` coordinates of a longer row as if the row were
    /// `query.len()` wide, and ignore a wider query's extra lanes.
    #[test]
    fn fp16_rerank_row_width_mismatch_fails_closed() -> Result<()> {
        const DIM: usize = 16;
        let params = proximadb_codec::Sq8Params {
            scale: 0.0,
            offset: 0.0,
            vmin: 0.0,
            vmax: 0.0,
        };
        // `[validity bitmap of eight rows][rows of dim halfs]`, all rows present.
        let mut stripe = vec![0xffu8; 8usize.div_ceil(8)];
        for row in 0..8usize {
            for lane in 0..DIM {
                let value = half::f16::from_f32((row * 3 + lane) as f32 * 0.25);
                stripe.extend(value.to_le_bytes());
            }
        }
        let entry = crate::vparam::VectorParamEntry {
            column_id: col_id::RERANK_BASE,
            dim: DIM as u32,
            quant_kind: QUANT_FP16,
            params,
        };
        assert_mismatched_query_is_refused(&entry, &stripe);
        Ok(())
    }

    /// FP16 rerank rows keep the scalar path and score exactly as before.
    #[test]
    fn fp16_rerank_rows_still_use_the_scalar_path() -> Result<()> {
        const DIM: usize = 24;
        const ROWS: usize = 12;
        let params = proximadb_codec::Sq8Params {
            scale: 0.0,
            offset: 0.0,
            vmin: 0.0,
            vmax: 0.0,
        };
        let vectors: Vec<Vec<f32>> = (0..ROWS)
            .map(|row| {
                (0..DIM)
                    .map(|lane| ((row * 31 + lane * 17) % 97) as f32 / 24.0 - 2.0)
                    .collect()
            })
            .collect();
        let mut stripe = vec![0xffu8; ROWS.div_ceil(8)];
        for vector in &vectors {
            for value in vector {
                stripe.extend_from_slice(&half::f16::from_f32(*value).to_le_bytes());
            }
        }
        let entry = crate::vparam::VectorParamEntry {
            column_id: col_id::RERANK_BASE,
            dim: DIM as u32,
            quant_kind: QUANT_FP16,
            params,
        };
        let query: Vec<f32> = (0..DIM).map(|lane| lane as f32 * 0.01 - 0.12).collect();
        let rows: Vec<usize> = (0..ROWS).collect();
        for metric in [RankMetric::L2, RankMetric::Cosine, RankMetric::DotProduct] {
            let actual =
                score_rerank_rows_from_stripe(&entry, None, &stripe, ROWS, &query, &rows, metric)?;
            let mut scratch = Vec::with_capacity(DIM);
            let mut expected: Vec<(usize, f32)> = vectors
                .iter()
                .enumerate()
                .map(|(row, vector)| {
                    let mut row_bytes = Vec::with_capacity(DIM * 2);
                    for value in vector {
                        row_bytes.extend_from_slice(&half::f16::from_f32(*value).to_le_bytes());
                    }
                    (
                        row,
                        score_rerank_row(
                            QUANT_FP16,
                            &params,
                            &row_bytes,
                            &query,
                            metric,
                            &mut scratch,
                        ),
                    )
                })
                .collect();
            expected.sort_by(|a, b| a.1.total_cmp(&b.1));
            assert_eq!(actual, expected, "{metric:?}: FP16 rerank changed");
        }
        Ok(())
    }

    #[test]
    fn clustered_sq8_rerank_is_metric_neutral() -> Result<()> {
        const ROWS_PER_CLUSTER: usize = 128;
        const DIM: usize = 32;
        let mut flat = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
            .with_quant(crate::writer::VectorQuant::RaBitQ);
        let mut clustered =
            PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
                .with_quant(crate::writer::VectorQuant::RaBitQ)
                .with_clustered_sq8_lossless(true);
        for row in 0..(ROWS_PER_CLUSTER * 2) {
            if row == ROWS_PER_CLUSTER {
                clustered.start_cluster_run();
            }
            let center = if row < ROWS_PER_CLUSTER { -4.0 } else { 7.0 };
            let embedding: Vec<f32> = (0..DIM)
                .map(|lane| center + ((row + lane) % 4) as f32 * 0.01)
                .collect();
            let record =
                make_record_with_embedding(&format!("r{row}"), "t", 1_000 + row as i64, embedding);
            flat.add_record(&record)?;
            clustered.add_record(&record)?;
        }
        let flat_block = flat.flush()?;
        let clustered_block = clustered.flush()?;
        let flat_reader = PaxBlockReader::open(&flat_block)?;
        let clustered_reader = PaxBlockReader::open(&clustered_block)?;
        assert!(
            clustered_reader
                .vector_params()
                .transform(col_id::RERANK_BASE)
                .is_some()
        );

        let rows: Vec<usize> = (0..ROWS_PER_CLUSTER * 2).collect();
        let query: Vec<f32> = (0..DIM).map(|lane| 7.0 + lane as f32 * 0.001).collect();
        for metric in [RankMetric::L2, RankMetric::Cosine, RankMetric::DotProduct] {
            assert_eq!(
                clustered_reader.rerank_rows(0, &query, &rows, metric),
                flat_reader.rerank_rows(0, &query, &rows, metric),
                "lossless transform changed {metric:?} rerank"
            );
        }
        Ok(())
    }

    #[test]
    fn f32_vec_stripe_no_per_row_dim_header() {
        // v2 vector stripes are fixed-stride with no per-row dim prefix: an SQ8
        // stripe is exactly ceil(n/8) validity bytes + n*dim code bytes.
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1);
        for i in 0..10 {
            writer
                .add_record(&make_record_with_embedding(
                    &format!("r{i}"),
                    "t",
                    1000 + i,
                    vec![
                        i as f32 * 0.1,
                        i as f32 * 0.2,
                        i as f32 * 0.3,
                        i as f32 * 0.4,
                    ],
                ))
                .unwrap();
        }
        let block = writer.flush().unwrap();
        let reader = PaxBlockReader::open(&block).unwrap();
        let meta = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == col_id::EMBED_BASE)
            .unwrap();
        let n = 10usize;
        let dim = 4usize;
        let expected = n.div_ceil(8) + n * dim; // SQ8: 1 byte/value, no dim prefix
        assert_eq!(meta.stripe_len as usize, expected);
    }

    #[test]
    fn rabitq_stripe_codes_and_reconstruction() {
        // Exercise the RaBitQ stripe format + decode without the env-gated writer
        // path: encode a stripe, parse its codes, run the estimator, and check the
        // coarse reconstruction preserves direction.
        use proximadb_codec::functions::rabitq;
        let dim = 32u32;
        let dimu = dim as usize;
        let near: Vec<f32> = (0..dimu).map(|i| (i as f32 * 0.07).sin()).collect();
        let mut far = near.clone();
        for (i, f) in far.iter_mut().enumerate() {
            *f += if i % 2 == 0 { 2.5 } else { -2.5 };
        }
        let vals: Vec<Option<&[f32]>> = vec![Some(near.as_slice()), None, Some(far.as_slice())];

        let (stripe, col) =
            crate::writer::encode_f32_vec_rabitq(&vals, dim, col_id::EMBED_BASE).unwrap();
        let codes = parse_rabitq_codes(&stripe, vals.len(), dimu).unwrap();
        assert!(codes[0].is_some() && codes[1].is_none() && codes[2].is_some());

        let params = RaBitQParams {
            dim: dimu,
            seed: col.seed,
            centroid: col.centroid.clone(),
        };
        let rotation = rabitq::build_rotation(dimu, col.seed).unwrap();

        // Estimator: query == near ⇒ near scores lower (closer) than far.
        let q = rabitq::rotate_query(&near, &params, &rotation).unwrap();
        let near_score = codes[0].as_ref().unwrap().l2_rank_score(&q);
        let far_score = codes[2].as_ref().unwrap().l2_rank_score(&q);
        assert!(
            near_score < far_score,
            "near {near_score} !< far {far_score}"
        );

        // Coarse reconstruction preserves direction (positive cosine).
        let recon = rabitq::reconstruct(codes[0].as_ref().unwrap(), &params, &rotation).unwrap();
        let dot: f32 = recon.iter().zip(near.iter()).map(|(a, b)| a * b).sum();
        let nr: f32 = recon.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nn: f32 = near.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cos = dot / (nr * nn + 1e-9);
        assert!(cos > 0.3, "reconstruction cosine {cos} too low");
    }

    /// RaBitQ recall@k with f32 rerank, through the on-disk stripe scoring path — the
    /// contract the ANN search executor will rely on: rank candidates by the binary
    /// estimator over decoded codes, then rerank the top candidates against full f32.
    /// Proves recall is preserved at ~16-30x compression. Uses `encode_f32_vec_rabitq`
    /// directly to avoid the process-global env kill-switch (same reason as the test above).
    #[test]
    fn rabitq_block_scoring_preserves_recall_at_k_with_rerank() {
        use proximadb_codec::functions::rabitq;

        const DIM: usize = 64;
        const N: usize = 200;
        const Q: usize = 20;
        const K: usize = 10;
        const REFINE: usize = 40; // candidate pool before f32 rerank

        // Deterministic splitmix-seeded corpus (distinct directions → real ranking).
        let gen_vec = |seed: u64| -> Vec<f32> {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            (0..DIM)
                .map(|_| {
                    s ^= s >> 30;
                    s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    s ^= s >> 27;
                    ((s >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
                })
                .collect()
        };
        let corpus: Vec<Vec<f32>> = (0..N).map(|i| gen_vec(i as u64)).collect();

        // Encode the corpus to a RaBitQ stripe, then decode the codes back.
        let refs: Vec<Option<&[f32]>> = corpus.iter().map(|v| Some(v.as_slice())).collect();
        let (stripe, col) =
            crate::writer::encode_f32_vec_rabitq(&refs, DIM as u32, col_id::EMBED_BASE).unwrap();
        let codes = parse_rabitq_codes(&stripe, N, DIM).unwrap();
        let params = RaBitQParams {
            dim: DIM,
            seed: col.seed,
            centroid: col.centroid.clone(),
        };
        let rotation = rabitq::build_rotation(DIM, col.seed).unwrap();

        // ~Compression: RaBitQ stride (8 + ceil(dim/8)) vs raw f32 (dim*4).
        let stride = 8 + DIM.div_ceil(8);
        let raw = DIM * 4;
        assert!(
            raw / stride >= 10,
            "RaBitQ compression {}x below 10x (stride={stride}, raw={raw})",
            raw / stride
        );

        let l2 =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
        let exact_topk = |q: &[f32]| -> Vec<usize> {
            let mut idx: Vec<usize> = (0..N).collect();
            idx.sort_by(|&a, &b| {
                l2(&corpus[a], q)
                    .partial_cmp(&l2(&corpus[b], q))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            idx.into_iter().take(K).collect()
        };

        let mut recalls = Vec::new();
        for qi in 0..Q {
            // Query = a corpus vector + small perturbation.
            let base = (qi * (N / Q)) % N;
            let noise = gen_vec((qi as u64).wrapping_add(1_000_000));
            let query: Vec<f32> = corpus[base]
                .iter()
                .zip(&noise)
                .map(|(v, n)| v + n * 0.01)
                .collect();

            // Stage 1: rank candidates by the binary estimator over codes — via the
            // public `rank_candidates` primitive that Phase C wires into the cold scan.
            let q_rot = rabitq::rotate_query(&query, &params, &rotation).unwrap();
            let mut refine = rabitq::rank_candidates(&q_rot, &codes, REFINE);

            // Stage 2: f32 rerank the top-REFINE candidates → final top-K.
            refine.sort_by(|&a, &b| {
                l2(&corpus[a], &query)
                    .partial_cmp(&l2(&corpus[b], &query))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let got: std::collections::HashSet<usize> = refine.into_iter().take(K).collect();

            let truth = exact_topk(&query);
            let hits = truth.iter().filter(|i| got.contains(i)).count();
            recalls.push(hits as f32 / K as f32);
        }
        let mean = recalls.iter().sum::<f32>() / recalls.len() as f32;
        assert!(
            mean >= 0.80,
            "RaBitQ recall@{K} with rerank = {mean:.3} < 0.80 (compression {}x)",
            raw / stride
        );
    }

    /// Deterministic LCG vector generator (same stream the corpus + query noise are
    /// built from). Seeded → reproducible recall numbers (mandate #11).
    fn lcg_vec(seed: u64, dim: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        (0..dim)
            .map(|_| {
                s ^= s >> 30;
                s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                s ^= s >> 27;
                ((s >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// One PAX block holding `corpus` as the production default writes it: RaBitQ
    /// codes in `EMBED_BASE` with the co-located SQ8 rerank column, one record per
    /// vector (`r{i}`, tenant `t`).
    fn rabitq_block_of(corpus: &[Vec<f32>]) -> Vec<u8> {
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
            .with_quant(crate::writer::VectorQuant::RaBitQ);
        for (i, v) in corpus.iter().enumerate() {
            writer
                .add_record(&make_record_with_embedding(
                    &format!("r{i}"),
                    "t",
                    1000 + i as i64,
                    v.clone(),
                ))
                .unwrap();
        }
        writer.flush().unwrap()
    }

    /// Build a deterministic corpus of `n` DIM=64 vectors and a REAL two-column
    /// PAX block: RaBitQ codes (`EMBED_BASE`) + co-located SQ8 rerank column
    /// (`RERANK_BASE`). Shared by the N=1k and N=100k cold-recall harnesses so the
    /// gate runs at small-N (brute-force-dominated) AND at production scale (where
    /// the RaBitQ→SQ8 cascade is the actual serving path).
    fn build_cold_recall_corpus_and_block(n: usize) -> (Vec<Vec<f32>>, Vec<u8>) {
        const DIM: usize = 64;
        let corpus: Vec<Vec<f32>> = (0..n).map(|i| lcg_vec(i as u64, DIM)).collect();

        let block = rabitq_block_of(&corpus);
        (corpus, block)
    }

    /// A block written before the structured rotation: `block` with the stored
    /// seed of its one RaBitQ column replaced by the legacy seed base, and the
    /// block checksum refreshed. Well-formed apart from its seed.
    fn block_with_legacy_seed(block: &[u8]) -> Vec<u8> {
        use proximadb_codec::functions::rotation::{RABITQ_SEED_BASE_V1, RABITQ_SEED_BASE_V2};

        let current = RABITQ_SEED_BASE_V2 ^ col_id::EMBED_BASE as u64;
        let needle = current.to_le_bytes();
        let occurrences = block.windows(needle.len()).filter(|w| *w == needle).count();
        assert_eq!(occurrences, 1, "the seed is stored once per RaBitQ column");
        let offset = block
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("the seed is present");
        let legacy = RABITQ_SEED_BASE_V1 ^ col_id::EMBED_BASE as u64;
        let mut stale = block.to_vec();
        stale[offset..offset + 8].copy_from_slice(&legacy.to_le_bytes());
        // The block body is CRC32-checked (checksum at header bytes 18..22), so
        // refresh it: the stale block must be well-formed apart from its seed.
        let block_size = BlockHeader::from_bytes(&stale[..HEADER_SIZE])
            .unwrap()
            .block_size as usize;
        let mut hasher = Crc32::new();
        hasher.update(&stale[HEADER_SIZE..block_size]);
        stale[18..22].copy_from_slice(&hasher.finalize().to_le_bytes());
        stale
    }

    /// An in-block RaBitQ stripe written before the structured rotation carries
    /// the legacy seed base in its `VectorParamBlock` trailer. It must be
    /// rejected — with a re-ingest instruction — rather than ranked with a
    /// rotation its codes were not written with.
    #[test]
    fn in_block_stripe_with_the_legacy_seed_base_is_rejected() {
        // A real RaBitQ block: one 64-d embedding column, codes in `EMBED_BASE`.
        let (corpus, block) = build_cold_recall_corpus_and_block(16);
        let query = &corpus[0];

        // The writer stores the current (structured) seed base, and the block ranks.
        let reader = PaxBlockReader::open(&block).unwrap();
        assert!(
            reader
                .rabitq_rank(query, 2, RankMetric::L2)
                .unwrap()
                .is_some()
        );

        let stale = block_with_legacy_seed(&block);
        let reader = PaxBlockReader::open(&stale).unwrap();
        let ranked = reader
            .rabitq_rank(query, 2, RankMetric::L2)
            .expect_err("a legacy seed must not be ranked");
        assert!(ranked.to_string().contains("re-ingest"), "{ranked}");
        // Reconstructing those codes is refused as well (no coarse stand-in).
        assert!(reader.decode_f32_vec_stripe(col_id::EMBED_BASE).is_none());
    }

    /// The record-rebuild path reads its input rows through the block reader,
    /// and compaction writes what it rebuilds. A RaBitQ stripe this build
    /// cannot reconstruct must stop the rebuild there: read as "column absent"
    /// it would return rows with no embeddings, and compaction would persist
    /// them without an error.
    #[test]
    fn record_rebuild_refuses_a_rabitq_stripe_it_cannot_reconstruct() {
        use crate::record::FlatRow;
        let (_corpus, block) = build_cold_recall_corpus_and_block(16);

        let current = PaxBlockReader::open(&block).unwrap();
        let rows = FlatRow::from_block_reader(&current).unwrap();
        assert!(
            rows.iter().all(|row| !row.embeddings.is_empty()),
            "the control block must rebuild rows with their embeddings"
        );

        let stale = block_with_legacy_seed(&block);
        let error = FlatRow::from_block_reader(&PaxBlockReader::open(&stale).unwrap())
            .expect_err("a stripe with the legacy seed base must not be rebuilt into rows");
        assert!(error.to_string().contains("re-ingest"), "{error}");
    }

    /// P3 Phase D f32 tier: with `with_f32_tier(true)` + RaBitQ, the block ALSO
    /// carries an exact-f32 column at `F32_TIER_BASE` (read lazily). It
    /// round-trips the EXACT original vectors (vs the SQ8 rerank column's
    /// approximation), and the RaBitQ hot + SQ8 rerank columns are still present.
    #[test]
    fn pax_block_f32_tier_round_trips_exact_vectors() {
        let corpus = [lcg_vec(1, 64), lcg_vec(2, 64), lcg_vec(3, 64)];

        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
            .with_quant(crate::writer::VectorQuant::RaBitQ)
            .with_f32_tier(true);
        for (i, v) in corpus.iter().enumerate() {
            writer
                .add_record(&make_record_with_embedding(
                    &format!("r{i}"),
                    "t",
                    1000 + i as i64,
                    v.clone(),
                ))
                .unwrap();
        }
        let block = writer.flush().unwrap();
        let reader = PaxBlockReader::open(&block).unwrap();

        // The f32 tier column is present + RAW_F32.
        let entry = reader
            .vector_params()
            .get(col_id::F32_TIER_BASE)
            .expect("f32 tier column present");
        assert_eq!(entry.quant_kind, crate::vparam::QUANT_RAW_F32);
        // The RaBitQ hot + SQ8 rerank columns are still present.
        assert_eq!(
            reader
                .vector_params()
                .get(col_id::EMBED_BASE)
                .unwrap()
                .quant_kind,
            crate::vparam::QUANT_RABITQ
        );
        assert_eq!(
            reader
                .vector_params()
                .get(crate::col_id::RERANK_BASE)
                .unwrap()
                .quant_kind,
            QUANT_SQ8
        );

        // The f32 tier decodes the EXACT original vectors (row-for-row).
        let f32_vecs = reader
            .decode_f32_vec_stripe(col_id::F32_TIER_BASE)
            .expect("f32 tier decodes");
        assert_eq!(f32_vecs.len(), corpus.len());
        for (got, want) in f32_vecs.iter().zip(corpus.iter()) {
            let got = got.as_ref().expect("non-null f32 row");
            assert_eq!(got.as_slice(), want.as_slice(), "f32 tier must be exact");
        }
    }

    /// Tier-2 rerank quant = FP16 (configurable tier-2, ADR-026 / TD-156 Phase 1):
    /// with `.with_rerank_quant(Fp16)` + RaBitQ, the co-located `RERANK_BASE`
    /// column is FP16-encoded (2 bytes/value, near-lossless) instead of the
    /// default SQ8. `rerank_rows` decodes it and scores candidates against a
    /// query; the FP16 distances must match the exact-f32 ground truth within
    /// FP16 tolerance, and the ranking order is preserved (FP16 is
    /// near-lossless → ordering unchanged for well-separated vectors).
    #[test]
    fn pax_block_fp16_rerank_round_trips_near_exact() {
        // Well-separated DIM=64 vectors so FP16 rounding can't reorder near-ties.
        let corpus = [
            lcg_vec(1, 64),
            lcg_vec(2, 64),
            lcg_vec(3, 64),
            lcg_vec(4, 64),
        ];

        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
            .with_quant(crate::writer::VectorQuant::RaBitQ)
            .with_rerank_quant(crate::writer::VectorQuant::Fp16);
        for (i, v) in corpus.iter().enumerate() {
            writer
                .add_record(&make_record_with_embedding(
                    &format!("r{i}"),
                    "t",
                    1000 + i as i64,
                    v.clone(),
                ))
                .unwrap();
        }
        let block = writer.flush().unwrap();
        let reader = PaxBlockReader::open(&block).unwrap();

        // The rerank column is present + FP16 (not the default SQ8).
        let entry = reader
            .vector_params()
            .get(crate::col_id::RERANK_BASE)
            .expect("rerank column present");
        assert_eq!(entry.quant_kind, QUANT_FP16);
        // The RaBitQ hot column is still present.
        assert_eq!(
            reader
                .vector_params()
                .get(crate::col_id::EMBED_BASE)
                .unwrap()
                .quant_kind,
            crate::vparam::QUANT_RABITQ
        );

        // Rerank the full candidate set against a query; FP16 distances must
        // match the exact-f32 squared-L2 within tolerance and preserve order.
        let rows: Vec<usize> = (0..corpus.len()).collect();
        let scored = reader
            .rerank_rows(0, &corpus[0], &rows, RankMetric::L2)
            .expect("FP16 rerank returns Some");

        // Ground-truth squared-L2 from the original f32 vectors.
        let l2 =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
        let mut truth: Vec<(usize, f32)> = rows
            .iter()
            .map(|&r| (r, l2(&corpus[r], &corpus[0])))
            .collect();
        truth.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Same ranking (FP16 is near-lossless → order preserved).
        let got_order: Vec<usize> = scored.iter().map(|(r, _)| *r).collect();
        let want_order: Vec<usize> = truth.iter().map(|(r, _)| *r).collect();
        assert_eq!(got_order, want_order, "FP16 rerank reorders candidates");

        // Distances within FP16 tolerance (relative ~5e-4/value; loose bound).
        for ((_, got), (_, want)) in scored.iter().zip(truth.iter()) {
            let tol = (want.abs() * 1e-2).max(1e-2);
            assert!(
                (got - want).abs() <= tol,
                "FP16 dist {got} vs exact {want} exceeds tolerance {tol}"
            );
        }
    }

    /// Phase D follow-up: with the exact-f32 tier present, the cascade's
    /// `rerank_rows_f32_exact` is exercised (returns `Some`) and holds baseline
    /// recall. NOTE: recall at this scale is POOL-LIMITED (the stage-1 RaBitQ
    /// candidate pool, not the rerank precision) — SQ8 ordering is already
    /// exact-enough that f32 ≈ SQ8 here (both ~0.93), so this is NOT a recall
    /// boost. The f32 tier's distinct value is exact-distance scoring + exact
    /// `include_vectors` (see `pax_block_f32_tier_round_trips_exact_vectors`);
    /// the exact rerank wired here is the foundation for both.
    #[test]
    fn rabitq_cascade_f32_rerank_exercised_holds_baseline_recall() {
        const N: usize = 1000;
        const Q: usize = 50;
        const K: usize = 10;
        const REFINE: usize = 100;
        const RATCHET: f32 = 0.90;
        const DIM: usize = 64;

        let corpus: Vec<Vec<f32>> = (0..N).map(|i| lcg_vec(i as u64, DIM)).collect();
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 1)
            .with_quant(crate::writer::VectorQuant::RaBitQ)
            .with_f32_tier(true);
        for (i, v) in corpus.iter().enumerate() {
            writer
                .add_record(&make_record_with_embedding(
                    &format!("r{i}"),
                    "t",
                    1000 + i as i64,
                    v.clone(),
                ))
                .unwrap();
        }
        let block = writer.flush().unwrap();
        let reader = PaxBlockReader::open(&block).unwrap();

        // f32 tier present + RAW_F32 → rerank_rows_f32_exact will serve.
        assert_eq!(
            reader
                .vector_params()
                .get(col_id::F32_TIER_BASE)
                .expect("f32 tier present")
                .quant_kind,
            crate::vparam::QUANT_RAW_F32
        );

        let l2 =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
        let exact_topk = |qv: &[f32]| -> std::collections::HashSet<usize> {
            let mut idx: Vec<usize> = (0..N).collect();
            idx.sort_by(|&a, &b| {
                l2(&corpus[a], qv)
                    .partial_cmp(&l2(&corpus[b], qv))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            idx.into_iter().take(K).collect()
        };

        let mut recalls = Vec::with_capacity(Q);
        for qi in 0..Q {
            let base = (qi * (N / Q)) % N;
            let noise = lcg_vec((qi as u64).wrapping_add(7_000_000), DIM);
            let query: Vec<f32> = corpus[base]
                .iter()
                .zip(&noise)
                .map(|(v, nn)| v + nn * 0.01)
                .collect();
            // Stage 1 RaBitQ prefilter → stage 2.5 EXACT f32 rerank.
            let cand = reader
                .rabitq_rank(&query, REFINE, RankMetric::L2)
                .unwrap()
                .unwrap();
            let reranked = reader
                .rerank_rows_f32_exact(0, &query, &cand, RankMetric::L2)
                .expect("f32 tier serves exact rerank");
            let got: std::collections::HashSet<usize> =
                reranked.into_iter().take(K).map(|(row, _)| row).collect();
            let truth = exact_topk(&query);
            let hits = truth.iter().filter(|i| got.contains(i)).count();
            recalls.push(hits as f32 / K as f32);
        }
        let mean = recalls.iter().sum::<f32>() / recalls.len() as f32;
        eprintln!("[recall-ratchet/f32-tier] N={N} REFINE={REFINE} mean recall@{K} = {mean:.4}");
        assert!(
            mean >= RATCHET,
            "f32-tier cascade recall@{K} = {mean:.3} < {RATCHET} baseline (exact-f32 rerank must hold baseline recall)"
        );
    }

    /// Mean recall@k of the RaBitQ→SQ8 cascade over `q` deterministic near-neighbour
    /// queries against `corpus` (read back through `reader`), against the exact top-k
    /// under `exact`. `refine` is the stage-1 RaBitQ candidate pool size; both stages
    /// rank by `metric`. Each query is a corpus vector plus 1% noise. Under cosine it
    /// is also re-normalized, so that its true neighbours are well defined on the
    /// unit sphere.
    fn cascade_recall_mean(
        reader: &PaxBlockReader,
        corpus: &[Vec<f32>],
        q: usize,
        k: usize,
        refine: usize,
        metric: RankMetric,
        exact: impl Fn(&[f32], &[f32]) -> f32,
    ) -> f32 {
        let n = corpus.len();
        let dim = corpus[0].len();
        let exact_topk = |qv: &[f32]| -> std::collections::HashSet<usize> {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| {
                exact(&corpus[a], qv)
                    .partial_cmp(&exact(&corpus[b], qv))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            idx.into_iter().take(k).collect()
        };

        let mut recalls = Vec::with_capacity(q);
        for qi in 0..q {
            let base = (qi * (n / q)) % n;
            let noise = lcg_vec((qi as u64).wrapping_add(7_000_000), dim);
            let mut query: Vec<f32> = corpus[base]
                .iter()
                .zip(&noise)
                .map(|(v, nn)| v + nn * 0.01)
                .collect();
            if matches!(metric, RankMetric::Cosine) {
                let qnorm: f32 = query.iter().map(|x| x * x).sum::<f32>().sqrt();
                if qnorm > 0.0 {
                    query = query.iter().map(|x| x / qnorm).collect();
                }
            }

            // Stage 1: RaBitQ candidate prefilter; Stage 2: SQ8 rerank over the pool.
            let cand = reader
                .rabitq_rank(&query, refine, metric)
                .expect("the fixture is written with the current seed base")
                .expect("EMBED_BASE is RaBitQ-coded");
            let reranked = reader.rerank_rows(0, &query, &cand, metric).unwrap();
            let got: std::collections::HashSet<usize> =
                reranked.into_iter().take(k).map(|(row, _)| row).collect();

            let truth = exact_topk(&query);
            let hits = truth.iter().filter(|i| got.contains(i)).count();
            recalls.push(hits as f32 / k as f32);
        }
        recalls.iter().sum::<f32>() / recalls.len() as f32
    }

    /// The cold-scan cascade under squared L2, vs the exact-f32 top-k.
    fn cold_cascade_recall_mean(
        reader: &PaxBlockReader,
        corpus: &[Vec<f32>],
        q: usize,
        k: usize,
        refine: usize,
    ) -> f32 {
        cascade_recall_mean(reader, corpus, q, k, refine, RankMetric::L2, |a, b| {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
        })
    }

    /// Phase E — cosine analog of `cold_cascade_recall_mean`: stage-1
    /// `RankMetric::Cosine` (RaBitQ `ip_rank_score`) → stage-2 exact cosine rerank,
    /// scored vs the exact-cosine top-k. Query is a perturbed, re-normalized corpus
    /// vector so its true cosine-NN is well-defined.
    fn cold_cascade_recall_mean_cosine(
        reader: &PaxBlockReader,
        corpus: &[Vec<f32>],
        q: usize,
        k: usize,
        refine: usize,
    ) -> f32 {
        cascade_recall_mean(reader, corpus, q, k, refine, RankMetric::Cosine, |a, b| {
            let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            if na > 0.0 && nb > 0.0 {
                1.0 - dot / (na * nb)
            } else {
                1.0
            }
        })
    }

    /// Phase E — normalized-corpus variant of `build_cold_recall_corpus_and_block`:
    /// L2-normalized DIM=64 vectors, the regime `RankMetric::Cosine` is validated on
    /// (for unit vectors cosine similarity == inner product).
    fn build_cold_recall_corpus_and_block_normalized(n: usize) -> (Vec<Vec<f32>>, Vec<u8>) {
        const DIM: usize = 64;
        let corpus: Vec<Vec<f32>> = (0..n).map(|i| normalized(lcg_vec(i as u64, DIM))).collect();
        let block = rabitq_block_of(&corpus);
        (corpus, block)
    }

    /// A normalized corpus whose vectors also share a direction, as text
    /// embeddings do: a common direction plus a private one of 0.65 times its
    /// length, which leaves the mean vector 0.84 long. InstructorXL embeddings
    /// of arXiv abstracts measure 0.84.
    fn build_cold_recall_corpus_and_block_shared_direction(n: usize) -> (Vec<Vec<f32>>, Vec<u8>) {
        const DIM: usize = 128;
        let shared = normalized(lcg_vec(u64::MAX - 5, DIM));
        let corpus: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let private = normalized(lcg_vec(i as u64, DIM));
                normalized((0..DIM).map(|d| shared[d] + 0.65 * private[d]).collect())
            })
            .collect();
        let block = rabitq_block_of(&corpus);
        (corpus, block)
    }

    fn normalized(mut v: Vec<f32>) -> Vec<f32> {
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    }

    /// TD-RDSTRAT-3 S1b parity, as an independent oracle for the Stage-2
    /// scorer. The rerank stripe is decoded here by hand (presence bitmap,
    /// payload, per-row stride) and every candidate row is scored by the scalar
    /// reference `score_rerank_row`. That must agree with `rerank_rows`, which
    /// reads the same stripe and scores SQ8 rows with the fused SIMD kernels:
    /// the same rows are kept, each distance agrees within the kernels'
    /// tolerance (`max(|score|, 1) · 1e-5`), and both come out nearest first.
    /// The two are not byte-identical, because the kernels sum in another
    /// order. The two read paths themselves (whole block against ranged) are
    /// compared by `ranged_rabitq_cascade_matches_whole_block`.
    #[test]
    fn ranged_rerank_scorer_matches_whole_rerank_rows() {
        const N: usize = 512;
        let (_corpus, block) = build_cold_recall_corpus_and_block(N);
        let reader = PaxBlockReader::open(&block).unwrap();
        let dim = reader.vector_params().get(col_id::EMBED_BASE).unwrap().dim as usize;
        // Same tolerance as the codec's fused-versus-decode oracle.
        let tolerance = |value: f32| f64::from(value.abs().max(1.0)) * 1e-5;

        for metric in [RankMetric::L2, RankMetric::Cosine, RankMetric::DotProduct] {
            let query = lcg_vec(42, dim);
            let cand = reader.rabitq_rank(&query, 64, metric).unwrap().unwrap();
            let whole = reader.rerank_rows(0, &query, &cand, metric).unwrap();

            let rer = reader
                .vector_params()
                .get(crate::col_id::RERANK_BASE)
                .unwrap();
            let raw = reader.read_stripe_raw(crate::col_id::RERANK_BASE).unwrap();
            let n = reader.row_count() as usize;
            let bm_len = n.div_ceil(8);
            let bitmap = &raw[..bm_len];
            let payload = &raw[bm_len..];
            let stride = if rer.quant_kind == QUANT_FP16 {
                rer.dim as usize * 2
            } else {
                rer.dim as usize
            };
            let present = |i: usize| bitmap[i / 8] & (1u8 << (i % 8)) != 0;
            let mut scratch: Vec<f32> = Vec::new();
            let mut scalar: Vec<(usize, f32)> = Vec::new();
            for &row in &cand {
                if row >= n || !present(row) {
                    continue;
                }
                let off = row * stride;
                if off + stride > payload.len() {
                    continue;
                }
                let d = score_rerank_row(
                    rer.quant_kind,
                    &rer.params,
                    &payload[off..off + stride],
                    &query,
                    metric,
                    &mut scratch,
                );
                scalar.push((row, d));
            }
            scalar.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut rows: Vec<usize> = scalar.iter().map(|(row, _)| *row).collect();
            rows.sort_unstable();
            let mut whole_rows: Vec<usize> = whole.iter().map(|(row, _)| *row).collect();
            whole_rows.sort_unstable();
            assert_eq!(
                rows, whole_rows,
                "the hand-decoded stripe kept other rows than rerank_rows ({metric:?})"
            );
            assert!(
                whole.windows(2).all(|pair| pair[0].1 <= pair[1].1),
                "rerank_rows is not nearest first ({metric:?})"
            );
            // Compare each row's own distance, not the distance at the same index:
            // the two lists are sorted by their own values, so a defect that moves
            // row labels between distances (while keeping the distances) leaves the
            // index-wise sequence identical and would pass unseen.
            let by_row: std::collections::HashMap<usize, f32> = scalar.iter().copied().collect();
            for (row, fused) in &whole {
                let by_hand = by_row.get(row).unwrap_or_else(|| {
                    panic!("row {row} scored by rerank_rows is absent from the hand-decoded stripe ({metric:?})")
                });
                assert!(
                    (f64::from(*by_hand) - f64::from(*fused)).abs() <= tolerance(*fused),
                    "row {row}: scalar {by_hand} against fused {fused} ({metric:?})"
                );
            }
        }
    }

    /// P3 Phase G — cold-recall ratchet at N=1000 over a REAL two-column PAX block.
    /// Storage-format mandate (#8): the RaBitQ→SQ8 cascade (stage-1 `rabitq_rank`
    /// prefilter → stage-2 `rerank_rows` SQ8 rerank) must hold recall@10 within
    /// tolerance of the exact-f32 baseline. Small-N is brute-force-dominated, so
    /// this is the fast gate; the N=100k harness below exercises the approximate
    /// path at production scale. RATCHET: mean recall@10 >= 0.90 — only goes up.
    #[test]
    fn rabitq_cold_recall_harness_n1000_recall_at_10() {
        const N: usize = 1000;
        const Q: usize = 50;
        const K: usize = 10;
        const REFINE: usize = 100; // candidate pool before SQ8 rerank
        const RATCHET: f32 = 0.90;

        let (corpus, block) = build_cold_recall_corpus_and_block(N);
        let reader = PaxBlockReader::open(&block).unwrap();

        // Both vector columns present and correctly quantized.
        let emb = reader.vector_params().get(col_id::EMBED_BASE).unwrap();
        assert_eq!(emb.quant_kind, crate::vparam::QUANT_RABITQ);
        let rer = reader
            .vector_params()
            .get(crate::col_id::RERANK_BASE)
            .unwrap();
        assert_eq!(rer.quant_kind, QUANT_SQ8);

        // ~30× target on the hot scan column: RaBitQ codes ≪ SQ8 rerank ≪ raw f32.
        let embed_len = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == col_id::EMBED_BASE)
            .unwrap()
            .stripe_len as usize;
        let rerank_len = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == crate::col_id::RERANK_BASE)
            .unwrap()
            .stripe_len as usize;
        let raw = N.div_ceil(8) + N * 64 * 4;
        assert!(
            embed_len < rerank_len && rerank_len < raw,
            "expected RaBitQ ({embed_len}) < SQ8 ({rerank_len}) < raw ({raw})"
        );

        let mean = cold_cascade_recall_mean(&reader, &corpus, Q, K, REFINE);
        eprintln!("[recall-ratchet] N={N} REFINE={REFINE} mean recall@{K} = {mean:.4}");
        assert!(
            mean >= RATCHET,
            "P3 Phase G: RaBitQ→SQ8 cascade recall@{K} at N={N} = {mean:.3} < ratchet \
             {RATCHET}. Recall regressed — add an f32 rerank column rather than lowering \
             the ratchet."
        );
    }

    /// Phase E — cosine cold-recall ratchet at N=1000. The RaBitQ→SQ8 cascade under
    /// `RankMetric::Cosine` (stage-1 `ip_rank_score` → stage-2 exact cosine rerank)
    /// must hold recall@10 vs the exact-cosine top-k on a normalized corpus. Gates
    /// the cosine path opened in `try_pax_cascade`. On normalized data cosine ranking
    /// coincides with L2 (‖a−b‖² = 2−2cos), so this lands near the L2 ratchet; the
    /// ratchet starts at 0.90 and only goes up.
    #[test]
    fn rabitq_cold_recall_harness_cosine_n1000_recall_at_10() {
        const N: usize = 1000;
        const Q: usize = 50;
        const K: usize = 10;
        const REFINE: usize = 100;
        const RATCHET: f32 = 0.90;

        let (corpus, block) = build_cold_recall_corpus_and_block_normalized(N);
        let reader = PaxBlockReader::open(&block).unwrap();

        // The cosine path uses the same RaBitQ + SQ8 columns as L2.
        let emb = reader.vector_params().get(col_id::EMBED_BASE).unwrap();
        assert_eq!(emb.quant_kind, crate::vparam::QUANT_RABITQ);
        assert_eq!(
            reader
                .vector_params()
                .get(crate::col_id::RERANK_BASE)
                .unwrap()
                .quant_kind,
            QUANT_SQ8
        );

        let mean = cold_cascade_recall_mean_cosine(&reader, &corpus, Q, K, REFINE);
        eprintln!("[recall-ratchet/cosine] N={N} REFINE={REFINE} mean recall@{K} = {mean:.4}");
        assert!(
            mean >= RATCHET,
            "Phase E: cosine RaBitQ→SQ8 cascade recall@{K} at N={N} = {mean:.3} < ratchet \
             {RATCHET}. The cosine stage-1 proxy (ip_rank_score) needs tuning \
             (pool/REFINE) or an f32 rerank column."
        );
    }

    /// The cosine ratchet on a corpus that shares a direction. The corpus above
    /// has a mean vector near zero; this one's is 0.84 long.
    #[test]
    fn rabitq_cold_recall_harness_cosine_shared_direction_n1000_recall_at_10() {
        const N: usize = 1_000;
        const Q: usize = 50;
        const K: usize = 10;
        const REFINE: usize = 100;
        const RATCHET: f32 = 0.90;

        let (corpus, block) = build_cold_recall_corpus_and_block_shared_direction(N);
        let reader = PaxBlockReader::open(&block).unwrap();
        let mean = cold_cascade_recall_mean_cosine(&reader, &corpus, Q, K, REFINE);
        eprintln!(
            "[recall-ratchet/cosine, shared direction] N={N} REFINE={REFINE} mean recall@{K} = {mean:.4}"
        );
        assert!(
            mean >= RATCHET,
            "cosine RaBitQ→SQ8 cascade recall@{K} at N={N} on a corpus that shares a direction = \
             {mean:.3} < ratchet {RATCHET}. Stage 1 must rank by the metric: the cosine each \
             code estimates, not the inner product of two residuals."
        );
    }

    /// Production-scale cold-recall ratchet (N=100k). At small-N the top-k is
    /// effectively brute-force-served and barely exercises the approximate cascade;
    /// this harness runs the RaBitQ→SQ8 path at a corpus size where the stage-1
    /// candidate pool (REFINE) is a real sub-sample of the corpus, proving recall
    /// holds before PAX quantization is flipped default-on (rollout Phase 2). Same
    /// deterministic corpus/cascade as the N=1k gate. RATCHET only goes up (#10).
    #[test]
    fn rabitq_cold_recall_harness_n100000_recall_at_10() {
        const N: usize = 100_000;
        const Q: usize = 50;
        const K: usize = 10;
        const REFINE: usize = 1000; // wider pool at scale — top-k of 10 from 100k
        const RATCHET: f32 = 0.90;

        let (corpus, block) = build_cold_recall_corpus_and_block(N);
        let reader = PaxBlockReader::open(&block).unwrap();
        let mean = cold_cascade_recall_mean(&reader, &corpus, Q, K, REFINE);
        eprintln!("[recall-ratchet] N={N} REFINE={REFINE} mean recall@{K} = {mean:.4}");
        assert!(
            mean >= RATCHET,
            "PAX RaBitQ→SQ8 cascade recall@{K} at N={N} = {mean:.3} < ratchet {RATCHET}. \
             A production-scale recall regression blocks the PAX default-on flip — widen \
             REFINE or add an f32 rerank tier rather than lowering the ratchet."
        );
    }

    #[test]
    fn raw_fallback_vector_stripe_round_trips_exactly() {
        // The raw fixed-stride path (quant_kind = RAW_F32) is exact. Exercise the
        // decoder directly so the test does not depend on a process-global env
        // kill-switch.
        use crate::vparam::{QUANT_RAW_F32, VectorParamEntry};
        use proximadb_codec::Sq8Params;
        let rows: Vec<Option<&[f32]>> = vec![Some(&[0.1, 0.2][..]), None, Some(&[0.3, 0.4][..])];
        let dim = 2u32;
        // build raw stripe via the writer's encoder
        let data = crate::writer::encode_f32_vec_raw_v2(&rows, dim);
        let entry = VectorParamEntry {
            column_id: 20,
            dim,
            quant_kind: QUANT_RAW_F32,
            params: Sq8Params {
                scale: 0.0,
                offset: 0.0,
                vmin: 0.1,
                vmax: 0.4,
            },
        };
        let decoded = decode_f32_vec_v2(&data, rows.len(), &entry, None).unwrap();
        assert_eq!(decoded[0], Some(vec![0.1, 0.2]));
        assert_eq!(decoded[1], None);
        assert_eq!(decoded[2], Some(vec![0.3, 0.4]));
    }

    #[test]
    fn reader_row_directory_lookup() {
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "col", 0, 0);
        writer.add_record(&make_record("r1", "t", 1000)).unwrap();
        writer.add_record(&make_record("r2", "t", 2000)).unwrap();
        let block = writer.flush().unwrap();

        let reader = PaxBlockReader::open(&block).unwrap();
        let dir = reader
            .row_directory()
            .unwrap()
            .expect("PAX has row directory");
        let hash = fnv1a_hash("r1");
        let row_idx = dir.find_visible(hash, i64::MAX);
        assert!(row_idx.is_some());
    }
}
