// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! RaBitQ — 1-bit-per-dimension binary quantization for f32 vector columns.
//!
//! Where SQ8 gives 4× (one byte per value), RaBitQ stores a single **bit** per
//! dimension plus two per-vector corrective scalars — roughly **~30×** smaller
//! for typical embedding widths — while supporting an *unbiased* distance
//! estimator whose error shrinks as O(1/√D) (so it gets more accurate at 768/
//! 1024-d). The search pattern is: rank candidates cheaply with the binary
//! estimator, then rerank the top `k·refine` against full-precision vectors.
//!
//! Method (Gao & Long, "RaBitQ", SIGMOD 2024), single-centroid variant:
//! 1. Center each vector by the column centroid `c`; keep `‖residual‖`.
//! 2. Apply a fixed random **orthonormal rotation** `R` (regenerated from a
//!    stored `u64` seed — no matrix is persisted) so quantization error is
//!    data-independent. [`super::rotation`] builds it: a structured
//!    Walsh–Hadamard transform where the dimension allows, the original dense
//!    matrix otherwise. The seed base says which one wrote a stored code.
//! 3. Quantize the rotated unit residual to its **sign bits**; the implied unit
//!    vector is `x̄ᵢ = ±1/√D`.
//! 4. Store the bits + `dist_to_centroid = ‖residual‖` + `inv_factor =
//!    1/⟨x̄, õ⟩` (the reciprocal of the cosine between the rotated unit residual
//!    and its sign quantization).
//!
//! For a query, rotating its residual once lets every candidate's `⟨q̃, õ⟩` be
//! estimated as `⟨q̃, x̄⟩ · inv_factor`, giving an L2 ranking score
//! `‖residual‖² − 2·‖residual‖·⟨q̃,x̄⟩·inv_factor` (lower = nearer; the constant
//! `‖q‖²` term is dropped). See [`RaBitQCode::l2_rank_score`].
//!
//! # Second bit plane
//!
//! A code may hold a second plane, [`RaBitQPlanes::Two`], named by a bit of the
//! stored seed. The sign plane alone gives every coordinate the same magnitude;
//! with the second plane a coordinate takes one of four levels, `±inner` or
//! `±outer`, the Lloyd–Max levels of a normal distribution, which the
//! coordinates of a rotated unit residual follow closely. The plane stores
//! `sign XNOR outer`, because then the level of coordinate `i` is
//! `BASE·s₁ᵢ + STEP·s₂ᵢ` with `s₁, s₂ = ±1` read from the two planes, and the
//! estimate is two passes of the one-plane dot product. The row keeps its two
//! scalars: `inv_factor` is the reciprocal cosine against the four-level vector.
//!
//! The estimators and [`QueryLut`] are independent of the rotation kind. Params
//! live in the PAX `VectorParamBlock` (centroid + seed), mirroring SQ8.

use anyhow::{Result, bail};
use std::cell::RefCell;
use std::sync::Arc;

use super::rotation::{RABITQ_TWO_PLANE_BIT, Rotation};

/// How many bit planes a code holds. The stored seed says which.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RaBitQPlanes {
    /// The sign plane alone.
    #[default]
    One,
    /// The sign plane and the magnitude plane (see the module docs).
    Two,
}

impl RaBitQPlanes {
    /// The planes of the codes a stored seed belongs to.
    pub fn of_seed(seed: u64) -> Self {
        if seed & RABITQ_TWO_PLANE_BIT == 0 {
            Self::One
        } else {
            Self::Two
        }
    }

    /// `seed` with the marker of these planes.
    pub fn mark_seed(self, seed: u64) -> u64 {
        match self {
            Self::One => seed & !RABITQ_TWO_PLANE_BIT,
            Self::Two => seed | RABITQ_TWO_PLANE_BIT,
        }
    }

    /// Bytes of packed bits per code: one or two planes of `ceil(dim/8)`.
    pub fn bits_len(self, dim: usize) -> usize {
        match self {
            Self::One => packed_len(dim),
            Self::Two => 2 * packed_len(dim),
        }
    }
}

/// Four-level quantizer of a standard normal (Lloyd–Max): the boundary between
/// the inner and the outer level, and the two levels as `BASE ∓ STEP`
/// (0.4528 and 1.5104). A unit vector's coordinates are these divided by `√D`.
const OUTER_BOUNDARY: f32 = 0.9817;
const LEVEL_BASE: f32 = 0.9816;
const LEVEL_STEP: f32 = 0.5288;

/// Per-column RaBitQ parameters: the centroid all vectors are centered by, the
/// rotation seed, and the dimensionality. The rotation itself is derived on
/// demand from `seed` via [`Rotation::build`] — never stored.
#[derive(Debug, Clone, PartialEq)]
pub struct RaBitQParams {
    pub dim: usize,
    pub seed: u64,
    pub centroid: Vec<f32>,
}

/// One vector's RaBitQ code: packed sign bits + the two corrective scalars.
#[derive(Debug, Clone, PartialEq)]
pub struct RaBitQCode {
    /// The sign plane, `ceil(dim/8)` bytes: bit `i` set ⇒ rotated unit-residual
    /// dim `i` ≥ 0. A two-plane code appends its second plane, of equal length.
    pub bits: Vec<u8>,
    /// `‖vector − centroid‖`.
    pub dist_to_centroid: f32,
    /// `1 / ⟨x̄, õ⟩` — reciprocal cosine of the residual vs its quantization.
    pub inv_factor: f32,
}

/// Reusable per-worker storage for RaBitQ encoding.
///
/// Segment encoders process millions of rows. Allocating residual, normalized,
/// and rotated vectors for every row causes allocator fragmentation and a large
/// retained-RSS tail even though only a handful of rows are active at once.
/// One scratch value per worker bounds those allocations to `O(workers * dim)`.
#[derive(Debug, Default)]
pub struct RaBitQEncodeScratch {
    residual: Vec<f32>,
    unit: Vec<f32>,
    rotated: Vec<f32>,
}

impl RaBitQEncodeScratch {
    pub fn new(dim: usize) -> Self {
        Self {
            residual: Vec::with_capacity(dim),
            unit: Vec::with_capacity(dim),
            rotated: Vec::with_capacity(dim),
        }
    }
}

/// Build the rotation a stored seed selects (see [`Rotation::build`]).
///
/// Fails closed — with a re-ingest instruction — for the pre-structured seed
/// base and for a seed carrying no known base.
pub fn build_rotation(dim: usize, seed: u64) -> Result<Rotation> {
    Rotation::build(dim, seed)
}

/// Per-thread cache of [`build_rotation`]: the rotation is deterministic from
/// `(dim, seed)`, so it is identical across blocks and queries. Without the
/// cache a dense rotation was rebuilt per block per query (O(dim³)
/// Gram–Schmidt) and dominated the cascade search cost. The cache builds ONCE
/// per thread and then hands out a shared handle — no matrix is copied.
pub fn build_rotation_cached(dim: usize, seed: u64) -> Result<Arc<Rotation>> {
    type RotCache = RefCell<Option<((usize, u64), Arc<Rotation>)>>;
    thread_local! {
        static CACHE: RotCache = const { RefCell::new(None) };
    }
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(((cached_dim, cached_seed), rotation)) = c.as_ref()
            && *cached_dim == dim
            && *cached_seed == seed
        {
            return Ok(Arc::clone(rotation));
        }
        let rotation = Arc::new(Rotation::build(dim, seed)?);
        *c = Some(((dim, seed), Arc::clone(&rotation)));
        Ok(rotation)
    })
}

/// Coarse full-vector reconstruction from a binary code (lossy — RaBitQ is a
/// search representation, not an exact codec). Rebuilds `centroid + ‖r‖ · Rᵀx̄`
/// where `x̄ᵢ = ±1/√D`. Direction is preserved far better than magnitude. Only the
/// sign plane is read, whatever the code holds.
pub fn reconstruct(
    code: &RaBitQCode,
    params: &RaBitQParams,
    rotation: &Rotation,
) -> Result<Vec<f32>> {
    let dim = params.dim;
    let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
    let x_rotated: Vec<f32> = (0..dim)
        .map(|i| {
            let set = code.bits[i / 8] & (1u8 << (i % 8)) != 0;
            if set { inv_sqrt_d } else { -inv_sqrt_d }
        })
        .collect();
    let x_unit = rotation.apply_transpose(&x_rotated)?;
    Ok(params
        .centroid
        .iter()
        .zip(x_unit.iter())
        .map(|(&c, &u)| c + code.dist_to_centroid * u)
        .collect())
}

/// Fit per-column params: centroid = mean of `vectors`; `seed` chosen by caller
/// (stored in the block so decode reproduces the rotation).
pub fn fit_params(vectors: &[&[f32]], dim: usize, seed: u64) -> RaBitQParams {
    let mut centroid = vec![0.0f32; dim];
    let mut n = 0usize;
    for v in vectors {
        if v.len() == dim {
            for (c, &x) in centroid.iter_mut().zip(v.iter()) {
                *c += x;
            }
            n += 1;
        }
    }
    if n > 0 {
        let inv = 1.0 / n as f32;
        for c in &mut centroid {
            *c *= inv;
        }
    }
    RaBitQParams {
        dim,
        seed,
        centroid,
    }
}

fn packed_len(dim: usize) -> usize {
    dim.div_ceil(8)
}

/// Encode one vector to a [`RaBitQCode`] using a prebuilt `rotation`
/// (`build_rotation(params.dim, params.seed)?`). A shape mismatch yields a
/// zeroed code, exactly as before the rotation type was introduced.
pub fn encode(vector: &[f32], params: &RaBitQParams, rotation: &Rotation) -> RaBitQCode {
    let mut scratch = RaBitQEncodeScratch::new(params.dim);
    let mut bits = vec![0u8; RaBitQPlanes::of_seed(params.seed).bits_len(params.dim)];
    let encoded = encode_into(vector, params, rotation, &mut bits, &mut scratch);
    let (dist_to_centroid, inv_factor) = encoded.unwrap_or((0.0, 0.0));
    RaBitQCode {
        bits,
        dist_to_centroid,
        inv_factor,
    }
}

/// Encode into caller-owned bits using reusable scratch storage.
///
/// The arithmetic order intentionally matches [`encode`] so the optimized
/// segment writer remains byte-identical to the established on-disk format.
/// `params.seed` says how many planes to write, and `bits` holds exactly those.
/// Returns `(distance_to_centroid, inverse_factor)`.
pub fn encode_into(
    vector: &[f32],
    params: &RaBitQParams,
    rotation: &Rotation,
    bits: &mut [u8],
    scratch: &mut RaBitQEncodeScratch,
) -> Result<(f32, f32)> {
    let dim = params.dim;
    if dim == 0 {
        bail!("RaBitQ encode requires dim > 0");
    }
    if vector.len() != dim || params.centroid.len() != dim {
        bail!(
            "RaBitQ encode dimension mismatch: vector={}, centroid={}, dim={dim}",
            vector.len(),
            params.centroid.len()
        );
    }
    if rotation.dim() != dim {
        bail!("RaBitQ rotation dim {} != dim {dim}", rotation.dim());
    }
    let planes = RaBitQPlanes::of_seed(params.seed);
    if bits.len() != planes.bits_len(dim) {
        bail!(
            "RaBitQ output length {} != packed length {}",
            bits.len(),
            planes.bits_len(dim)
        );
    }

    // residual = v - centroid
    scratch.residual.clear();
    scratch.residual.extend(
        vector
            .iter()
            .zip(params.centroid.iter())
            .map(|(&v, &c)| v - c),
    );
    let dist_to_centroid = scratch.residual.iter().map(|v| v * v).sum::<f32>().sqrt();

    // unit residual, then rotate.
    scratch.unit.clear();
    if dist_to_centroid > 1e-12 {
        scratch
            .unit
            .extend(scratch.residual.iter().map(|v| v / dist_to_centroid));
    } else {
        scratch.unit.resize(dim, 0.0);
    }
    scratch.rotated.clear();
    rotation.apply_into(&scratch.unit, &mut scratch.rotated)?;

    // sign bits + factor = <x̄, õ> = (1/√D) Σ|õ_i|
    bits.fill(0);
    let mut abs_sum = 0.0f32;
    for (i, &val) in scratch.rotated.iter().enumerate() {
        if val >= 0.0 {
            bits[i / 8] |= 1u8 << (i % 8);
        }
        abs_sum += val.abs();
    }
    let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
    if planes == RaBitQPlanes::Two {
        abs_sum = encode_second_plane(&scratch.rotated, inv_sqrt_d, bits);
    }
    let factor = inv_sqrt_d * abs_sum; // ⟨x̄, õ⟩, in [0,1] for one plane
    let inv_factor = if factor > 1e-6 { 1.0 / factor } else { 0.0 };

    Ok((dist_to_centroid, inv_factor))
}

/// Write the second plane behind the sign plane already in `bits`, and return
/// `Σ|õᵢ|·levelᵢ`, the four-level counterpart of the sign plane's `Σ|õᵢ|`.
fn encode_second_plane(rotated: &[f32], inv_sqrt_d: f32, bits: &mut [u8]) -> f32 {
    let boundary = OUTER_BOUNDARY * inv_sqrt_d;
    let (_, second) = bits.split_at_mut(packed_len(rotated.len()));
    let mut weighted = 0.0f32;
    for (i, &val) in rotated.iter().enumerate() {
        let outer = val.abs() >= boundary;
        if outer == (val >= 0.0) {
            second[i / 8] |= 1u8 << (i % 8);
        }
        let level = if outer {
            LEVEL_BASE + LEVEL_STEP
        } else {
            LEVEL_BASE - LEVEL_STEP
        };
        weighted += val.abs() * level;
    }
    weighted
}

/// `⟨x̄, q̃⟩` of a packed code from `dot`, the product of one plane with the
/// query. The planes are told apart by length alone: a one-plane code is
/// `plane_len` bytes. `None` for any other length.
#[inline(always)]
fn dot_of_planes(bits: &[u8], plane_len: usize, dot: impl Fn(&[u8]) -> f32) -> Option<f32> {
    if bits.len() == plane_len {
        return Some(dot(bits));
    }
    let (first, second) = bits.split_at_checked(plane_len)?;
    (second.len() == plane_len).then(|| LEVEL_BASE * dot(first) + LEVEL_STEP * dot(second))
}

/// Rotate a query's residual once per query: `q̃ = R · (query − centroid)`.
/// Fails when the query is shorter than the column dimension.
pub fn rotate_query(query: &[f32], params: &RaBitQParams, rotation: &Rotation) -> Result<Vec<f32>> {
    let residual: Vec<f32> = query
        .iter()
        .zip(params.centroid.iter())
        .map(|(&v, &c)| v - c)
        .collect();
    rotation.apply(&residual)
}

impl RaBitQCode {
    /// `⟨x̄, q̃⟩` — the sign-weighted sum of the rotated query, the cheap core of
    /// the estimator. Branchless + per-byte (8 dims/iteration) so the inner loop
    /// auto-vectorizes — the prior per-dim `if set { += q } else { -= q }` was a
    /// data-dependent branch (128 mispredicted branches/code) that dominated the
    /// cascade search cost (~90% at N=100k).
    fn binary_dot(bits: &[u8], q_rotated: &[f32]) -> f32 {
        let dim = q_rotated.len();
        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let mut acc = 0.0f32;
        let n_full_bytes = dim / 8;
        for b in 0..n_full_bytes {
            let byte = bits[b];
            let qs = &q_rotated[b * 8..b * 8 + 8];
            // Branchless: bit → sign ±1.0, multiply-add. The fixed 8-iter loop
            // over contiguous `qs` lets the compiler unroll + vectorize.
            for bit in 0..8 {
                let sign = 2.0 * ((byte >> bit) & 1) as f32 - 1.0;
                acc += sign * qs[bit];
            }
        }
        // Tail (dim not a multiple of 8).
        for i in (n_full_bytes * 8)..dim {
            let sign = 2.0 * ((bits[i >> 3] >> (i & 7)) & 1) as f32 - 1.0;
            acc += sign * q_rotated[i];
        }
        acc * inv_sqrt_d
    }

    /// Estimated `⟨residual_unit, q̃⟩` via the RaBitQ corrective factor.
    pub fn estimate_unit_ip(&self, q_rotated: &[f32]) -> f32 {
        dot_of_planes(&self.bits, packed_len(q_rotated.len()), |plane| {
            Self::binary_dot(plane, q_rotated)
        })
        .map_or(f32::NEG_INFINITY, |dot| dot * self.inv_factor)
    }

    /// L2 ranking score against a rotated query (lower = nearer). The shared
    /// `‖q‖²` term is dropped since it is constant across candidates:
    /// `score = ‖r‖² − 2·‖r‖·⟨r̂, q̃⟩`.
    pub fn l2_rank_score(&self, q_rotated: &[f32]) -> f32 {
        let r = self.dist_to_centroid;
        r * r - 2.0 * r * self.estimate_unit_ip(q_rotated)
    }

    /// Inner-product ranking score against a rotated query (lower = higher IP =
    /// nearer) — the cosine / max-IP analog of [`l2_rank_score`]. Ranks by the
    /// residual inner product `‖r‖·⟨r̂, q̃⟩`; the centroid·q term is dropped, as in
    /// the L2 proxy (a ranking approximation validated empirically by the cosine
    /// recall ratchet). Negated so the shared ascending "lower = nearer" order
    /// selects max inner-product first.
    pub fn ip_rank_score(&self, q_rotated: &[f32]) -> f32 {
        -self.dist_to_centroid * self.estimate_unit_ip(q_rotated)
    }
}

/// Stage-1 RaBitQ candidate ranking: score every present code with the binary L2
/// estimator against an already-[`rotate_query`]`d query and return up to `pool` row
/// indices ordered nearest-first (lower estimator score = nearer). This is the
/// approximate prefilter; the caller reranks the returned candidates against the
/// full-precision source (decoupled rerank, per RABITQ_PAX_SEGMENT_MIGRATION_PLAN) — the
/// codes alone are ~30× smaller and too coarse to be the final answer.
pub fn rank_candidates(q_rotated: &[f32], codes: &[Option<RaBitQCode>], pool: usize) -> Vec<usize> {
    let lut = QueryLut::build(q_rotated);
    rank_candidates_lut(&lut, codes, pool)
}

/// Stage-1 RaBitQ candidate ranking by **inner product** (cosine / max-IP):
/// mirror of [`rank_candidates`] using [`RaBitQCode::ip_rank_score`] so the
/// ascending "lower score = nearer" order surfaces the max-IP candidates first.
/// Stage-2 rerank then computes the exact metric on the SQ8-decoded vectors.
pub fn rank_candidates_ip(
    q_rotated: &[f32],
    codes: &[Option<RaBitQCode>],
    pool: usize,
) -> Vec<usize> {
    let lut = QueryLut::build(q_rotated);
    rank_candidates_ip_lut(&lut, codes, pool)
}

// ---------------------------------------------------------------------------
// Query-bound LUT for fast RaBitQ binary_dot (FAISS-standard approach).
// ---------------------------------------------------------------------------

/// Query-bound lookup table for fast RaBitQ `binary_dot`. Built once per query
/// from the rotated query `q̃` — then each candidate's `binary_dot` is 16 table
/// lookups + 15 additions (vs 128 branchless multiply-adds per code in the scalar
/// path). ~27× faster per code; the LUT build cost (~50µs) is negligible.
///
/// **Layout:** `tables[k * 256 + byte]` = the partial dot product contribution
/// of byte-position `k` when the packed-bits byte equals `byte`. The final
/// `sum_q` (Σ q̃) is stored at `tables[n_bytes * 256]` for the
/// `binary_dot = (2 × dot − sum_q) × inv_sqrt_d` correction.
///
/// Size: `(n_bytes × 256 + 1) × 4` bytes ≈ 16 KB for 128-dim (fits in L1).
pub struct QueryLut {
    tables: Vec<f32>,
    n_bytes: usize,
    inv_sqrt_d: f32,
    sum_q: f32,
}

impl QueryLut {
    /// Build the LUT from the rotated query `q̃`. Call once per query (or per
    /// `rabitq_rank` call), then pass to `rank_candidates_lut`.
    pub fn build(q_rotated: &[f32]) -> Self {
        let dim = q_rotated.len();
        let n_bytes = dim.div_ceil(8);
        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let sum_q: f32 = q_rotated.iter().sum();
        let mut tables = vec![0.0f32; n_bytes * 256];
        for k in 0..n_bytes {
            for byte in 0..256u32 {
                let mut partial = 0.0f32;
                for bit in 0..8 {
                    let dim_idx = k * 8 + bit;
                    if dim_idx < dim && (byte >> bit) & 1 == 1 {
                        partial += q_rotated[dim_idx];
                    }
                }
                tables[k * 256 + byte as usize] = partial;
            }
        }
        Self {
            tables,
            n_bytes,
            inv_sqrt_d,
            sum_q,
        }
    }

    /// Fast `binary_dot` via LUT lookup: 16 indexed loads + 15 additions.
    #[inline(always)]
    pub fn binary_dot(&self, bits: &[u8]) -> f32 {
        let mut dot = 0.0f32;
        for k in 0..self.n_bytes {
            dot += self.tables[k * 256 + bits[k] as usize];
        }
        (2.0 * dot - self.sum_q) * self.inv_sqrt_d
    }

    /// [`RaBitQCode::estimate_unit_ip`] by lookup; `None` for bits of another
    /// width than the query's one or two planes.
    #[inline(always)]
    fn unit_ip(&self, inv_factor: f32, bits: &[u8]) -> Option<f32> {
        dot_of_planes(bits, self.n_bytes, |plane| self.binary_dot(plane))
            .map(|dot| dot * inv_factor)
    }

    /// L2 rank score (lower = nearer). Same formula as
    /// [`RaBitQCode::l2_rank_score`] but via the LUT.
    #[inline(always)]
    pub fn l2_rank_score(&self, code: &RaBitQCode) -> f32 {
        self.l2_rank_score_parts(code.dist_to_centroid, code.inv_factor, &code.bits)
            .unwrap_or(f32::INFINITY)
    }

    /// IP rank score (lower = higher IP = nearer).
    #[inline(always)]
    pub fn ip_rank_score(&self, code: &RaBitQCode) -> f32 {
        self.ip_rank_score_parts(code.dist_to_centroid, code.inv_factor, &code.bits)
            .unwrap_or(f32::INFINITY)
    }

    /// L2 rank score directly from the packed code fields.
    ///
    /// This avoids constructing an owned [`RaBitQCode`] when a storage reader
    /// already has a validated fixed-stride `dist | inv | bits` row.
    #[inline(always)]
    pub fn l2_rank_score_parts(
        &self,
        dist_to_centroid: f32,
        inv_factor: f32,
        bits: &[u8],
    ) -> Option<f32> {
        let r = dist_to_centroid;
        self.unit_ip(inv_factor, bits)
            .map(|ip| r * r - 2.0 * r * ip)
    }

    /// Inner-product rank score directly from the packed code fields.
    #[inline(always)]
    pub fn ip_rank_score_parts(
        &self,
        dist_to_centroid: f32,
        inv_factor: f32,
        bits: &[u8],
    ) -> Option<f32> {
        Some(-dist_to_centroid * self.unit_ip(inv_factor, bits)?)
    }
}

/// LUT-accelerated `rank_candidates` — takes a pre-built [`QueryLut`] (caller
/// builds once per query, reuses across blocks).
pub fn rank_candidates_lut(
    lut: &QueryLut,
    codes: &[Option<RaBitQCode>],
    pool: usize,
) -> Vec<usize> {
    let scored: Vec<(usize, f32)> = codes
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.as_ref().map(|c| (i, lut.l2_rank_score(c))))
        .collect();
    select_top_scores(scored, pool)
}

/// LUT-accelerated `rank_candidates_ip` — takes a pre-built [`QueryLut`].
pub fn rank_candidates_ip_lut(
    lut: &QueryLut,
    codes: &[Option<RaBitQCode>],
    pool: usize,
) -> Vec<usize> {
    let scored: Vec<(usize, f32)> = codes
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.as_ref().map(|c| (i, lut.ip_rank_score(c))))
        .collect();
    select_top_scores(scored, pool)
}

/// Keep only the best `pool` scores before sorting the retained prefix.
///
/// The old ranker fully sorted every probed row even though the cascade keeps
/// only a small survivor pool (normally 1%). `select_nth_unstable_by` reduces
/// that work from `O(N log N)` to expected `O(N) + O(pool log pool)`. The row
/// ordinal is an explicit tie-breaker, preserving the old stable-sort result
/// for equal finite scores while keeping the optimized result deterministic.
fn select_top_scores(mut scored: Vec<(usize, f32)>, pool: usize) -> Vec<usize> {
    let keep = pool.min(scored.len());
    if keep == 0 {
        return Vec::new();
    }
    let compare = |a: &(usize, f32), b: &(usize, f32)| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    };
    if keep < scored.len() {
        scored.select_nth_unstable_by(keep, compare);
        scored.truncate(keep);
    }
    scored.sort_unstable_by(compare);
    scored.into_iter().map(|(i, _)| i).collect()
}

/// Convenience: encode a whole column (used by tests / the block writer).
pub fn encode_column(vectors: &[&[f32]], params: &RaBitQParams) -> Result<Vec<RaBitQCode>> {
    if params.dim == 0 {
        bail!("RaBitQ requires dim > 0");
    }
    let rotation = build_rotation(params.dim, params.seed)?;
    Ok(vectors
        .iter()
        .map(|v| encode(v, params, &rotation))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::functions::rotation::{
        RABITQ_SEED_BASE_V1, RABITQ_SEED_BASE_V2, RotationKind,
    };

    fn l2(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    /// Deterministic generic vector in [-1, 1). Shared with the reference
    /// capture of the pre-structured encoder below.
    fn synth(len: usize, s: usize) -> Vec<f32> {
        let mut z = (s as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x1234_5678);
        // 2^-53 is a power of two, so scaling by it is exact, like dividing.
        let scale = 1.0 / (1u64 << 53) as f32;
        (0..len)
            .map(|_| {
                z = z
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((z >> 11) as f32 * scale) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn rotation_is_rebuilt_from_its_seed() {
        let dim = 64;
        let seed = RABITQ_SEED_BASE_V2 ^ 12345;
        let first = build_rotation(dim, seed).expect("valid seed");
        let again = build_rotation(dim, seed).expect("valid seed");
        assert_eq!(first, again);
        assert_ne!(first, build_rotation(dim, seed ^ 1).expect("valid seed"));
        let v: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.13).sin()).collect();
        assert_eq!(
            first.apply(&v).expect("matching dim"),
            again.apply(&v).expect("matching dim")
        );
    }

    #[test]
    fn bit_packing_round_trips_signs() {
        let dim = 20;
        let params = fit_params(&[], dim, RABITQ_SEED_BASE_V2 ^ 7); // zero centroid
        let rot = build_rotation(dim, params.seed).expect("valid seed");
        let v: Vec<f32> = (0..dim)
            .map(|i| if i % 3 == 0 { 1.0 } else { -0.5 })
            .collect();
        let code = encode(&v, &params, &rot);
        assert_eq!(code.bits.len(), dim.div_ceil(8));
        // recompute expected signs from the rotated unit residual
        let unit_norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let unit: Vec<f32> = v.iter().map(|x| x / unit_norm).collect();
        let rotated = rot.apply(&unit).expect("matching dim");
        for (i, &val) in rotated.iter().enumerate() {
            let set = code.bits[i / 8] & (1u8 << (i % 8)) != 0;
            assert_eq!(set, val >= 0.0, "bit {i} sign mismatch");
        }
    }

    #[test]
    fn reusable_encode_is_byte_identical_and_rejects_bad_shapes() {
        let dim = 32;
        let seed = RABITQ_SEED_BASE_V2 ^ 73;
        let corpus = [
            (0..dim).map(|i| i as f32 * 0.25).collect::<Vec<_>>(),
            (0..dim).map(|i| (i as f32 * 0.3).sin()).collect::<Vec<_>>(),
        ];
        let refs = corpus.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let params = fit_params(&refs, dim, seed);
        let rotation = build_rotation(dim, seed).expect("valid seed");
        // Allocation-heavy reference retained in the test to pin the exact
        // arithmetic order and therefore the persisted code bytes.
        let residual = corpus[1]
            .iter()
            .zip(&params.centroid)
            .map(|(&value, &centroid)| value - centroid)
            .collect::<Vec<_>>();
        let expected_distance = residual
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        let unit = if expected_distance > 1e-12 {
            residual
                .iter()
                .map(|value| value / expected_distance)
                .collect::<Vec<_>>()
        } else {
            vec![0.0; dim]
        };
        let rotated = rotation.apply(&unit).expect("matching dim");
        let mut expected_bits = vec![0u8; dim.div_ceil(8)];
        let mut abs_sum = 0.0f32;
        for (index, &value) in rotated.iter().enumerate() {
            if value >= 0.0 {
                expected_bits[index / 8] |= 1u8 << (index % 8);
            }
            abs_sum += value.abs();
        }
        let factor = abs_sum / (dim as f32).sqrt();
        let expected_inverse = if factor > 1e-6 { 1.0 / factor } else { 0.0 };
        let mut bits = vec![0u8; dim.div_ceil(8)];
        let mut scratch = RaBitQEncodeScratch::new(dim);
        let (distance, inverse) =
            encode_into(&corpus[1], &params, &rotation, &mut bits, &mut scratch)
                .expect("valid shapes encode");
        assert_eq!(bits, expected_bits);
        assert_eq!(distance.to_bits(), expected_distance.to_bits());
        assert_eq!(inverse.to_bits(), expected_inverse.to_bits());

        assert!(
            encode_into(
                &corpus[1][..dim - 1],
                &params,
                &rotation,
                &mut bits,
                &mut scratch
            )
            .is_err()
        );
        let short_len = bits.len() - 1;
        assert!(
            encode_into(
                &corpus[1],
                &params,
                &rotation,
                &mut bits[..short_len],
                &mut scratch
            )
            .is_err()
        );
        // A rotation built for another dimension cannot encode this column.
        let foreign = build_rotation(dim * 2, seed).expect("valid seed");
        assert!(encode_into(&corpus[1], &params, &foreign, &mut bits, &mut scratch).is_err());
    }

    /// Reference codes produced by the pre-structured encoder (the dense
    /// matrix, same seeds) for the dimensions that still take the dense
    /// rotation. Every stored field must be reproduced exactly: the dense path's
    /// arithmetic is unchanged.
    #[test]
    fn dense_fallback_encodes_what_the_previous_encoder_wrote() {
        for (dim, column, s, dist_bits, inv_bits, bits_hex) in [
            (
                96usize,
                5u64,
                11usize,
                0x4094_9f55u32,
                0x3f98_faf4u32,
                "87285c3ef360b03f3dbd640a",
            ),
            (
                100,
                5,
                12,
                0x40aa_8b64,
                0x3f9a_a2b4,
                "df10a2b5d6ace2a41796be7008",
            ),
            (32, 73, 13, 0x4021_07af, 0x3fa1_16a5, "107b3f13"),
        ] {
            let vectors: Vec<Vec<f32>> = (0..8).map(|i| synth(dim, s + i)).collect();
            let seed = RABITQ_SEED_BASE_V2 ^ column;
            let refs: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
            let params = fit_params(&refs, dim, seed);
            let rotation = build_rotation(dim, seed).expect("valid seed");
            assert_eq!(rotation.kind(), RotationKind::Dense, "dim {dim}");
            let code = encode(&vectors[3], &params, &rotation);
            let expected_bits: Vec<u8> = (0..bits_hex.len() / 2)
                .map(|i| u8::from_str_radix(&bits_hex[2 * i..2 * i + 2], 16).expect("hex"))
                .collect();
            assert_eq!(code.bits, expected_bits, "dim {dim} sign bits");
            assert_eq!(
                code.dist_to_centroid.to_bits(),
                dist_bits,
                "dim {dim} distance"
            );
            assert_eq!(
                code.inv_factor.to_bits(),
                inv_bits,
                "dim {dim} inverse factor"
            );
        }
    }

    #[test]
    fn legacy_and_unknown_seeds_never_build_a_rotation() {
        assert!(build_rotation(128, RABITQ_SEED_BASE_V1 ^ 20).is_err());
        assert!(build_rotation(128, 7).is_err());
        assert!(
            build_rotation_cached(128, RABITQ_SEED_BASE_V1 ^ 20).is_err(),
            "a rejected seed must not be cached either"
        );
        let seed = RABITQ_SEED_BASE_V2 ^ 20;
        let first = build_rotation_cached(128, seed).expect("valid seed");
        let again = build_rotation_cached(128, seed).expect("valid seed");
        assert!(Arc::ptr_eq(&first, &again), "the cached handle is shared");
    }

    #[test]
    fn estimator_orders_by_similarity() {
        // A vector close to the query should score lower (nearer) than a far one.
        let dim = 64;
        let seed = RABITQ_SEED_BASE_V2 ^ 99;
        let near: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.05).sin()).collect();
        let mut far: Vec<f32> = near.clone();
        for (i, f) in far.iter_mut().enumerate() {
            *f += if i % 2 == 0 { 3.0 } else { -3.0 }; // push far away
        }
        let query = near.clone();
        let corpus = [near.as_slice(), far.as_slice()];
        let params = fit_params(&corpus, dim, seed);
        let rot = build_rotation(dim, seed).expect("valid seed");
        let q = rotate_query(&query, &params, &rot).expect("matching dim");
        let near_code = encode(&near, &params, &rot);
        let far_code = encode(&far, &params, &rot);
        assert!(
            near_code.l2_rank_score(&q) < far_code.l2_rank_score(&q),
            "near {} not < far {}",
            near_code.l2_rank_score(&q),
            far_code.l2_rank_score(&q)
        );
        // A query shorter than the column cannot be rotated.
        assert!(rotate_query(&query[..dim - 1], &params, &rot).is_err());
    }

    /// ⟨x̄, õ⟩ must stay near the √(2/π) ≈ 0.80 a random rotation gives, for
    /// both rotation kinds: it is what the stored `inv_factor` corrects.
    #[test]
    fn both_rotation_kinds_keep_the_estimator_factor_in_range() {
        for (dim, kind) in [
            (96usize, RotationKind::Dense),
            (128, RotationKind::Structured),
            (384, RotationKind::Structured),
            (768, RotationKind::Structured),
        ] {
            let seed = RABITQ_SEED_BASE_V2 ^ 20;
            let params = fit_params(&[], dim, seed);
            let rotation = build_rotation(dim, seed).expect("valid seed");
            assert_eq!(rotation.kind(), kind, "dim {dim}");
            let mut mean = 0.0f64;
            let samples = 64;
            for s in 0..samples {
                let code = encode(&synth(dim, s + 1), &params, &rotation);
                assert!(
                    code.inv_factor.is_finite() && code.inv_factor > 0.0,
                    "dim {dim}"
                );
                mean += f64::from(1.0 / code.inv_factor);
            }
            mean /= samples as f64;
            assert!(
                (0.60..=1.0).contains(&mean),
                "dim {dim} kind {kind:?}: mean ⟨x̄, õ⟩ = {mean}"
            );
        }
    }

    /// Encode → rank → exact rerank on a clustered corpus, for each rotation
    /// kind a dimension selects: rank by the binary estimator, rerank the top 3×
    /// candidates against exact L2, and check recall@10 against the exact top-10.
    #[test]
    fn rabitq_recall_at_10_with_rerank() {
        for (dim, kind) in [
            (64usize, RotationKind::Structured),
            (100, RotationKind::Dense),
            (128, RotationKind::Structured),
            (384, RotationKind::Structured),
            (768, RotationKind::Structured),
        ] {
            let n = 400usize;
            let seed = RABITQ_SEED_BASE_V2 ^ 2024;
            let gen_vec = |s: usize| -> Vec<f32> {
                let cluster = (s % 5) as f32;
                (0..dim)
                    .map(|d| {
                        let base = (cluster * 7.0 + d as f32 * 0.013).sin();
                        let jitter = (((s * 131 + d * 17) % 100) as f32 / 100.0 - 0.5) * 0.3;
                        base + jitter
                    })
                    .collect()
            };
            let corpus: Vec<Vec<f32>> = (0..n).map(gen_vec).collect();
            let query = gen_vec(3); // sits in cluster 3
            let refs: Vec<&[f32]> = corpus.iter().map(|v| v.as_slice()).collect();

            // exact top-10
            let mut exact: Vec<(usize, f32)> = corpus
                .iter()
                .enumerate()
                .map(|(i, v)| (i, l2(&query, v)))
                .collect();
            exact.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let exact_top: std::collections::HashSet<usize> =
                exact.iter().take(10).map(|(i, _)| *i).collect();

            // RaBitQ rank → top 30 candidates → rerank by exact L2 → top 10
            let params = fit_params(&refs, dim, seed);
            let rot = build_rotation(dim, seed).expect("valid seed");
            assert_eq!(rot.kind(), kind, "dim {dim}");
            let q = rotate_query(&query, &params, &rot).expect("matching dim");
            let codes: Vec<RaBitQCode> = refs.iter().map(|v| encode(v, &params, &rot)).collect();
            let mut approx: Vec<(usize, f32)> = codes
                .iter()
                .enumerate()
                .map(|(i, c)| (i, c.l2_rank_score(&q)))
                .collect();
            approx.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let mut cand: Vec<usize> = approx.iter().take(30).map(|(i, _)| *i).collect();
            cand.sort_by(|&a, &b| {
                l2(&query, &corpus[a])
                    .partial_cmp(&l2(&query, &corpus[b]))
                    .unwrap()
            });
            let got: std::collections::HashSet<usize> = cand.into_iter().take(10).collect();

            let hits = got.iter().filter(|i| exact_top.contains(i)).count();
            let recall = hits as f32 / 10.0;
            assert!(
                recall >= 0.8,
                "dim {dim} kind {kind:?}: RaBitQ recall@10 with rerank = {recall} (< 0.8)"
            );
        }
    }

    #[test]
    fn partial_selection_matches_full_stable_sort() {
        let scores = (0..10_003)
            .map(|i| {
                // Deliberate ties exercise the row-ordinal tie break.
                let score = ((i * 7919) % 257) as f32;
                (i, score)
            })
            .collect::<Vec<_>>();
        for pool in [0, 1, 17, 100, scores.len(), scores.len() + 1] {
            let mut expected = scores.clone();
            expected.sort_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            expected.truncate(pool);
            let expected = expected.into_iter().map(|(i, _)| i).collect::<Vec<_>>();
            assert_eq!(select_top_scores(scores.clone(), pool), expected);
        }
    }

    #[test]
    fn packed_field_scoring_matches_owned_code() {
        let query = (0..129)
            .map(|index| (index as f32 * 0.137).sin())
            .collect::<Vec<_>>();
        let lut = QueryLut::build(&query);
        let code = RaBitQCode {
            dist_to_centroid: 3.25,
            inv_factor: 0.875,
            bits: (0..17).map(|index| (index * 37 + 11) as u8).collect(),
        };
        assert_eq!(
            lut.l2_rank_score_parts(code.dist_to_centroid, code.inv_factor, &code.bits),
            Some(lut.l2_rank_score(&code))
        );
        assert_eq!(
            lut.ip_rank_score_parts(code.dist_to_centroid, code.inv_factor, &code.bits),
            Some(lut.ip_rank_score(&code))
        );
        assert!(
            lut.l2_rank_score_parts(code.dist_to_centroid, code.inv_factor, &code.bits[..16])
                .is_none()
        );
    }

    fn wave(seed: usize, dim: usize) -> Vec<f32> {
        (0..dim)
            .map(|i| ((i * 31 + seed * 17) as f32 * 0.713).sin() + (seed as f32 * 0.37).cos() * 0.2)
            .collect()
    }

    /// The second plane leaves the sign plane and the distance as they are, and
    /// the score read from the two planes is the four-level estimate computed
    /// from its definition.
    #[test]
    fn two_planes_score_the_four_level_estimate() {
        for dim in [64usize, 100, 128, 384] {
            let vectors: Vec<Vec<f32>> = (0..40).map(|s| wave(s, dim)).collect();
            let refs: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
            let one = fit_params(&refs, dim, RABITQ_SEED_BASE_V2 ^ 20);
            let mut two = one.clone();
            two.seed = RaBitQPlanes::Two.mark_seed(one.seed);
            let rotation = build_rotation(dim, one.seed).unwrap();
            let two_rotation = build_rotation(dim, two.seed).unwrap();
            let query = wave(99, dim);
            let q_rotated = rotate_query(&query, &two, &two_rotation).unwrap();
            let lut = QueryLut::build(&q_rotated);
            let scale = 1.0 / (dim as f32).sqrt();

            for vector in &vectors {
                let sign = encode(vector, &one, &rotation);
                let code = encode(vector, &two, &two_rotation);
                let plane_len = dim.div_ceil(8);
                assert_eq!(code.bits.len(), 2 * plane_len);
                assert_eq!(code.bits[..plane_len], sign.bits[..]);
                assert_eq!(code.dist_to_centroid, sign.dist_to_centroid);

                let residual: Vec<f32> = vector
                    .iter()
                    .zip(&one.centroid)
                    .map(|(a, b)| a - b)
                    .collect();
                let norm = residual.iter().map(|x| x * x).sum::<f32>().sqrt();
                let unit: Vec<f32> = residual.iter().map(|x| x / norm).collect();
                let rotated = rotation.apply(&unit).unwrap();
                let level = |x: f32| {
                    let size = if x.abs() >= 0.9817 * scale {
                        1.5104
                    } else {
                        0.4528
                    };
                    size * scale * if x >= 0.0 { 1.0 } else { -1.0 }
                };
                let with_query: f32 = rotated
                    .iter()
                    .zip(&q_rotated)
                    .map(|(&x, q)| level(x) * q)
                    .sum();
                let with_self: f32 = rotated.iter().map(|&x| level(x) * x).sum();
                let expected = norm * norm - 2.0 * norm * with_query / with_self;
                let tolerance = 1e-3 * (1.0 + expected.abs());
                assert!((lut.l2_rank_score(&code) - expected).abs() < tolerance);
                assert!((code.l2_rank_score(&q_rotated) - expected).abs() < tolerance);
                let ip = -norm * with_query / with_self;
                assert!((lut.ip_rank_score(&code) - ip).abs() < tolerance);
            }
        }
    }

    /// The four-level estimate is closer to the true inner product than the sign
    /// estimate, which is what the extra bytes are for.
    #[test]
    fn a_second_plane_lowers_the_estimation_error() {
        let dim = 128;
        let vectors: Vec<Vec<f32>> = (0..200).map(|s| wave(s, dim)).collect();
        let refs: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
        let query = wave(777, dim);
        let error = |planes: RaBitQPlanes| -> f32 {
            let params = fit_params(&refs, dim, planes.mark_seed(RABITQ_SEED_BASE_V2 ^ 20));
            let rotation = build_rotation(dim, params.seed).unwrap();
            let q = rotate_query(&query, &params, &rotation).unwrap();
            vectors
                .iter()
                .map(|v| {
                    let residual = v.iter().zip(&params.centroid).map(|(a, b)| a - b);
                    let centred = query.iter().zip(&params.centroid).map(|(a, b)| a - b);
                    let truth: f32 = residual.zip(centred).map(|(a, b)| a * b).sum();
                    let code = encode(v, &params, &rotation);
                    (code.dist_to_centroid * code.estimate_unit_ip(&q) - truth).powi(2)
                })
                .sum()
        };
        let (one, two) = (error(RaBitQPlanes::One), error(RaBitQPlanes::Two));
        assert!(
            two < 0.5 * one,
            "squared error: two planes {two}, one plane {one}"
        );
    }
}
