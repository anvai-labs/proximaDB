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

/// The planes of a packed code. They are told apart by length alone: a one-plane
/// code is `plane_len` bytes. `None` for any other length than one or two planes.
#[inline(always)]
fn planes_of(bits: &[u8], plane_len: usize) -> Option<(&[u8], Option<&[u8]>)> {
    if bits.len() == plane_len {
        return Some((bits, None));
    }
    let (first, second) = bits.split_at_checked(plane_len)?;
    (second.len() == plane_len).then_some((first, Some(second)))
}

/// `⟨x̄, q̃⟩` of a packed code from `dot`, the product of one plane with the query.
#[inline(always)]
fn dot_of_planes(bits: &[u8], plane_len: usize, dot: impl Fn(&[u8]) -> f32) -> Option<f32> {
    let (first, second) = planes_of(bits, plane_len)?;
    Some(match second {
        None => dot(first),
        Some(second) => LEVEL_BASE * dot(first) + LEVEL_STEP * dot(second),
    })
}

/// `‖x̄‖²` of a four-level code, the mean square of its levels. The planes agree
/// where a coordinate takes the outer level and differ where it takes the inner.
#[inline(always)]
fn four_level_norm_squared(first: &[u8], second: &[u8], inv_sqrt_d: f32) -> f32 {
    let inner: u32 = first
        .iter()
        .zip(second)
        .map(|(a, b)| (a ^ b).count_ones())
        .sum();
    let inner_share = inner as f32 * inv_sqrt_d * inv_sqrt_d;
    let (outer_level, inner_level) = (LEVEL_BASE + LEVEL_STEP, LEVEL_BASE - LEVEL_STEP);
    outer_level * outer_level * (1.0 - inner_share) + inner_level * inner_level * inner_share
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
    /// Present for a cosine ranking only: the region's terms each vector's norm
    /// is estimated from ([`QueryLut::build_cosine`]).
    cosine: Option<Box<CosineTerms>>,
}

/// What a cosine ranking needs of a region besides the query's tables. A code
/// estimates `⟨vector − centroid, v⟩` against any rotated vector `v` the way it
/// estimates it against the rotated query, so the same tables serve for the
/// centroid. `‖vector‖²` is then `‖centroid‖² + 2·⟨vector − centroid, centroid⟩
/// + ‖vector − centroid‖²`, and the last term is the distance the code stores.
struct CosineTerms {
    /// The tables of the region's rotated centroid.
    centroid: QueryLut,
    /// `⟨centroid, query⟩`.
    centroid_query: f32,
    /// `‖centroid‖²`.
    centroid_norm_squared: f32,
    /// `9 · 4 · ‖centroid‖² / (D − 1)`: what turns a code's `r² · (inv² − 1)` into
    /// the square of three standard errors of the squared norm it estimates.
    norm_error_scale: f32,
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
            cosine: None,
        }
    }

    /// [`Self::build`] for an inner-product ranking: the query rotated about the
    /// origin. `⟨vector, query⟩` is `⟨centroid, query⟩` plus
    /// `⟨vector − centroid, query⟩`, and the first term is the same for every row.
    /// Fails when the query is not of the rotation's dimension.
    pub fn build_inner_product(query: &[f32], rotation: &Rotation) -> Result<Self> {
        Ok(Self::build(&rotation.apply(query)?))
    }

    /// [`Self::build_inner_product`] for a cosine ranking, with the terms that
    /// divide the inner product by the vector's norm ([`CosineTerms`]). Fails
    /// when the query or the centroid is not of the rotation's dimension.
    pub fn build_cosine(query: &[f32], params: &RaBitQParams, rotation: &Rotation) -> Result<Self> {
        let rotated = rotation.apply(query)?;
        let centroid = rotation.apply(&params.centroid)?;
        let centroid_norm_squared: f32 = params.centroid.iter().map(|c| c * c).sum();
        let other_dims = params.dim.saturating_sub(1).max(1) as f32;
        Ok(Self {
            cosine: Some(Box::new(CosineTerms {
                centroid: Self::build(&centroid),
                centroid_query: query.iter().zip(&params.centroid).map(|(q, c)| q * c).sum(),
                centroid_norm_squared,
                norm_error_scale: 36.0 * centroid_norm_squared / other_dims,
            })),
            ..Self::build(&rotated)
        })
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

    /// IP rank score (lower = higher IP = nearer). For tables built by
    /// [`Self::build_cosine`]: the estimated cosine, negated.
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

    /// Inner-product rank score directly from the packed code fields; for tables
    /// built by [`Self::build_cosine`], the estimated cosine, negated.
    #[inline(always)]
    pub fn ip_rank_score_parts(
        &self,
        dist_to_centroid: f32,
        inv_factor: f32,
        bits: &[u8],
    ) -> Option<f32> {
        let Some(cosine) = &self.cosine else {
            return Some(-dist_to_centroid * self.unit_ip(inv_factor, bits)?);
        };
        let (first, second) = planes_of(bits, self.n_bytes)?;
        let (mut query, mut centroid) = self.binary_dot_pair(&cosine.centroid, first);
        let mut code_norm_squared = 1.0;
        if let Some(second) = second {
            let (query_step, centroid_step) = self.binary_dot_pair(&cosine.centroid, second);
            query = LEVEL_BASE * query + LEVEL_STEP * query_step;
            centroid = LEVEL_BASE * centroid + LEVEL_STEP * centroid_step;
            code_norm_squared = four_level_norm_squared(first, second, self.inv_sqrt_d);
        }
        Some(cosine.rank_score(
            dist_to_centroid,
            inv_factor,
            code_norm_squared,
            query,
            centroid,
        ))
    }

    /// [`Self::binary_dot`] of `self` and of `other` for the same code, in one
    /// pass over it. A sum of table lookups is a chain of additions in which
    /// each waits for the one before. Two tables read in four places each give
    /// eight such chains to overlap, so the pair costs less than one chain
    /// alone. The two tables must be of one dimension.
    #[inline(always)]
    fn binary_dot_pair(&self, other: &QueryLut, bits: &[u8]) -> (f32, f32) {
        debug_assert_eq!(self.n_bytes, other.n_bytes);
        let mut sums = [0.0f32; 8];
        let (groups, rest) = bits.as_chunks::<4>();
        for (group, places) in groups.iter().enumerate() {
            for (place, &byte) in places.iter().enumerate() {
                let column = (group * 4 + place) * 256;
                sums[place] += self.tables[column + byte as usize];
                sums[place + 4] += other.tables[column + byte as usize];
            }
        }
        for (place, &byte) in rest.iter().enumerate() {
            let column = (groups.len() * 4 + place) * 256;
            sums[place] += self.tables[column + byte as usize];
            sums[place + 4] += other.tables[column + byte as usize];
        }
        (
            (2.0 * (sums[0] + sums[1] + sums[2] + sums[3]) - self.sum_q) * self.inv_sqrt_d,
            (2.0 * (sums[4] + sums[5] + sums[6] + sums[7]) - other.sum_q) * other.inv_sqrt_d,
        )
    }
}

impl CosineTerms {
    /// The cosine a code estimates, negated: a negative score is a positive
    /// cosine. `query_dot` and `centroid_dot` are the code's dots with the
    /// rotated query and centroid.
    ///
    /// The squared norm is itself an estimate. For a vector shorter than the
    /// centroid its error is a large share of it: divided by the estimate alone,
    /// the rows whose error happens to be negative score above any cosine and
    /// take the places of neighbours. So the norm used is the estimate and three
    /// standard errors of it, added in quadrature: next to nothing for a vector
    /// of ordinary length, and all of it for one the code cannot measure. A
    /// code estimates `⟨residual_unit, v⟩` with standard error
    /// `‖v‖ · √((1/cos² − 1) / (D − 1))` (the RaBitQ bound), `cos` being that of
    /// the unit residual and the code: `1/cos²` is `inv_factor²` times the code's
    /// squared norm, which is 1 for a sign code.
    #[inline(always)]
    fn rank_score(
        &self,
        dist_to_centroid: f32,
        inv_factor: f32,
        code_norm_squared: f32,
        query_dot: f32,
        centroid_dot: f32,
    ) -> f32 {
        let scale = dist_to_centroid * inv_factor;
        let residual_squared = dist_to_centroid * dist_to_centroid;
        let estimated = self.centroid_norm_squared + residual_squared + 2.0 * scale * centroid_dot;
        // In f64: these are fourth powers of a length, which leave the range of an f32.
        let error_squared = f64::from(self.norm_error_scale)
            * f64::from(residual_squared)
            * f64::from((inv_factor * inv_factor * code_norm_squared - 1.0).max(0.0));
        let estimated = f64::from(estimated.max(0.0));
        let norm_squared = (estimated * estimated + error_squared).sqrt() as f32;
        // Only a zero vector about a zero centroid is left without a length.
        if norm_squared <= 0.0 {
            return 0.0;
        }
        -(self.centroid_query + scale * query_dot) / norm_squared.sqrt()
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

/// [`rank_candidates_lut`] by inner product or cosine, whichever the tables were
/// built for ([`QueryLut::build_inner_product`], [`QueryLut::build_cosine`]).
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
        let code = RaBitQCode {
            dist_to_centroid: 3.25,
            inv_factor: 0.875,
            bits: (0..17).map(|index| (index * 37 + 11) as u8).collect(),
        };
        let mut luts = vec![QueryLut::build(&query)];
        // A zero centroid leaves the cosine tables the inner product over the
        // stored distance, and both score the same packed row either way.
        let params = fit_params(&[], 129, RABITQ_SEED_BASE_V2 ^ 5);
        let rotation = build_rotation(129, params.seed).expect("valid seed");
        luts.push(QueryLut::build_cosine(&query, &params, &rotation).expect("matching dim"));
        luts.push(QueryLut::build_inner_product(&query, &rotation).expect("matching dim"));
        for lut in &luts {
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
            assert!(
                lut.ip_rank_score_parts(code.dist_to_centroid, code.inv_factor, &code.bits[..16])
                    .is_none()
            );
        }
    }

    /// Unit vectors with a common direction and a private one of 0.65 times its
    /// length: the mean is 0.84 long, as InstructorXL embeddings of arXiv
    /// abstracts measure.
    struct SharedDirection {
        params: RaBitQParams,
        rotation: Rotation,
        base: Vec<Vec<f32>>,
        queries: Vec<Vec<f32>>,
        codes: Vec<RaBitQCode>,
    }

    impl SharedDirection {
        /// `n - queries` rows and `queries` held-out queries; `length` scales a row
        /// after it was normalised.
        fn new(dim: usize, n: usize, queries: usize, length: impl Fn(usize) -> f32) -> Self {
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let row = |s: usize| -> Vec<f32> {
                let shared = synth(dim, usize::MAX - 5);
                let private = synth(dim, s);
                let (shared_norm, private_norm) = (norm(&shared), norm(&private));
                let unit: Vec<f32> = (0..dim)
                    .map(|d| shared[d] / shared_norm + 0.65 * private[d] / private_norm)
                    .collect();
                let unit_norm = norm(&unit);
                unit.iter().map(|x| length(s) * x / unit_norm).collect()
            };
            let base: Vec<Vec<f32>> = (0..n - queries).map(row).collect();
            let queries: Vec<Vec<f32>> = (n - queries..n).map(row).collect();
            let refs: Vec<&[f32]> = base.iter().map(Vec::as_slice).collect();
            let seed = RABITQ_SEED_BASE_V2 ^ 91;
            let params = fit_params(&refs, dim, seed);
            let rotation = build_rotation(dim, seed).expect("valid seed");
            let codes = refs.iter().map(|r| encode(r, &params, &rotation)).collect();
            Self {
                params,
                rotation,
                base,
                queries,
                codes,
            }
        }

        /// Mean recall@10 of the 100 rows `tables` keeps for each query,
        /// against the exact top ten under `similarity` (higher = nearer).
        fn recall(
            &self,
            tables: impl Fn(&Self, &[f32]) -> QueryLut,
            similarity: impl Fn(&[f32], &[f32]) -> f32,
        ) -> f32 {
            let mut kept = 0usize;
            for query in &self.queries {
                let mut exact: Vec<(usize, f32)> = self
                    .base
                    .iter()
                    .map(|row| similarity(row, query))
                    .enumerate()
                    .collect();
                exact.sort_by(|a, b| b.1.total_cmp(&a.1));
                let truth: std::collections::HashSet<usize> =
                    exact.into_iter().take(10).map(|(row, _)| row).collect();
                let lut = tables(self, query);
                let mut shortlist: Vec<(usize, f32)> = self
                    .codes
                    .iter()
                    .map(|code| lut.ip_rank_score(code))
                    .enumerate()
                    .collect();
                shortlist.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                kept += shortlist
                    .into_iter()
                    .take(100)
                    .filter(|(row, _)| truth.contains(row))
                    .count();
            }
            kept as f32 / (10 * self.queries.len()) as f32
        }

        fn cosine_tables(&self, query: &[f32]) -> QueryLut {
            QueryLut::build_cosine(query, &self.params, &self.rotation).expect("matching dim")
        }

        fn inner_product_tables(&self, query: &[f32]) -> QueryLut {
            QueryLut::build_inner_product(query, &self.rotation).expect("matching dim")
        }

        /// The control: tables of the centred query, which the L2 ranking uses.
        fn centred_tables(&self, query: &[f32]) -> QueryLut {
            let rotated = rotate_query(query, &self.params, &self.rotation);
            QueryLut::build(&rotated.expect("matching dim"))
        }

        fn cosine(a: &[f32], b: &[f32]) -> f32 {
            Self::dot(a, b) / (Self::dot(a, a).sqrt() * Self::dot(b, b).sqrt())
        }

        fn dot(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
        }
    }

    /// The cosine tables on unit vectors: 0.83 of the neighbours in a shortlist
    /// of 100 in 3,000, where tables built from the centred query keep 0.67.
    #[test]
    fn cosine_tables_keep_the_neighbours_of_a_corpus_that_shares_a_direction() {
        let corpus = SharedDirection::new(128, 3_000, 30, |_| 1.0);
        let metric = corpus.recall(SharedDirection::cosine_tables, SharedDirection::cosine);
        // Control: tables built from the centred query rank two residuals
        // against each other, which leaves out what `⟨vector, centroid⟩` moves.
        let residual = corpus.recall(SharedDirection::centred_tables, SharedDirection::cosine);
        eprintln!("cosine tables {metric:.3}, centred tables {residual:.3}");
        assert!(metric >= 0.76, "cosine tables: recall@10 {metric:.3}");
        assert!(
            residual < metric - 0.05,
            "centred tables: recall@10 {residual:.3}; cosine tables {metric:.3}"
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

    /// A two-plane cosine is the four-level estimate over the norm the same code
    /// estimates, computed here from the definitions. The error of that norm
    /// takes the cosine between the unit residual and the four-level code.
    #[test]
    fn two_planes_score_the_cosine_by_its_definition() {
        for dim in [64usize, 100, 768] {
            // Every other row is short: there the error is a large share of the norm.
            let corpus = SharedDirection::new(dim, 41, 1, |row| [1.0, 0.2][row % 2]);
            let (rows, query) = (&corpus.base, &corpus.queries[0]);
            let mut params = corpus.params.clone();
            params.seed = RaBitQPlanes::Two.mark_seed(params.seed);
            let rotation = &corpus.rotation;
            let lut = QueryLut::build_cosine(query, &params, rotation).unwrap();
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            let rotated_query = rotation.apply(query).unwrap();
            let rotated_centroid = rotation.apply(&params.centroid).unwrap();
            let centroid_squared = dot(&params.centroid, &params.centroid);
            let scale = 1.0 / (dim as f32).sqrt();
            for row in rows {
                let residual: Vec<f32> = row
                    .iter()
                    .zip(&params.centroid)
                    .map(|(a, b)| a - b)
                    .collect();
                let r = dot(&residual, &residual).sqrt();
                let unit: Vec<f32> = residual.iter().map(|x| x / r).collect();
                let unit = rotation.apply(&unit).unwrap();
                let levels: Vec<f32> = unit
                    .iter()
                    .map(|x| {
                        let outer = x.abs() >= 0.9817 * scale;
                        x.signum() * scale * if outer { 1.5104 } else { 0.4528 }
                    })
                    .collect();
                let with_self = dot(&levels, &unit);
                let along = |v: &[f32]| r * dot(&levels, v) / with_self;
                let norm_squared = centroid_squared + r * r + 2.0 * along(&rotated_centroid);
                let cos_squared = with_self * with_self / dot(&levels, &levels);
                let error = 6.0 * r * (centroid_squared * (1.0 / cos_squared - 1.0)).sqrt()
                    / ((dim - 1) as f32).sqrt();
                let norm = norm_squared.max(0.0).hypot(error).sqrt();
                let expected = -(dot(&params.centroid, query) + along(&rotated_query)) / norm;
                let score = lut.ip_rank_score(&encode(row, &params, rotation));
                assert!(
                    (score - expected).abs() < 1e-3 * (1.0 + expected.abs()),
                    "dim {dim}: {score}, by definition {expected}"
                );
            }
        }
    }

    /// On a corpus that shares a direction the second plane adds to what the
    /// metric's tables keep, for cosine and for inner product.
    #[test]
    fn two_planes_keep_more_neighbours_of_a_corpus_that_shares_a_direction() {
        let lengths = |row: usize| ((row % 5) as f32 / 2.0 - 1.0).exp2();
        for (name, unit, tables, similarity) in [
            (
                "cosine",
                true,
                SharedDirection::cosine_tables as fn(&SharedDirection, &[f32]) -> QueryLut,
                SharedDirection::cosine as fn(&[f32], &[f32]) -> f32,
            ),
            (
                "inner product",
                false,
                SharedDirection::inner_product_tables,
                SharedDirection::dot,
            ),
        ] {
            let mut corpus =
                SharedDirection::new(128, 3_000, 30, |row| if unit { 1.0 } else { lengths(row) });
            let one = corpus.recall(tables, similarity);
            corpus.params.seed = RaBitQPlanes::Two.mark_seed(corpus.params.seed);
            corpus.codes = corpus
                .base
                .iter()
                .map(|row| encode(row, &corpus.params, &corpus.rotation))
                .collect();
            let two = corpus.recall(tables, similarity);
            eprintln!("{name}: one plane {one:.3}, two planes {two:.3}");
            assert!(two > one + 0.05, "{name}: one {one:.3}, two {two:.3}");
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

    #[test]
    fn cosine_tables_hold_when_vector_lengths_differ_fourfold() {
        let corpus =
            SharedDirection::new(128, 3_000, 30, |row| ((row % 5) as f32 / 2.0 - 1.0).exp2());
        let cosine = corpus.recall(SharedDirection::cosine_tables, SharedDirection::cosine);
        let residual = corpus.recall(SharedDirection::centred_tables, SharedDirection::cosine);
        eprintln!("lengths 0.5 to 2: cosine tables {cosine:.3}, centred tables {residual:.3}");
        assert!(
            cosine >= 0.55,
            "cosine tables on lengths 0.5 to 2: {cosine:.3}"
        );
    }

    #[test]
    fn inner_product_tables_follow_the_inner_product() {
        let corpus =
            SharedDirection::new(128, 3_000, 30, |row| ((row % 5) as f32 / 2.0 - 1.0).exp2());
        let metric = corpus.recall(SharedDirection::inner_product_tables, SharedDirection::dot);
        let residual = corpus.recall(SharedDirection::centred_tables, SharedDirection::dot);
        eprintln!("inner-product tables {metric:.3}, centred tables {residual:.3}");
        assert!(
            metric >= 0.60,
            "inner-product tables: recall@10 {metric:.3}"
        );
        assert!(residual < 0.50, "centred tables: recall@10 {residual:.3}");
    }

    /// The one-pass pair is the two single dots, whatever remainder the code's
    /// byte length leaves after its groups of four.
    #[test]
    fn the_one_pass_pair_is_the_two_single_dots_for_every_code_length() {
        for dim in [8usize, 16, 24, 32, 40, 100, 129, 1_000] {
            let first = QueryLut::build(&synth(dim, 1));
            let second = QueryLut::build(&synth(dim, 2));
            let bits: Vec<u8> = (0..dim.div_ceil(8)).map(|i| (i * 37 + 11) as u8).collect();
            let (a, b) = first.binary_dot_pair(&second, &bits);
            let (one, two) = (first.binary_dot(&bits), second.binary_dot(&bits));
            assert!((a - one).abs() < 1e-4, "dim {dim}: first {a}, alone {one}");
            assert!((b - two).abs() < 1e-4, "dim {dim}: second {b}, alone {two}");
        }
    }

    /// Rows much shorter than the rest have a squared norm the code estimates
    /// badly. They must not displace the neighbours of ordinary rows. A tenth of
    /// the length is below the error of the estimate; three tenths, in 768
    /// dimensions, is just above it, where a floor under the estimate alone lets
    /// them fill the shortlist.
    #[test]
    fn short_rows_do_not_displace_the_neighbours_of_the_others() {
        short_rows_leave_the_others_alone(128, 20, 0.1, 0.72);
        short_rows_leave_the_others_alone(768, 5, 0.3, 0.72);
    }

    /// One row in `every` is `length` long; recall is over the other rows.
    fn short_rows_leave_the_others_alone(dim: usize, every: usize, length: f32, bar: f32) {
        let corpus =
            SharedDirection::new(
                dim,
                3_000,
                27,
                |row| {
                    if row % every == 2 { length } else { 1.0 }
                },
            );
        // The ten nearest among the ordinary rows only.
        let ordinary = |a: &[f32], b: &[f32]| {
            let length = SharedDirection::dot(a, a).sqrt();
            if length < 0.5 {
                -1.0
            } else {
                SharedDirection::cosine(a, b)
            }
        };
        let cosine = corpus.recall(SharedDirection::cosine_tables, ordinary);
        let centred = corpus.recall(SharedDirection::centred_tables, ordinary);
        let case = format!("{dim} dimensions, one row in {every} at {length}");
        eprintln!("{case}: cosine tables {cosine:.3}, centred tables {centred:.3}");
        assert!(cosine >= bar, "{case}: cosine tables {cosine:.3}");
        assert!(
            cosine > centred,
            "{case}: {cosine:.3}, centred {centred:.3}"
        );
    }

    #[test]
    fn a_vector_of_no_length_never_ranks_as_a_neighbour() {
        let corpus = SharedDirection::new(64, 500, 1, |_| 1.0);
        let lut = corpus.cosine_tables(&corpus.base[0]);
        let nearest = lut.ip_rank_score(&corpus.codes[0]);
        for length in [0.0f32, 1e-6, 1e-3] {
            let row: Vec<f32> = corpus.base[0].iter().map(|x| x * length).collect();
            let score = lut.ip_rank_score(&encode(&row, &corpus.params, &corpus.rotation));
            assert!(
                score.abs() < 0.5 * nearest.abs(),
                "length {length}: {score}, nearest {nearest}"
            );
        }
        // No centroid and no length: nothing to divide by.
        let origin = fit_params(&[], 64, corpus.params.seed);
        let lut = QueryLut::build_cosine(&corpus.base[0], &origin, &corpus.rotation).expect("dim");
        assert_eq!(
            lut.ip_rank_score(&encode(&[0.0; 64], &origin, &corpus.rotation)),
            0.0
        );
    }

    /// A cosine does not depend on the unit of length, nor may its estimate: the
    /// error of a squared norm grows with the fourth power of the length.
    #[test]
    fn cosine_scores_do_not_depend_on_the_scale_of_the_vectors() {
        let scores = |length: f32| -> Vec<f32> {
            let corpus = SharedDirection::new(64, 200, 1, |_| length);
            let lut = corpus.cosine_tables(&corpus.base[0]);
            // The query is as long as the rows; a cosine is over its length too.
            let score = |code| lut.ip_rank_score(code) / length;
            corpus.codes.iter().map(score).collect()
        };
        let unit = scores(1.0);
        for length in [1e-6f32, 1e6, 1e12] {
            for (row, (scaled, unit)) in scores(length).into_iter().zip(&unit).enumerate() {
                assert!(
                    (scaled - unit).abs() < 1e-3,
                    "length {length:e}, row {row}: {scaled} against {unit}"
                );
            }
        }
    }

    #[test]
    fn ranking_tables_refuse_a_query_of_another_dimension() {
        let corpus = SharedDirection::new(64, 64, 1, |_| 1.0);
        let short = &corpus.base[0][..63];
        assert!(QueryLut::build_cosine(short, &corpus.params, &corpus.rotation).is_err());
        assert!(QueryLut::build_inner_product(short, &corpus.rotation).is_err());
    }
}
