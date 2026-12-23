// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Orthogonal rotations for sign-quantized (RaBitQ-style) vector codes.
//!
//! A sign code is taken after an orthonormal rotation `R`, so quantization
//! error does not depend on the embedding's own basis. Two kinds exist:
//!
//! * **Structured** — a two-layer randomized Walsh–Hadamard transform,
//!   `R = W₂ · D₂ · W₁ · D₁`. `W₁` is a block-diagonal normalized Hadamard
//!   transform; `W₂` is the same transform over a seeded random permutation of
//!   the coordinates, so every output depends on every input; `D₁` and `D₂` are
//!   seeded random sign diagonals. Applying it costs `O(dim · log block)` and
//!   its state is `O(dim)`, against `O(dim²)` per apply for a dense matrix. The
//!   block size is the largest power-of-two divisor of the dimension, so 384-,
//!   768- and 1536-d embeddings need no padding (padding each to a power of two
//!   would add a third to every code).
//! * **Dense** — the original seeded Gaussian + Gram–Schmidt matrix, unchanged,
//!   for dimensions whose largest power-of-two divisor is below
//!   [`MIN_STRUCTURED_BLOCK`] (96-d, 100-d, …).
//!
//! # Seed base
//!
//! A stored seed is `base ^ column_id`, and the base says which rotation wrote
//! the codes: [`RABITQ_SEED_BASE_V2`] selects the rotation above;
//! [`RABITQ_SEED_BASE_V1`] is the dense rotation that preceded it. This build
//! rejects a v1 (or unrecognised) seed instead of ranking codes with a rotation
//! they were not written with — see [`validate_seed`].
//!
//! [`RABITQ_TWO_PLANE_BIT`] in the seed says that every row holds a second bit
//! plane. It does not change the rotation: a vector's sign bits are the same
//! with and without the second plane.

use anyhow::{Result, bail};

/// Seed base of every RaBitQ code written before the structured rotation
/// existed. That rotation was the dense Gaussian matrix, which this build no
/// longer applies: a stored seed with this base is rejected (see
/// [`validate_seed`]) so the codes are re-ingested instead of being ranked with
/// a rotation they were not written with.
pub const RABITQ_SEED_BASE_V1: u64 = 0x9E37_79B9_7F4A_7C15;

/// Seed base of every RaBitQ code this build writes. It differs from
/// [`RABITQ_SEED_BASE_V1`] in bit 63 only, so the base stays recognisable in a
/// stored `base ^ column_id` seed (column ids are non-negative `i32`).
pub const RABITQ_SEED_BASE_V2: u64 = RABITQ_SEED_BASE_V1 ^ (1u64 << 63);

/// Set in a stored seed whose codes hold two bit planes per row. It lies outside
/// the 32 bits a column id occupies, and a reader that does not know it finds no
/// known base in the seed and rejects the codes instead of misreading the rows.
pub const RABITQ_TWO_PLANE_BIT: u64 = 1 << 62;

/// The part of a stored seed that selects the rotation.
fn rotation_seed(seed: u64) -> u64 {
    seed & !RABITQ_TWO_PLANE_BIT
}

/// Smallest Hadamard block that replaces the dense matrix. Below it (96-d,
/// 100-d, …) the dense rotation is kept and those dimensions encode as before.
pub const MIN_STRUCTURED_BLOCK: usize = 64;

/// Hadamard layers in the structured rotation: one over physical blocks, then
/// one over a seeded coordinate permutation, so every output depends on every
/// input.
const STRUCTURED_LAYERS: usize = 2;

/// Domain separators: one stored seed drives different streams for the dense
/// matrix and for the structured layers.
const DENSE_DOMAIN: u64 = 0xA5A5_5A5A_DEAD_BEEF;
const STRUCTURED_DOMAIN: u64 = 0x51ED_2701_A3C9_11F5;

/// SplitMix64 — a tiny, dependency-free deterministic PRNG so a rotation is
/// reproducible from its seed on both encode and decode.
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform f64 in [0, 1).
    fn next_f64(&mut self) -> f64 {
        // top 53 bits → [0,1)
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal via Box–Muller.
    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

/// The start of every message that says a segment's codes were written by a
/// rotation this build does not apply. A reader that holds only the text of an
/// error — one that crossed a task boundary as a string — recognises it with
/// [`is_reingest_required`]; a reader that holds the error itself downcasts to
/// [`UnsupportedRotationSeed`].
pub const REINGEST_REQUIRED: &str = "re-ingest required;";

/// Whether an error's text says the data must be re-ingested before it can be
/// ranked: see [`REINGEST_REQUIRED`].
pub fn is_reingest_required(message: &str) -> bool {
    message.contains(REINGEST_REQUIRED)
}

/// A stored RaBitQ seed this build cannot rank with. A condition of the data,
/// not of the read that found it: no fallback ranks such a segment, and none
/// may drop it quietly, so a search returns it to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedRotationSeed {
    pub seed: u64,
}

impl UnsupportedRotationSeed {
    /// The seed carries the base of the codes written before the structured
    /// rotation (the dense matrix this build no longer applies).
    pub fn is_legacy(&self) -> bool {
        carries_base(self.seed, RABITQ_SEED_BASE_V1)
    }
}

impl std::fmt::Display for UnsupportedRotationSeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{REINGEST_REQUIRED} ")?;
        if self.is_legacy() {
            write!(
                f,
                "RaBitQ seed {:#018x} carries the legacy seed base: the segment was written \
                 with the dense rotation this build no longer applies, so ranking it would return \
                 wrong neighbours; re-ingest the collection to rewrite its codes",
                self.seed
            )
        } else {
            write!(
                f,
                "RaBitQ seed {:#018x} carries no known seed base; re-ingest the collection so its \
                 codes are rewritten with a recognized rotation",
                self.seed
            )
        }
    }
}

impl std::error::Error for UnsupportedRotationSeed {}

/// A column id is a non-negative `i32`, so it occupies only the low 32 bits of
/// a stored seed; the high 32 bits name the base.
fn carries_base(seed: u64, base: u64) -> bool {
    (seed ^ base) >> 32 == 0
}

/// Accept a stored RaBitQ seed, or fail closed with a re-ingest instruction.
///
/// The seed base is the only marker separating codes written by the structured
/// rotation from older ones, so this check is what stops an older segment from
/// being ranked with the wrong rotation (which would silently return wrong
/// neighbours). Every reader must reach a rotation through
/// [`Rotation::build`] or this function before ranking stored codes.
pub fn validate_seed(seed: u64) -> Result<(), UnsupportedRotationSeed> {
    if carries_base(rotation_seed(seed), RABITQ_SEED_BASE_V2) {
        return Ok(());
    }
    Err(UnsupportedRotationSeed { seed })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationKind {
    /// Seeded dense Gaussian + Gram–Schmidt matrix: `O(dim²)` per apply.
    Dense,
    /// Two-layer randomized Walsh–Hadamard transform: `O(dim · log block)` per
    /// apply.
    Structured,
}

/// Largest power of two that divides `dim` (0 when `dim` is 0).
pub fn hadamard_block(dim: usize) -> usize {
    if dim == 0 {
        0
    } else {
        1 << dim.trailing_zeros()
    }
}

/// The rotation kind a dimension selects once its seed is accepted.
pub fn kind_for_dim(dim: usize) -> RotationKind {
    if hadamard_block(dim) >= MIN_STRUCTURED_BLOCK {
        RotationKind::Structured
    } else {
        RotationKind::Dense
    }
}

/// An orthonormal rotation, rebuilt from `(dim, seed)` and never persisted.
#[derive(Debug, Clone, PartialEq)]
pub struct Rotation {
    dim: usize,
    inner: RotationInner,
}

#[derive(Debug, Clone, PartialEq)]
enum RotationInner {
    Dense(DenseRotation),
    Structured(StructuredRotation),
}

impl Rotation {
    /// Build the rotation a stored seed selects.
    ///
    /// Fails closed — with a re-ingest instruction — for the pre-structured
    /// seed base and for a seed carrying no known base, so codes are never
    /// ranked with a rotation they were not written with.
    pub fn build(dim: usize, seed: u64) -> Result<Self> {
        if dim == 0 {
            bail!("RaBitQ rotation requires dim > 0");
        }
        if dim > u32::MAX as usize {
            bail!("RaBitQ rotation dim {dim} exceeds the u32 segment dimension");
        }
        validate_seed(seed)?;
        let seed = rotation_seed(seed);
        Ok(match kind_for_dim(dim) {
            RotationKind::Dense => Self {
                dim,
                inner: RotationInner::Dense(DenseRotation::build(dim, seed)),
            },
            RotationKind::Structured => Self {
                dim,
                inner: RotationInner::Structured(StructuredRotation::build(dim, seed)),
            },
        })
    }

    /// The dimension this rotation applies to.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Which rotation the dimension selected.
    pub fn kind(&self) -> RotationKind {
        match &self.inner {
            RotationInner::Dense(_) => RotationKind::Dense,
            RotationInner::Structured(_) => RotationKind::Structured,
        }
    }

    /// `out = R · v`, reusing `out`'s allocation.
    pub fn apply_into(&self, v: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.check_input(v)?;
        match &self.inner {
            RotationInner::Dense(dense) => dense.apply_into(self.dim, v, out),
            RotationInner::Structured(structured) => structured.apply_into(v, out),
        }
        Ok(())
    }

    /// `R · v`.
    pub fn apply(&self, v: &[f32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.apply_into(v, &mut out)?;
        Ok(out)
    }

    /// `out = Rᵀ · v`, reusing `out`'s allocation.
    pub fn apply_transpose_into(&self, v: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.check_input(v)?;
        match &self.inner {
            RotationInner::Dense(dense) => dense.apply_transpose_into(self.dim, v, out),
            RotationInner::Structured(structured) => structured.apply_transpose_into(v, out),
        }
        Ok(())
    }

    /// `Rᵀ · v`.
    pub fn apply_transpose(&self, v: &[f32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.apply_transpose_into(v, &mut out)?;
        Ok(out)
    }

    fn check_input(&self, v: &[f32]) -> Result<()> {
        if v.len() != self.dim {
            bail!(
                "RaBitQ rotation dimension mismatch: vector {}, rotation {}",
                v.len(),
                self.dim
            );
        }
        Ok(())
    }
}

/// Seeded Gaussian + Gram–Schmidt rotation matrix (row-major `dim × dim`).
#[derive(Debug, Clone, PartialEq)]
struct DenseRotation {
    matrix: Vec<f32>,
}

impl DenseRotation {
    /// Build a `dim × dim` orthonormal rotation matrix from `seed` via a
    /// seeded Gaussian matrix + modified Gram–Schmidt. Deterministic: the same
    /// `(dim, seed)` always yields the same matrix, so decode regenerates it.
    fn build(dim: usize, seed: u64) -> Self {
        let mut rng = SplitMix64(seed ^ DENSE_DOMAIN);
        let mut rows: Vec<Vec<f32>> = (0..dim)
            .map(|_| (0..dim).map(|_| rng.next_gaussian()).collect())
            .collect();
        // Modified Gram–Schmidt orthonormalization.
        for i in 0..dim {
            for j in 0..i {
                let dot: f32 = (0..dim).map(|k| rows[i][k] * rows[j][k]).sum();
                for k in 0..dim {
                    rows[i][k] -= dot * rows[j][k];
                }
            }
            let norm: f32 = rows[i].iter().map(|v| v * v).sum::<f32>().sqrt();
            let inv = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
            for k in 0..dim {
                rows[i][k] *= inv;
            }
        }
        // Flatten to row-major contiguous for cache-friendly apply.
        Self {
            matrix: rows.into_iter().flatten().collect(),
        }
    }

    fn apply_into(&self, dim: usize, v: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend(
            self.matrix
                .chunks(dim)
                .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum::<f32>()),
        );
    }

    fn apply_transpose_into(&self, dim: usize, v: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.resize(dim, 0.0f32);
        for (i, &vi) in v.iter().enumerate() {
            // row i of P contributes vi to every output column (Pᵀ column i = P row i).
            let row = &self.matrix[i * dim..(i + 1) * dim];
            for (o, &r) in out.iter_mut().zip(row) {
                *o += vi * r;
            }
        }
    }
}

/// Two-layer randomized block Walsh–Hadamard transform.
#[derive(Debug, Clone, PartialEq)]
struct StructuredRotation {
    /// Power-of-two block size; `dim` is a multiple of it.
    block: usize,
    inv_sqrt_block: f32,
    layers: Vec<SignHadamardLayer>,
}

/// One `W · D` factor of the structured rotation.
#[derive(Debug, Clone, PartialEq)]
struct SignHadamardLayer {
    /// Random ±1 diagonal applied before this layer's transform.
    signs: Vec<f32>,
    /// Coordinate order of this layer's Hadamard blocks: logical element `i` of
    /// block `J` lives at physical slot `order[J · block + i]`. `None` for the
    /// first layer, whose blocks are the physical contiguous ones.
    order: Option<Vec<u32>>,
}

impl StructuredRotation {
    fn build(dim: usize, seed: u64) -> Self {
        let block = hadamard_block(dim);
        let mut rng = SplitMix64(seed ^ STRUCTURED_DOMAIN);
        let layers = (0..STRUCTURED_LAYERS)
            .map(|layer| SignHadamardLayer {
                signs: (0..dim)
                    .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                    .collect(),
                order: (layer > 0).then(|| random_order(dim, &mut rng)),
            })
            .collect();
        Self {
            block,
            inv_sqrt_block: 1.0 / (block as f32).sqrt(),
            layers,
        }
    }

    fn apply_into(&self, v: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(v);
        self.transform(out);
    }

    fn apply_transpose_into(&self, v: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(v);
        self.transform_transpose(out);
    }

    /// `W_L · D_L · … · W₁ · D₁`, in place.
    fn transform(&self, buf: &mut [f32]) {
        for layer in &self.layers {
            for (x, &sign) in buf.iter_mut().zip(&layer.signs) {
                *x *= sign;
            }
            self.hadamard(buf, layer.order.as_deref());
        }
    }

    /// The transpose runs the same layers in reverse: every factor is symmetric.
    fn transform_transpose(&self, buf: &mut [f32]) {
        for layer in self.layers.iter().rev() {
            self.hadamard(buf, layer.order.as_deref());
            for (x, &sign) in buf.iter_mut().zip(&layer.signs) {
                *x *= sign;
            }
        }
    }

    /// Block-diagonal normalized Hadamard transform. `Some(order)` takes the
    /// blocks over `order` instead of over physical contiguous coordinates.
    fn hadamard(&self, buf: &mut [f32], order: Option<&[u32]>) {
        match order {
            None => {
                for chunk in buf.chunks_mut(self.block) {
                    walsh_hadamard(chunk, None);
                    for x in chunk.iter_mut() {
                        *x *= self.inv_sqrt_block;
                    }
                }
            }
            Some(order) => {
                for block in order.chunks(self.block) {
                    walsh_hadamard(buf, Some(block));
                    for &position in block {
                        buf[position as usize] *= self.inv_sqrt_block;
                    }
                }
            }
        }
    }
}

/// Uniform Fisher–Yates permutation of `0..dim`.
fn random_order(dim: usize, rng: &mut SplitMix64) -> Vec<u32> {
    let mut order: Vec<u32> = (0..dim as u32).collect();
    for i in (1..dim).rev() {
        let bound = i as u64 + 1;
        let j = (rng.next_u64() % bound) as usize;
        order.swap(i, j);
    }
    order
}

/// One Hadamard butterfly over two positions of `buf`:
/// `(buf[a], buf[b]) ← (buf[a] + buf[b], buf[a] − buf[b])`.
#[inline(always)]
fn butterfly(buf: &mut [f32], a: usize, b: usize) {
    let x = buf[a];
    let y = buf[b];
    buf[a] = x + y;
    buf[b] = x - y;
}

/// Unnormalized Walsh–Hadamard transform over each logical block. With
/// `order`, logical element `i` of a block is the physical slot `order[i]`, so
/// the same transform runs over a permuted coordinate set without moving data.
/// Every block length must be a power of two.
#[inline]
fn walsh_hadamard(buf: &mut [f32], order: Option<&[u32]>) {
    let n = match order {
        Some(order) => order.len(),
        None => buf.len(),
    };
    let at = |i: usize| match order {
        Some(order) => order[i] as usize,
        None => i,
    };
    let mut h = 1;
    while h < n {
        let mut base = 0;
        while base < n {
            for j in base..base + h {
                butterfly(buf, at(j), at(j + h));
            }
            base += 2 * h;
        }
        h *= 2;
    }
}

/// In-place unnormalized Walsh–Hadamard transform. `a.len()` must be a power of
/// two, or zero (an empty slice is left alone); callers that keep magnitudes
/// multiply by `1/√n` afterwards.
pub fn walsh_hadamard_in_place(a: &mut [f32]) {
    if a.is_empty() {
        return;
    }
    debug_assert!(a.len().is_power_of_two());
    walsh_hadamard(a, None);
}

/// Deterministic ±1 sign vector of length `n` (the `D` of a randomized Hadamard
/// rotation `H·D`). Pure splitmix64 over `(seed, i)` — no RNG crate — so the
/// rotation is byte-for-byte stable across builds and restarts.
pub fn sign_vector(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            if z & 1 == 0 { 1.0 } else { -1.0 }
        })
        .collect()
}

/// Rotate the residual `vector - centroid` by the padded single-layer randomized
/// Hadamard transform `H·D`: zero-pads to `signs.len()`, applies the sign
/// vector, then the unnormalized Walsh–Hadamard transform. The caller
/// sign-quantizes the result, so no `1/√n` factor is applied. `vector` and
/// `centroid` are the unpadded `dim`-length vectors.
pub fn rotate_residual_padded(vector: &[f32], centroid: &[f32], signs: &[f32]) -> Vec<f32> {
    let n = signs.len();
    let mut out = vec![0.0f32; n];
    let dim = vector.len().min(centroid.len()).min(n);
    for i in 0..dim {
        out[i] = (vector[i] - centroid[i]) * signs[i];
    }
    // Padded positions: residual 0, already 0.
    walsh_hadamard_in_place(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic uniform f32 in [-1, 1) from a tiny LCG.
    struct Lcg(u64);

    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn unit_vector(dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1));
        let v: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|&x| x / norm).collect()
    }

    fn norm(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// The dimensions the structured rotation and the dense fallback must both
    /// cover: powers of two, `3 ×` a power of two (384/768/1536), and the small
    /// power-of-two divisors that fall back to the dense matrix.
    const DIMS: [usize; 7] = [64, 96, 100, 128, 384, 768, 1536];

    #[test]
    fn seed_base_selects_the_rotation_and_rejects_legacy() {
        for seed in [
            RABITQ_SEED_BASE_V2,
            RABITQ_SEED_BASE_V2 ^ 20,
            RABITQ_SEED_BASE_V2 ^ 0x7FFF_FFFF,
        ] {
            validate_seed(seed).expect("a structured seed base is accepted");
        }
        let legacy =
            validate_seed(RABITQ_SEED_BASE_V1 ^ 20).expect_err("the legacy seed base is rejected");
        let legacy = legacy.to_string();
        assert!(legacy.contains("legacy seed base"), "{legacy}");
        assert!(legacy.contains("re-ingest"), "{legacy}");
        assert!(
            Rotation::build(128, RABITQ_SEED_BASE_V1 ^ 20).is_err(),
            "legacy codes must not be ranked"
        );
        for seed in [0, 7, RABITQ_SEED_BASE_V1, u64::MAX] {
            let unknown = validate_seed(seed).expect_err("an unknown seed is rejected");
            assert!(unknown.to_string().contains("re-ingest"), "{unknown}");
        }
        assert!(Rotation::build(0, RABITQ_SEED_BASE_V2).is_err());
    }

    #[test]
    fn dimension_selects_the_rotation_kind() {
        for (dim, expected) in [
            (64, RotationKind::Structured),
            (96, RotationKind::Dense),
            (100, RotationKind::Dense),
            (128, RotationKind::Structured),
            (384, RotationKind::Structured),
            (768, RotationKind::Structured),
            (1536, RotationKind::Structured),
            (200, RotationKind::Dense),
            (3072, RotationKind::Structured),
        ] {
            assert_eq!(kind_for_dim(dim), expected, "dim {dim}");
            let rotation = Rotation::build(dim, RABITQ_SEED_BASE_V2 ^ 20).expect("valid seed");
            assert_eq!(rotation.kind(), expected, "dim {dim}");
            assert_eq!(rotation.dim(), dim);
        }
    }

    #[test]
    fn rotation_preserves_norms_and_inverts() {
        for &dim in &DIMS {
            let rotation = Rotation::build(dim, RABITQ_SEED_BASE_V2 ^ 20).expect("valid seed");
            for s in 0..4 {
                let v = unit_vector(dim, s + 1);
                let rv = rotation.apply(&v).expect("matching dim");
                assert!(
                    (norm(&rv) - 1.0).abs() < 1e-4,
                    "dim {dim} kind {:?}: norm not preserved ({})",
                    rotation.kind(),
                    norm(&rv)
                );
                let back = rotation.apply_transpose(&rv).expect("matching dim");
                let err = max_abs_diff(&back, &v);
                assert!(
                    err < 1e-4,
                    "dim {dim} kind {:?}: Rᵀ·R·v differs from v by {err}",
                    rotation.kind()
                );
            }
        }
    }

    #[test]
    fn rotation_rejects_a_mismatched_dimension() {
        let rotation = Rotation::build(384, RABITQ_SEED_BASE_V2).expect("valid seed");
        assert!(rotation.apply(&[0.0; 383]).is_err());
        assert!(rotation.apply_transpose(&[0.0; 385]).is_err());
        let mut out = vec![0.0; 384];
        assert!(rotation.apply_into(&[0.0; 384], &mut out).is_ok());
        assert_eq!(out.len(), 384);
    }

    #[test]
    fn structured_rotation_spreads_a_basis_vector_over_every_coordinate() {
        // One input coordinate must reach every block of the result: no
        // padding, and no block left untouched. The property is stated on the
        // energy of each output block, which the block transform preserves: a
        // block's energy is the energy the permutation delivered to it, so a
        // single coordinate of the result can still cancel to zero by chance
        // while an untouched block cannot. A one-layer transform leaves every
        // block but the input's own at zero energy. The result must also stay
        // far from concentrated.
        for &dim in &DIMS {
            let rotation = Rotation::build(dim, RABITQ_SEED_BASE_V2 ^ 20).expect("valid seed");
            if rotation.kind() != RotationKind::Structured {
                continue;
            }
            let block = hadamard_block(dim);
            for coordinate in [0, dim / 3, dim - 1] {
                let mut e = vec![0.0f32; dim];
                e[coordinate] = 1.0;
                let re = rotation.apply(&e).expect("matching dim");
                assert_eq!(re.len(), dim, "dim {dim}: padded");
                for (index, output) in re.chunks(block).enumerate() {
                    let energy: f32 = output.iter().map(|x| x * x).sum();
                    assert!(
                        energy > 1e-12,
                        "dim {dim}, input {coordinate}: output block {index} of {} is untouched",
                        dim / block
                    );
                }
                let largest = re.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                // A random orthonormal rotation puts the largest coordinate of
                // R·e₀ near sqrt(2·ln(dim)/dim) (0.18 at 384-d); allow slack.
                let bound = 1.6 * (2.0 * (dim as f32).ln() / dim as f32).sqrt();
                assert!(
                    largest < bound,
                    "dim {dim}, input {coordinate}: basis vector concentrated, largest |coordinate| {largest} (bound {bound})"
                );
            }
        }
    }

    #[test]
    fn walsh_hadamard_matches_the_hadamard_matrix_exactly() {
        // Small integers keep every partial sum exact in f32, so this is an
        // exact comparison against the explicit Hadamard matrix.
        for n in [1usize, 2, 8, 64, 256] {
            let mut rng = Lcg(n as u64 + 7);
            let a: Vec<f32> = (0..n)
                .map(|_| ((rng.next_f32() * 8.0) as i32) as f32)
                .collect();
            let mut got = a.clone();
            walsh_hadamard_in_place(&mut got);
            for (i, &g) in got.iter().enumerate() {
                let expected: f32 = (0..n)
                    .map(|j| {
                        let sign = if (i & j).count_ones() % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        sign * a[j]
                    })
                    .sum();
                assert_eq!(g, expected, "n {n} row {i}");
            }
        }
    }

    #[test]
    fn permuted_hadamard_equals_gather_transform_scatter() {
        let n = 24usize;
        let block = 8usize;
        let order: Vec<u32> = vec![
            5, 0, 17, 9, 22, 1, 12, 3, 7, 21, 4, 14, 2, 19, 11, 6, 23, 8, 15, 10, 20, 13, 16, 18,
        ];
        let mut rng = Lcg(99);
        let a: Vec<f32> = (0..n)
            .map(|_| ((rng.next_f32() * 8.0) as i32) as f32)
            .collect();
        let mut buf = a.clone();
        for logical in order.chunks(block) {
            walsh_hadamard(&mut buf, Some(logical));
        }
        // Reference: gather each logical block, transform contiguously, scatter back.
        let mut expected = a.clone();
        for logical in order.chunks(block) {
            let mut gathered: Vec<f32> = logical.iter().map(|&p| a[p as usize]).collect();
            walsh_hadamard_in_place(&mut gathered);
            for (&p, value) in logical.iter().zip(gathered) {
                expected[p as usize] = value;
            }
        }
        assert_eq!(buf, expected);
    }

    #[test]
    fn sign_vector_and_padded_rotation_keep_their_values() {
        let signs = sign_vector(8, 0x9E37_79B9_7F4A_7C15);
        assert_eq!(signs.len(), 8);
        assert!(signs.iter().all(|&s| s == 1.0 || s == -1.0));
        assert_eq!(signs, sign_vector(8, 0x9E37_79B9_7F4A_7C15));
        assert_ne!(signs, sign_vector(8, 1));

        // dim 5 pads to 8: the residual is sign-flipped, then transformed.
        let vector = [1.0f32, -2.0, 3.0, -4.0, 5.0];
        let centroid = [0.5f32, 0.5, -0.5, 0.0, 0.5];
        let residual: Vec<f32> = vector.iter().zip(centroid).map(|(v, c)| v - c).collect();
        let mut expected = vec![0.0f32; 8];
        for i in 0..5 {
            expected[i] = residual[i] * signs[i];
        }
        walsh_hadamard_in_place(&mut expected);
        assert_eq!(rotate_residual_padded(&vector, &centroid, &signs), expected);
    }

    /// Cost of the rotation per vector, by dimension and kind. An eval, not a
    /// gate:
    /// `cargo test --release -p proximadb-codec --lib rotation_cost_eval -- --ignored --nocapture`.
    ///
    /// Prints one `ROTATION_COST_JSON {..}` line per dimension: the
    /// microseconds of one `encode` (the production call: rotate, then
    /// sign-quantize) and of one `apply` (the rotation alone), for the dense
    /// matrix, which is the algorithm every dimension used before the
    /// structured rotation and is still the choice below
    /// [`MIN_STRUCTURED_BLOCK`], and for the structured transform. Best of
    /// three passes over 1,000 vectors, one thread. The vectors come from the
    /// test's generator, not from a corpus, and the number is a kernel cost:
    /// it says what the rotation costs a flush per vector, and nothing about a
    /// query or an end-to-end flush.
    #[test]
    #[ignore = "eval: prints the rotation's cost per vector; run with --ignored"]
    fn rotation_cost_eval() {
        use super::super::rabitq::{encode, fit_params};

        const VECTORS: usize = 1_000;
        let seed = RABITQ_SEED_BASE_V2 ^ 20;
        for &dim in &[128usize, 384, 768, 1536] {
            let mut rng = Lcg(dim as u64);
            let vectors: Vec<Vec<f32>> = (0..VECTORS)
                .map(|_| (0..dim).map(|_| rng.next_f32()).collect())
                .collect();
            let refs: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
            let params = fit_params(&refs, dim, seed);
            let dense = Rotation {
                dim,
                inner: RotationInner::Dense(DenseRotation::build(dim, seed)),
            };
            let structured = Rotation {
                dim,
                inner: RotationInner::Structured(StructuredRotation::build(dim, seed)),
            };
            let per_vector_us = |run: &dyn Fn(&[f32])| {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    for vector in &vectors {
                        run(vector);
                    }
                    best = best.min(started.elapsed().as_secs_f64() * 1e6 / VECTORS as f64);
                }
                best
            };
            let encode_cost = |rotation: &Rotation| {
                per_vector_us(&|vector| {
                    std::hint::black_box(encode(vector, &params, rotation));
                })
            };
            let apply_cost = |rotation: &Rotation| {
                per_vector_us(&|vector| {
                    std::hint::black_box(
                        rotation
                            .apply(vector)
                            .expect("rotation and vector share a dimension"),
                    );
                })
            };
            println!(
                "ROTATION_COST_JSON {}",
                serde_json::json!({
                    "dim": dim,
                    "vectors": VECTORS,
                    "dense_encode_us": encode_cost(&dense),
                    "structured_encode_us": encode_cost(&structured),
                    "dense_apply_us": apply_cost(&dense),
                    "structured_apply_us": apply_cost(&structured),
                })
            );
        }
    }
}
