// SPDX-License-Identifier: Apache-2.0
//! Conservative L2 intervals for a resident SQ8 shortlist. Example only.
//! Intervals enclose the scalar f32 kernel in this experiment.
// Writer-side residual. One extra f32 per ordinal, bound to the same
// immutable region and decoder. Invalid input disables pruning.
pub fn radius(raw: &[f32], decoded: &[f32]) -> f32 {
    if raw.len() != decoded.len() {
        return f32::INFINITY;
    }
    let mut max = 0.0_f32;
    for (&x, &y) in raw.iter().zip(decoded) {
        let delta = (x - y).abs();
        if !delta.is_finite() {
            return f32::INFINITY;
        }
        max = max.max(delta);
    }
    if max == 0.0 { 0.0 } else { max.next_up() }
}

// Monotonic subtraction, squaring the endpoint closest to zero and the
// farthest, then accumulating in exactly the scalar reference order.
// No dot-product rewrite, reassociation or fused multiply-add.
pub fn bounds(decoded: &[f32], query: &[f32], error: f32) -> (f32, f32) {
    let unknown = (0., f32::INFINITY);
    if !error.is_finite() || error < 0. || decoded.len() != query.len() {
        return unknown;
    }
    let (mut lo, mut hi) = (0., 0.);
    for (&x, &q) in decoded.iter().zip(query) {
        if !x.is_finite() || !q.is_finite() {
            return unknown;
        }
        let (a, b) = if error == 0. {
            (x - q, x - q)
        } else {
            ((x - error).next_down() - q, (x + error).next_up() - q)
        };
        let near = if a <= 0. && b >= 0. {
            0.
        } else {
            a.abs().min(b.abs())
        };
        let far = a.abs().max(b.abs());
        lo += near * near;
        hi += far * far;
    }
    (lo, hi)
}

// Only omit a raw read when an interval is definitely outside top-k or
// its required output is already known. Lower endpoints on the ID path
// are internal sort keys only. Never expose these as distances.
pub fn select(
    intervals: &[(f32, f32, usize)],
    k: usize,
    ids_only: bool,
) -> (Vec<usize>, Vec<(f32, usize)>) {
    assert!(k > 0 && k <= intervals.len());
    let mut high: Vec<_> = intervals.iter().map(|x| x.1).collect();
    let limit = *high.select_nth_unstable_by(k - 1, f32::total_cmp).1;
    let mut reads = Vec::new();
    let mut ready = Vec::new();
    for &(lo, hi, id) in intervals {
        if lo > limit {
            continue;
        }
        if lo == hi
            || (ids_only
                && hi <= limit
                && intervals
                    .iter()
                    .all(|&(a, b, other)| id == other || hi < a || b < lo))
        {
            ready.push((lo, id));
        } else {
            reads.push(id);
        }
    }
    (reads, ready)
}

// Optional resident refinement stripe. A signed byte per dimension and
// two f32 values per row. Only decode the 128 shortlisted rows. The bound
// is measured on the reconstruction, accounting for rounded coefficients.
pub struct Residual<const D: usize> {
    codes: [i8; D],
    scale: f32,
    pub error: f32,
}

impl<const D: usize> Residual<D> {
    pub fn encode(raw: &[f32; D], approx: &[f32; D]) -> Self {
        let scale = radius(raw, approx) / 127.;
        let mut layer = Self {
            codes: [0; D],
            scale,
            error: f32::INFINITY,
        };
        if scale > 0. && scale.is_finite() {
            for ((c, x), y) in layer.codes.iter_mut().zip(raw).zip(approx) {
                *c = ((x - y) / scale).round().clamp(-127., 127.) as i8;
            }
        }
        let mut restored = *approx;
        layer.apply(&mut restored);
        layer.error = radius(raw, &restored);
        layer
    }

    pub fn apply(&self, approx: &mut [f32; D]) {
        for (y, &c) in approx.iter_mut().zip(&self.codes) {
            *y += f32::from(c) * self.scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refinement_keeps_an_outward_bound_after_reconstruction() {
        for raw in [[0.0; 4], [0.25, -0.2, 1e-5, 0.053]] {
            let mut approx = [0.; 4];
            let extra = Residual::encode(&raw, &approx);
            extra.apply(&mut approx);
            assert_eq!(extra.error, radius(&raw, &approx));
            assert!(extra.error <= 0.001);
        }
    }

    #[test]
    fn rounded_bounds_cover_the_reference_including_a_zero_crossing() {
        let q = [4.0, 1.0, 0.0];
        for i in -512..=512 {
            let f = i as f32 / 7.0;
            let x = [f, 0.1, 0.3];
            let approx = [f.round(), 1.0, 0.5];
            let d = super::super::l2(&x, &q);
            let (lo, hi) = bounds(&approx, &q, radius(&x, &approx));
            assert!(lo <= d && d <= hi);
        }
        assert_eq!(bounds(&[2.0], &[1.0], 0.0), (1.0, 1.0));
        assert_eq!(bounds(&[f32::NAN], &[1.0], 0.1), (0.0, f32::INFINITY));
    }

    #[test]
    fn ids_only_skips_disjoint_hits_but_scores_require_originals() {
        let intervals = [(1., 2., 10), (3., 5., 20), (4., 6., 30), (7., 8., 40)];
        let (reads, ready) = select(&intervals, 2, true);
        assert_eq!(reads, [20, 30]);
        assert_eq!(ready, [(1., 10)]);
        let (reads, ready) = select(&intervals, 2, false);
        assert_eq!(reads, [10, 20, 30]);
        assert!(ready.is_empty());
    }

    #[test]
    fn keep_ties_at_cutoff_and_unknown_bounds() {
        let intervals = [(2., 3., 0), (3., 4., 1), (0., f32::INFINITY, 2)];
        assert_eq!(select(&intervals, 1, true).0, [0, 1, 2]);
    }
}
