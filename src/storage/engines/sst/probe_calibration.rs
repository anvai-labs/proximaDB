//! Measuring, while a compaction clusters its output, how many cells a search of
//! that output has to read (TD-RDSTRAT-15). The result is stored in the segment:
//! `proximadb_storage_common::probe_calibration`.
//!
//! A strided sample of the output's rows act as queries. Each is compared with
//! every other row under the collection's metric, and its nearest rows' cells are
//! looked up in the order a search ranks the cells in.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use proximadb_distance_kernel::engine::{DistanceMetric, SimilarityResult, UnifiedDistanceCompute};
use proximadb_storage_common::probe_calibration::{K_POINTS, ProbeCalibration};

use super::block_cluster::IvfProbeClassifier;

/// Rows used as queries. Compared with every row, 256 of them put the recall of
/// held-out queries within 0.02 of the target on three corpora (TD-RDSTRAT-15).
const SAMPLE: usize = 256;

/// Rows compared per parallel step.
pub(crate) const CHUNK: usize = 2_048;

/// A row by its position among the rows that carry a vector, and its cell.
pub(crate) type CellRow<'a> = (usize, &'a [f32], usize);

struct Neighbour {
    distance: f32,
    ordinal: usize,
    cell: usize,
}

impl Ord for Neighbour {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.ordinal.cmp(&other.ordinal))
    }
}
impl PartialOrd for Neighbour {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Neighbour {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Neighbour {}

struct SampledQuery {
    ordinal: usize,
    vector: Vec<f32>,
    /// The nearest rows seen, farthest on top.
    nearest: BinaryHeap<Neighbour>,
}

pub(crate) struct CellCalibrator {
    metric: DistanceMetric,
    compute: UnifiedDistanceCompute,
    /// Bounded like the encoder's: compaction leaves cores for queries.
    pool: rayon::ThreadPool,
    queries: Vec<SampledQuery>,
}

impl CellCalibrator {
    /// Whether the row at `ordinal` of `rows` is one of the queries.
    pub(crate) fn samples(ordinal: usize, rows: usize) -> bool {
        ordinal.is_multiple_of(rows.div_ceil(SAMPLE).max(1))
    }

    /// `queries` are the rows [`Self::samples`] names, as `(ordinal, vector)`.
    pub(crate) fn new(
        metric: DistanceMetric,
        queries: impl IntoIterator<Item = (usize, Vec<f32>)>,
    ) -> Option<Self> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(proximadb_block_format::encode_pool_threads())
            .build()
            .inspect_err(|error| tracing::warn!(%error, "no pool to calibrate the probe with"))
            .ok()?;
        Some(Self {
            metric,
            compute: UnifiedDistanceCompute::new(metric),
            pool,
            queries: queries
                .into_iter()
                .map(|(ordinal, vector)| SampledQuery {
                    ordinal,
                    vector,
                    nearest: BinaryHeap::new(),
                })
                .collect(),
        })
    }

    /// Compare every query with `rows`. A query is not its own neighbour.
    pub(crate) fn observe(&mut self, rows: &[CellRow<'_>]) {
        use rayon::prelude::*;
        let keep = K_POINTS[K_POINTS.len() - 1];
        let (metric, compute, queries) = (self.metric, &self.compute, &mut self.queries);
        self.pool.install(|| {
            queries.par_iter_mut().for_each(|query| {
                for &(ordinal, vector, cell) in rows {
                    if ordinal == query.ordinal {
                        continue;
                    }
                    let raw = compute.distance_with_metric(&query.vector, vector, &metric);
                    let row = Neighbour {
                        distance: SimilarityResult::new(raw, metric).distance,
                        ordinal,
                        cell,
                    };
                    if query.nearest.len() < keep {
                        query.nearest.push(row);
                    } else if let Some(mut farthest) = query.nearest.peek_mut()
                        && row < *farthest
                    {
                        *farthest = row;
                    }
                }
            });
        });
    }

    /// The curves for cells ranked by `classifier`, of which `cell_rows` (in the
    /// classifier's own order) hold rows.
    pub(crate) fn finish(
        self,
        classifier: &IvfProbeClassifier,
        cell_rows: &[u64],
    ) -> Option<ProbeCalibration> {
        let mut ranks: [Vec<u32>; K_POINTS.len()] = Default::default();
        let queries = u32::try_from(self.queries.len()).ok()?;
        for query in self.queries {
            let rank_of = classifier.search_ranks(&query.vector, cell_rows);
            let nearest = query.nearest.into_sorted_vec();
            for (ranks, k) in ranks.iter_mut().zip(K_POINTS) {
                ranks.extend(nearest.iter().take(k).map(|n| rank_of[n.cell]));
            }
        }
        ProbeCalibration::from_ranks(queries, ranks)
    }
}

/// Calibrate an output whose rows are all in memory: `rows` in order, each with
/// its cell. `None` when this write was not asked to.
pub(crate) fn calibrate_rows(
    metric: Option<DistanceMetric>,
    rows: &[CellRow<'_>],
    classifier: &IvfProbeClassifier,
    cell_rows: &[u64],
) -> Option<ProbeCalibration> {
    let started = std::time::Instant::now();
    let sampled = rows
        .iter()
        .filter(|(ordinal, ..)| CellCalibrator::samples(*ordinal, rows.len()))
        .map(|(ordinal, vector, _)| (*ordinal, vector.to_vec()));
    let mut calibrator = CellCalibrator::new(metric?, sampled)?;
    for chunk in rows.chunks(CHUNK) {
        calibrator.observe(chunk);
    }
    let calibration = calibrator.finish(classifier, cell_rows);
    log_calibration(calibration.as_ref(), rows.len(), cell_rows.len(), started);
    calibration
}

pub(crate) fn log_calibration(
    calibration: Option<&ProbeCalibration>,
    rows: usize,
    cells: usize,
    started: std::time::Instant,
) {
    tracing::info!(
        rows,
        cells,
        cells_for_95 = ?calibration.and_then(|c| c.cells_for(10, 0.95)),
        cells_for_98 = ?calibration.and_then(|c| c.cells_for(10, 0.98)),
        seconds = started.elapsed().as_secs_f64(),
        "calibrated the cells a search of this segment reads"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The nearest rows are the ones a search of the collection's metric returns:
    /// under the inner product the largest product, not the smallest.
    #[test]
    fn the_nearest_rows_follow_the_metric() {
        let rows = [[1.0f32, 0.0], [9.0, 1.0], [1.1, 0.0], [-5.0, 0.0]];
        for (metric, nearest) in [
            (DistanceMetric::DotProduct, [1, 2, 3]),
            (DistanceMetric::Euclidean, [2, 3, 1]),
            (DistanceMetric::Cosine, [2, 1, 3]),
        ] {
            let mut calibrator =
                CellCalibrator::new(metric, [(0, rows[0].to_vec())]).expect("a pool");
            let rows: Vec<CellRow<'_>> = rows
                .iter()
                .enumerate()
                .map(|(i, row)| (i, &row[..], i))
                .collect();
            calibrator.observe(&rows);
            let found: Vec<usize> = calibrator
                .queries
                .remove(0)
                .nearest
                .into_sorted_vec()
                .iter()
                .map(|n| n.ordinal)
                .collect();
            assert_eq!(found, nearest, "{metric:?}");
        }
    }
}
