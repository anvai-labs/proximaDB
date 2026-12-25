//! The cells a search of one segment has to read, measured on that segment's own
//! rows when compaction wrote it (TD-RDSTRAT-15).
//!
//! `ceil(2·√cells)` reads the same share of the cells of every corpus, and the
//! share a corpus needs differs several times over. A compaction that is asked to
//! (`algorithm = "calibrated"`) compares a sample of the segment's rows with every
//! row, ranks the cells for each sampled row as a search would, and records how
//! many of the nearest cells hold a given share of the true neighbours.
//!
//! ```text
//! [queries u32][for each of K_POINTS: for each of RECALL_POINTS: cells u32]
//! ```

use anyhow::{Result, bail};

use crate::coarse_directory::read_u32;

/// The neighbour counts a calibration measures.
pub const K_POINTS: [usize; 2] = [10, 100];

/// The shares of the true neighbours a calibration records a cell count for.
pub const RECALL_POINTS: [f64; 8] = [0.80, 0.90, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995];

/// Serialized length of one [`ProbeCalibration`].
pub const CALIBRATION_LEN: usize = 4 + 4 * K_POINTS.len() * RECALL_POINTS.len();

/// How many of a segment's nearest non-empty cells hold each of
/// [`RECALL_POINTS`] of the true nearest rows, for each of [`K_POINTS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeCalibration {
    /// Rows of the segment used as queries.
    pub queries: u32,
    cells: [[u32; RECALL_POINTS.len()]; K_POINTS.len()],
}

impl ProbeCalibration {
    /// The curves from, for each of [`K_POINTS`], the 0-based rank of the cell of
    /// every true neighbour of every query. `None` without a neighbour to count.
    pub fn from_ranks(queries: u32, mut ranks: [Vec<u32>; K_POINTS.len()]) -> Option<Self> {
        let mut cells = [[0u32; RECALL_POINTS.len()]; K_POINTS.len()];
        for (curve, ranks) in cells.iter_mut().zip(&mut ranks) {
            ranks.sort_unstable();
            for (slot, share) in curve.iter_mut().zip(RECALL_POINTS) {
                let held = (share * ranks.len() as f64).ceil() as usize;
                *slot = ranks.get(held.max(1) - 1)?.saturating_add(1);
            }
        }
        Some(Self { queries, cells })
    }

    /// The largest neighbour count measured. Above it, [`Self::cells_for`] is a
    /// lower bound.
    pub const MAX_K: usize = K_POINTS[K_POINTS.len() - 1];

    /// Cells that hold at least `recall` of the `k` nearest rows, or `None` when
    /// `recall` is above the last point measured. A `k` between two measured
    /// ones takes the larger, which needs more cells.
    pub fn cells_for(&self, k: usize, recall: f64) -> Option<usize> {
        let curve = K_POINTS
            .iter()
            .position(|&point| k <= point)
            .unwrap_or(K_POINTS.len() - 1);
        let at = RECALL_POINTS
            .iter()
            .position(|&point| point + 1e-9 >= recall)?;
        Some(self.cells[curve][at] as usize)
    }

    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.queries.to_le_bytes());
        for value in self.cells.iter().flatten() {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// Parse and check: a curve starts at one cell or more and never descends.
    pub(crate) fn read_from(input: &[u8], p: &mut usize) -> Result<Self> {
        let queries = read_u32(input, p)?;
        let mut cells = [[0u32; RECALL_POINTS.len()]; K_POINTS.len()];
        for curve in &mut cells {
            let mut previous = 1;
            for slot in curve {
                *slot = read_u32(input, p)?;
                if *slot < previous {
                    bail!("probe calibration curve descends");
                }
                previous = *slot;
            }
        }
        Ok(Self { queries, cells })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks() -> [Vec<u32>; K_POINTS.len()] {
        // 100 neighbours in the cells ranked 0 to 99, then ten times as spread.
        [(0..100).collect(), (0..100).map(|r| r * 10).collect()]
    }

    #[test]
    fn a_curve_holds_the_share_it_names_and_rounds_up() {
        let c = ProbeCalibration::from_ranks(10, ranks()).unwrap();
        assert_eq!(c.cells_for(10, 0.80), Some(80));
        assert_eq!(c.cells_for(10, 0.95), Some(95));
        assert_eq!(c.cells_for(10, 0.96), Some(97), "the next point measured");
        assert_eq!(
            c.cells_for(11, 0.80),
            Some(791),
            "k above 10 takes the 100 curve"
        );
        assert_eq!(c.cells_for(1_000, 0.80), Some(791));
        assert_eq!(c.cells_for(10, 0.999), None, "above what was measured");
    }

    #[test]
    fn no_neighbour_is_no_calibration() {
        assert_eq!(ProbeCalibration::from_ranks(1, [vec![], vec![]]), None);
        assert_eq!(ProbeCalibration::from_ranks(1, [vec![1], vec![]]), None);
    }

    #[test]
    fn the_wire_form_round_trips_and_refuses_a_descending_curve() {
        let c = ProbeCalibration::from_ranks(10, ranks()).unwrap();
        let mut bytes = Vec::new();
        c.write_to(&mut bytes);
        assert_eq!(bytes.len(), CALIBRATION_LEN);
        assert_eq!(ProbeCalibration::read_from(&bytes, &mut 0).unwrap(), c);
        assert!(ProbeCalibration::read_from(&bytes[..bytes.len() - 1], &mut 0).is_err());
        bytes[4..8].copy_from_slice(&1_000u32.to_le_bytes());
        assert!(ProbeCalibration::read_from(&bytes, &mut 0).is_err());
        bytes[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert!(ProbeCalibration::read_from(&bytes, &mut 0).is_err());
    }
}
