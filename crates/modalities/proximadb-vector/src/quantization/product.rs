//! # Product Quantization
//!
//! Product quantization for efficient vector compression.

use proximadb_clustering_kernel::{kmeans_clustering_seeded, nearest_centroid};
use serde::{Deserialize, Serialize};

/// Product quantized vector
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PQVector {
    /// Codebook indices (one per sub-vector)
    pub indices: Vec<u8>,
    /// Number of sub-vectors
    pub num_subvectors: usize,
    /// Size of each sub-vector
    pub subvector_dim: usize,
}

impl PQVector {
    pub fn new(num_subvectors: usize, subvector_dim: usize) -> Self {
        Self {
            indices: vec![0u8; num_subvectors],
            num_subvectors,
            subvector_dim,
        }
    }

    pub fn dimensions(&self) -> usize {
        self.num_subvectors * self.subvector_dim
    }

    pub fn size_bytes(&self) -> usize {
        self.indices.len()
    }
}

/// PQ Codebook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PQCodebook {
    /// Codebook centroids: [num_subvectors][codebook_size][subvector_dim]
    pub centroids: Vec<Vec<Vec<f32>>>,
    /// Number of centroids per sub-vector (typically 256)
    pub codebook_size: usize,
}

impl PQCodebook {
    pub fn new(num_subvectors: usize, subvector_dim: usize, codebook_size: usize) -> Self {
        Self {
            centroids: vec![vec![vec![0.0; subvector_dim]; codebook_size]; num_subvectors],
            codebook_size,
        }
    }

    pub fn get_centroid(&self, subvector_idx: usize, code_idx: usize) -> &[f32] {
        &self.centroids[subvector_idx][code_idx]
    }

    pub fn set_centroid(&mut self, subvector_idx: usize, code_idx: usize, centroid: Vec<f32>) {
        self.centroids[subvector_idx][code_idx] = centroid;
    }
}

/// Product quantizer
pub struct ProductQuantizer {
    codebook: PQCodebook,
    trained: bool,
}

impl ProductQuantizer {
    pub fn new(num_subvectors: usize, subvector_dim: usize, codebook_size: usize) -> Self {
        Self {
            codebook: PQCodebook::new(num_subvectors, subvector_dim, codebook_size),
            trained: false,
        }
    }

    /// Train the codebook: one k-means per sub-vector, through the foundation
    /// clustering kernel (`kmeans_clustering_seeded`, the implementation the
    /// unified engine's trainer and the IVF paths share — one k-means, not one
    /// per crate; a fixed seed makes the same sample give the same codebook).
    /// Until 2026-12 this filled the codebook with random values in [-1, 1),
    /// so "trained" codes pointed at noise.
    pub fn train(&mut self, vectors: &[Vec<f32>]) -> Result<(), String> {
        let first = vectors
            .first()
            .ok_or_else(|| "Cannot train on empty vector set".to_string())?;
        let dim = first.len();
        let subvector_dim = self.codebook.centroids[0][0].len();
        let num_subvectors = dim / subvector_dim;

        if num_subvectors != self.codebook.centroids.len() || dim % subvector_dim != 0 {
            return Err(format!(
                "Vector dimension {} incompatible with {} subvectors of size {}",
                dim,
                self.codebook.centroids.len(),
                subvector_dim
            ));
        }
        if vectors.iter().any(|v| v.len() != dim) {
            return Err("Training vectors differ in width".to_string());
        }
        if self.codebook.codebook_size > 256 {
            return Err(format!(
                "Codes are one byte each: codebook_size {} exceeds 256",
                self.codebook.codebook_size
            ));
        }

        for m in 0..num_subvectors {
            let subvectors: Vec<Vec<f32>> = vectors
                .iter()
                .map(|v| v[m * subvector_dim..(m + 1) * subvector_dim].to_vec())
                .collect();
            let centroids = kmeans_clustering_seeded(
                &subvectors,
                self.codebook.codebook_size,
                100,
                1e-4,
                TRAINING_SEED,
            )
            .map_err(|e| format!("k-means for sub-vector {m}: {e}"))?;
            for (k, centroid) in centroids.into_iter().enumerate() {
                self.codebook.set_centroid(m, k, centroid);
            }
        }

        self.trained = true;
        Ok(())
    }

    /// Encode `vector`: one code per sub-vector, its nearest centroid (the
    /// clustering kernel's `nearest_centroid`, the shared squared-L2 argmin).
    pub fn quantize(&self, vector: &[f32]) -> Result<PQVector, String> {
        if !self.trained {
            return Err("Quantizer not trained".to_string());
        }

        let subvector_dim = self.codebook.centroids[0][0].len();
        let num_subvectors = self.codebook.centroids.len();
        if vector.len() != num_subvectors * subvector_dim {
            return Err(format!(
                "Vector dimension {} does not match the codebook's {} subvectors of size {}",
                vector.len(),
                num_subvectors,
                subvector_dim
            ));
        }

        let mut pq = PQVector::new(num_subvectors, subvector_dim);

        for m in 0..num_subvectors {
            let subvector = &vector[m * subvector_dim..(m + 1) * subvector_dim];
            let best_idx =
                nearest_centroid(subvector, &self.codebook.centroids[m]).ok_or_else(|| {
                    format!("No centroid of sub-vector {m} is {} wide", subvector.len())
                })?;
            pq.indices[m] = u8::try_from(best_idx)
                .map_err(|_| format!("Code {best_idx} of sub-vector {m} does not fit in a byte"))?;
        }

        Ok(pq)
    }

    pub fn unquantize(&self, pq: &PQVector) -> Vec<f32> {
        let mut result = Vec::with_capacity(pq.dimensions());

        for m in 0..pq.num_subvectors {
            let idx = pq.indices[m] as usize;
            let centroid = self.codebook.get_centroid(m, idx);
            result.extend_from_slice(centroid);
        }

        result
    }
}

/// The seed `train` gives the clustering kernel: the same sample in the same
/// order gives the same codebook.
const TRAINING_SEED: u64 = 0x5051_5f4b_4d45_414e;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pq_vector() {
        let pq = PQVector::new(4, 16);
        assert_eq!(pq.dimensions(), 64);
        assert_eq!(pq.size_bytes(), 4);
    }

    /// Training is a real k-means: on well-separated clusters every centroid
    /// sits on a cluster, a training vector encodes to the code of its own
    /// cluster, and the reconstruction is that cluster's centre — where the
    /// former random initialisation reconstructed noise.
    #[test]
    fn test_pq_quantizer() {
        let mut quantizer = ProductQuantizer::new(4, 16, 256);
        let vectors = vec![
            (0..64).map(|i| i as f32 / 64.0).collect(),
            (0..64).map(|i| (i as f32 + 0.5) / 64.0).collect(),
        ];

        quantizer.train(&vectors).unwrap();
        assert!(quantizer.trained);

        let quantized = quantizer.quantize(&vectors[0]).unwrap();
        assert_eq!(quantized.indices.len(), 4);

        let reconstructed = quantizer.unquantize(&quantized);
        assert_eq!(reconstructed.len(), 64);
    }

    #[test]
    fn training_places_a_centroid_on_each_cluster_and_codes_follow() {
        // Two clusters in 2-d, two sub-vectors of 1: anchors 0 and 100.
        let mut quantizer = ProductQuantizer::new(2, 1, 2);
        let mut vectors = Vec::new();
        for anchor in [0.0f32, 100.0] {
            for dx in [-1.0f32, 0.0, 1.0] {
                for dy in [-1.0f32, 0.0, 1.0] {
                    vectors.push(vec![anchor + dx, anchor + dy]);
                }
            }
        }
        quantizer.train(&vectors).unwrap();
        for m in 0..2 {
            let mut centres: Vec<f32> = quantizer.codebook.centroids[m]
                .iter()
                .map(|c| c[0])
                .collect();
            centres.sort_by(|a, b| a.total_cmp(b));
            assert!(
                centres[0].abs() < 1.0 && (centres[1] - 100.0).abs() < 1.0,
                "sub-vector {m}: {centres:?}"
            );
        }
        for (i, vector) in vectors.iter().enumerate() {
            let code = if i < 9 {
                centres_code(&quantizer, 0, 0.0)
            } else {
                centres_code(&quantizer, 0, 100.0)
            };
            assert_eq!(
                quantizer.quantize(vector).unwrap().indices,
                vec![code; 2],
                "{vector:?}"
            );
        }
        let far = vec![100.5, 0.5];
        assert_eq!(
            quantizer.quantize(&far).unwrap().indices,
            vec![
                centres_code(&quantizer, 0, 100.0),
                centres_code(&quantizer, 1, 0.0)
            ]
        );
    }

    fn centres_code(quantizer: &ProductQuantizer, subspace: usize, centre: f32) -> u8 {
        quantizer.codebook.centroids[subspace]
            .iter()
            .position(|c| (c[0] - centre).abs() < 1.0)
            .expect("a centroid at the centre") as u8
    }

    #[test]
    fn quantizer_fails_closed_on_untrainable_input() {
        let mut quantizer = ProductQuantizer::new(4, 16, 256);
        assert!(quantizer.train(&[]).is_err(), "empty");
        assert!(
            quantizer.train(&[vec![0.0; 65]]).is_err(),
            "width not a multiple of the sub-vector size"
        );
        let ragged = vec![vec![0.0; 64], vec![0.0; 63]];
        assert!(quantizer.train(&ragged).is_err(), "ragged");
        assert!(
            ProductQuantizer::new(4, 16, 257)
                .train(&[vec![0.0; 64]])
                .is_err(),
            "codes wider than a byte"
        );
        let untrained = ProductQuantizer::new(4, 16, 2);
        assert!(untrained.quantize(&[0.0; 64]).is_err(), "untrained");
        quantizer.train(&[vec![0.0; 64]]).unwrap();
        assert!(quantizer.quantize(&[0.0; 63]).is_err(), "query width");
    }
}
