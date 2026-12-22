//! ProximaDB Unified Benchmark Suite using Criterion
//!
//! A comprehensive benchmark suite for ProximaDB that tests:
//! - Distance computation performance
//! - Vector operations
//! - Index operations (HNSW)
//! - Storage engines and concurrent operations
//!
//! Run with: cargo bench --bench proximadb_consolidated_bench

mod common;
use common::benchmark_utils::{STANDARD_BATCH_SIZES, STANDARD_DIMENSIONS, print_system_info};

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use proximadb::{
    compute::distance_computation::{DistanceMetric, engine::UnifiedDistanceCompute},
    index::axis::{
        AxisVectorIndex,
        indexes::hnsw_index::{AxisHnswConfig, create_hnsw_index},
    },
    proto::proximadb_v1::VectorRecord,
};
use std::collections::HashMap;
use std::sync::Once;
use std::time::Duration;

/// Global initialization for hardware capabilities
static INIT: Once = Once::new();

/// Initialize hardware capabilities once for all benchmarks
fn init_hardware() {
    INIT.call_once(|| {
        let _ = proximadb::core::hardware_capabilities::initialize_hardware_capabilities_default();
    });
}

/// Generate test vectors
fn generate_test_vectors(count: usize, dimension: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|i| {
            (0..dimension)
                .map(|j| ((i + j) as f32 * 0.1).sin())
                .collect()
        })
        .collect()
}

/// Generate VectorRecord instances for benchmarking
fn generate_vector_records(count: usize, dimension: usize) -> Vec<VectorRecord> {
    (0..count)
        .map(|i| VectorRecord {
            id: format!("vec_{:08}", i),
            vector: (0..dimension)
                .map(|j| ((i + j) as f32 * 0.1).sin())
                .collect(),
            metadata: HashMap::new(),
            timestamp: Some(i as i64),
            updated_at: Some(chrono::Utc::now().timestamp()),
            expires_at: None,
            version: Some(1),
            source: None,
        })
        .collect()
}

/// Benchmark distance computation algorithms
fn bench_distance_metrics(c: &mut Criterion) {
    print_system_info("Complete Suite Benchmarks");
    init_hardware();

    let mut group = c.benchmark_group("distance_computation");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    // Use standard dimensions
    let dimensions = STANDARD_DIMENSIONS.to_vec();
    let metrics = vec![
        DistanceMetric::Cosine,
        DistanceMetric::Euclidean,
        DistanceMetric::DotProduct,
        DistanceMetric::Manhattan,
    ];

    for dimension in dimensions {
        // Generate test vectors
        let a: Vec<f32> = (0..dimension).map(|i| (i as f32).sin()).collect();
        let b: Vec<f32> = (0..dimension).map(|i| (i as f32).cos()).collect();

        for metric in &metrics {
            let compute = UnifiedDistanceCompute::new(*metric);

            group.bench_with_input(
                BenchmarkId::new(format!("{:?}", metric), dimension),
                &dimension,
                |bencher, _| {
                    bencher.iter(|| {
                        let result = compute.calculate_distance(&a, &b, metric);
                        black_box(result)
                    });
                },
            );
        }
    }

    group.finish();
}

/// Benchmark vector operations
fn bench_vector_operations(c: &mut Criterion) {
    init_hardware();

    let mut group = c.benchmark_group("vector_operations");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    // Use subset of standard dimensions and batch sizes
    let dimensions = vec![384, 768]; // MiniLM, BERT
    let vector_counts = STANDARD_BATCH_SIZES.to_vec(); // [128, 512, 1024]

    for dimension in dimensions {
        for &count in &vector_counts {
            group.throughput(Throughput::Elements(count as u64));

            // Benchmark VectorRecord creation — cap at 1000 to avoid 30+ MB/iter for large counts
            if count <= 1000 {
                group.bench_with_input(
                    BenchmarkId::new("create", format!("dim_{}_count_{}", dimension, count)),
                    &(dimension, count),
                    |bencher, &(dim, cnt)| {
                        bencher.iter(|| {
                            let records = generate_vector_records(cnt, dim);
                            black_box(records)
                        });
                    },
                );
            }

            // Benchmark vector normalization
            let vectors = generate_test_vectors(count, dimension);
            group.bench_with_input(
                BenchmarkId::new("normalize", format!("dim_{}_count_{}", dimension, count)),
                &vectors,
                |bencher, vecs| {
                    bencher.iter(|| {
                        let normalized: Vec<Vec<f32>> = vecs
                            .iter()
                            .map(|v| {
                                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                                if norm > 0.0 {
                                    v.iter().map(|x| x / norm).collect()
                                } else {
                                    v.clone()
                                }
                            })
                            .collect();
                        black_box(normalized)
                    });
                },
            );

            // Benchmark batch distance computation
            if count <= 1024 {
                // Limit for larger operations
                let query = vec![0.5f32; dimension];
                // Create compute engine once outside iter() — avoids re-allocating per sample
                let compute = UnifiedDistanceCompute::new(DistanceMetric::Cosine);
                group.bench_with_input(
                    BenchmarkId::new(
                        "batch_distance",
                        format!("dim_{}_count_{}", dimension, count),
                    ),
                    &(&query, &vectors),
                    |bencher, (q, vecs)| {
                        bencher.iter(|| {
                            let distances: Vec<_> = vecs
                                .iter()
                                .map(|v| compute.calculate_distance(q, v, &DistanceMetric::Cosine))
                                .collect();
                            black_box(distances)
                        });
                    },
                );
            }
        }
    }

    group.finish();
}

/// Benchmark HNSW index operations
fn bench_hnsw_index(c: &mut Criterion) {
    init_hardware();

    let mut group = c.benchmark_group("hnsw_index");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(10);

    let runtime = tokio::runtime::Runtime::new().unwrap();
    // Use subset of standard dimensions for index tests
    let dimensions = vec![384, 768]; // MiniLM, BERT (smaller for index tests)
    let vector_counts = vec![64, 256]; // Reduced batch sizes for index operations

    for dimension in dimensions {
        for &count in &vector_counts {
            let vectors = generate_test_vectors(count, dimension);

            // Benchmark index creation and insertion
            group.bench_with_input(
                BenchmarkId::new("build", format!("dim_{}_count_{}", dimension, count)),
                &(dimension, &vectors),
                |bencher, (dim, vecs)| {
                    bencher.iter(|| {
                        runtime.block_on(async {
                            let config = AxisHnswConfig {
                                m: 16,
                                ef_construction: 200,
                                ef: 128,
                                max_layers: 16,
                                distance_metric: DistanceMetric::Cosine,
                                gamma: 1.0,
                                selectivity_min: 0.001,
                            };

                            let index = create_hnsw_index(config, *dim).unwrap();

                            for (i, vec) in vecs.iter().enumerate() {
                                index.add(format!("vec_{}", i), vec.clone()).await.unwrap();
                            }

                            black_box(index)
                        })
                    });
                },
            );

            // Benchmark search operations
            let config = AxisHnswConfig {
                m: 16,
                ef_construction: 200,
                ef: 128,
                max_layers: 16,
                distance_metric: DistanceMetric::Cosine,
                gamma: 1.0,
                selectivity_min: 0.001,
            };

            let index = runtime.block_on(async {
                let idx = create_hnsw_index(config, dimension).unwrap();
                for (i, vec) in vectors.iter().enumerate() {
                    idx.add(format!("vec_{}", i), vec.clone()).await.unwrap();
                }
                idx
            });

            let query = &vectors[0];
            group.bench_with_input(
                BenchmarkId::new("search", format!("dim_{}_count_{}", dimension, count)),
                query,
                |bencher, q| {
                    bencher.iter(|| {
                        runtime.block_on(async {
                            let results = index.search(q, 10, None).await;
                            black_box(results)
                        })
                    });
                },
            );
        }
    }

    group.finish();
}

/// Benchmark concurrent operations
fn bench_concurrent_operations(c: &mut Criterion) {
    init_hardware();

    let mut group = c.benchmark_group("concurrent_operations");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    let dimension = 768; // BERT dimension
    // Cap at 4 threads to avoid excessive thread spawning pressure on macOS
    let num_threads = vec![1, 2, 4];
    let operations_per_thread = 32;

    for &threads in &num_threads {
        group.throughput(Throughput::Elements(
            (threads * operations_per_thread) as u64,
        ));

        group.bench_with_input(
            BenchmarkId::new("distance_computation", threads),
            &threads,
            |bencher, &thread_count| {
                bencher.iter(|| {
                    let handles: Vec<_> = (0..thread_count)
                        .map(|_| {
                            std::thread::spawn(move || {
                                let compute = UnifiedDistanceCompute::new(DistanceMetric::Cosine);
                                let a: Vec<f32> =
                                    (0..dimension).map(|i| (i as f32).sin()).collect();
                                let b: Vec<f32> =
                                    (0..dimension).map(|i| (i as f32).cos()).collect();

                                for _ in 0..operations_per_thread {
                                    let result =
                                        compute.calculate_distance(&a, &b, &DistanceMetric::Cosine);
                                    black_box(result);
                                }
                            })
                        })
                        .collect();

                    for handle in handles {
                        handle.join().unwrap();
                    }
                });
            },
        );
    }

    group.finish();
}

// Configure with consistent settings across all benchmarks
criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(15)
        .measurement_time(std::time::Duration::from_secs(3))
        .warm_up_time(std::time::Duration::from_secs(1));
    targets = bench_distance_metrics,
              bench_vector_operations,
              bench_hnsw_index,
              bench_concurrent_operations
}
criterion_main!(benches);
