// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for the compaction test targets: the record and collection
//! builders, the flush driver with its quiescence wait, and the segment and
//! live-row inspectors. Each target used to carry its own copy of these helpers;
//! this is the single copy. Include it per test target with:
//!
//! ```ignore
//! #[path = "common/sst_compaction_fixture.rs"]
//! mod fixture;
//! ```
//!
//! and import what the test uses: `fixture::{BATCH, DIM, ROUNDS, TOP_K, collection,
//! compaction_ran, flush_batch, live_row_total, pax_segments, quiesce, record,
//! search_ids, vector_for}`.
//!
//! Record ids are `v{row:05}` (so row 17 is `v00017`); [`record`] and
//! [`collection`] are one shape — a different record or tag set is a different
//! fixture, not a parameter of this one.

#![allow(dead_code, unused_imports)]

use anyhow::Result;
use proximadb::compute::distance_computation::DistanceMetric;
use proximadb::core::search::{BlockPruneConfig, BlockPruneMode, SearchParams};
use proximadb::storage::engines::sst::SstEngine;
use proximadb::storage::traits::{
    FlushParameters, FlushResult, StorageQueryContext, StorageQueryMetadata, UnifiedStorageEngine,
};
use proximadb_proto::v1::{Collection, CollectionConfig, StorageAssignment, StorageEngine};
use proximadb_records::{EmbeddingCell, ProximaRecord};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const DIM: usize = 8;
pub const BATCH: usize = 64;
pub const ROUNDS: usize = 5;
pub const TOP_K: usize = 10;

pub fn vector_for(row: usize) -> Vec<f32> {
    let mut s = (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32
        })
        .collect()
}

pub fn record(row: usize) -> ProximaRecord {
    ProximaRecord {
        oid: format!("v{row:05}"),
        created_at_ns: 1_000 + row as i64,
        updated_at_ns: 1_000 + row as i64,
        record_version: 1,
        embeddings: vec![EmbeddingCell::new_fp32(
            "test",
            "dense_vector",
            DIM as u32,
            vector_for(row),
        )],
        ..ProximaRecord::default()
    }
}

pub fn next_object_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed).to_string()
}

pub fn collection(name: &str, base_location: &str) -> Collection {
    Collection {
        id: next_object_id(),
        config: Some(CollectionConfig {
            name: name.to_string(),
            dimension: DIM as u32,
            distance_metric: Some(DistanceMetric::Euclidean as i32),
            storage_engine: Some(StorageEngine::Sst as i32),
            tags: vec!["workload_profile:append".into(), "l0_threshold:2".into()],
            ..Default::default()
        }),
        storage_assignment: Some(StorageAssignment {
            base_location: base_location.to_string(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Flush `rows` (as [`record`]s) and return the engine's flush result, so a
/// caller can assert on it (`success`, `compaction_ran`, `compaction_error`).
pub async fn flush_batch(
    engine: &SstEngine,
    coll: &Collection,
    rows: std::ops::Range<usize>,
) -> Result<FlushResult> {
    let params = FlushParameters {
        collection_id: Some(coll.id.clone()),
        vector_records: rows.map(record).collect(),
        force: true,
        synchronous: true,
        collection_config: Some(coll.clone()),
        ..Default::default()
    };
    engine.do_flush(&params).await
}

/// Whether the flush's engine metrics report that compaction executed. A
/// flush can set `compaction_triggered` without running anything, so this —
/// not the flag — is what "compaction ran inline" means (TD-WLP-7).
pub fn compaction_ran(result: &FlushResult) -> bool {
    result
        .engine_metrics
        .get("compaction_ran")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

pub async fn quiesce(engine: &SstEngine) {
    if let Some(cm) = engine.compaction_manager() {
        let quiet = cm
            .await_compaction_quiescence(std::time::Duration::from_secs(60))
            .await;
        assert!(quiet, "compaction did not quiesce within 60s");
    }
}

pub fn pax_segments(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "pax") {
                out.push(p);
            }
        }
    }
    out
}

pub async fn search_ids(engine: &SstEngine, coll: &Collection, query: Vec<f32>) -> Vec<String> {
    let ctx = StorageQueryContext {
        search_params: Arc::new(SearchParams {
            query_vectors: Some(vec![query]),
            top_k: Some(TOP_K as u16),
            distance_metric: Some(DistanceMetric::Euclidean),
            block_prune: BlockPruneConfig {
                radius_k: 0.0,
                force_exact: false,
                mode: BlockPruneMode::Ratio,
                ratio: 1.0,
                min_keep: 1,
                max_keep: 0,
                min_blocks_override: Some(0),
            },
            ..Default::default()
        }),
        collection: Arc::new(coll.clone()),
        metadata: StorageQueryMetadata {
            collection_id: coll.id.clone(),
            ..Default::default()
        },
        user_context: None,
        tenant_context: None,
    };
    engine
        .search_vectors_unified(&ctx)
        .await
        .expect("search succeeds")
        .into_iter()
        .map(|r| r.id)
        .collect()
}

/// Sum of live rows via the footer (tail 16 B = footer_len + PAXSEG01; footer
/// prefix 9 B = version u8 + rows u64 LE).
pub fn live_row_total(segments: &[PathBuf]) -> u64 {
    segments
        .iter()
        .map(|p| {
            let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            assert!(bytes.len() >= 25, "{} too short", p.display());
            let tail = &bytes[bytes.len() - 16..];
            assert_eq!(&tail[8..], b"PAXSEG01", "{} missing PAX tail", p.display());
            let footer_len = u64::from_le_bytes(tail[0..8].try_into().unwrap()) as usize;
            let footer_start = bytes.len() - 16 - footer_len;
            assert_eq!(bytes[footer_start], 1, "{} footer version", p.display());
            u64::from_le_bytes(
                bytes[footer_start + 1..footer_start + 9]
                    .try_into()
                    .unwrap(),
            )
        })
        .sum()
}
