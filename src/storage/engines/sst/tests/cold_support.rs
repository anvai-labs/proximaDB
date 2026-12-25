//! Scaffolding shared by the `cold_*_test.rs` targets (TD-DELVEC-1): a
//! 4-dim SST collection on a temp dir, a unit-step record, and a file-backed
//! engine. The copies this replaced were the same code: `collection` and
//! [`record`] in `cold_delete_dv`, `cold_read_merge` and
//! `cold_recovery_reconcile`; [`make_engine`] in `cold_delete_dv`,
//! `cold_read_merge` and `cold_cascade_merge`; [`rec`] in `cold_cascade_merge`
//! and `cold_compaction_dv`, each with its own `DIM` constant where this takes
//! `dim`.
//!
//! Two near-copies stay where they were, because they are not the same:
//! `cold_cascade_merge`'s `collection` has dimension `DIM`, and
//! `cold_recovery_reconcile`'s engine installs a `ConfigFallbackResolver`.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;

use tempfile::TempDir;

use crate::proto::proximadb_v1::{
    Collection, CollectionConfig, StorageAssignment, StorageEngine, VectorRecord,
};
use crate::storage::engines::sst::{SstConfig, core::SstEngine};
use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
use proximadb_records::{EmbeddingCell, ProximaRecord};

/// A 4-dim SST collection whose `base_location` is `temp_dir`.
pub fn collection(id: &str, temp_dir: &TempDir) -> Collection {
    Collection {
        id: id.to_string(),
        config: Some(CollectionConfig {
            name: id.to_string(),
            dimension: 4,
            storage_engine: Some(StorageEngine::Sst as i32),
            ..Default::default()
        }),
        storage_assignment: Some(StorageAssignment {
            base_location: temp_dir.path().to_str().unwrap().to_string(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// A 4-dim legacy `VectorRecord` whose vector is `[i, 0, 0, 0]`.
pub fn record(oid: &str, i: usize) -> VectorRecord {
    VectorRecord {
        id: oid.to_string(),
        vector: vec![i as f32, 0.0, 0.0, 0.0],
        metadata: HashMap::new(),
        version: Some(1),
        timestamp: Some(i as i64),
        updated_at: None,
        expires_at: None,
        source: None,
    }
}

/// A `dim`-dimensional `ProximaRecord` on tenant `t`, with a deterministic
/// unit-step vector (`(i + d) * 0.1` for coordinate `d`).
pub fn rec(oid: &str, i: usize, dim: usize) -> ProximaRecord {
    let ts = 1_700_000_000_000_000_000 + i as i64;
    let mut r = ProximaRecord {
        oid: oid.into(),
        tenant_id: "t".into(),
        created_at_ns: ts,
        updated_at_ns: ts,
        ..Default::default()
    };
    let vec: Vec<f32> = (0..dim).map(|d| (i as f32 + d as f32) * 0.1).collect();
    r.embeddings
        .push(EmbeddingCell::new_fp32("", "dense", dim as u32, vec));
    r
}

/// Build synchronous, compaction-disabled `FlushParameters` for cold-tier DV tests.
pub fn flush_params(
    collection: &Collection,
    vector_records: Vec<ProximaRecord>,
    hints: HashMap<String, serde_json::Value>,
) -> crate::storage::traits::FlushParameters {
    crate::storage::traits::FlushParameters {
        collection_id: Some(collection.id.clone()),
        vector_records,
        force: true,
        synchronous: true,
        hints,
        timeout_ms: None,
        trigger_compaction: false,
        batch_ids: vec![],
        collection_config: Some(collection.clone()),
        estimated_size: 0,
        collection_properties: None,
    }
}

/// An SST engine on a local filesystem rooted at `base_path`.
pub async fn make_engine(base_path: &str) -> SstEngine {
    let fs_config = FilesystemConfig {
        default_fs: Some(format!("file://{base_path}")),
        ..Default::default()
    };
    let filesystem = Arc::new(FilesystemFactory::create(fs_config).await.unwrap());
    let distance_compute = Arc::new(UnifiedDistanceCompute::default());
    SstEngine::new_with_config(SstConfig::default(), filesystem, distance_compute)
        .await
        .unwrap()
}
