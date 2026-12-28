//! Canonical point-read collaborator for `VectorOperationsService`.
//!
//! Owns the WAL-to-persisted-engine boundary for get-by-id operations. A read
//! checks the write buffer first, then resolves the collection's persisted
//! storage assignment and delegates to that engine's neutral `point_lookup`
//! contract. Keeping this boundary in one place prevents protocol surfaces from
//! inventing SST-specific fallbacks that bypass HELIX/NOVA or object-store
//! routing.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use proximadb_records::ProximaRecord;

use crate::storage::persistence::write_ahead_log::WriteAheadLogManager;

use super::resolver::CollectionResolver;

/// Freshness order between two physical versions of one id: the later
/// `updated_at_ns` wins, then the tombstone wins an exact-tie (TD-MEMTABLE-MVCC-1
/// residual (e): the flushed read must not resurrect a row whose tombstone won
/// the memtable comparator pre-flush), then the higher `record_version`.
/// Used by get-by-id (choosing among flushed versions) and by both halves of
/// the storage-inclusive list merge — matching the memtable's `mvcc_is_newer`
/// on all three components.
pub(crate) fn is_fresher(candidate: &ProximaRecord, current: &ProximaRecord) -> bool {
    if candidate.updated_at_ns != current.updated_at_ns {
        return candidate.updated_at_ns > current.updated_at_ns;
    }
    // Exact-instant tie: tombstone wins BEFORE version (mandate 16d —
    // matching the memtable's mvcc_is_newer and the search path's
    // unflushed_supersedes; TD-MEMTABLE-MVCC-1 residual (e)).
    let tombstone = |r: &ProximaRecord| r.valid_to_ns == Some(0);
    if tombstone(candidate) != tombstone(current) {
        return tombstone(candidate);
    }
    candidate.record_version > current.record_version
}

/// The freshest of several physical versions of one id (see [`is_fresher`]).
pub(crate) fn freshest_version(records: Vec<ProximaRecord>) -> Option<ProximaRecord> {
    records.into_iter().reduce(|best, candidate| {
        if is_fresher(&candidate, &best) {
            candidate
        } else {
            best
        }
    })
}

/// Owns the handles required for a canonical point read. Constructed on demand
/// from cheap `Arc` clones by `VectorOperationsService::read_coordinator`.
pub(crate) struct VectorReadCoordinator {
    wal_manager: Arc<WriteAheadLogManager>,
    resolver: CollectionResolver,
}

impl VectorReadCoordinator {
    pub(crate) fn new(
        wal_manager: Arc<WriteAheadLogManager>,
        resolver: CollectionResolver,
    ) -> Self {
        Self {
            wal_manager,
            resolver,
        }
    }

    /// Fetch one canonical record by id, preferring the write buffer and then
    /// routing the persisted lookup through the collection's configured engine.
    pub(crate) async fn vector(
        &self,
        collection_id: &str,
        vector_id: &str,
        include_vector: bool,
        include_metadata: bool,
    ) -> Result<Option<ProximaRecord>> {
        let mut live = self
            .live_records(collection_id, &[vector_id.to_string()])
            .await?;
        Ok(live
            .remove(vector_id)
            .map(|record| Self::project(record, include_vector, include_metadata)))
    }

    /// The live records behind `ids`, by id. An id that no record holds, or whose
    /// newest copy is dead, is absent. The write buffer is scanned once, and
    /// the engine is asked once for all ids that the buffer does not answer.
    pub(crate) async fn live_records(
        &self,
        collection_id: &str,
        ids: &[String],
    ) -> Result<HashMap<String, ProximaRecord>> {
        // Writes are keyed by the catalog-owned numeric object id. Resolve a
        // caller-facing name/alias at the same boundary before consulting
        // either read tier; otherwise a just-written WAL record is invisible
        // until flush merely because the caller used the collection name.
        let collection_id = self
            .resolver
            .resolve_collection_object_id(collection_id)
            .await?
            .to_string();
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        // The unflushed winners, tombstones included. A winner with a vector is
        // served as the newest copy. A tombstone or a row without a vector is compared with
        // the flushed copies first.
        let mut newest = self
            .wal_manager
            .search_latest_versions(&collection_id, &ids.iter().map(String::as_str).collect())
            .await?;
        let to_read: Vec<String> = ids
            .iter()
            .filter(|id| !newest.get(*id).is_some_and(ProximaRecord::has_vector))
            .cloned()
            .collect();
        if !to_read.is_empty() {
            let collection = self.resolver.get_or_load_collection(&collection_id).await?;
            let storage_assignment = collection.storage_assignment.as_ref();
            let base_path = storage_assignment
                .map(|assignment| assignment.base_location.as_str())
                .unwrap_or("");
            let identity = crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                storage_assignment,
            );
            let engine = self
                .resolver
                .get_engine_for_collection(&collection_id)
                .await?;
            // `point_lookup` returns EVERY flushed version of an id, unordered
            // (SST filters `read_all_records` by oid). Taking the first one
            // served a superseded version: update → flush → GET returned the
            // pre-update record.
            let mut versions: HashMap<String, Vec<ProximaRecord>> = HashMap::new();
            for record in engine
                .point_lookup(&collection_id, base_path, &to_read, identity)
                .await?
            {
                versions.entry(record.oid.clone()).or_default().push(record);
            }
            for (id, versions) in versions {
                let Some(stored) = freshest_version(versions) else {
                    continue;
                };
                // The newest copy decides, the unflushed one on a tie.
                if newest.get(&id).is_none_or(|unflushed: &ProximaRecord| {
                    stored.version_key().supersedes(&unflushed.version_key())
                }) {
                    newest.insert(id, stored);
                }
            }
        }
        // If the newest copy is dead, so is the row.
        newest.retain(|_, record| !record.is_dead(now_ns));
        Ok(newest)
    }

    /// Apply the get-by-id projection (drop the vector and/or props on request).
    ///
    /// (Associated fn so the WAL-hit early return and the storage path share it.)
    fn project(
        mut record: ProximaRecord,
        include_vector: bool,
        include_metadata: bool,
    ) -> ProximaRecord {
        if !include_vector {
            record.embeddings.clear();
        }
        if !include_metadata {
            record.props.clear();
        }
        record
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn freshest_version_prefers_later_update_then_higher_version() {
        let v = |oid: &str, updated: i64, version: u64| super::ProximaRecord {
            oid: oid.to_string(),
            updated_at_ns: updated,
            record_version: version,
            ..Default::default()
        };
        // Order of the input must not matter (point_lookup is unordered).
        for input in [
            vec![v("x", 10, 0), v("x", 20, 0)],
            vec![v("x", 20, 0), v("x", 10, 0)],
        ] {
            assert_eq!(super::freshest_version(input).unwrap().updated_at_ns, 20);
        }
        let tied = super::freshest_version(vec![v("x", 10, 2), v("x", 10, 1)]).unwrap();
        assert_eq!(
            tied.record_version, 2,
            "equal stamps fall back to the version"
        );
        assert!(super::freshest_version(Vec::new()).is_none());
    }

    /// TD-MEMTABLE-MVCC-1 residual (e): at an exact-timestamp tie, the
    /// tombstone must win over a higher-version live copy — matching the
    /// memtable's mvcc_is_newer and the search path's unflushed_supersedes.
    /// Without this, a delete → flush sequence RESURRECTS the row: the
    /// memtable correctly picks the tombstone (dead pre-flush), but the
    /// flushed read picks the live copy (alive post-flush).
    #[test]
    fn freshest_version_tombstone_wins_exact_tie_over_higher_version() {
        let live = super::ProximaRecord {
            oid: "x".to_string(),
            updated_at_ns: 100,
            record_version: 2,
            valid_to_ns: None,
            ..Default::default()
        };
        let tombstone = super::ProximaRecord {
            oid: "x".to_string(),
            updated_at_ns: 100, // EXACT tie
            record_version: 0,
            valid_to_ns: Some(0), // dead
            ..Default::default()
        };
        // Both orderings must pick the tombstone
        for input in [
            vec![live.clone(), tombstone.clone()],
            vec![tombstone.clone(), live.clone()],
        ] {
            let winner = super::freshest_version(input).unwrap();
            assert!(
                winner.valid_to_ns == Some(0),
                "TD-MEMTABLE-MVCC-1 (e): the tombstone must win an exact-tie over a higher-version live copy; got valid_to_ns={:?} version={}",
                winner.valid_to_ns,
                winner.record_version
            );
        }
    }

    use async_trait::async_trait;
    use dashmap::DashMap;
    use tempfile::TempDir;
    use tokio::sync::Mutex;

    use crate::storage::traits::{
        CompactionParameters, CompactionResult, FlushParameters, FlushResult,
        StorageFormatStrategy, StorageQueryContext, UnifiedStorageFormat,
    };

    use super::*;

    type PointLookupCall = (
        String,
        String,
        Vec<String>,
        Option<crate::core::stable_id::CollectionIdentity>,
    );

    struct PointLookupProbeEngine {
        record: ProximaRecord,
        calls: Arc<Mutex<Vec<PointLookupCall>>>,
    }

    #[async_trait]
    impl UnifiedStorageFormat for PointLookupProbeEngine {
        fn engine_name(&self) -> &'static str {
            "point-lookup-probe"
        }

        fn engine_version(&self) -> &'static str {
            "1"
        }

        fn strategy(&self) -> StorageFormatStrategy {
            StorageFormatStrategy::Helix
        }

        async fn do_flush(&self, _params: &FlushParameters) -> Result<FlushResult> {
            Ok(FlushResult::default())
        }

        async fn do_compact(&self, _params: &CompactionParameters) -> Result<CompactionResult> {
            Ok(CompactionResult::default())
        }

        async fn collect_engine_metrics(&self) -> Result<HashMap<String, serde_json::Value>> {
            Ok(HashMap::new())
        }

        async fn vector_by_id(
            &self,
            _collection_id: &str,
            _base_path: &str,
            _vector_id: &str,
        ) -> Result<Option<ProximaRecord>> {
            Ok(None)
        }

        async fn point_lookup(
            &self,
            collection_id: &str,
            base_path: &str,
            ids: &[String],
            identity: Option<crate::core::stable_id::CollectionIdentity>,
        ) -> Result<Vec<ProximaRecord>> {
            self.calls.lock().await.push((
                collection_id.to_string(),
                base_path.to_string(),
                ids.to_vec(),
                identity,
            ));
            Ok(ids
                .iter()
                .any(|id| id == &self.record.oid)
                .then(|| self.record.clone())
                .into_iter()
                .collect())
        }

        async fn search_vectors_unified(
            &self,
            _ctx: &StorageQueryContext,
        ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
            Ok(Vec::new())
        }
    }

    fn record_with_vector(id: &str, values: Vec<f32>) -> ProximaRecord {
        ProximaRecord {
            oid: id.to_string(),
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "default",
                "vector",
                values.len() as u32,
                values,
            )],
            ..Default::default()
        }
    }

    async fn create_test_coordinator() -> Result<(
        VectorReadCoordinator,
        Arc<Mutex<Vec<PointLookupCall>>>,
        TempDir,
    )> {
        let temp_dir = TempDir::new()?;
        let wal_config = crate::storage::persistence::write_ahead_log::WALConfig::default();
        let wal_manager = Arc::new(
            crate::storage::persistence::write_ahead_log::WriteAheadLogManager::new(
                std::sync::Arc::new(
                    crate::storage::persistence::write_ahead_log::WalContext::new(),
                ),
                wal_config,
            )
            .await?,
        );

        let metadata_url = format!("file://{}", temp_dir.path().join("metadata").display());
        let mut config = crate::core::Config::default();
        config.storage.metadata_url = metadata_url.clone();
        let catalog_manager = Arc::new(crate::catalog::CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &metadata_url)
            .await?;
        let collection_port = Arc::new(
            crate::services::collection::manager::CollectionService::new(config.storage)
                .await?
                .with_catalog_manager(catalog_manager),
        );

        let collection_id = "13";
        let base_path = "adls://proximadb/collections";
        let collection_cache = Arc::new(DashMap::new());
        collection_cache.insert(
            13,
            Arc::new(crate::proto::proximadb_v1::Collection {
                id: collection_id.to_string(),
                config: Some(crate::proto::proximadb_v1::CollectionConfig {
                    name: collection_id.to_string(),
                    storage_engine: Some(crate::proto::proximadb_v1::StorageEngine::Helix as i32),
                    ..Default::default()
                }),
                storage_assignment: Some(crate::proto::proximadb_v1::StorageAssignment {
                    primary_path: base_path.to_string(),
                    base_location: base_path.to_string(),
                    engine: crate::proto::proximadb_v1::StorageEngine::Helix as i32,
                    typed_account_id: Some(7),
                    typed_namespace_id: Some(11),
                    typed_collection_id: Some(13),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        );

        let calls = Arc::new(Mutex::new(Vec::new()));
        let engine_cache: Arc<
            DashMap<crate::core::stable_id::CollectionObjectId, Arc<dyn UnifiedStorageFormat>>,
        > = Arc::new(DashMap::new());
        engine_cache.insert(
            13,
            Arc::new(PointLookupProbeEngine {
                record: record_with_vector("persisted-record", vec![1.0, 2.0, 3.0]),
                calls: calls.clone(),
            }),
        );

        let resolver = CollectionResolver::new(
            collection_cache,
            engine_cache,
            collection_port,
            wal_manager.clone(),
        );
        Ok((
            VectorReadCoordinator::new(wal_manager, resolver),
            calls,
            temp_dir,
        ))
    }

    /// An engine may read all of its files for one lookup, so many ids are one.
    #[tokio::test]
    async fn many_ids_are_one_engine_lookup() {
        let (coordinator, calls, _temp_dir) = create_test_coordinator().await.unwrap();
        let ids = ["new-1", "persisted-record", "new-2"].map(str::to_string);

        let live = coordinator.live_records("13", &ids).await.unwrap();

        assert_eq!(live.keys().collect::<Vec<_>>(), ["persisted-record"]);
        let calls = calls.lock().await;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].2, ids);
    }

    #[tokio::test]
    async fn wal_miss_routes_to_collection_engine_and_object_store_base_path() {
        let (coordinator, calls, _temp_dir) = create_test_coordinator().await.unwrap();

        let record = coordinator
            .vector("13", "persisted-record", true, true)
            .await
            .unwrap()
            .expect("configured HELIX engine should serve the recovered record");

        assert_eq!(record.oid, "persisted-record");
        assert_eq!(record.embeddings.len(), 1);
        assert_eq!(
            calls.lock().await.as_slice(),
            &[(
                "13".to_string(),
                "adls://proximadb/collections".to_string(),
                vec!["persisted-record".to_string()],
                Some(crate::core::stable_id::CollectionIdentity {
                    account_id: 7,
                    namespace_id: 11,
                    collection_id: 13,
                }),
            )]
        );
    }
}
