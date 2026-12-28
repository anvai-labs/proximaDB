//! TD-DELVEC-2 Step 1 integration tests: SST supersede-on-upsert deletion
//! vectors, MVCC snapshot correctness, zero-self-deletion structural guard,
//! and moved-vector non-resurface on both exact scan AND RaBitQ ANN cascade.

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::Arc;

    use anyhow::Result;
    use tempfile::TempDir;

    use super::super::cold_support::flush_params;
    use crate::core::search::{SearchMode, SearchParams};
    use crate::proto::proximadb_v1::{
        Collection, CollectionConfig, StorageAssignment, StorageEngine,
    };
    use crate::services::collection::manager::CollectionService;
    use crate::services::operations::vectors::VectorOperationsService;
    use crate::storage::engines::sst::segment_format::{
        read_segment_records, write_pax_segment_with_f32_tier,
    };
    use crate::storage::engines::sst::{SstConfig, core::SstEngine};
    use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
    use crate::storage::persistence::write_ahead_log::{WALConfig, WriteAheadLogManager};
    use crate::storage::trait_components::path_resolver::ConfigFallbackResolver;
    use crate::storage::traits::{StorageQueryContext, UnifiedStorageFormat};
    use proximadb_block_format::VectorQuant;
    use proximadb_distance_kernel::DistanceMetric;
    use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
    use proximadb_records::{EmbeddingCell, ProximaRecord};

    /// RaBitQ needs a non-trivial dimension; 64 mirrors `cold_cascade_merge_test`.
    const DIM: usize = 64;
    const VICTIM: &str = "moved_victim";

    fn make_record(
        oid: &str,
        vector: Vec<f32>,
        version: u64,
        ts_ns: i64,
        valid_to_ns: Option<i64>,
    ) -> ProximaRecord {
        ProximaRecord {
            oid: oid.to_string(),
            tenant_id: proximadb_tenant::DEFAULT_TENANT.to_string(),
            embeddings: vec![EmbeddingCell::new_fp32("", "dense", DIM as u32, vector)],
            created_at_ns: ts_ns,
            updated_at_ns: ts_ns,
            record_version: version,
            valid_to_ns,
            ..Default::default()
        }
    }

    /// Vector aligned with axis 0 — top-1 match for `query_near_v1`.
    fn v1_near_vector() -> Vec<f32> {
        let mut v = vec![0.0_f32; DIM];
        v[0] = 1.0;
        v
    }

    /// Vector moved orthogonal / opposite to axis 0 — far from `query_near_v1`.
    fn v2_far_vector() -> Vec<f32> {
        let mut v = vec![0.0_f32; DIM];
        v[0] = -1.0;
        v[DIM - 1] = 0.5;
        v
    }

    /// Filler vectors spread across middle dimensions (moderate cosine similarity
    /// to neither v1 nor v2, so live fillers remain searchable).
    fn filler_vector(i: usize) -> Vec<f32> {
        (0..DIM)
            .map(|d| {
                if d == 0 {
                    0.15
                } else {
                    (((i * 31 + d * 17) % 97) as f32 / 97.0) + 0.05
                }
            })
            .collect()
    }

    /// Build a real `VectorOperationsService` + `SstEngine` + `WriteAheadLogManager`
    /// rooted at `temp_dir`, with `ConfigFallbackResolver` wired so
    /// `list_pax_segments` / `resolve_oid_positions` find the exact flushed `.pax`
    /// segments.
    async fn build_sst_vector_service(
        temp_dir: &TempDir,
        collection_name: &str,
    ) -> Result<(Arc<VectorOperationsService>, Arc<SstEngine>, Collection)> {
        let data_root = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_root)?;
        let data_root_str = data_root.to_string_lossy().into_owned();
        let data_root_url = format!("file://{data_root_str}");

        let fs_config = FilesystemConfig {
            default_fs: Some(data_root_url.clone()),
            ..Default::default()
        };
        let filesystem = Arc::new(FilesystemFactory::create(fs_config).await?);
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());
        let sst_engine = Arc::new(
            SstEngine::new_with_config(SstConfig::default(), filesystem, distance_compute)
                .await?
                .with_path_resolver(Arc::new(ConfigFallbackResolver::new(data_root_url.clone()))),
        );

        let mut config = crate::core::Config::default();
        config.storage.storage_locations = vec![crate::core::config::StorageLocation {
            url: data_root_str.clone(),
            weight: 1,
            tags: vec![],
            io_budget: None,
        }];
        let metadata_url = format!("file://{}", temp_dir.path().join("metadata").display());
        config.storage.metadata_url = metadata_url.clone();

        let wal_manager = Arc::new(
            WriteAheadLogManager::new(
                Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new()),
                WALConfig::default(),
            )
            .await?,
        );
        let catalog_manager = Arc::new(crate::catalog::CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &metadata_url)
            .await?;
        let collection_port: Arc<dyn proximadb_runtime::CollectionPort> = Arc::new(
            CollectionService::new(config.storage.clone())
                .await?
                .with_catalog_manager(catalog_manager),
        );
        let axis_cfg = crate::index::axis::types::AxisConfig::default();
        let axis_manager =
            Arc::new(crate::index::axis::management::manager::AxisManager::new(axis_cfg).await?);
        let collection_cfg = CollectionConfig {
            name: collection_name.to_string(),
            dimension: DIM as u32,
            storage_engine: Some(StorageEngine::Sst as i32),
            ..Default::default()
        };
        let mut collection = collection_port
            .create_collection(collection_cfg, None)
            .await?;
        collection.storage_assignment = Some(StorageAssignment {
            base_location: data_root_str,
            ..Default::default()
        });

        let service = Arc::new(VectorOperationsService::new(
            sst_engine.clone(),
            wal_manager,
            axis_manager,
            collection_port,
        ));

        Ok((service, sst_engine, collection))
    }

    fn exact_query_ctx(
        collection: &Collection,
        query: Vec<f32>,
        top_k: u16,
    ) -> StorageQueryContext {
        // Exact scan + non-cascade metric (Manhattan) routes through `search_pax_file_exact`.
        let params = Arc::new(SearchParams {
            vector: Some(query),
            top_k: Some(top_k),
            distance_metric: Some(DistanceMetric::Manhattan),
            search_mode: SearchMode::Exact,
            ..Default::default()
        });
        StorageQueryContext::new(params, Arc::new(collection.clone()))
    }

    fn cascade_query_ctx(
        collection: &Collection,
        query: Vec<f32>,
        top_k: u16,
    ) -> StorageQueryContext {
        // Unfiltered Cosine query routes through the coalesced RaBitQ cascade (`try_pax_cascade`).
        let params = Arc::new(SearchParams {
            vector: Some(query),
            top_k: Some(top_k),
            distance_metric: Some(DistanceMetric::Cosine),
            ..Default::default()
        });
        StorageQueryContext::new(params, Arc::new(collection.clone()))
    }

    /// TD-DELVEC-2 Step 1 Acceptance Case (delete + TTL-expire variants):
    /// 1. Flush v1 (near query vector) + fillers into a coalesced RaBitQ PAX
    ///    segment S1.
    /// 2. Upsert v2 (same ID, vector MOVED far from query!) through
    ///    `VectorOperationsService::insert_records_with_tenant_context`.
    /// 3. Verify S1's `.dv` marks v1's position at v2's WAL LSN with exact
    ///    MVCC snapshot semantics (`lsn - 1` => false, `lsn` => true), and
    ///    v2 is NOT marked.
    /// 4. Flush v2 (either deleted or expired) into S2.
    /// 5. Verify BOTH exact scan AND RaBitQ ANN cascade NEVER resurface v1!
    #[tokio::test]
    async fn moved_vector_upsert_marks_v1_dv_and_never_resurfaces_exact_and_cascade() -> Result<()>
    {
        for use_ttl_expiry in [false, true] {
            let temp_dir = TempDir::new()?;
            let coll_name = if use_ttl_expiry {
                "cold_supersede_moved_ttl"
            } else {
                "cold_supersede_moved_delete"
            };
            let (service, engine, collection) =
                build_sst_vector_service(&temp_dir, coll_name).await?;

            // Write coalesced RaBitQ segment S1 containing fillers + v1 (near query).
            let storage_url = StorageQueryContext::new(
                Arc::new(SearchParams::default()),
                Arc::new(collection.clone()),
            )
            .collection_storage_path()
            .expect("collection storage path");
            tokio::fs::create_dir_all(&storage_url).await?;

            let now_ns = proximadb_kernel::time::now_unix_ns();
            let mut s1_records: Vec<ProximaRecord> = (0..12)
                .map(|i| make_record(&format!("filler_{i:02}"), filler_vector(i), 1, now_ns, None))
                .collect();
            s1_records.push(make_record(VICTIM, v1_near_vector(), 1, now_ns, None));

            // Advance the WAL/memtable sequence with v1's initial write (just as
            // production does before flushing v1 into S1) so the subsequent
            // superseding v2 upsert receives a strictly positive LSN (`>= 1`),
            // allowing MVCC snapshot assertions at `v2_lsn - 1` vs `v2_lsn`.
            let init_res = service
                .insert_records_with_tenant_context(&collection.id, s1_records.clone(), None)
                .await?;
            assert!(init_res.success, "v1 initial insert must succeed");

            let s1_local = format!("{storage_url}/L0_00001_s1.pax");
            write_pax_segment_with_f32_tier(
                Path::new(&s1_local),
                &s1_records,
                &collection.id,
                1,
                VectorQuant::RaBitQ,
                true,
                None,
                None,
            )?;

            // Resolve v1's exact on-disk segment URL & row position in S1.
            let v1_hits = engine.resolve_oid_positions(&collection.id, VICTIM).await?;
            assert_eq!(v1_hits.len(), 1, "v1 must resolve to S1");
            let (s1_seg, v1_pos) = v1_hits[0].clone();

            // Positive control: v1 is visible on both exact and RaBitQ cascade scans.
            let pre_exact = engine
                .search_vectors_unified(&exact_query_ctx(&collection, v1_near_vector(), 16))
                .await?;
            let pre_cascade = engine
                .search_vectors_unified(&cascade_query_ctx(&collection, v1_near_vector(), 16))
                .await?;
            assert!(
                pre_exact.iter().any(|h| h.id == VICTIM),
                "pre-upsert exact scan must find v1"
            );
            assert!(
                pre_cascade.iter().any(|h| h.id == VICTIM),
                "pre-upsert RaBitQ cascade scan must find v1"
            );

            // Upsert v2 (moved far from query!) through VectorOperationsService.
            // For the TTL variant, set valid_to_ns in the past so once flushed v2 is
            // already expired.
            let v2_valid_to = if use_ttl_expiry {
                Some(now_ns - 1_000_000_000)
            } else {
                None
            };
            let v2_record = make_record(VICTIM, v2_far_vector(), 2, now_ns + 10_000, v2_valid_to);
            let upsert_res = service
                .insert_records_with_tenant_context(&collection.id, vec![v2_record.clone()], None)
                .await?;
            assert!(upsert_res.success, "v2 upsert must succeed");

            // S1's DV sidecar MUST now have v1's position marked at v2's LSN,
            // with MVCC snapshot correctness.
            let dv = engine
                .deletion_vector_store
                .as_ref()
                .expect("DV store armed under cold-deletion-vectors");
            let s1_dv = dv
                .get(&s1_seg)
                .await
                .expect("S1 must have a DV entry immediately after v2 upsert");
            let v2_lsn = s1_dv
                .delete_gen(v1_pos)
                .expect("v1 position must have a deletion LSN after v2 upsert");
            assert!(v2_lsn > 0, "v2 LSN must be > 0, got {v2_lsn}");
            assert!(
                !dv.is_deleted_as_of(&s1_seg, v1_pos, v2_lsn - 1).await,
                "MVCC: v1 must remain visible at snapshot (v2_lsn - 1)"
            );
            assert!(
                dv.is_deleted_as_of(&s1_seg, v1_pos, v2_lsn).await,
                "MVCC: v1 must be deleted at snapshot v2_lsn"
            );
            assert!(
                Path::new(&format!("{s1_local}.dv")).exists(),
                "S1.dv sidecar must be persisted to disk"
            );

            // Flush v2 into a second coalesced RaBitQ segment S2.
            // Include > top_k closer live fillers in S2 so that on the
            // TTL-expiry variant S2's top-k shortlist drops far-away v2_record
            // before stage-1 NewestVersionIndex can see it — proving that
            // suppression of v1 in S1 non-vacuously depends on S1's DV.
            let mut s2_records = vec![v2_record];
            for i in 0..24usize {
                s2_records.push(make_record(
                    &format!("s2_filler_{i:02}"),
                    filler_vector(100 + i),
                    1,
                    now_ns + 10_000,
                    None,
                ));
            }
            let s2_local = format!("{storage_url}/L0_00002_s2.pax");
            write_pax_segment_with_f32_tier(
                Path::new(&s2_local),
                &s2_records,
                &collection.id,
                1,
                VectorQuant::RaBitQ,
                true,
                None,
                None,
            )?;

            // Confirm v2 in S2 was NOT marked deleted by the upsert.
            let s2_on_disk = read_segment_records(&std::fs::read(&s2_local)?, &[], &[], None)?;
            let v2_pos = s2_on_disk
                .iter()
                .position(|r| r.oid == VICTIM)
                .expect("v2 in S2") as u32;
            let s2_url = format!("file://{s2_local}");
            assert!(
                !dv.is_deleted_as_of(&s2_url, v2_pos, u64::MAX).await,
                "live v2 in S2 must NOT be marked deleted by its own upsert"
            );

            if !use_ttl_expiry {
                // Delete v2 through VectorOperationsService (which marks S2's DV).
                let del_res = service
                    .delete_records_with_tenant_context(
                        &collection.id,
                        vec![VICTIM.to_string()],
                        None,
                    )
                    .await?;
                assert!(del_res.success, "v2 delete must succeed");
                assert!(
                    dv.is_deleted_as_of(&s2_url, v2_pos, u64::MAX).await,
                    "S2 v2 must be marked deleted after explicit delete"
                );
            }

            // Now query near v1's original vector (top_k = 8 < 24 closer S2
            // fillers): BOTH exact scan AND RaBitQ cascade scan must NEVER
            // resurface v1 (while still returning live fillers).
            let post_exact = engine
                .search_vectors_unified(&exact_query_ctx(&collection, v1_near_vector(), 8))
                .await?;
            let post_cascade = engine
                .search_vectors_unified(&cascade_query_ctx(&collection, v1_near_vector(), 8))
                .await?;

            assert!(
                post_exact.iter().any(|h| h.id.contains("filler_")),
                "exact scan positive control: live fillers must still be returned"
            );
            assert!(
                post_cascade.iter().any(|h| h.id.contains("filler_")),
                "cascade scan positive control: live fillers must still be returned"
            );
            assert!(
                !post_exact.iter().any(|h| h.id == VICTIM),
                "exact scan (ttl={use_ttl_expiry}) must NEVER resurface superseded v1: {:?}",
                post_exact.iter().map(|h| &h.id).collect::<Vec<_>>()
            );
            assert!(
                !post_cascade.iter().any(|h| h.id == VICTIM),
                "RaBitQ cascade scan (ttl={use_ttl_expiry}) must NEVER resurface superseded v1: {:?}",
                post_cascade.iter().map(|h| &h.id).collect::<Vec<_>>()
            );
        }

        Ok(())
    }

    /// TD-DELVEC-2 Step 1 Zero Self-Deletion Structural Guard Test:
    ///
    /// Simulates the exact concurrent-flush race where v2 is ALREADY flushed
    /// into a new segment S2 BEFORE `mark_superseded_flushed_positions` runs
    /// (for example via `spawn_inline_flush` or `AutoFlushDriver`). Because
    /// `pre_existing_segments` was snapshotted BEFORE the WAL append, S2 is
    /// absent from `pre_existing_segments`, so marking marks ONLY `(S1, pos_v1)`
    /// and NEVER `(S2, pos_v2)` — leaving v2 visible in both exact and RaBitQ
    /// cascade searches.
    #[tokio::test]
    async fn pre_append_snapshot_guard_never_self_deletes_concurrently_flushed_v2() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let (service, engine, collection) =
            build_sst_vector_service(&temp_dir, "cold_supersede_no_self_delete").await?;

        let now_ns = proximadb_kernel::time::now_unix_ns();
        let v1 = make_record(VICTIM, v1_near_vector(), 1, now_ns, None);
        let res1 = engine
            .do_flush(&flush_params(&collection, vec![v1], HashMap::new()))
            .await?;
        assert!(res1.success && res1.file_paths.len() == 1);

        // Step 1 (pre-append): snapshot published .pax segments -> contains ONLY S1.
        let pre_existing_segments = engine.list_pax_segments(&collection.id).await?;
        assert_eq!(
            pre_existing_segments.len(),
            1,
            "pre-append snapshot must contain exactly S1"
        );

        // Step 2 (concurrent flush race): v2 is materialized into brand-new S2
        // BEFORE `mark_superseded_flushed_positions` executes!
        let v2 = make_record(VICTIM, v2_far_vector(), 2, now_ns + 50_000, None);
        let res2 = engine
            .do_flush(&flush_params(&collection, vec![v2], HashMap::new()))
            .await?;
        assert!(res2.success && res2.file_paths.len() == 1);

        // Verify both S1 and S2 are now live on disk and both contain VICTIM.
        let all_hits = engine.resolve_oid_positions(&collection.id, VICTIM).await?;
        assert_eq!(
            all_hits.len(),
            2,
            "both S1 and S2 must be on disk containing VICTIM before marking"
        );
        let s1_norm = crate::storage::engines::sst::oid_resolve::normalize_segment_path(
            &pre_existing_segments[0],
        );
        let (s1_seg, s1_pos) = all_hits
            .iter()
            .find(|(seg, _)| {
                crate::storage::engines::sst::oid_resolve::normalize_segment_path(seg) == s1_norm
            })
            .cloned()
            .expect("S1 hit");
        let (s2_seg, s2_pos) = all_hits
            .iter()
            .find(|(seg, _)| {
                crate::storage::engines::sst::oid_resolve::normalize_segment_path(seg) != s1_norm
            })
            .cloned()
            .expect("S2 hit");

        // Step 3 (post-append DV mark): runs with the pre-append snapshot `[S1]`.
        let v2_lsn = 250u64;
        service
            .mark_superseded_flushed_positions(
                &collection.id,
                &[VICTIM.to_string()],
                &[v2_lsn],
                &pre_existing_segments,
            )
            .await;

        let dv = engine
            .deletion_vector_store
            .as_ref()
            .expect("DV store armed");

        // S1 (v1) MUST be marked deleted at v2_lsn (and NOT before).
        assert!(
            !dv.is_deleted_as_of(&s1_seg, s1_pos, v2_lsn - 1).await,
            "S1 v1 must remain visible before v2_lsn"
        );
        assert!(
            dv.is_deleted_as_of(&s1_seg, s1_pos, v2_lsn).await,
            "S1 v1 must be marked deleted at v2_lsn"
        );

        // S2 (v2) MUST NOT be marked deleted (zero self-deletion!).
        assert!(
            !dv.is_deleted_as_of(&s2_seg, s2_pos, u64::MAX).await,
            "concurrently flushed S2 holding v2 MUST NEVER be self-deleted"
        );

        // Search near v2 confirms live v2 is returned on both exact and cascade scans.
        let exact_hits = engine
            .search_vectors_unified(&exact_query_ctx(&collection, v2_far_vector(), 5))
            .await?;
        assert!(
            exact_hits.iter().any(|h| h.id == VICTIM),
            "v2 must remain visible in exact search after supersede marking"
        );
        let cascade_hits = engine
            .search_vectors_unified(&cascade_query_ctx(&collection, v2_far_vector(), 5))
            .await?;
        assert!(
            cascade_hits.iter().any(|h| h.id == VICTIM),
            "v2 must remain visible in RaBitQ cascade search after supersede marking"
        );
        Ok(())
    }
}
