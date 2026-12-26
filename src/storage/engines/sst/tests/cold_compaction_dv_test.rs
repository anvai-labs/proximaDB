//! TD-DELVEC-1 WI-6 test: compaction's `build_deleted_oids` collects the oids
//! deleted (DV bit set) across the input segments — the core of compaction
//! DV-awareness (a DV-deleted row is physically dropped at the merge, else it
//! resurrects in the compacted output).
//!
//! Writes a coalesced RaBitQ `.pax` (OID resolver embedded) → marks one position
//! deleted in a `.dv` → asserts a fresh `build_deleted_oids` pass (as compaction
//! runs it, with a fresh `DeletionVectorStore` loading the `.dv` from disk)
//! collects exactly that oid, not the live ones. In-crate so it can call the
//! `pub(crate)` feature-gated associated fn + the segment helpers.

#[cfg(test)]
mod tests {
    use super::super::cold_support::rec;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use anyhow::Result;
    use tempfile::TempDir;

    use crate::storage::engines::sst::compaction::Compaction;
    use crate::storage::engines::sst::deletion_vector_store::DeletionVectorStore;
    use crate::storage::engines::sst::segment_format::{read_segment_records, write_pax_segment};
    use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
    use proximadb_block_format::VectorQuant;
    use proximadb_records::ProximaRecord;

    /// RaBitQ needs a non-trivial dimension; 64 mirrors the coalesced-cascade tests.
    const DIM: usize = 64;

    #[tokio::test]
    async fn build_deleted_oids_collects_dv_deleted_oids_only() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let base = temp_dir.path().to_str().unwrap().to_string();
        let pax_local = format!("{base}/seg.pax");
        let seg = format!("file://{pax_local}");

        // Write a coalesced RaBitQ segment (OID resolver embedded in the footer).
        let records: Vec<ProximaRecord> = (0..3).map(|i| rec(&format!("r{i}"), i, DIM)).collect();
        write_pax_segment(
            Path::new(&pax_local),
            &records,
            "col",
            1,
            VectorQuant::RaBitQ,
            None,
            None, // destination_url
        )?;

        // Find r1's on-disk row position (the space the DV keys on).
        let bytes = std::fs::read(&pax_local)?;
        let on_disk = read_segment_records(&bytes, &[], &[], None)?;
        let r1_pos = on_disk
            .iter()
            .position(|r| r.oid == "r1")
            .expect("r1 in segment") as u32;

        // Filesystem rooted at the temp dir.
        let mut fs_config = FilesystemConfig::default();
        fs_config.default_fs = Some(format!("file://{base}"));
        let fs = Arc::new(FilesystemFactory::create(fs_config).await?);

        // Mark r1 deleted (writes `{seg}.dv` — disk-authoritative).
        let dv_marker = DeletionVectorStore::new(fs.clone());
        assert!(
            dv_marker.mark_deleted(&seg, r1_pos, 100).await?,
            "r1 mark should be newly-set"
        );

        // A FRESH DV store (as compaction uses it) loads `{seg}.dv` from disk.
        let dv_store = DeletionVectorStore::new(fs.clone());
        let deleted = Compaction::build_deleted_oids(&fs, &dv_store, &[PathBuf::from(&seg)]).await;

        assert!(
            deleted.contains("r1"),
            "the DV-deleted oid r1 must be collected: {deleted:?}"
        );
        assert!(
            !deleted.contains("r0") && !deleted.contains("r2"),
            "live oids r0/r2 must not be collected: {deleted:?}"
        );
        Ok(())
    }

    /// TD-DELVEC-2 Step 1: compaction DV coherence + per-segment positional
    /// filtering.
    ///
    /// When S1 holds superseded v1 (marked deleted in S1's DV) and S2 holds live
    /// v2 of the SAME oid (NOT marked in S2's DV), canonical compaction over
    /// `[S1, S2]` MUST:
    /// 1. drop S1's superseded v1 while preserving S2's live v2 in the output;
    /// 2. NOT report the superseded oid as deleted (since v2 survived);
    /// 3. evict S1 from the shared live `DeletionVectorStore` (no stale orphan
    ///    entries left behind in `SstEngine`'s in-memory DV store) and remove
    ///    `S1.dv` from storage.
    #[tokio::test]
    async fn compaction_preserves_live_superseding_v2_and_evicts_retired_dv_from_shared_store()
    -> Result<()> {
        use crate::storage::engines::sst::SstConfig;

        let temp_dir = TempDir::new()?;
        let base = temp_dir.path().to_str().unwrap().to_string();
        let data_dir = format!("{base}/col/data");
        std::fs::create_dir_all(&data_dir)?;

        let s1_local = format!("{data_dir}/L0_00001_s1.pax");
        let s2_local = format!("{data_dir}/L0_00002_s2.pax");
        let out_local = format!("{data_dir}/L1_00003_out.pax");
        let s1_url = format!("file://{s1_local}");

        // S1 has live r0, superseded r1 (v1), and genuinely deleted r2.
        let mut r1_v1 = rec("r1", 1, DIM);
        r1_v1.record_version = 1;
        let s1_records = vec![rec("r0", 0, DIM), r1_v1, rec("r2", 2, DIM)];
        write_pax_segment(
            Path::new(&s1_local),
            &s1_records,
            "col",
            1,
            VectorQuant::RawF32,
            None,
            None,
        )?;

        // S2 has live superseding r1 (v2) with a distinct vector + newer version.
        let mut r1_v2 = rec("r1", 9, DIM);
        r1_v2.record_version = 2;
        r1_v2.created_at_ns += 10_000;
        r1_v2.updated_at_ns += 10_000;
        write_pax_segment(
            Path::new(&s2_local),
            &[r1_v2.clone()],
            "col",
            2,
            VectorQuant::RawF32,
            None,
            None,
        )?;

        // Locate r1 (superseded) and r2 (deleted) positions inside S1.
        let s1_on_disk = read_segment_records(&std::fs::read(&s1_local)?, &[], &[], None)?;
        let r1_pos = s1_on_disk
            .iter()
            .position(|r| r.oid == "r1")
            .expect("r1 in S1") as u32;
        let r2_pos = s1_on_disk
            .iter()
            .position(|r| r.oid == "r2")
            .expect("r2 in S1") as u32;

        // Build a Compaction linked to a shared DeletionVectorStore (mirroring
        // `SstEngine::new_with_config`).
        let mut fs_config = FilesystemConfig::default();
        fs_config.default_fs = Some(format!("file://{base}"));
        let fs = Arc::new(FilesystemFactory::create(fs_config).await?);
        let shared_dv_store = Arc::new(DeletionVectorStore::new(fs.clone()));

        // Mark both r1 (superseded by v2 in S2) and r2 (deleted) in S1's DV.
        shared_dv_store.mark_deleted(&s1_url, r1_pos, 100).await?;
        shared_dv_store.mark_deleted(&s1_url, r2_pos, 101).await?;
        assert!(
            shared_dv_store.get(&s1_url).await.is_some(),
            "precondition: S1 resident in shared DV store"
        );
        assert!(
            Path::new(&format!("{s1_local}.dv")).exists(),
            "precondition: S1.dv exists on disk"
        );

        let mut compaction = Compaction::new(SstConfig::default()).await?;
        compaction.set_deletion_vector_store(shared_dv_store.clone());

        let task = make_test_compaction_task(
            vec![PathBuf::from(&s1_local), PathBuf::from(&s2_local)],
            PathBuf::from(&out_local),
        );

        let stats = compaction
            .perform_compaction_enhanced(&task, &SstConfig::default(), None, None)
            .await?;

        // 1. Output segment must contain r0 AND live r1 (v2), and NOT deleted r2.
        let out_records = read_segment_records(&std::fs::read(&out_local)?, &[], &[], None)?;
        let out_oids: Vec<&str> = out_records.iter().map(|r| r.oid.as_str()).collect();
        assert!(
            out_oids.contains(&"r0"),
            "live r0 must survive compaction: {out_oids:?}"
        );
        assert!(
            out_oids.contains(&"r1"),
            "live superseding v2 of r1 MUST survive compaction (not dropped by S1's DV!): {out_oids:?}"
        );
        assert!(
            !out_oids.contains(&"r2"),
            "genuinely DV-deleted r2 must be physically dropped by compaction: {out_oids:?}"
        );
        let surviving_r1 = out_records
            .iter()
            .find(|r| r.oid == "r1")
            .expect("surviving r1");
        let surviving_vec = surviving_r1
            .embeddings
            .first()
            .expect("surviving r1 embedding")
            .as_fp32_cow();
        let expected_v2_vec = r1_v2
            .embeddings
            .first()
            .expect("v2 embedding")
            .as_fp32_cow();
        assert_eq!(
            surviving_vec.as_ref(),
            expected_v2_vec.as_ref(),
            "surviving r1 must carry v2's vector, not superseded v1"
        );

        // 2. DV-dropped OIDs must NOT be emitted into `deleted_vector_ids`
        //    (under supersede-on-upsert, a DV bit on a partial-subset input
        //    segment may represent an update whose live v2 sits outside
        //    `task.input_files` or in the WAL memtable).
        assert!(
            !stats.deleted_vector_ids.contains(&"r1".to_string())
                && !stats.deleted_vector_ids.contains(&"r2".to_string()),
            "DV-dropped OIDs must not be emitted into deleted_vector_ids: {:?}",
            stats.deleted_vector_ids
        );

        // 3. Shared DV store coherence: retired S1 must be evicted from memory
        //    AND its `.dv` file removed from disk (even though S1 was marked
        //    under `file://...` and compacted as a raw local path).
        assert!(
            shared_dv_store.get(&s1_url).await.is_none(),
            "retired S1 must be evicted from the live shared DeletionVectorStore"
        );
        assert!(
            !Path::new(&format!("{s1_local}.dv")).exists(),
            "retired S1.dv sidecar must be removed from disk"
        );
        Ok(())
    }

    fn make_test_compaction_task(
        input_files: Vec<PathBuf>,
        output_file: PathBuf,
    ) -> crate::storage::engines::sst::compaction::SstCompactionTask {
        use crate::core::stable_id::CollectionIdentity;
        use crate::storage::engines::sst::compaction::{CompactionPriority, SstCompactionTask};

        SstCompactionTask {
            collection_object_id: 1,
            collection_identity: CollectionIdentity::default(),
            level: 1,
            input_files,
            input_bytes: 0,
            output_file,
            priority: CompactionPriority::Medium,
            block_size_kb: None,
            compression_config: None,
            precision_hint: None,
            rg_layout: None,
            vector_quant: Some(VectorQuant::RawF32),
            access_tier: None,
            min_live_segments: None,
            distance_metric: None,
        }
    }

    /// A corrupted `.dv` sidecar must fail compaction closed rather than
    /// swallowing the reload error, dropping authoritative delete bits, and
    /// retiring the input segment + sidecar.
    #[tokio::test]
    async fn compaction_fails_closed_on_corrupted_dv_sidecar() -> Result<()> {
        use crate::storage::engines::sst::SstConfig;

        let dir = TempDir::new()?;
        let base = dir.path().display().to_string();
        let seg_local = format!("{base}/L0_corrupt_dv.pax");
        let dv_local = format!("{seg_local}.dv");
        let out_local = format!("{base}/L1_should_not_exist.pax");

        write_pax_segment(
            Path::new(&seg_local),
            &[rec("r0", 0, DIM)],
            "col",
            1,
            VectorQuant::RawF32,
            None,
            None,
        )?;
        // Write garbage bytes to the `.dv` sidecar so reload() fails deserialization.
        std::fs::write(&dv_local, b"CORRUPT_DV_BYTES")?;

        let compaction = Compaction::new(SstConfig::default()).await?;
        let task =
            make_test_compaction_task(vec![PathBuf::from(&seg_local)], PathBuf::from(&out_local));
        let outcome = compaction
            .perform_compaction_enhanced(&task, &SstConfig::default(), None, None)
            .await;

        assert!(
            outcome.is_err(),
            "compaction must fail closed when an authoritative .dv sidecar is unreadable/corrupt"
        );
        assert!(
            !Path::new(&out_local).exists(),
            "failed compaction must not publish an output segment"
        );
        assert!(
            Path::new(&seg_local).exists() && Path::new(&dv_local).exists(),
            "failed compaction must leave input segment and .dv sidecar untouched"
        );
        Ok(())
    }

    /// Local-spill compaction must also fail closed when an authoritative `.dv`
    /// sidecar is corrupted, leaving inputs intact and publishing no output.
    #[tokio::test]
    async fn local_spill_compaction_fails_closed_on_corrupted_dv_sidecar() -> Result<()> {
        use crate::core::config::CompactionConfig;
        use crate::storage::engines::sst::SstConfig;

        let dir = TempDir::new()?;
        let base = dir.path().display().to_string();
        let spill_dir = format!("{base}/spill");
        std::fs::create_dir_all(&spill_dir)?;
        let seg_local = format!("{base}/L0_spill_corrupt_dv.pax");
        let dv_local = format!("{seg_local}.dv");
        let out_local = format!("{base}/L1_spill_should_not_exist.pax");

        write_pax_segment(
            Path::new(&seg_local),
            &[rec("r0", 0, DIM), rec("r1", 1, DIM)],
            "col",
            1,
            VectorQuant::RaBitQ,
            None,
            None,
        )?;
        std::fs::write(&dv_local, b"CORRUPT_SPILL_DV_BYTES")?;

        let mut cfg = SstConfig::default();
        cfg.compaction_config = Some(CompactionConfig {
            spill_enabled: true,
            spill_directory: Some(spill_dir),
            ..CompactionConfig::default()
        });
        let compaction = Compaction::new(cfg).await?;
        let mut task =
            make_test_compaction_task(vec![PathBuf::from(&seg_local)], PathBuf::from(&out_local));
        task.vector_quant = Some(VectorQuant::RaBitQ);

        let outcome = compaction.test_perform_local_spill_compaction(&task).await;
        assert!(
            outcome.is_err(),
            "local-spill compaction must fail closed on a corrupted .dv sidecar"
        );
        assert!(
            !Path::new(&out_local).exists(),
            "failed local-spill compaction must not publish an output segment"
        );
        assert!(
            Path::new(&seg_local).exists() && Path::new(&dv_local).exists(),
            "failed local-spill compaction must leave input segment and .dv sidecar untouched"
        );
        Ok(())
    }
}
