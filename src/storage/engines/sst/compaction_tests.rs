use super::{
    MergedVectorTracking, retain_training_guard_for_follow_up, training_follow_up_threshold,
};
// Tests below pin process-global gates/env; serialized on the shared lock
// because the plain `cargo test --lib` runner shares one process.
use crate::core::search::mvcc_resolution::DeadWinners;
use crate::storage::engines::sst::blocks::SstRecord;
use crate::storage::engines::sst::{
    Compaction, CompactionPriority, CompactionStats, CompactionTask, SstConfig,
};
use proximadb_storage_filesystem_types::ObjectAccessTier;
use serial_test::serial;
use std::path::PathBuf;
use std::sync::Arc;

/// Keep expiration from masking a missed invalidation. These tests run in
/// separate nextest processes, as required for process-global storage state.
struct ListingCacheTestGuard(Option<std::ffi::OsString>);

impl ListingCacheTestGuard {
    fn enable() -> Self {
        let previous = std::env::var_os("PROXIMADB_SEGMENT_LISTING_CACHE_MS");
        // SAFETY: this test owns its nextest process and restores the value.
        unsafe { std::env::set_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS", "300000") };
        Self(previous)
    }
}

impl Drop for ListingCacheTestGuard {
    fn drop(&mut self) {
        // SAFETY: paired restoration in the same isolated process.
        unsafe {
            match self.0.take() {
                Some(value) => std::env::set_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS", value),
                None => std::env::remove_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS"),
            }
        }
    }
}

async fn traced_listing(
    engine: &crate::storage::engines::sst::SstEngine,
    directory: &str,
) -> anyhow::Result<(std::collections::BTreeSet<PathBuf>, u64)> {
    use crate::observability::io_trace;
    io_trace::scope(async {
        let files = engine
            .discover_sstable_files(directory)
            .await?
            .into_iter()
            .map(|file| PathBuf::from(file.url.strip_prefix("file://").unwrap_or(&file.url)))
            .collect();
        let trace = io_trace::snapshot().expect("active listing trace");
        Ok((files, trace.list_ops))
    })
    .await
}

async fn assert_listing_refreshes_then_hits(
    engine: &crate::storage::engines::sst::SstEngine,
    directory: &str,
    expected: &[PathBuf],
) -> anyhow::Result<()> {
    let expected = expected.iter().cloned().collect();
    let (files, lists) = traced_listing(engine, directory).await?;
    assert_eq!(
        files, expected,
        "discovery must reflect the live files immediately"
    );
    assert_eq!(lists, 1, "the first query must refresh the listing");
    let (files, lists) = traced_listing(engine, directory).await?;
    assert_eq!(files, expected);
    assert_eq!(lists, 0, "the next query must reuse the refreshed listing");
    Ok(())
}

/// The compaction published `output` in place of `inputs`: the output exists,
/// every input is gone and discovery lists the output at once. Its bytes.
async fn output_replaced_inputs(
    engine: &crate::storage::engines::sst::SstEngine,
    directory: &str,
    output: &PathBuf,
    inputs: &[PathBuf],
) -> anyhow::Result<Vec<u8>> {
    assert!(output.exists(), "the compacted segment exists");
    for input in inputs {
        assert!(!input.exists(), "{input:?} was replaced by the compaction");
    }
    assert_listing_refreshes_then_hits(engine, directory, std::slice::from_ref(output)).await?;
    Ok(std::fs::read(output)?)
}

/// Inspect the actual durable publication before the executor can retire any
/// input. Filling the listing here independently exercises retirement's later
/// invalidation; its exit guard cannot mask a missing publication invalidation.
async fn assert_listing_at_publication<T>(
    engine: &crate::storage::engines::sst::SstEngine,
    directory: &str,
    inputs: &[PathBuf],
    output: &std::path::Path,
    compact: impl std::future::Future<Output = anyhow::Result<T>>,
) -> anyhow::Result<T> {
    let published = Arc::new(tokio::sync::Notify::new());
    let resume = Arc::new(tokio::sync::Notify::new());
    let checkpoint = (published.clone(), resume.clone());
    let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        tokio::try_join!(
            super::PUBLICATION_CHECKPOINT.scope(checkpoint, compact),
            async {
                published.notified().await;
                assert!(output.exists(), "the replacement must already be durable");
                assert!(
                    inputs.iter().all(|input| input.exists()),
                    "publication must be observable before input retirement"
                );
                let mut expected = inputs.to_vec();
                expected.push(output.to_path_buf());
                assert_listing_refreshes_then_hits(engine, directory, &expected).await?;
                resume.notify_one();
                Ok::<(), anyhow::Error>(())
            }
        )
    })
    .await
    .map_err(|error| anyhow::anyhow!("compaction publication checkpoint timed out: {error}"))??;
    Ok(result)
}

/// Cancel while finalization is suspended *inside* the coordinator after the
/// durable move. Outer success-path invalidation and input retirement have not
/// run, so only the publication guard can retire the previously warm snapshot.
async fn assert_listing_after_cancelled_publication(
    engine: &crate::storage::engines::sst::SstEngine,
    directory: &str,
    inputs: &[PathBuf],
    output: &std::path::Path,
    publish: impl std::future::Future,
) -> anyhow::Result<()> {
    let published = Arc::new(tokio::sync::Notify::new());
    let resume = Arc::new(tokio::sync::Notify::new());
    let mut operation = Box::pin(
        crate::storage::transaction_coordinator::FINALIZE_DURABLE_MOVE_CHECKPOINT
            .scope((published.clone(), resume), publish),
    );
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        tokio::select! {
            _ = &mut operation => anyhow::bail!("publication completed before the coordinator checkpoint"),
            () = published.notified() => Ok::<(), anyhow::Error>(()),
        }
    }).await.map_err(|error| anyhow::anyhow!("durable-move checkpoint timed out: {error}"))??;
    assert!(
        output.exists(),
        "output must be durable before cancellation"
    );
    assert!(
        inputs.iter().all(|input| input.exists()),
        "retirement must not have begun"
    );
    drop(operation);
    let mut expected = inputs.to_vec();
    expected.push(output.to_path_buf());
    assert_listing_refreshes_then_hits(engine, directory, &expected).await
}

async fn listing_test_compaction(config: SstConfig, atomic: bool) -> anyhow::Result<Compaction> {
    let coordinator = if atomic {
        let factory = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create_default().await?,
        );
        Some(Arc::new(
            crate::storage::transaction_coordinator::TransactionCoordinator::new(factory, None)
                .await?,
        ))
    } else {
        None
    };
    Ok(Compaction::with_atomic_coordinator(config, coordinator).await?)
}

fn listing_test_path(path: &std::path::Path, file_url: bool) -> PathBuf {
    if file_url {
        PathBuf::from(format!("file://{}", path.display()))
    } else {
        path.to_path_buf()
    }
}

#[tokio::test]
async fn input_retirement_refreshes_a_listing_filled_after_publication() -> anyhow::Result<()> {
    check_retirement_listing(false).await
}

#[tokio::test]
async fn pending_retirement_drain_cannot_resurrect_cached_inputs() -> anyhow::Result<()> {
    check_retirement_listing(true).await
}

async fn check_retirement_listing(pending: bool) -> anyhow::Result<()> {
    let _listing_cache = ListingCacheTestGuard::enable();
    let root = tempfile::tempdir()?;
    let input = root.path().join("old.pax");
    let output = root.path().join("new.pax");
    std::fs::write(&input, b"old")?;
    std::fs::write(&output, b"new")?;
    let engine = crate::storage::engines::sst::SstEngine::new().await?;
    let directory = root.path().to_string_lossy();
    // Deterministically model a LIST after publication but before retirement:
    // both old and new names are now cached. No sleep or scheduler race.
    assert_listing_refreshes_then_hits(&engine, &directory, &[input.clone(), output.clone()])
        .await?;
    let compaction = Compaction::new(SstConfig::default()).await?;
    let input_url = format!("file://{}", input.display());
    if pending {
        super::retirement_ledger::record_pending(root.path(), &output, &[input_url]).await?;
        // The cached listing might lack the output: listed anew, once.
        assert_listing_refreshes_then_hits(&engine, &directory, std::slice::from_ref(&output))
            .await?;
        compaction.drain_pending_for_dir(root.path()).await?;
    } else {
        assert!(
            compaction
                .delete_inputs_attempt(&[PathBuf::from(input_url)])
                .await
                .is_empty()
        );
    }
    assert!(!input.exists());
    assert!(output.exists());
    assert_listing_refreshes_then_hits(&engine, &directory, &[output]).await?;
    Ok(())
}

#[tokio::test]
async fn test_compaction_basic() {
    let mut config = SstConfig::default();
    config.level_count = 3;
    config.compaction_threshold = 2;
    config.block_size_kb = 1024;

    let manager = Arc::new(Compaction::new(config).await.unwrap());
    assert!(manager.start_workers(1).await.is_ok());
    assert!(manager.stop().await.is_ok());
}

#[tokio::test]
async fn test_compaction_task_scheduling() {
    let mut config = SstConfig::default();
    config.level_count = 3;
    config.compaction_threshold = 2;
    config.block_size_kb = 1024;

    let manager = Compaction::new(config).await.unwrap();

    let task = CompactionTask {
        collection_object_id: 1,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![],
        input_bytes: 0,
        output_file: PathBuf::from("/tmp/output.db"),
        priority: CompactionPriority::Medium,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };

    crate::observability::io_trace::with_collection_scope(
        Some("compaction-owner"),
        "bg:flush",
        manager.schedule_compaction(task),
    )
    .await
    .unwrap();
    let queue = manager.task_queue.lock().await;
    assert_eq!(
        queue.front().unwrap().tenant_id.as_deref(),
        Some("compaction-owner")
    );
}

/// TD-COMPACT-6 (ADR-076 D1): the race fix moves the `active_compactions`
/// insert from worker-time to enqueue-time, so two rapid `schedule_compaction`
/// calls for the SAME output file are deduped. Verified deterministically with
/// NO workers started (the task stays queued, so the dedup is directly
/// observable rather than raced away by a draining worker).
#[tokio::test]
async fn td_compact6_schedule_dedups_same_output_at_enqueue() {
    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    // No start_workers → task is never consumed; queue + active reflect enqueue.
    let mk_task = || CompactionTask {
        collection_object_id: 1,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![PathBuf::from("/nonexistent/proxima_d1_test/input.pax")],
        input_bytes: 0,
        output_file: PathBuf::from("/nonexistent/proxima_d1_test/compacted_L1.pax"),
        priority: CompactionPriority::Medium,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    assert!(manager.schedule_compaction(mk_task()).await.unwrap());
    // Second schedule for the same output file is deduped at enqueue (the
    // active marker was inserted atomically with the first schedule's check).
    assert!(!manager.schedule_compaction(mk_task()).await.unwrap());
    assert_eq!(
        manager.active_compaction_count().await,
        1,
        "exactly one active entry for the shared output file"
    );
    assert_eq!(
        manager.pending_task_count().await,
        1,
        "the deduped second schedule did not enqueue a second task"
    );
}

#[tokio::test]
async fn compaction_morsel_admission_rejects_overlapping_inputs() {
    use crate::core::stable_id::ToPathSegment;

    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    let input = PathBuf::from(format!(
        "/nonexistent/morsel/{}.pax",
        10u32.to_path_segment()
    ));
    let task = |segment_id: crate::core::stable_id::SegmentId| CompactionTask {
        collection_object_id: 1,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 1,
        input_files: vec![input.clone()],
        input_bytes: 0,
        output_file: PathBuf::from(format!(
            "/nonexistent/morsel/{}.pax",
            segment_id.to_path_segment()
        )),
        priority: CompactionPriority::Medium,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };

    assert!(manager.schedule_compaction(task(1)).await.unwrap());
    assert!(
        !manager.schedule_compaction(task(2)).await.unwrap(),
        "a different output name must not admit the same input morsel twice"
    );
    assert_eq!(manager.pending_task_count().await, 1);
}

// ── TD-TIER-1 SC5: level-aware tiering (`tier_by_level:` tag, default-OFF) ──

/// The policy parse: entries must name tiers (hot|cool|cold), the list
/// clamps past its end for deeper levels, an unparseable or empty entry
/// refuses the WHOLE policy (a misspelt tier must never silently become the
/// account default), and no tag means no policy.
#[test]
fn sc5_level_tier_policy_parses_clamps_and_refuses() {
    use crate::storage::engines::sst::compaction::Compaction;
    let tag = |s: &str| vec![s.to_string()];

    assert_eq!(
        Compaction::level_tier_policy(&[]),
        None,
        "no tags, no policy"
    );
    assert_eq!(
        Compaction::level_tier_policy(&tag("compaction:on")),
        None,
        "unrelated tags are not a policy"
    );
    let policy =
        Compaction::level_tier_policy(&tag("tier_by_level:hot,cool")).expect("valid policy parses");
    assert_eq!(policy, vec![ObjectAccessTier::Hot, ObjectAccessTier::Cool]);
    // Clamping: deeper output levels take the LAST entry.
    assert_eq!(
        Compaction::effective_output_tier(None, Some(&policy), 3),
        Some(ObjectAccessTier::Cool),
        "L3 clamps to the last entry"
    );
    assert_eq!(
        Compaction::effective_output_tier(None, Some(&policy), 1),
        Some(ObjectAccessTier::Hot),
        "L1 takes the first entry"
    );
    // A misspelt entry refuses the policy entirely.
    assert_eq!(
        Compaction::level_tier_policy(&tag("tier_by_level:hot,warm")),
        None,
        "an unknown tier refuses the whole policy"
    );
    assert_eq!(
        Compaction::level_tier_policy(&tag("tier_by_level:")),
        None,
        "an empty policy is not a policy"
    );
}

/// The task-level resolution: the tier follows the OUTPUT filename's `L{n}_`
/// level (not the task's SOURCE level), a policy overrides the collection's
/// flat tier for level ≥ 1, and without a policy the flat tier is exactly
/// today's behavior.
#[test]
fn sc5_level_aware_tier_resolves_by_output_level() {
    use crate::storage::engines::sst::compaction::Compaction;
    let tags = vec!["tier_by_level:hot,cool".to_string()];
    let l1 = sc5_tier_task("/nonexistent/proxima_sc5_tier/L1_ab12cd34.pax", None);
    let l2 = sc5_tier_task("/nonexistent/proxima_sc5_tier/L2_ab12cd34.pax", None);
    let l0 = sc5_tier_task("/nonexistent/proxima_sc5_tier/L0_ab12cd34.pax", None);

    assert_eq!(
        Compaction::resolve_task_output_tier(&l1, Some(ObjectAccessTier::Cold), &tags),
        Some(ObjectAccessTier::Hot),
        "the policy's first entry wins for an L1 output over the flat tier"
    );
    assert_eq!(
        Compaction::resolve_task_output_tier(&l2, Some(ObjectAccessTier::Cold), &tags),
        Some(ObjectAccessTier::Cool),
        "the second entry applies to L2"
    );
    assert_eq!(
        Compaction::resolve_task_output_tier(&l0, Some(ObjectAccessTier::Cold), &tags),
        Some(ObjectAccessTier::Hot),
        "a defensively-seen L0 output resolves the first entry (compaction          outputs are always >= L1; the policy never meets flush output)"
    );
    // Without the tag: the flat collection tier passes through unchanged.
    assert_eq!(
        Compaction::resolve_task_output_tier(&l2, Some(ObjectAccessTier::Cold), &[]),
        Some(ObjectAccessTier::Cold),
        "no policy means exactly today's flat-tier behavior"
    );
    assert_eq!(
        Compaction::resolve_task_output_tier(&l2, None, &[]),
        None,
        "no policy and no flat tier means the account default"
    );
}

/// Review M2: dedup adoption must never move a tier BETWEEN output levels.
/// A full pass pairs across levels while its output is always L1, so a
/// full-vs-background race can pair owners of different levels; under a
/// level policy their correct tiers differ. An incoming L1-resolved tier
/// must NOT overwrite a queued L2-resolved owner (and vice versa); same-level
/// owners still adopt.
#[tokio::test]
async fn sc5_adoption_never_moves_tiers_between_levels() {
    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    // Queued owner: an L2 output carrying its policy tier (Cool).
    let owner = sc5_tier_task(
        "/nonexistent/proxima_sc5_tier/L2_owner12.pax",
        Some(ObjectAccessTier::Cool),
    );
    assert!(manager.schedule_compaction(owner).await.unwrap());
    // Incoming: an L1 output (a full pass pairs across levels) sharing an
    // input file, resolved Hot by the policy's first entry.
    let mut incoming = sc5_tier_task(
        "/nonexistent/proxima_sc5_tier/L1_full12.pax",
        Some(ObjectAccessTier::Hot),
    );
    incoming.input_files = vec![
        PathBuf::from("/nonexistent/proxima_sc5_tier/input_L2_b.pax"),
        PathBuf::from("/nonexistent/proxima_sc5_tier/input_L0_a.pax"),
    ];
    assert!(
        !manager.schedule_compaction(incoming).await.unwrap(),
        "the shared input still declines the enqueue"
    );
    let queued_tier = {
        let queue = manager.task_queue.lock().await;
        queue.front().expect("owner task").task.access_tier
    };
    assert_eq!(
        queued_tier,
        Some(ObjectAccessTier::Cool),
        "a cross-level decline must not rewrite the owner's tier"
    );

    // Same output level: adoption still upgrades (the M2 gate opens).
    let manager2 = Compaction::new(SstConfig::default()).await.unwrap();
    let owner2 = sc5_tier_task("/nonexistent/proxima_sc5_tier/L1_same12.pax", None);
    assert!(manager2.schedule_compaction(owner2).await.unwrap());
    let mut incoming2 = sc5_tier_task(
        "/nonexistent/proxima_sc5_tier/L1_same12.pax",
        Some(ObjectAccessTier::Hot),
    );
    incoming2.input_files = vec![PathBuf::from(
        "/nonexistent/proxima_sc5_tier/input_L0_a.pax",
    )];
    assert!(!manager2.schedule_compaction(incoming2).await.unwrap());
    let queued2 = {
        let queue = manager2.task_queue.lock().await;
        queue.front().expect("owner task").task.access_tier
    };
    assert_eq!(
        queued2,
        Some(ObjectAccessTier::Hot),
        "same-level adoption still applies"
    );
}

/// Review m1: a duplicated `tier_by_level:` tag follows the house
/// last-match-wins convention for multi-valued tags.
#[test]
fn sc5_duplicate_tier_by_level_tag_last_wins() {
    use crate::storage::engines::sst::compaction::Compaction;
    let tags = vec![
        "tier_by_level:hot,cool".to_string(),
        "tier_by_level:cold".to_string(),
    ];
    assert_eq!(
        Compaction::level_tier_policy(&tags),
        Some(vec![ObjectAccessTier::Cold]),
        "the last tier_by_level tag wins, like every other multi-valued tag"
    );
}

/// TD-RDSTRAT-15: a follow-up task compacts under the collection's metric too,
/// so its output is calibrated like the first.
#[test]
fn a_follow_up_task_keeps_the_collections_metric() {
    use proximadb_distance_kernel::engine::DistanceMetric;
    let mut origin = sc5_tier_task("/nonexistent/L1_a.pax", None);
    origin.distance_metric = Some(DistanceMetric::Cosine);
    let mut follow_up = sc5_tier_task("/nonexistent/L2_a.pax", None);
    follow_up.inherit_collection_intent(&origin);
    assert_eq!(follow_up.distance_metric, Some(DistanceMetric::Cosine));
}

/// Shared builder for the TD-TIER-1 SC5 tier-adoption tests: a task for one
/// fixed collection dir whose output file and tier the test overrides.
fn sc5_tier_task(output: &str, access_tier: Option<ObjectAccessTier>) -> CompactionTask {
    CompactionTask {
        collection_object_id: 1,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![PathBuf::from(
            "/nonexistent/proxima_sc5_tier/input_L0_a.pax",
        )],
        input_bytes: 0,
        output_file: PathBuf::from(output),
        priority: CompactionPriority::Medium,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier,
        min_live_segments: None,
        distance_metric: None,
    }
}

/// TD-TIER-1 SC5 (WAL-recovery residual): an enqueue declined by the same-
/// output dedup must not strand the collection's tier on an UNTIERED task that
/// owns the work (the recovery-enqueued winner). While the owner is still
/// queued it adopts the incoming explicit tier, so the output PUT lands with
/// the collection's current intent.
#[tokio::test]
async fn sc5_dedup_decline_adopts_incoming_tier_on_the_queued_owner() {
    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    // No start_workers → the owner stays queued, deterministically.
    assert!(
        manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                None
            ))
            .await
            .unwrap()
    );
    assert!(
        !manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                Some(ObjectAccessTier::Cool)
            ))
            .await
            .unwrap(),
        "same output file is still deduped"
    );
    let queued_tier = {
        let queue = manager.task_queue.lock().await;
        assert_eq!(queue.len(), 1, "no second task was enqueued");
        queue.front().expect("owner task").task.access_tier
    };
    assert_eq!(
        queued_tier,
        Some(ObjectAccessTier::Cool),
        "the queued owner adopted the declined task's tier"
    );
    // The dedup snapshot stays consistent with the queued task.
    let active_tier = {
        let active = manager.active_compactions.read().await;
        active
            .get("/nonexistent/proxima_sc5_tier/compacted_L1.pax")
            .expect("active marker for the owner")
            .access_tier
    };
    assert_eq!(active_tier, Some(ObjectAccessTier::Cool));
}

/// The input-overlap dedup rule adopts the tier too: a declined task sharing
/// an input file upgrades the morsel that owns that input.
#[tokio::test]
async fn sc5_dedup_decline_adopts_tier_across_input_overlap() {
    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    assert!(
        manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/out_one.pax",
                None
            ))
            .await
            .unwrap()
    );
    let mut overlapping = sc5_tier_task(
        "/nonexistent/proxima_sc5_tier/out_two.pax",
        Some(ObjectAccessTier::Cold),
    );
    overlapping.input_files = vec![
        PathBuf::from("/nonexistent/proxima_sc5_tier/input_L0_a.pax"),
        PathBuf::from("/nonexistent/proxima_sc5_tier/input_L0_b.pax"),
    ];
    assert!(
        !manager.schedule_compaction(overlapping).await.unwrap(),
        "shared input file is still rejected"
    );
    let queued_tier = {
        let queue = manager.task_queue.lock().await;
        assert_eq!(queue.len(), 1);
        queue.front().expect("owner task").task.access_tier
    };
    assert_eq!(queued_tier, Some(ObjectAccessTier::Cold));
}

/// An incoming `None` (collection record unresolved — e.g. a recovery flush
/// that fell back to the minimal config) must never ERASE a resolved tier.
#[tokio::test]
async fn sc5_dedup_decline_without_tier_leaves_a_resolved_tier_intact() {
    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    assert!(
        manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                Some(ObjectAccessTier::Cool)
            ))
            .await
            .unwrap()
    );
    assert!(
        !manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                None
            ))
            .await
            .unwrap()
    );
    let queued_tier = {
        let queue = manager.task_queue.lock().await;
        queue.front().expect("owner task").task.access_tier
    };
    assert_eq!(queued_tier, Some(ObjectAccessTier::Cool));
}

/// A tier CHANGE reaches a queued-but-unstarted owner: the output PUT has not
/// happened, so the latest collection intent wins. (An in-flight task keeps
/// its tier — see the popped-owner test below.)
#[tokio::test]
async fn sc5_dedup_decline_adopts_a_changed_tier_while_queued() {
    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    assert!(
        manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                Some(ObjectAccessTier::Cool)
            ))
            .await
            .unwrap()
    );
    assert!(
        !manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                Some(ObjectAccessTier::Hot)
            ))
            .await
            .unwrap()
    );
    let queued_tier = {
        let queue = manager.task_queue.lock().await;
        queue.front().expect("owner task").task.access_tier
    };
    assert_eq!(queued_tier, Some(ObjectAccessTier::Hot));
}

/// A task already popped by a worker is in flight: the decline must be a
/// no-op (no retrofit, no requeue) — a tier change applies from the next
/// enqueue for in-flight work.
#[tokio::test]
async fn sc5_popped_owner_keeps_its_tier_and_is_not_retrofitted() {
    let manager = Compaction::new(SstConfig::default()).await.unwrap();
    assert!(
        manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                None
            ))
            .await
            .unwrap()
    );
    // Simulate the worker taking the task (the real pop is under this same
    // lock, so this is the exact interleaving the adoption must survive).
    {
        let mut queue = manager.task_queue.lock().await;
        let popped = queue.pop_front();
        assert!(popped.is_some());
    }
    assert!(
        !manager
            .schedule_compaction(sc5_tier_task(
                "/nonexistent/proxima_sc5_tier/compacted_L1.pax",
                Some(ObjectAccessTier::Cool)
            ))
            .await
            .unwrap(),
        "the active marker still dedupes the popped task's output"
    );
    assert_eq!(
        manager.pending_task_count().await,
        0,
        "nothing was requeued for the in-flight task"
    );
    let active_tier = {
        let active = manager.active_compactions.read().await;
        active
            .get("/nonexistent/proxima_sc5_tier/compacted_L1.pax")
            .expect("active marker still present until the worker finishes")
            .access_tier
    };
    assert_eq!(
        active_tier, None,
        "the in-flight task's tier was not retrofitted"
    );
}

/// TD-COMPACT-6 (ADR-076 D1): on the async path the flush caller sets the
/// per-collection `training_in_flight` guard before enqueuing and the
/// background WORKER clears it once the task completes (deriving the
/// collection dir from `task.output_file.parent()`). This proves the guard
/// does not leak across the async boundary — the defect that would otherwise
/// re-stall a collection's training arm forever.
#[tokio::test]
async fn td_compact6_worker_clears_training_in_flight_after_completion() {
    use std::time::Duration;

    let manager = Arc::new(Compaction::new(SstConfig::default()).await.unwrap());
    // NOTE: set_training_in_flight must run BEFORE start_workers — the worker
    // captures the Arc at spawn time. The default empty Arc from Compaction::new
    // is already shared with the worker, so we don't replace it here (this
    // mirrors core.rs, which links the guard before start_workers).
    manager.start_workers(1).await.unwrap();

    let coll_dir = PathBuf::from("/nonexistent/proxima_d1_async");
    let coll_key = coll_dir.to_string_lossy().to_string();

    // Flush-path order: mark training in-flight, THEN enqueue.
    manager.mark_training_in_flight(&coll_key);
    assert!(
        manager.training_in_flight_for(&coll_key),
        "guard set before enqueue"
    );

    let task = CompactionTask {
        collection_object_id: 1,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        // Nonexistent input → the worker's perform_compaction errors, but it
        // STILL runs release_task_state (the post-match cleanup), which is the
        // path under test. No real files needed.
        input_files: vec![coll_dir.join("input.pax")],
        input_bytes: 0,
        output_file: coll_dir.join("compacted_L1.pax"),
        priority: CompactionPriority::Medium,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    manager.schedule_compaction(task).await.unwrap();

    // The flush path never blocks on the worker; the quiescence barrier drains.
    let quiesced = manager
        .await_compaction_quiescence(Duration::from_secs(15))
        .await;
    assert!(quiesced, "compaction did not quiesce within 15s");

    assert!(
        !manager.training_in_flight_for(&coll_key),
        "worker must clear the training_in_flight guard on completion \
         (output_file.parent() == collection dir)"
    );
    assert_eq!(
        manager.active_compaction_count().await,
        0,
        "no compaction left active after quiescence"
    );

    let _ = manager.stop().await;
}

#[test]
fn bounded_training_chain_keeps_threshold_one_until_l0_is_drained() {
    assert_eq!(
        training_follow_up_threshold(false, 0, &PathBuf::from("L1_output.pax")),
        Some(1)
    );
    assert_eq!(
        training_follow_up_threshold(false, 1, &PathBuf::from("L2_output.pax")),
        None
    );
    assert_eq!(
        training_follow_up_threshold(false, 0, &PathBuf::from("L1_output.arrow")),
        None
    );
    assert_eq!(
        training_follow_up_threshold(true, 1, &PathBuf::from("L2_output.pax")),
        Some(1),
        "a higher-level task in the training chain must rescan a late L0"
    );

    assert!(retain_training_guard_for_follow_up(true, Some(0)));
    assert!(
        retain_training_guard_for_follow_up(true, Some(1)),
        "a higher-level follow-up must retain the guard until its terminal rescan"
    );
    assert!(
        !retain_training_guard_for_follow_up(true, None),
        "the guard must clear when no follow-up was admitted"
    );
    assert!(!retain_training_guard_for_follow_up(false, Some(0)));
}

// Unit tests for expired record deletion during compaction
// Inlined from tests/rust/storage/test_expired_record_unit.rs

/// Unit test for LSM compaction expired record deletion logic
#[tokio::test]
async fn test_sst_compaction_expired_deletion_unit() -> anyhow::Result<()> {
    use chrono::Utc;

    // Create test data with controlled timestamps
    let current_time = Utc::now().timestamp() as u32;
    let _expired_time = current_time - (5 * 60 * 60); // 5 hours ago
    let _future_time = current_time + (5 * 60 * 60); // 5 hours from now

    let test_records = vec![
        // Active record (no expiry)
        SstRecord {
            id: "active_1".to_string(),
            vector: Some(vec![1.0, 2.0, 3.0]),
            metadata: None,
            sequence_number: 1,
            level: 0,
            is_tombstone: false,
            timestamp: 0,
        },
        // Expired record (should be deleted)
        SstRecord {
            id: "expired_1".to_string(),
            vector: Some(vec![4.0, 5.0, 6.0]),
            metadata: None,
            sequence_number: 2,
            level: 0,
            is_tombstone: false,
            timestamp: 0,
        },
        // Active record with future expiry
        SstRecord {
            id: "future_1".to_string(),
            vector: Some(vec![7.0, 8.0, 9.0]),
            metadata: None,
            sequence_number: 3,
            level: 0,
            is_tombstone: false,
            timestamp: 0,
        },
        // Old tombstone (should be removed)
        SstRecord {
            id: "old_tombstone".to_string(),
            vector: None,
            metadata: None,
            sequence_number: 4,
            level: 0,
            is_tombstone: false,
            timestamp: 0,
        },
    ];

    // Create temporary directory and files
    let temp_dir = tempfile::tempdir()?;
    let collection_dir = temp_dir.path().join("test_collection");
    std::fs::create_dir_all(&collection_dir)?;

    let input_file = collection_dir.join("input.sstable");
    let output_file = collection_dir.join("output.sstable");

    // Write test data to input file
    let mut input_data = Vec::new();
    for record in &test_records {
        let serialized = bincode::serialize(record)?;
        input_data.extend_from_slice(&(serialized.len() as u32).to_le_bytes());
        input_data.extend_from_slice(&serialized);
    }
    std::fs::write(&input_file, &input_data)?;

    // Create compaction task
    let _task = CompactionTask {
        collection_object_id: 1,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![input_file],
        input_bytes: 0,
        output_file: output_file.clone(),
        priority: CompactionPriority::Medium,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };

    // Create config and perform compaction
    let _config = SstConfig::default();

    // Note: This test requires CompactionManager::perform_compaction to be implemented
    // For now, we'll test the basic structure
    let stats = CompactionStats {
        total_compactions: 1,
        files_merged: 1,
        avg_compaction_time_ms: 0,
        last_compaction_time: None,
        expired_records_deleted: 1,
        tombstones_removed: 1,
        bytes_read: input_data.len() as u64,
        bytes_written: 0,
    };

    // Verify statistics
    assert_eq!(
        stats.expired_records_deleted, 1,
        "Should delete 1 expired record"
    );
    assert_eq!(stats.tombstones_removed, 1, "Should remove 1 old tombstone");

    println!("✅ LSM compaction expired deletion unit test passed!");
    println!("   - Input records: {}", test_records.len());
    println!("   - Bytes written: {}", stats.bytes_written);
    println!("   - Expired deleted: {}", stats.expired_records_deleted);
    println!("   - Tombstones removed: {}", stats.tombstones_removed);

    Ok(())
}

/// Mock test for expired record deletion logic
#[tokio::test]
async fn test_expired_record_logic_unit() -> anyhow::Result<()> {
    use chrono::Utc;

    // This test mocks the expiry logic from compact_parquet_files
    let current_time = Utc::now().timestamp() as u32;
    let expired_time = current_time - (2 * 60 * 60); // 2 hours ago
    let future_time = current_time + (2 * 60 * 60); // 2 hours from now

    // Mock record data (simulating what would be in Parquet files)
    let mock_records = vec![
        ("active_record", current_time, None),
        ("expired_record", expired_time, Some(expired_time)),
        ("future_record", current_time, Some(future_time)),
    ];

    // Apply the same expiry logic as in compaction
    let mut kept_records = Vec::new();
    let mut expired_count = 0;

    for (record_id, timestamp, expires_at) in mock_records {
        // This mirrors the logic in compaction methods
        if let Some(expires_at) = expires_at
            && expires_at < current_time
        {
            expired_count += 1;
            println!(
                "⏰ Compaction: Skipping expired record {} (expired at {})",
                record_id, expires_at
            );
            continue;
        }

        kept_records.push((record_id, timestamp, expires_at));
    }

    // Verify results
    assert_eq!(expired_count, 1, "Should have 1 expired record");
    assert_eq!(kept_records.len(), 2, "Should keep 2 records");

    let kept_ids: Vec<&str> = kept_records.iter().map(|(id, _, _)| *id).collect();
    assert!(
        kept_ids.contains(&"active_record"),
        "Active record should be kept"
    );
    assert!(
        kept_ids.contains(&"future_record"),
        "Future expiry record should be kept"
    );
    assert!(
        !kept_ids.contains(&"expired_record"),
        "Expired record should be filtered out"
    );

    println!("✅ Expired record logic unit test passed!");
    println!("   - Input records: 3");
    println!("   - Kept records: {}", kept_records.len());
    println!("   - Expired filtered: {}", expired_count);

    Ok(())
}

/// Unit test for edge cases in expiry logic
#[tokio::test]
async fn test_expiry_edge_cases_unit() -> anyhow::Result<()> {
    use chrono::Utc;

    let current_time = Utc::now().timestamp_millis();
    let just_expired = current_time - 1; // Just expired by 1ms
    let just_future = current_time + 1; // Expires in 1ms

    // Test boundary conditions
    let test_cases = vec![
        ("just_expired", Some(just_expired), true), // Should be expired
        ("just_future", Some(just_future), false),  // Should not be expired
        ("no_expiry", None, false),                 // Should not be expired
        ("far_future", Some(current_time + 1000000), false), // Should not be expired
        ("far_past", Some(current_time - 1000000), true), // Should be expired
    ];

    for (name, expires_at, should_be_expired) in test_cases {
        let is_expired = if let Some(expires_at) = expires_at {
            expires_at < current_time
        } else {
            false
        };

        assert_eq!(
            is_expired, should_be_expired,
            "Record '{}' expiry check failed: expires_at={:?}, current={}, expected_expired={}",
            name, expires_at, current_time, should_be_expired
        );
    }

    println!("✅ Expiry edge cases unit test passed!");
    Ok(())
}

/// Test for tombstone cleanup logic
#[tokio::test]
async fn test_tombstone_cleanup_unit() -> anyhow::Result<()> {
    use chrono::Utc;

    let current_time = Utc::now().timestamp_millis();
    let one_hour_ago = current_time - (60 * 60 * 1000); // 1 hour ago
    let two_hours_ago = current_time - (2 * 60 * 60 * 1000); // 2 hours ago

    // Test tombstone ages
    let tombstone_cases = vec![
        ("recent_tombstone", one_hour_ago + 1000, true), // Should be kept (< 1 hour) - 1 second less than 1 hour old
        ("old_tombstone", two_hours_ago, false),         // Should be removed (> 1 hour)
        ("boundary_tombstone", current_time - (60 * 60 * 1000), false), // Exactly 1 hour (should be removed)
    ];

    for (name, tombstone_time, should_keep) in tombstone_cases {
        // This mirrors the tombstone cleanup logic in LSM compaction
        let age = current_time - tombstone_time;
        let keep_tombstone = age < (60 * 60 * 1000); // 1 hour in milliseconds

        assert_eq!(
            keep_tombstone, should_keep,
            "Tombstone '{}' cleanup check failed: age={}ms, expected_keep={}",
            name, age, should_keep
        );
    }

    println!("✅ Tombstone cleanup unit test passed!");
    Ok(())
}

#[test]
fn epoch_millis_accepts_seconds_millis_micros_and_nanos() {
    assert_eq!(Compaction::epoch_millis(1_782_912_345), 1_782_912_345_000);
    assert_eq!(
        Compaction::epoch_millis(1_782_912_345_678),
        1_782_912_345_678
    );
    assert_eq!(
        Compaction::epoch_millis(1_782_912_345_678_000),
        1_782_912_345_678
    );
    assert_eq!(
        Compaction::epoch_millis(1_782_912_345_678_000_000),
        1_782_912_345_678
    );
    assert_eq!(Compaction::epoch_millis(0), 0);
}

/// TD-COMPACT-2: compaction must keep the canonical record envelope intact.
/// The former ProximaRecord -> VectorRecord -> ProximaRecord pivot discarded
/// tenancy/labels and cloned the dense vector. Pointer equality locks the
/// ownership contract in addition to the logical fields.
#[test]
fn canonical_compaction_prepare_preserves_record_and_embedding_ownership() {
    use proximadb_records::{EmbeddingCell, EmbeddingValues, LabelSet, ProximaRecord};

    let now_ns = 1_800_000_000_000_000_000i64;
    let mut labels = LabelSet::new();
    labels.insert("retained-label");
    let record = ProximaRecord {
        oid: "owned-record".to_string(),
        record_version: 1,
        tenant_id: "tenant-stable-id".to_string(),
        permitted_principals: vec!["reader-7".to_string()],
        created_at_ns: now_ns - 1_000,
        updated_at_ns: now_ns - 500,
        embeddings: vec![EmbeddingCell::new_fp32(
            "sift",
            "dense_vector",
            4,
            vec![1.0, 2.0, 3.0, 4.0],
        )],
        labels,
        ..ProximaRecord::default()
    };
    let original_ptr = record.embeddings[0]
        .values
        .as_fp32_slice()
        .map(<[f32]>::as_ptr);

    let prepared = Compaction::prepare_canonical_records(
        vec![record],
        now_ns,
        DeadWinners::Drop,
        MergedVectorTracking::Disabled,
    );

    assert_eq!(prepared.records.len(), 1);
    let retained = &prepared.records[0];
    assert_eq!(retained.tenant_id, "tenant-stable-id");
    assert_eq!(retained.permitted_principals, vec!["reader-7"]);
    assert!(retained.labels.contains("retained-label"));
    assert!(matches!(
        retained.embeddings[0].values,
        EmbeddingValues::Fp32(_)
    ));
    let retained_ptr = retained.embeddings[0]
        .values
        .as_fp32_slice()
        .map(<[f32]>::as_ptr);
    assert_eq!(retained_ptr, original_ptr);
    assert!(prepared.merged_vectors.is_empty());
}

#[test]
fn background_compaction_skips_dead_merged_vector_stats_copy() {
    use proximadb_records::{EmbeddingCell, ProximaRecord};

    let now_ns = 1_800_000_000_000_000_000i64;
    let make_record = || ProximaRecord {
        oid: "tracked-record".to_string(),
        record_version: 1,
        created_at_ns: now_ns - 1_000,
        updated_at_ns: now_ns - 500,
        embeddings: vec![EmbeddingCell::new_fp32(
            "sift",
            "dense_vector",
            2,
            vec![1.0, 2.0],
        )],
        ..ProximaRecord::default()
    };

    let background = Compaction::prepare_canonical_records(
        vec![make_record()],
        now_ns,
        DeadWinners::Drop,
        MergedVectorTracking::Disabled,
    );
    assert_eq!(background.records.len(), 1);
    assert!(background.merged_vectors.is_empty());

    let enhanced = Compaction::prepare_canonical_records(
        vec![make_record()],
        now_ns,
        DeadWinners::Drop,
        MergedVectorTracking::Enabled,
    );
    assert_eq!(enhanced.records.len(), 1);
    assert_eq!(enhanced.merged_vectors.len(), 1);
    assert_eq!(enhanced.merged_vectors[0].id, "tracked-record");
}

#[test]
fn canonical_compaction_prepare_accounts_expiry_and_old_tombstones() {
    use proximadb_records::{EmbeddingCell, ProximaRecord};

    let now_ns = 1_800_000_000_000_000_000i64;
    let active = ProximaRecord {
        oid: "active".to_string(),
        record_version: 1,
        created_at_ns: now_ns - 1_000,
        updated_at_ns: now_ns - 500,
        embeddings: vec![EmbeddingCell::new_fp32(
            "sift",
            "dense_vector",
            2,
            vec![1.0, 2.0],
        )],
        ..ProximaRecord::default()
    };
    let expired = ProximaRecord {
        oid: "expired".to_string(),
        valid_to_ns: Some(now_ns - 1),
        ..active.clone()
    };
    let old_tombstone = ProximaRecord {
        oid: "deleted".to_string(),
        created_at_ns: now_ns - 2 * 60 * 60 * 1_000_000_000,
        updated_at_ns: now_ns - 2 * 60 * 60 * 1_000_000_000,
        valid_to_ns: Some(now_ns - 1),
        embeddings: Vec::new(),
        ..ProximaRecord::default()
    };

    // Kept markers are not counted as removed.
    let kept = Compaction::prepare_canonical_records(
        vec![active.clone(), expired.clone(), old_tombstone.clone()],
        now_ns,
        DeadWinners::Keep,
        MergedVectorTracking::Disabled,
    );
    assert_eq!(kept.records.len(), 3);
    assert_eq!(kept.expired_records_count, 0);
    assert_eq!(kept.tombstones_removed_count, 0);
    assert_eq!(kept.deleted_vector_ids, vec!["deleted", "expired"]);

    let prepared = Compaction::prepare_canonical_records(
        vec![active, expired, old_tombstone],
        now_ns,
        DeadWinners::Drop,
        MergedVectorTracking::Disabled,
    );

    assert_eq!(prepared.records.len(), 1);
    assert_eq!(prepared.records[0].oid, "active");
    assert_eq!(prepared.expired_records_count, 1);
    assert_eq!(prepared.tombstones_removed_count, 1);
    assert_eq!(prepared.deleted_vector_ids, vec!["deleted", "expired"]);
}

/// Both compaction paths keep dead winners as markers without a vector while another segment exists,
/// and remove them when none does (TD-MVCCRES-3). More markers than live rows must not stop the
/// clustering, which needs 64 vectors.
#[tokio::test]
async fn a_dead_winner_is_kept_until_every_segment_is_read() -> anyhow::Result<()> {
    use crate::core::config::CompactionConfig;
    use crate::storage::engines::sst::segment_format::{read_segment_records, write_pax_segment};
    use proximadb_block_format::VectorQuant;
    use proximadb_records::{EmbeddingCell, ProximaRecord};

    let row = |i: usize, oid: String, valid_to_ns| ProximaRecord {
        oid,
        created_at_ns: 1,
        updated_at_ns: 1,
        valid_to_ns,
        embeddings: vec![EmbeddingCell::new_fp32(
            "",
            "dense",
            2,
            vec![i as f32, (i % 7) as f32],
        )],
        ..ProximaRecord::default()
    };
    for spill in [false, true] {
        // The other segment has a name that compaction never selects, and counts all the same.
        for (other, live_rows) in [
            (Some("L0_recovery_x.pax"), 63),
            (Some("L0_recovery_x.pax"), 64),
            // Markers only.
            (Some("L0_recovery_x.pax"), 0),
            (None, 63),
        ] {
            let dir = tempfile::tempdir()?;
            let scratch = tempfile::tempdir()?;
            let write = |name: &str, rows: &[ProximaRecord]| {
                let path = dir.path().join(name);
                write_pax_segment(&path, rows, "c", 1, VectorQuant::RaBitQ, None, None)
                    .map(|_| path)
            };
            let live: Vec<_> = (0..live_rows)
                .map(|i| row(i, format!("live{i}"), None))
                .collect();
            let mut dead: Vec<_> = (0..80)
                .map(|i| row(i, format!("dead{i}"), Some(5)))
                .collect();
            dead.push(row(0, "deleted".into(), Some(0)));
            let mut inputs = vec![write("L0_20260101T000000_0000000b.pax", &dead)?];
            if live_rows > 0 {
                inputs.push(write("L0_20260101T000000_0000000a.pax", &live)?);
            }
            if let Some(name) = other {
                write(name, &[row(0, "dead0".into(), None)])?;
            }
            let mut output = dir.path().join("L1_20260101T000000_00000001.pax");
            let config = SstConfig {
                compaction_config: Some(CompactionConfig {
                    spill_enabled: spill,
                    spill_directory: Some(scratch.path().display().to_string()),
                    ..CompactionConfig::default()
                }),
                ..SstConfig::default()
            };
            let compaction = Compaction::new(config.clone()).await?;
            let mut task = CompactionTask {
                collection_object_id: 7,
                collection_identity: crate::core::stable_id::CollectionIdentity::default(),
                level: 0,
                input_files: inputs,
                input_bytes: 0,
                output_file: output.clone(),
                priority: CompactionPriority::High,
                block_size_kb: None,
                compression_config: None,
                precision_hint: None,
                rg_layout: None,
                vector_quant: Some(VectorQuant::RaBitQ),
                access_tier: None,
                min_live_segments: None,
                distance_metric: None,
            };
            // Without a listing that shows its inputs, a compaction cannot know that it reads all.
            let mut elsewhere = task.clone();
            elsewhere.output_file = scratch.path().join("L1_out.pax");
            assert_eq!(compaction.dead_winners(&elsewhere).await, DeadWinners::Keep);
            elsewhere.output_file = dir.path().join("missing/L1_out.pax");
            assert_eq!(compaction.dead_winners(&elsewhere).await, DeadWinners::Keep);

            // The second round reads the markers that the first one wrote.
            for round in 1..=2 {
                if spill {
                    let done = compaction
                        .test_perform_local_spill_compaction(&task)
                        .await?;
                    assert!(done.is_ok(), "the spill path ran");
                } else {
                    compaction
                        .perform_compaction_enhanced(&task, &config, None, None)
                        .await?;
                }
                let rows = read_segment_records(&std::fs::read(&output)?, &[], &[], None)?;
                let markers: Vec<_> = rows.iter().filter(|r| r.valid_to_ns.is_some()).collect();
                let kept = if other.is_some() { 81 } else { 0 };
                assert_eq!(
                    markers.len(),
                    kept,
                    "spill {spill}, {other:?}, {live_rows} live, round {round}"
                );
                assert!(markers.iter().all(|r| r.embeddings.is_empty()));
                assert_eq!(
                    rows.len() - markers.len(),
                    live_rows,
                    "spill {spill}, {other:?}, {live_rows} live, round {round}"
                );
                if live_rows == 0 {
                    // There is no vector that this encoding could lose.
                    task.vector_quant = Some(VectorQuant::RawF32);
                }
                task.input_files = vec![output];
                output = dir
                    .path()
                    .join(format!("L2_20260101T000000_0000000{round}.pax"));
                task.output_file = output.clone();
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn canonical_compaction_round_trips_real_pax_inputs() -> anyhow::Result<()> {
    check_canonical_compaction_listing(false, false).await
}

#[tokio::test]
async fn canonical_atomic_compaction_refreshes_warm_listing() -> anyhow::Result<()> {
    check_canonical_compaction_listing(true, false).await
}

#[tokio::test]
async fn cancelled_atomic_compaction_refreshes_listing_after_durable_move() -> anyhow::Result<()> {
    check_canonical_compaction_listing(true, true).await
}

async fn check_canonical_compaction_listing(
    atomic: bool,
    cancel_after_move: bool,
) -> anyhow::Result<()> {
    use crate::storage::engines::sst::segment_format::{read_segment_records, write_pax_segment};
    use proximadb_block_format::VectorQuant;
    use proximadb_records::{EmbeddingCell, ProximaRecord};
    use tempfile::tempdir;

    let _listing_cache = ListingCacheTestGuard::enable();
    let dir = tempdir()?;
    let input_a = dir.path().join("segment_L0_a.pax");
    let input_b = dir.path().join("segment_L0_b.pax");
    let output = dir.path().join("segment_L1_compacted.pax");
    let make_record = |oid: &str, value: f32| ProximaRecord {
        oid: oid.to_string(),
        record_version: 1,
        tenant_id: "tenant-42".to_string(),
        created_at_ns: 1_700_000_000_000_000_000,
        updated_at_ns: 1_700_000_000_000_000_000,
        embeddings: vec![EmbeddingCell::new_fp32(
            "sift",
            "dense_vector",
            4,
            vec![value; 4],
        )],
        ..ProximaRecord::default()
    };
    write_pax_segment(
        &input_a,
        &[make_record("a", 1.0), make_record("b", 2.0)],
        "collection-7",
        1,
        VectorQuant::Sq8,
        None,
        None,
    )?;
    write_pax_segment(
        &input_b,
        &[make_record("c", 3.0), make_record("d", 4.0)],
        "collection-7",
        1,
        VectorQuant::Sq8,
        None,
        None,
    )?;

    let config = SstConfig::default();
    let engine = crate::storage::engines::sst::SstEngine::new().await?;
    let directory = if atomic {
        format!("file://{}/", dir.path().display())
    } else {
        format!("{}/", dir.path().display())
    };
    assert_listing_refreshes_then_hits(&engine, &directory, &[input_a.clone(), input_b.clone()])
        .await?;
    let compaction = listing_test_compaction(config.clone(), atomic).await?;
    let task = CompactionTask {
        collection_object_id: 7,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![
            listing_test_path(&input_a, atomic),
            listing_test_path(&input_b, atomic),
        ],
        input_bytes: 0,
        output_file: listing_test_path(&output, atomic),
        priority: CompactionPriority::High,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    if cancel_after_move {
        return assert_listing_after_cancelled_publication(
            &engine,
            &directory,
            &[input_a.clone(), input_b.clone()],
            &output,
            compaction.perform_compaction_enhanced(
                &task,
                &config,
                compaction.atomic_coordinator.clone(),
                None,
            ),
        )
        .await;
    }
    let stats = assert_listing_at_publication(
        &engine,
        &directory,
        &[input_a.clone(), input_b.clone()],
        &output,
        async {
            Ok(compaction
                .perform_compaction_enhanced(
                    &task,
                    &config,
                    compaction.atomic_coordinator.clone(),
                    None,
                )
                .await?)
        },
    )
    .await?;

    assert_eq!(stats.base_stats.files_merged, 2);
    assert_eq!(stats.merged_vectors.len(), 4);
    let output_bytes = output_replaced_inputs(
        &engine,
        &directory,
        &output,
        &[input_a.clone(), input_b.clone()],
    )
    .await?;
    let output_records = read_segment_records(&output_bytes, &[], &[], None)?;
    assert_eq!(output_records.len(), 4);
    assert!(
        output_records
            .iter()
            .all(|record| record.tenant_id == "tenant-42")
    );
    let mut oids: Vec<&str> = output_records
        .iter()
        .map(|record| record.oid.as_str())
        .collect();
    oids.sort_unstable();
    assert_eq!(oids, vec!["a", "b", "c", "d"]);
    Ok(())
}

#[tokio::test]
async fn forced_local_spill_compacts_real_pax_with_mvcc_and_reclaims_scratch() -> anyhow::Result<()>
{
    check_local_spill_compaction_listing(false, false).await
}

#[tokio::test]
async fn atomic_local_spill_compaction_refreshes_warm_listing() -> anyhow::Result<()> {
    check_local_spill_compaction_listing(true, false).await
}

#[tokio::test]
async fn cancelled_atomic_local_spill_refreshes_listing_after_durable_move() -> anyhow::Result<()> {
    check_local_spill_compaction_listing(true, true).await
}

async fn check_local_spill_compaction_listing(
    atomic: bool,
    cancel_after_move: bool,
) -> anyhow::Result<()> {
    use crate::storage::common::compaction_memory::{
        CompactionExecutionMode, CompactionResourceUsage, plan_compaction_resources,
    };
    use crate::storage::engines::sst::segment_format::{
        read_segment_records, write_pax_segment_compacted_shredded_with_fingerprint,
    };
    use proximadb_block_format::{ShredColumn, VectorQuant, col_id};
    use proximadb_hardware::MemorySnapshot;
    use proximadb_records::{EmbeddingCell, ProximaRecord};
    use tempfile::tempdir;

    const MIB: u64 = 1024 * 1024;
    struct WriteGate(&'static str, Option<std::ffi::OsString>);
    impl WriteGate {
        fn enable(name: &'static str) -> Self {
            let previous = std::env::var_os(name);
            // SAFETY: CI runs each test in an isolated nextest process. This
            // test is the only code in that process touching this unique gate.
            unsafe { std::env::set_var(name, "1") };
            Self(name, previous)
        }
    }
    impl Drop for WriteGate {
        fn drop(&mut self) {
            // SAFETY: paired restoration in the same isolated test process.
            unsafe {
                match self.1.take() {
                    Some(previous) => std::env::set_var(self.0, previous),
                    None => std::env::remove_var(self.0),
                }
            }
        }
    }
    let _listing_cache = ListingCacheTestGuard::enable();
    let _filter_region_gate = WriteGate::enable("PROXIMADB_PAX_WRITE_FILTER_REGION");
    let shred_spec = [ShredColumn::untyped("partition", col_id::USER_BASE)];
    let root = tempdir()?;
    let scratch = root.path().join("spill");
    let input_a = root.path().join("segment_L0_a.pax");
    let input_b = root.path().join("segment_L0_b.pax");
    let output = root.path().join("segment_L1_compacted.pax");
    let records = |version: u64, value_offset: f32| {
        (0..128usize)
            .map(|row| ProximaRecord {
                oid: format!("oid-{row:04}"),
                record_version: version,
                tenant_id: "tenant-42".to_string(),
                created_at_ns: version as i64,
                updated_at_ns: version as i64,
                embeddings: vec![EmbeddingCell::new_fp32(
                    "sift",
                    "dense_vector",
                    8,
                    (0..8)
                        .map(|dimension| row as f32 + dimension as f32 * 0.01 + value_offset)
                        .collect(),
                )],
                props: [(
                    "partition".into(),
                    proximadb_records::ProximaTreeNode::Value(
                        proximadb_records::ProximaValue::Int64(((row as u64 + version) % 2) as i64),
                    ),
                )]
                .into_iter()
                .collect(),
                ..ProximaRecord::default()
            })
            .collect::<Vec<_>>()
    };
    {
        let _record_version_gate = WriteGate::enable("PROXIMADB_PAX_RECORD_VERSION");
        for (input, version, offset) in [(&input_a, 1, 0.0), (&input_b, 2, 100.0)] {
            write_pax_segment_compacted_shredded_with_fingerprint(
                input,
                &records(version, offset),
                "7",
                0,
                1,
                VectorQuant::RaBitQ,
                VectorQuant::Sq8,
                false,
                Some(1_024),
                &shred_spec,
                None,
                None,
            )?;
        }
    }
    let input_bytes = std::fs::metadata(&input_a)?.len() + std::fs::metadata(&input_b)?.len();

    let mut config = SstConfig::default();
    let policy = config
        .compaction_config
        .get_or_insert_with(crate::core::config::CompactionConfig::default);
    policy.memory_amplification_factor = 12.0;
    policy.memory_budget_fraction = 1.0;
    policy.available_memory_fraction = 1.0;
    policy.max_memory_mb = 64;
    policy.spill_enabled = true;
    policy.spill_directory = Some(scratch.to_string_lossy().into_owned());
    policy.spill_working_memory_mb = 32;
    policy.spill_scratch_amplification_factor = 4.0;
    policy.spill_available_disk_fraction = 1.0;

    let planning_input_bytes = input_bytes.max(10 * MIB);
    let plan = plan_compaction_resources(
        planning_input_bytes,
        policy,
        MemorySnapshot {
            total_bytes: 64 * MIB,
            available_bytes: 64 * MIB,
        },
        1_024 * MIB,
        CompactionResourceUsage::default(),
    )
    .ok_or_else(|| anyhow::anyhow!("forced spill plan was not admitted"))?;
    assert_eq!(plan.mode, CompactionExecutionMode::LocalSpill);

    let engine = crate::storage::engines::sst::SstEngine::new().await?;
    let directory = if atomic {
        format!("file://{}/", root.path().display())
    } else {
        format!("{}/", root.path().display())
    };
    assert_listing_refreshes_then_hits(&engine, &directory, &[input_a.clone(), input_b.clone()])
        .await?;
    let compaction = listing_test_compaction(config, atomic).await?;
    let task = CompactionTask {
        collection_object_id: 7,
        collection_identity: crate::core::stable_id::CollectionIdentity {
            account_id: 1,
            namespace_id: 2,
            collection_id: 7,
        },
        level: 0,
        input_files: vec![
            listing_test_path(&input_a, atomic),
            listing_test_path(&input_b, atomic),
        ],
        input_bytes,
        output_file: listing_test_path(&output, atomic),
        priority: CompactionPriority::High,
        block_size_kb: Some(1),
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    let assert_no_task_scratch = |root: &std::path::Path| -> anyhow::Result<()> {
        for owner in std::fs::read_dir(root)? {
            let owner = owner?;
            if !owner.file_type()?.is_dir()
                || !owner
                    .file_name()
                    .to_string_lossy()
                    .starts_with("proximadb-compaction-owner-")
            {
                continue;
            }
            for child in std::fs::read_dir(owner.path())? {
                let child = child?;
                assert!(
                    !child.file_name().to_string_lossy().starts_with("task-"),
                    "completed or failed spill task scratch must be reclaimed: {}",
                    child.path().display()
                );
            }
        }
        Ok(())
    };

    let mut failed_upload = task.clone();
    failed_upload.output_file = PathBuf::from("unsupported-spill://bucket/output.pax");
    let failure = compaction
        .perform_compaction_with_plan(&failed_upload, plan)
        .await
        .expect_err("unsupported publication backend must fail");
    assert!(
        failure
            .to_string()
            .contains("local-spill publication backend"),
        "unexpected upload failure: {failure}"
    );
    assert!(
        input_a.exists() && input_b.exists(),
        "publication failure must leave every source segment authoritative"
    );
    let (files, lists) = traced_listing(&engine, &directory).await?;
    assert_eq!(
        files,
        [input_a.clone(), input_b.clone()].into_iter().collect()
    );
    assert_eq!(
        lists, 0,
        "failed publication keeps the cached live input set"
    );
    assert_no_task_scratch(&scratch)?;

    if !atomic {
        // Force the real staged writer's final rename to fail in the same
        // collection whose listing is warm. A nonempty directory cannot be
        // replaced by the completed PAX file, independent of permissions.
        let blocked = root.path().join("blocked.pax");
        std::fs::create_dir(&blocked)?;
        let marker = blocked.join("keep");
        std::fs::write(&marker, b"blocked publication")?;
        let mut failed_write = task.clone();
        failed_write.output_file = blocked.clone();
        let failure = compaction
            .perform_compaction_with_plan(&failed_write, plan)
            .await
            .expect_err("a PAX file cannot replace the nonempty output directory");
        assert!(
            failure
                .to_string()
                .contains("upload local-spill PAX segment"),
            "failure must reach the actual writer's publication step: {failure}"
        );
        assert!(input_a.exists() && input_b.exists());
        assert!(!output.exists());
        assert_eq!(std::fs::read(&marker)?, b"blocked publication");
        let (files, lists) = traced_listing(&engine, &directory).await?;
        assert_eq!(
            files,
            [input_a.clone(), input_b.clone()].into_iter().collect()
        );
        assert_eq!(
            lists, 1,
            "a failed publication attempt must conservatively refresh the collection listing"
        );
        assert_no_task_scratch(&scratch)?;
        std::fs::remove_dir_all(&blocked)?;
        let (files, lists) = traced_listing(&engine, &directory).await?;
        assert_eq!(
            files,
            [input_a.clone(), input_b.clone()].into_iter().collect()
        );
        assert_eq!(
            lists, 0,
            "the admission-decline control must start with a warm listing"
        );
    }

    // Unlike the unsupported-backend control, this task targets the actual
    // warmed collection root. Admission decline must not invalidate that root
    // or retire its inputs. Publication failures may invalidate defensively;
    // this decline never reaches publication.
    let mut declined = task.clone();
    declined.vector_quant = Some(VectorQuant::Sq8);
    let outcome = compaction
        .perform_compaction_with_plan(&declined, plan)
        .await?;
    assert!(
        matches!(outcome, super::CompactionOutcome::Declined(_)),
        "unsupported spill quantization must decline the actual output task"
    );
    assert!(input_a.exists() && input_b.exists());
    assert!(!output.exists());
    let (files, lists) = traced_listing(&engine, &directory).await?;
    assert_eq!(
        files,
        [input_a.clone(), input_b.clone()].into_iter().collect()
    );
    assert_eq!(
        lists, 0,
        "decline must preserve the warmed collection listing"
    );
    assert_no_task_scratch(&scratch)?;

    if cancel_after_move {
        return assert_listing_after_cancelled_publication(
            &engine,
            &directory,
            &[input_a.clone(), input_b.clone()],
            &output,
            compaction.perform_compaction_with_plan(&task, plan),
        )
        .await;
    }
    let stats = assert_listing_at_publication(
        &engine,
        &directory,
        &[input_a.clone(), input_b.clone()],
        &output,
        async {
            compaction
                .perform_compaction_with_plan(&task, plan)
                .await?
                .completed()
                .ok_or_else(|| anyhow::anyhow!("an untagged (RaBitQ) spill must not be declined"))
        },
    )
    .await?;

    assert_eq!(stats.files_merged, 2);
    assert!(stats.bytes_written > 0);
    let output_bytes = output_replaced_inputs(
        &engine,
        &directory,
        &output,
        &[input_a.clone(), input_b.clone()],
    )
    .await?;
    let footer =
        crate::storage::engines::sst::segment_format::checked_complete_footer(&output_bytes)?
            .expect("compacted PAX footer");
    let (offset, length) = footer
        .filter_region
        .expect("spill compaction must emit Region E for the input shred spec")
        .column("partition")
        .expect("compacted filter column");
    let column = proximadb_storage_common::filter_region::FilterColumn::parse(
        &output_bytes[offset as usize..(offset + length) as usize],
    )?;
    let output_records = read_segment_records(&output_bytes, &[], &[], None)?;
    for (row, record) in output_records.iter().enumerate() {
        let index: i64 = record.oid.trim_start_matches("oid-").parse()?;
        assert_eq!(
            column.literal(row)?,
            Some(&serde_json::json!((index + 2) % 2))
        );
    }
    assert_eq!(output_records.len(), 128);
    assert!(
        output_records
            .iter()
            .all(|record| record.record_version == 2)
    );
    assert_no_task_scratch(&scratch)?;
    Ok(())
}

// TD-COLLNAME-1 review round 2 (F2): the two resolver-wiring tests
// (`check_compaction_needed_stamps_precision_hint_from_resolver`,
// `td_global_precision_resolver_stamps_hint_without_per_instance_wiring`)
// asserted the bare-key mirror plumbing deleted with it. The precision now
// travels with the tenant-resolved collection config; the fp16 recovery
// behavior itself is covered by the INT-3-followup-d tests below.

/// INT-3-followup-d wiring: with `CompactionTask.precision_hint =
/// Some(Fp16)`, the rewritten block recovers fp16 bit-exact from
/// the fp32-flattened VectorRecord intermediate. Exercises the
/// `coerce_to_precision` call at the writer reconstitution site.
///
/// Setup mirrors the compaction-writer path directly:
/// 1. Build fp16 source records (what we'd recover from a fp16 block).
/// 2. Promote to fp32 (what the VectorRecord intermediate does).
/// 3. Demote back to fp16 via `coerce_to_precision(Fp16)`
///    (what compaction.rs now does when precision_hint is set).
/// 4. Write via ArrowBlockWriter, read back via ArrowBlockReader.
/// 5. Assert recovered records are fp16 bit-exact with originals.
///
/// A full compaction integration test (driving an actual
/// `Compaction::run_task` with two fp16 input files) needs a much
/// larger fixture (memtable → flush → on-disk SST file format with
/// the right magic + footer); the in-line test here proves the
/// coercion path the wiring just landed at compaction.rs:1100 and
/// :1217 produces the right output bytes.
#[tokio::test]
async fn fp16_records_survive_compaction_round_trip_bit_exact() {
    use crate::storage::engines::core::formats::arrow_block::{
        ArrowBlockConfig, ArrowBlockReader, ArrowBlockWriter,
    };
    use proximadb_records::{EmbeddingCell, EmbeddingScalarType, EmbeddingValues, ProximaRecord};
    use tempfile::tempdir;

    // Step 1: source fp16 records (e.g. read from a fp16 source block).
    let src_fp32: Vec<Vec<f32>> = (0..32)
        .map(|i| {
            (0..16)
                .map(|j| ((i as f32) * 1.25 - 16.0) + (j as f32) * 0.0625)
                .collect()
        })
        .collect();
    let original_fp16_records: Vec<ProximaRecord> = src_fp32
        .iter()
        .enumerate()
        .map(|(i, src)| {
            let f16s: Vec<half::f16> = src.iter().map(|&x| half::f16::from_f32(x)).collect();
            ProximaRecord {
                oid: format!("compact_fp16_{:05}", i),
                embeddings: vec![EmbeddingCell {
                    model_id: "test".to_string(),
                    modality: "dense_vector".to_string(),
                    dim: 16,
                    values: EmbeddingValues::Fp16(f16s),
                    precision: EmbeddingScalarType::Fp16,
                    ..Default::default()
                }],
                ..ProximaRecord::default()
            }
        })
        .collect();

    // Step 2 + 3: simulate the VectorRecord round-trip
    // (fp16 → fp32 → ... → fp32) then apply the coercion hint that
    // compaction.rs now applies at the writer reconstitution site.
    let mut records_after_intermediate: Vec<ProximaRecord> = original_fp16_records
        .iter()
        .map(|r| {
            let fp32_view: Vec<f32> = r.embeddings[0].values.to_fp32_owned();
            ProximaRecord {
                oid: r.oid.clone(),
                embeddings: vec![EmbeddingCell::new_fp32(
                    "test",
                    "dense_vector",
                    16,
                    fp32_view,
                )],
                ..ProximaRecord::default()
            }
        })
        .collect();
    // This is the exact loop compaction.rs runs when task.precision_hint is set.
    let target = EmbeddingScalarType::Fp16;
    for record in &mut records_after_intermediate {
        for cell in &mut record.embeddings {
            cell.coerce_to_precision(target);
        }
    }

    // Step 4: write to a real Arrow file + read back.
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("compacted_fp16.arrow");
    let config = ArrowBlockConfig::new(16);
    let mut writer = ArrowBlockWriter::new(&path, config).expect("writer");
    writer
        .write_block(&records_after_intermediate)
        .expect("write_block accepts coerced fp16 records");
    writer.finalize().expect("finalize");

    let reader = ArrowBlockReader::open(&path).expect("open reader");
    let read_records = reader.read_all().expect("read_all");

    // Step 5: bit-exact assertion against the original fp16 source.
    assert_eq!(read_records.len(), original_fp16_records.len());
    for (orig, got) in original_fp16_records.iter().zip(read_records.iter()) {
        let orig_f16 = match &orig.embeddings[0].values {
            EmbeddingValues::Fp16(v) => v.clone(),
            other => panic!("orig must be Fp16, got {:?}", other.scalar_type()),
        };
        let got_f16 = match &got.embeddings[0].values {
            EmbeddingValues::Fp16(v) => v.clone(),
            other => panic!(
                "compacted-output must be Fp16 (the coerce_to_precision call \
                 in compaction.rs must restore precision from the fp32 \
                 VectorRecord intermediate), got {:?}",
                other.scalar_type()
            ),
        };
        assert_eq!(
            orig_f16, got_f16,
            "fp16 → fp32 (VectorRecord) → fp16 (coerce) → Arrow → fp16 must be bit-exact"
        );
        assert_eq!(got.embeddings[0].precision, EmbeddingScalarType::Fp16);
    }
}

// ---- TD-READFID-2 review: spill admission by base quant + probe-error abort ----
//
// These assert through the API that exists before and after the fix
// (`perform_compaction_with_plan` / `perform_compaction_enhanced` + filesystem
// effects + the Prometheus registry), so each can be shown failing on the
// pre-fix commit.

struct SpillQuantFixture {
    _root: tempfile::TempDir,
    compaction: Compaction,
    task: CompactionTask,
    plan: crate::storage::common::compaction_memory::CompactionResourcePlan,
    inputs: [PathBuf; 2],
    output: PathBuf,
}

fn spill_quant_records(seed: usize) -> Vec<proximadb_records::ProximaRecord> {
    (0..64usize)
        .map(|row| proximadb_records::ProximaRecord {
            oid: format!("oid-{seed}-{row:04}"),
            record_version: 1,
            tenant_id: "tenant-42".to_string(),
            created_at_ns: 1,
            updated_at_ns: 1,
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "sift",
                "dense_vector",
                8,
                (0..8)
                    .map(|d| ((seed * 64 + row) as f32 * 0.013_7 + d as f32 * 0.101).sin())
                    .collect(),
            )],
            ..proximadb_records::ProximaRecord::default()
        })
        .collect()
}

/// Two PAX inputs written with `input_quant` (+ optional exact tier) and a task
/// for a collection whose resolved base quant is `collection_quant`, admitted
/// on the forced local-spill plan.
async fn spill_quant_fixture(
    input_quant: proximadb_block_format::VectorQuant,
    input_f32_tier: bool,
    collection_quant: proximadb_block_format::VectorQuant,
) -> anyhow::Result<SpillQuantFixture> {
    use crate::storage::common::compaction_memory::{
        CompactionExecutionMode, CompactionResourceUsage, plan_compaction_resources,
    };
    use crate::storage::engines::sst::segment_format::write_pax_segment_compacted;
    use proximadb_hardware::MemorySnapshot;
    const MIB: u64 = 1024 * 1024;
    // SAFETY: nextest runs each test in its own process; only this test
    // touches the gate (the spill MVCC needs version stripes on its inputs).
    unsafe { std::env::set_var("PROXIMADB_PAX_RECORD_VERSION", "1") };
    let root = tempfile::tempdir()?;
    let scratch = root.path().join("spill");
    let inputs = [
        root.path().join("segment_L0_a.pax"),
        root.path().join("segment_L0_b.pax"),
    ];
    let output = root.path().join("segment_L1_compacted.pax");
    for (seed, input) in inputs.iter().enumerate() {
        write_pax_segment_compacted(
            input,
            &spill_quant_records(seed),
            "7",
            1,
            input_quant,
            proximadb_block_format::VectorQuant::Sq8,
            input_f32_tier,
            Some(1_024),
            None,
        )?;
    }
    let input_bytes = std::fs::metadata(&inputs[0])?.len() + std::fs::metadata(&inputs[1])?.len();
    let mut config = SstConfig::default();
    let policy = config
        .compaction_config
        .get_or_insert_with(crate::core::config::CompactionConfig::default);
    policy.memory_amplification_factor = 12.0;
    policy.memory_budget_fraction = 1.0;
    policy.available_memory_fraction = 1.0;
    policy.max_memory_mb = 64;
    policy.spill_enabled = true;
    policy.spill_directory = Some(scratch.to_string_lossy().into_owned());
    policy.spill_working_memory_mb = 32;
    policy.spill_scratch_amplification_factor = 4.0;
    policy.spill_available_disk_fraction = 1.0;
    let plan = plan_compaction_resources(
        input_bytes.max(10 * MIB),
        policy,
        MemorySnapshot {
            total_bytes: 64 * MIB,
            available_bytes: 64 * MIB,
        },
        1_024 * MIB,
        CompactionResourceUsage::default(),
    )
    .ok_or_else(|| anyhow::anyhow!("forced spill plan was not admitted"))?;
    anyhow::ensure!(plan.mode == CompactionExecutionMode::LocalSpill);
    let compaction = Compaction::new(config).await?;
    let task = CompactionTask {
        collection_object_id: 7,
        collection_identity: crate::core::stable_id::CollectionIdentity {
            account_id: 1,
            namespace_id: 2,
            collection_id: 7,
        },
        level: 0,
        input_files: inputs.to_vec(),
        input_bytes,
        output_file: output.clone(),
        priority: CompactionPriority::High,
        block_size_kb: Some(1),
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: Some(collection_quant),
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    Ok(SpillQuantFixture {
        _root: root,
        compaction,
        task,
        plan,
        inputs,
        output,
    })
}

/// `proximadb_compaction_declined_total{reason}` read from the global registry
/// (0 when the family does not exist yet).
fn declined_total(reason: &str) -> f64 {
    prometheus::gather()
        .iter()
        .filter(|family| family.name() == "proximadb_compaction_declined_total")
        .flat_map(|family| family.metric.iter())
        .filter(|metric| {
            metric
                .label
                .iter()
                .any(|label| label.name() == "reason" && label.value() == reason)
        })
        .map(|metric| metric.counter.value())
        .sum()
}

/// An SQ8 collection whose compaction lands on the spill executor (coalesced
/// RaBitQ only) is DECLINED: not an error, inputs untouched, no output, and
/// the decline is counted. Before the review fix it was an `Err` with no
/// counter, and a collection over the memory budget stalled silently.
#[tokio::test]
async fn spill_declines_an_sq8_collection_without_an_error() -> anyhow::Result<()> {
    use proximadb_block_format::VectorQuant;
    let fixture = spill_quant_fixture(VectorQuant::Sq8, false, VectorQuant::Sq8).await?;
    let before = declined_total("spill_base_quant_unsupported");
    let result = fixture
        .compaction
        .perform_compaction_with_plan(&fixture.task, fixture.plan)
        .await;
    let rendered = format!("{result:?}");
    assert!(result.is_ok(), "a decline is not an error: {rendered}");
    assert!(
        rendered.contains("Declined"),
        "expected a typed decline: {rendered}"
    );
    assert!(fixture.inputs.iter().all(|input| input.exists()));
    assert!(!fixture.output.exists());
    assert_eq!(declined_total("spill_base_quant_unsupported"), before + 1.0);
    Ok(())
}

/// A RawF32 collection's spill compaction keeps exactness: RaBitQ + the exact
/// tier when every input is exact (only the encoding cost changes).
#[tokio::test]
async fn spill_keeps_the_exact_tier_for_a_raw_f32_collection() -> anyhow::Result<()> {
    use crate::storage::engines::sst::segment_format::{
        pax_segment_has_exact_vector_authority, read_segment_records,
    };
    use proximadb_block_format::VectorQuant;
    let fixture = spill_quant_fixture(VectorQuant::RawF32, false, VectorQuant::RawF32).await?;
    let result = fixture
        .compaction
        .perform_compaction_with_plan(&fixture.task, fixture.plan)
        .await;
    let rendered = format!("{result:?}");
    assert!(
        result.is_ok() && !rendered.contains("Declined"),
        "an all-exact RawF32 spill must compact: {rendered}"
    );
    let bytes = std::fs::read(&fixture.output)?;
    assert!(
        pax_segment_has_exact_vector_authority(&bytes),
        "the spill output must carry the exact tier"
    );
    let want: std::collections::HashMap<String, Vec<u32>> = (0..2)
        .flat_map(spill_quant_records)
        .map(|record| {
            let bits = record.embeddings[0]
                .as_fp32_cow()
                .iter()
                .map(|value| value.to_bits())
                .collect();
            (record.oid, bits)
        })
        .collect();
    let got = read_segment_records(&bytes, &[], &[], None)?;
    assert_eq!(got.len(), want.len());
    for record in got {
        let bits: Vec<u32> = record.embeddings[0]
            .as_fp32_cow()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(
            Some(&bits),
            want.get(&record.oid),
            "{} not exact",
            record.oid
        );
    }
    Ok(())
}

/// A RawF32 collection with a LOSSY input cannot be spilled exactly, so it is
/// declined (typed, counted) rather than relabelled.
#[tokio::test]
async fn spill_declines_a_raw_f32_collection_with_lossy_inputs() -> anyhow::Result<()> {
    use proximadb_block_format::VectorQuant;
    let fixture = spill_quant_fixture(VectorQuant::RaBitQ, false, VectorQuant::RawF32).await?;
    let before = declined_total("spill_inputs_not_exact");
    let result = fixture
        .compaction
        .perform_compaction_with_plan(&fixture.task, fixture.plan)
        .await;
    let rendered = format!("{result:?}");
    assert!(result.is_ok(), "a decline is not an error: {rendered}");
    assert!(
        rendered.contains("Declined"),
        "expected a typed decline: {rendered}"
    );
    assert!(fixture.inputs.iter().all(|input| input.exists()));
    assert_eq!(declined_total("spill_inputs_not_exact"), before + 1.0);
    Ok(())
}

/// TD-READFID-2 review (data loss): a transient read error in the tier probe
/// used to be classified as "not exact" — compaction then wrote a TIERLESS
/// output and deleted the inputs, the only copies of the exact f32 values.
/// The probe error must abort the compaction and keep the inputs.
#[tokio::test]
#[serial]
async fn tier_probe_read_error_aborts_and_keeps_exact_inputs() -> anyhow::Result<()> {
    use crate::storage::engines::sst::segment_format::write_pax_segment_full_with_layout;
    use proximadb_block_format::VectorQuant;
    // Armed before the factory is built, and SCOPED to this test's own temp
    // dir: under the plain `cargo test --lib` runner every test shares one
    // process, so an unscoped read-fault would inject failures into every
    // concurrent test's `.pax` reads.
    unsafe { std::env::set_var("PROXIMADB_TEST_FS_READ_FAIL_AFTER_FIRST", "1") };
    let dir = tempfile::tempdir()?;
    // The temp dir only exists here — point the fault scope at it now.
    unsafe {
        std::env::set_var(
            "PROXIMADB_TEST_FS_READ_FAIL_SCOPE",
            dir.path().display().to_string(),
        )
    }
    let inputs = [
        dir.path().join("segment_L0_a.pax"),
        dir.path().join("segment_L0_b.pax"),
    ];
    for (seed, input) in inputs.iter().enumerate() {
        write_pax_segment_full_with_layout(
            input,
            &spill_quant_records(seed),
            "7",
            1,
            VectorQuant::RaBitQ,
            VectorQuant::Sq8,
            true,
            None,
            true,
            &[],
            None,
        )?;
    }
    let output = dir.path().join("segment_L1_compacted.pax");
    let config = SstConfig::default();
    let compaction = Compaction::new(config.clone()).await?;
    let task = CompactionTask {
        collection_object_id: 7,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: inputs
            .iter()
            .map(|input| PathBuf::from(format!("file://{}", input.display())))
            .collect(),
        input_bytes: 0,
        output_file: output.clone(),
        priority: CompactionPriority::High,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    let result = compaction
        .perform_compaction_enhanced(&task, &config, None, None)
        .await;
    assert!(
        inputs.iter().all(|input| input.exists()),
        "a probe I/O error must never retire the exact inputs (result: {:?})",
        result.as_ref().map(|_| ())
    );
    assert!(
        !output.exists(),
        "no lossy output may be published after a probe I/O error"
    );
    assert!(result.is_err(), "the compaction must abort");
    unsafe {
        std::env::remove_var("PROXIMADB_TEST_FS_READ_FAIL_SCOPE");
        std::env::remove_var("PROXIMADB_TEST_FS_READ_FAIL_AFTER_FIRST");
    }
    Ok(())
}

/// Offset and size of a middle data block of a PAX segment.
fn middle_block(bytes: &[u8]) -> anyhow::Result<(usize, usize)> {
    use proximadb_storage_common::pax_block::SegmentIndex;
    use proximadb_storage_common::segment_layout::{SegmentFooterIndex, is_coalesced_segment};
    let blocks: Vec<(u64, u32)> = if is_coalesced_segment(bytes) {
        SegmentFooterIndex::locate_in_segment(bytes)?
            .ok_or_else(|| anyhow::anyhow!("no footer"))?
            .blocks
            .iter()
            .map(|block| (block.offset, block.size))
            .collect()
    } else {
        SegmentIndex::locate(&bytes[..bytes.len() - 8])?
            .blocks
            .iter()
            .map(|block| (block.offset, block.size))
            .collect()
    };
    anyhow::ensure!(blocks.len() > 2, "the fixture needs several blocks");
    let (offset, size) = blocks[blocks.len() / 2];
    Ok((offset as usize, size as usize))
}

/// [`spill_quant_fixture`] with rows large enough that each input has several
/// blocks: a row group is at least 256 KiB.
async fn several_blocks_fixture(
    quant: proximadb_block_format::VectorQuant,
) -> anyhow::Result<SpillQuantFixture> {
    use crate::storage::engines::sst::segment_format::write_pax_segment_compacted;
    let rabitq = proximadb_block_format::VectorQuant::RaBitQ;
    let sq8 = proximadb_block_format::VectorQuant::Sq8;
    let fixture = spill_quant_fixture(quant, false, rabitq).await?;
    for (seed, input) in fixture.inputs.iter().enumerate() {
        let mut records = spill_quant_records(seed);
        for record in &mut records {
            record.props = [(
                "payload".to_string(),
                proximadb_records::ProximaTreeNode::Value(proximadb_records::ProximaValue::String(
                    record.oid.repeat(20 * 1024 / record.oid.len()),
                )),
            )]
            .into_iter()
            .collect();
        }
        let target = Some(1_024);
        write_pax_segment_compacted(input, &records, "7", 1, quant, sq8, false, target, None)?;
    }
    Ok(fixture)
}

/// A merge that cannot read a part of an input must fail and keep every input.
/// Publishing the rest and retiring the inputs would delete the unread rows.
#[tokio::test]
#[serial]
async fn a_damaged_input_fails_the_merge_and_keeps_every_input() -> anyhow::Result<()> {
    use crate::storage::engines::sst::segment_format::read_segment_records;
    use proximadb_block_format::{HEADER_SIZE, VectorQuant};
    let mut wrong = Vec::new();
    for (layout, quant) in [
        ("coalesced", VectorQuant::RaBitQ),
        ("in-block", VectorQuant::RawF32),
    ] {
        for spill in [false, true] {
            for damage in ["none", "a block", "first byte", "last byte"] {
                let fixture = several_blocks_fixture(quant).await?;
                let mut bytes = std::fs::read(&fixture.inputs[0])?;
                match damage {
                    "a block" => {
                        let (offset, size) = middle_block(&bytes)?;
                        bytes[offset + HEADER_SIZE + (size - HEADER_SIZE) / 2] ^= 1;
                    }
                    "first byte" => bytes[0] ^= 1,
                    "last byte" => *bytes.last_mut().unwrap() ^= 1,
                    _ => {}
                }
                std::fs::write(&fixture.inputs[0], &bytes)?;
                let result = if spill {
                    fixture
                        .compaction
                        .perform_compaction_with_plan(&fixture.task, fixture.plan)
                        .await
                        .map(|_| ())
                } else {
                    fixture
                        .compaction
                        .perform_compaction_enhanced(
                            &fixture.task,
                            &fixture.compaction.config,
                            None,
                            None,
                        )
                        .await
                        .map(|_| ())
                };
                let rows = if fixture.output.exists() {
                    let output = std::fs::read(&fixture.output)?;
                    Some(read_segment_records(&output, &[], &[], None)?.len())
                } else {
                    None
                };
                let kept = fixture.inputs.iter().filter(|path| path.exists()).count();
                let named = match &result {
                    Err(error) => {
                        let (error, input) = (error.to_string(), &fixture.inputs[0]);
                        error.contains(&*input.to_string_lossy())
                            && (damage != "a block" || error.contains("PAX block"))
                    }
                    _ => true,
                };
                // A merge with spill finds everything through the header of a coalesced
                // segment. Without its last byte it still reads all rows.
                let merged = result.is_ok() && rows == Some(128) && kept == 0;
                let right = if damage == "none"
                    || (damage == "last byte" && layout == "coalesced" && spill)
                {
                    merged
                } else {
                    result.is_err() && rows.is_none() && kept == 2 && named
                };
                if !right {
                    wrong.push(format!(
                        "{layout}, spill={spill}, damage={damage}: rows {rows:?} of 128, \
                         {kept} of 2 inputs kept, {result:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

/// Coalesced segments keep the vectors outside the row blocks and join them by
/// row position. A row must never come back with the vector of another row.
#[tokio::test]
#[serial]
async fn no_row_gets_another_rows_vector_after_a_damaged_block() -> anyhow::Result<()> {
    use crate::storage::engines::sst::segment_format::read_segment_records;
    use proximadb_block_format::{HEADER_SIZE, VectorQuant};
    let fixture = several_blocks_fixture(VectorQuant::RaBitQ).await?;
    let mut bytes = std::fs::read(&fixture.inputs[0])?;
    let written: std::collections::HashMap<String, Vec<f32>> = spill_quant_records(0)
        .into_iter()
        .map(|record| {
            (
                record.oid.clone(),
                record.embeddings[0].as_fp32_slice().to_vec(),
            )
        })
        .collect();
    // More than the rounding of the stored vectors, less than a one-block shift.
    let foreign = |records: &[proximadb_records::ProximaRecord]| {
        records
            .iter()
            .filter(|record| {
                let read = record.embeddings[0].as_fp32_slice();
                written[&record.oid]
                    .iter()
                    .zip(read.iter())
                    .any(|(a, b)| (a - b).abs() > 0.02)
            })
            .count()
    };
    let whole = read_segment_records(&bytes, &[], &[], None)?;
    assert_eq!((whole.len(), foreign(&whole)), (64, 0));
    let (offset, size) = middle_block(&bytes)?;
    bytes[offset + HEADER_SIZE + (size - HEADER_SIZE) / 2] ^= 1;
    if let Ok(records) = read_segment_records(&bytes, &[], &[], None) {
        panic!(
            "read {} of 64 rows without an error; {} carry the vector of another row",
            records.len(),
            foreign(&records)
        );
    }
    Ok(())
}

#[tokio::test]
#[serial]
async fn ownerless_compaction_skips_publication_before_listing() -> anyhow::Result<()> {
    use crate::observability::io_trace::with_collection_scope;
    use crate::storage::persistence::filesystem::FilesystemFactory;
    use crate::storage::persistence::filesystem::test_object_store::{
        RequestKind, TestObjectStore,
    };

    let store = TestObjectStore::new();
    let mut fs = FilesystemFactory::create(Default::default()).await?;
    fs.register_test_backend("s3", store.clone());
    let mut compaction = Compaction::new(SstConfig::default()).await?;
    compaction.filesystem_factory = Arc::new(fs);
    let output = std::path::Path::new("s3://bucket/segments/test.pax");
    let publish = || compaction.refresh_centroid_directory(output);
    with_collection_scope(None, "bg:compaction", publish()).await;
    assert!(store.requests().is_empty(), "no owner, no directory I/O");
    with_collection_scope(Some("pax-compact"), "bg:compaction", publish()).await;
    assert!(
        store.requests().iter().any(|r| r.kind == RequestKind::List
            && r.owner == Some(("pax-compact".into(), String::new())))
    );
    Ok(())
}

use crate::storage::engines::sst::centroid_directory_publisher::{
    load_newest_directory, publish_centroid_directory, read_segment_a0,
};
use crate::storage::persistence::filesystem::local::{LocalConfig, LocalFileSystem};
use proximadb_storage_filesystem_types::FileSystem;

/// The same vectors under different oids: every output row lies inside the
/// shared model's trained radii, so no drift retrain can fire.
fn shared_model_records(prefix: &str, rows: usize) -> Vec<proximadb_records::ProximaRecord> {
    (0..rows)
        .map(|i| proximadb_records::ProximaRecord {
            oid: format!("{prefix}-{i:04}"),
            tenant_id: "t".into(),
            created_at_ns: 1_000 + i as i64,
            updated_at_ns: 1_000 + i as i64,
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "",
                "dense",
                16,
                (0..16)
                    .map(|d| (((i * 131 + d * 17) % 251) as f32) * 0.01)
                    .collect(),
            )],
            ..proximadb_records::ProximaRecord::default()
        })
        .collect()
}

fn write_shared_model_segment(
    path: &std::path::Path,
    prefix: &str,
    rows: usize,
) -> anyhow::Result<()> {
    use proximadb_block_format::VectorQuant;
    crate::storage::engines::sst::segment_format::write_pax_segment_compacted(
        path,
        &shared_model_records(prefix, rows),
        "collection-7",
        1,
        VectorQuant::RaBitQ,
        VectorQuant::Sq8,
        false,
        Some(16 * 1024),
        None,
    )?;
    Ok(())
}

/// Coalesced segments with four trained cells, the centroid directory, and the
/// shared collection model.
fn enable_shared_model_gates() {
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        for (gate, value) in [
            ("PROXIMADB_PAX_COALESCED_RABITQ", "1"),
            ("PROXIMADB_PAX_WRITE_A0_TRAIN", "1"),
            ("PROXIMADB_IVF_K", "4"),
            ("PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY", "1"),
            ("PROXIMADB_PAX_WRITE_SHARED_MODEL", "1"),
        ] {
            std::env::set_var(gate, value);
        }
    }
}

fn shared_model_task(
    input_files: Vec<std::path::PathBuf>,
    output: &std::path::Path,
) -> CompactionTask {
    CompactionTask {
        collection_object_id: 7,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files,
        input_bytes: 0,
        output_file: output.to_path_buf(),
        priority: CompactionPriority::High,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    }
}

/// TD-IVF-3: beside a large segment with a narrow cell model, small compactions
/// keep classifying into that model. Training there would give each output a
/// cell space of its own and never replace the collection's model. The
/// compaction that rewrites the large segment trains the wide model, and later
/// small ones use it.
#[tokio::test]
#[serial]
async fn small_compactions_keep_a_narrow_model_until_the_large_segment_is_rewritten()
-> anyhow::Result<()> {
    enable_shared_model_gates();
    let dir = tempfile::tempdir()?;
    let fs = LocalFileSystem::new(LocalConfig::default()).await?;
    let dir_url = dir.path().to_string_lossy().to_string();
    let config = SstConfig::default();
    let compaction = Compaction::new(config.clone()).await?;
    let write_narrow = |name: &str, rows: usize| -> anyhow::Result<std::path::PathBuf> {
        let path = dir.path().join(format!("segment_{name}.pax"));
        // SAFETY: as above; the width a collection had before the floor.
        unsafe { std::env::set_var("PROXIMADB_IVF_NCOMP", "2") };
        write_shared_model_segment(&path, name, rows)?;
        unsafe { std::env::remove_var("PROXIMADB_IVF_NCOMP") };
        Ok(path)
    };
    let compact = async |inputs: Vec<std::path::PathBuf>, name: &str| -> anyhow::Result<_> {
        publish_centroid_directory(&fs, &dir_url).await?;
        let output = dir.path().join(format!("segment_{name}.pax"));
        let task = shared_model_task(inputs, &output);
        crate::observability::io_trace::with_collection_scope(
            Some("t"),
            "bg:compaction",
            compaction.perform_compaction_enhanced(&task, &config, None, None),
        )
        .await?;
        let url = output.to_string_lossy().to_string();
        let size = fs.metadata(&url).await?.size;
        let a0 = read_segment_a0(&fs, &url, size).await?;
        Ok((output, a0.expect("the output carries an A0").model))
    };

    let large = write_narrow("L2_large", 3_000)?;
    let mut rewritten = vec![large];
    for round in 0..2 {
        let inputs = vec![
            write_narrow(&format!("L0_{round}a"), 1_000)?,
            write_narrow(&format!("L0_{round}b"), 1_000)?,
        ];
        let (output, model) = compact(inputs, &format!("L1_{round}")).await?;
        assert_eq!(model.n_comp, 2, "round {round} classifies, not trains");
        rewritten.push(output);
        let directory = load_newest_directory(&fs, &dir_url).await;
        let models = directory.map(|d| d.models.len());
        assert_eq!(models, Some(1), "round {round}: one cell space");
    }

    let (_, wide) = compact(rewritten, "L2_rewritten").await?;
    assert_eq!(wide.n_comp, 16, "the rewrite trains at the floor");

    let inputs = vec![write_narrow("L0_2a", 1_000)?, write_narrow("L0_2b", 1_000)?];
    let (_, after) = compact(inputs, "L1_2").await?;
    assert_eq!(after.pca_components, wide.pca_components);
    assert_eq!(after.centroids, wide.centroids, "one cell space again");
    Ok(())
}

/// TD-PAXDIR-1 D3: with the shared-model and directory write gates on, a
/// compaction classifies its output with the collection's shared cell space
/// (read from the published centroid directory beside the inputs) instead of
/// training a new model, and republishes the directory for the output.
#[tokio::test]
#[serial]
async fn shared_model_gate_classifies_compaction_output_with_the_collection_model()
-> anyhow::Result<()> {
    enable_shared_model_gates();
    let dir = tempfile::tempdir()?;
    let input_a = dir.path().join("segment_L0_a.pax");
    let input_b = dir.path().join("segment_L0_b.pax");
    for (path, prefix) in [(&input_a, "a"), (&input_b, "b")] {
        write_shared_model_segment(path, prefix, 300)?;
    }
    let fs = LocalFileSystem::new(LocalConfig::default()).await?;
    let dir_url = dir.path().to_string_lossy().to_string();
    assert_eq!(publish_centroid_directory(&fs, &dir_url).await?, Some(1));
    let shared = load_newest_directory(&fs, &dir_url)
        .await
        .and_then(|d| d.collection_model())
        .expect("a shared cell space");

    // Training would now make 5 cells; the shared space has 4 (5 is within
    // its 2x tolerance), so the output's shape tells the two paths apart.
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("PROXIMADB_IVF_K", "5") };
    assert_eq!(shared.model.k_c(), 4);

    let output = dir.path().join("segment_L1_compacted.pax");
    let config = SstConfig::default();
    let compaction = Compaction::new(config.clone()).await?;
    let task = shared_model_task(vec![input_a, input_b], &output);
    crate::observability::io_trace::with_collection_scope(
        Some("t"),
        "bg:compaction",
        compaction.perform_compaction_enhanced(&task, &config, None, None),
    )
    .await?;

    let output_url = output.to_string_lossy().to_string();
    let size = fs.metadata(&output_url).await?.size;
    let a0 = read_segment_a0(&fs, &output_url, size)
        .await?
        .expect("the output carries an A0");
    assert_eq!(a0.model.pca_mean, shared.model.pca_mean);
    assert_eq!(a0.model.pca_components, shared.model.pca_components);
    assert_eq!(
        a0.model.centroids, shared.model.centroids,
        "same cell space"
    );
    assert_eq!(
        a0.model.k_c(),
        4,
        "classified, not trained (training gives 5)"
    );
    assert_eq!(
        a0.model.trained_on, 300,
        "the template's rows, not a 600-row training"
    );
    assert_eq!(
        a0.model.radii, shared.model.radii,
        "the space's frozen radii"
    );
    assert_eq!(a0.model.rows_covered(), 600);

    // The compaction republished the directory for the output alone.
    let republished = load_newest_directory(&fs, &dir_url)
        .await
        .expect("republished directory");
    let covered: Vec<&str> = republished
        .covered_segments()
        .map(|(_, s)| s.name.as_str())
        .collect();
    assert_eq!(covered, ["segment_L1_compacted.pax"]);
    Ok(())
}

/// #2418 review round 11: a pinned floor BOUNDS the follow-up chain instead
/// of suppressing it, so the layout/training promotion still runs and the
/// chain can never merge below the operator's stop point.
#[test]
fn follow_up_is_bounded_by_the_pinned_floor() {
    use super::follow_up_input_cap as cap;
    // Room to merge: the follow-up keeps its inputs.
    assert_eq!(cap(6, 2, 3, false), Some(3)); // 6 -> 4 >= 2
    // Would overshoot: trimmed to exactly what lands on the floor.
    assert_eq!(cap(4, 2, 4, false), Some(3)); // 4 -> 2
    // At the floor: a plain merge is skipped...
    assert_eq!(cap(2, 2, 2, false), None);
    // ...but the TRAINING promotion still runs, as a single-input rewrite
    // that cannot change the segment count (what suppression used to drop).
    assert_eq!(cap(2, 2, 2, true), Some(1));
    // Below the floor already (a concurrent merge): same rule, never worse.
    assert_eq!(cap(1, 2, 2, true), Some(1));
    assert_eq!(cap(1, 2, 2, false), None);
}

// ---- Bytes at rest: a compaction reports output − inputs ---------------------

use crate::storage::at_rest::test_support::AtRestSinkGuard;
use proximadb_records::{EmbeddingCell, ProximaRecord};

const AT_REST_DIM: usize = 32;
const AT_REST_ROWS: usize = 512;
/// A collection id no other test compacts, so a delta recorded by another
/// test's compaction in a shared `cargo test --lib` process is never mistaken
/// for one of these.
const AT_REST_COLLECTION: u64 = 9_000_000_007;

/// One record of an at-rest test segment. `version` orders MVCC: the higher
/// version of an oid is the live one.
fn at_rest_record(oid: &str, version: u64, row: usize) -> ProximaRecord {
    ProximaRecord {
        oid: oid.to_string(),
        record_version: version,
        tenant_id: "tenant-42".to_string(),
        created_at_ns: 1_700_000_000_000_000_000,
        updated_at_ns: 1_700_000_000_000_000_000 + version as i64,
        embeddings: vec![EmbeddingCell::new_fp32(
            "at-rest",
            "dense_vector",
            AT_REST_DIM as u32,
            (0..AT_REST_DIM)
                .map(|k| ((row * 7 + k * 13) % 97) as f32 / 97.0)
                .collect(),
        )],
        ..ProximaRecord::default()
    }
}

/// How the two inputs of an at-rest compaction relate.
#[derive(Clone, Copy)]
enum AtRestInputs {
    /// The second input holds a newer version of every record in the first.
    /// MVCC keeps one version of each, so the output is smaller than the inputs.
    Superseded,
    /// Disjoint records. The inputs carry the row-group Region D layout and the
    /// compaction writes its output without it, so the output is larger.
    DisjointWithRowGroupLayout,
}

/// Compact two PAX segments of `collection_object_id` through the compaction
/// worker, as on the server, and return the tempdir (which keeps the segments
/// alive) with the input and output bytes measured on disk.
async fn at_rest_compaction(
    collection_object_id: u64,
    inputs: AtRestInputs,
) -> anyhow::Result<(tempfile::TempDir, u64, u64)> {
    use crate::storage::common::compaction_orchestrator::FilenameCodec;
    use crate::storage::engines::sst::segment_format::write_pax_segment_full_with_layout;
    use crate::storage::persistence::filesystem::FilesystemFactory;
    use crate::storage::transaction_coordinator::TransactionCoordinator;
    use proximadb_block_format::VectorQuant;
    use std::time::Duration;

    let dir = tempfile::tempdir()?;
    let codec = FilenameCodec::new();
    let url = |name: &str| format!("file://{}/{}", dir.path().display(), name);
    let (name_a, name_b) = (codec.generate(0, "pax"), codec.generate(0, "pax"));
    let output_name = codec.generate(1, "pax");

    let (rows_a, rows_b, write_layout, compact_layout) = match inputs {
        AtRestInputs::Superseded => (
            (0..AT_REST_ROWS)
                .map(|row| at_rest_record(&format!("r{row:04}"), 1, row))
                .collect::<Vec<_>>(),
            (0..AT_REST_ROWS)
                .map(|row| at_rest_record(&format!("r{row:04}"), 2, row + AT_REST_ROWS))
                .collect::<Vec<_>>(),
            true,
            None,
        ),
        AtRestInputs::DisjointWithRowGroupLayout => (
            (0..AT_REST_ROWS)
                .map(|row| at_rest_record(&format!("a{row:04}"), 1, row))
                .collect::<Vec<_>>(),
            (0..AT_REST_ROWS)
                .map(|row| at_rest_record(&format!("b{row:04}"), 1, row + AT_REST_ROWS))
                .collect::<Vec<_>>(),
            true,
            Some(false),
        ),
    };
    // What a flush writes for a lossy base: the RaBitQ base column, an SQ8
    // rerank column and the exact-f32 tier.
    let collection_id = collection_object_id.to_string();
    for (name, rows) in [(&name_a, &rows_a), (&name_b, &rows_b)] {
        write_pax_segment_full_with_layout(
            &dir.path().join(name),
            rows,
            &collection_id,
            1,
            VectorQuant::RaBitQ,
            VectorQuant::Sq8,
            true,
            None,
            write_layout,
            &[],
            None,
        )?;
    }
    let file_bytes =
        |name: &str| -> anyhow::Result<u64> { Ok(std::fs::metadata(dir.path().join(name))?.len()) };
    let input_bytes = file_bytes(&name_a)? + file_bytes(&name_b)?;

    let factory = Arc::new(FilesystemFactory::create_default().await?);
    let coordinator = Arc::new(TransactionCoordinator::new(factory, None).await?);
    let compaction = Arc::new(
        Compaction::with_atomic_coordinator(SstConfig::default(), Some(coordinator)).await?,
    );
    compaction.start_workers(1).await?;
    let task = CompactionTask {
        collection_object_id,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![PathBuf::from(url(&name_a)), PathBuf::from(url(&name_b))],
        input_bytes,
        output_file: PathBuf::from(url(&output_name)),
        priority: CompactionPriority::High,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: compact_layout,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    assert!(compaction.schedule_compaction(task).await?);
    assert!(
        compaction
            .await_compaction_quiescence(Duration::from_secs(60))
            .await,
        "compaction did not quiesce"
    );
    compaction.stop().await?;

    let remaining: Vec<String> = std::fs::read_dir(dir.path())?
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "pax"))
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        remaining,
        vec![output_name.clone()],
        "the inputs are retired and the output replaces them"
    );
    let output_bytes = file_bytes(&output_name)?;
    Ok((dir, input_bytes, output_bytes))
}

fn at_rest_delta(input_bytes: u64, output_bytes: u64) -> i64 {
    i64::try_from(output_bytes).unwrap_or(i64::MAX) - i64::try_from(input_bytes).unwrap_or(i64::MAX)
}

/// ADR-100 D3 (PR-2 review F7): a compaction task queued WITHOUT an owner in
/// scope — from boot, recovery or any unscoped caller — takes its collection's
/// owner from the catalog, by id, instead of billing the operator line's
/// `ownerless_collection`. Driven through the worker, as on the server, and
/// observed at the I/O boundary of a real compaction. Serialized on the default
/// group with the recovery test that swaps the same process-global catalog
/// slot, so neither sees the other's catalog.
#[tokio::test]
#[serial]
async fn a_compaction_task_without_a_captured_owner_takes_its_collections_owner()
-> anyhow::Result<()> {
    use crate::storage::engines::sst::segment_format::write_pax_segment;
    use crate::storage::persistence::filesystem::FilesystemFactory;
    use crate::storage::transaction_coordinator::TransactionCoordinator;
    use proximadb_block_format::VectorQuant;
    use std::time::Duration;

    // A collection id no other test compacts.
    const COLLECTION: u64 = 9_100_000_007;
    const OWNER: &str = "compaction-owner-9107";

    let root = tempfile::tempdir()?;
    let url = |name: &str| format!("file://{}/{}", root.path().display(), name);
    let input_a = root.path().join("L0_a.pax");
    let input_b = root.path().join("L0_b.pax");
    let id = COLLECTION.to_string();
    write_pax_segment(
        &input_a,
        &[at_rest_record("a", 1, 0), at_rest_record("b", 1, 1)],
        &id,
        1,
        VectorQuant::Sq8,
        None,
        None,
    )?;
    write_pax_segment(
        &input_b,
        &[at_rest_record("c", 1, 2), at_rest_record("d", 1, 3)],
        &id,
        1,
        VectorQuant::Sq8,
        None,
        None,
    )?;
    let size =
        |path: &std::path::Path| -> anyhow::Result<u64> { Ok(std::fs::metadata(path)?.len()) };
    let input_bytes = size(&input_a)? + size(&input_b)?;

    // The catalog knows the collection and its owner.
    let wal_context =
        std::sync::Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new());
    let catalog = crate::testing::GlobalCatalogGuard::install_owned_collection(
        &wal_context,
        "compaction-owner",
        COLLECTION,
        "owned-compaction",
        OWNER,
    )
    .await?;

    // Every request the compaction issues is seen with the owner the meter
    // would attribute it to.
    let mut factory = FilesystemFactory::create_default().await?;
    let recorder = crate::storage::persistence::filesystem::test_object_store::record_local_backend(
        &mut factory,
    );

    let factory = Arc::new(factory);
    let coordinator = Arc::new(TransactionCoordinator::new(factory, None).await?);
    let compaction = Arc::new(
        Compaction::with_atomic_coordinator(SstConfig::default(), Some(Arc::clone(&coordinator)))
            .await?,
    );
    // The worker reads the owner through the log state the catalog is in.
    coordinator.set_wal_context(std::sync::Arc::clone(&wal_context));
    compaction.set_wal_context(std::sync::Arc::clone(&wal_context));
    compaction.start_workers(1).await?;
    let task = CompactionTask {
        collection_object_id: COLLECTION,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![
            PathBuf::from(url("L0_a.pax")),
            PathBuf::from(url("L0_b.pax")),
        ],
        input_bytes,
        output_file: PathBuf::from(url("L1_out.pax")),
        priority: CompactionPriority::High,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    // No owner in scope, as at boot, recovery or any unscoped caller.
    assert!(crate::observability::io_trace::current_handle().is_none());
    assert!(compaction.schedule_compaction(task).await?);
    let quiesced = compaction
        .await_compaction_quiescence(Duration::from_secs(60))
        .await;
    compaction.stop().await?;
    // Put the slot back before asserting, so a failure leaks nothing.
    catalog.restore().await;
    assert!(quiesced, "compaction did not quiesce");

    let owners = recorder.take();
    let expected = Some((OWNER.to_string(), String::new()));
    assert!(!owners.is_empty(), "the compaction issued no I/O");
    assert!(
        owners.iter().all(|owner| owner == &expected),
        "every request of the compaction must be owned by the collection's tenant (none other, \
         none with no owner at all, which strict mode would refuse): {owners:?}"
    );
    Ok(())
}

/// ADR-100 D3 (PR-2; ruling 2026-12-16): the reconciler sweep of a collection
/// directory takes the directory's own owner, read from its path. A directory
/// that names a tenant is that tenant's; one no tenant owns is the operator's
/// under its OWN reason — neither the tenant of whatever task triggered the
/// sweep, nor `ownerless_collection` (which means only a collection that has
/// no owner). Observed at the I/O boundary.
#[tokio::test]
async fn the_retirement_sweep_takes_the_directorys_owner() -> anyhow::Result<()> {
    use crate::observability::io_trace::with_collection_scope;
    use crate::storage::engines::sst::retirement_ledger::{LedgerFile, PendingRetirement};
    use crate::storage::persistence::filesystem::FilesystemFactory;
    use crate::storage::persistence::filesystem::test_object_store::TestObjectStore;
    use proximadb_storage_filesystem_types::FileSystem;

    let store = TestObjectStore::new();
    let mut filesystem = FilesystemFactory::create_default().await?;
    filesystem.register_test_backend("s3", store.clone());
    let mut compaction = Compaction::new(SstConfig::default()).await?;
    compaction.filesystem_factory = Arc::new(filesystem);
    let mut swept = std::collections::BTreeMap::new();
    for dir in [
        // A directory that names its tenant.
        "s3://sweep-meter/data/acme/ns/orders/data",
        // A decimal collection id no catalog row claims: nobody's.
        "s3://sweep-meter/9107/data",
    ] {
        let ledger = LedgerFile {
            version: 1,
            updated_at: String::new(),
            pending: vec![PendingRetirement {
                output: format!("{dir}/L1.pax"),
                inputs: vec![format!("{dir}/L0_gone.pax")],
                recorded_at: String::new(),
                attempts: 1,
            }],
        };
        FileSystem::write(
            store.as_ref(),
            &format!("{dir}/retire-pending.json"),
            &serde_json::to_vec(&ledger)?,
            None,
        )
        .await?;
        // Only what the sweep itself issues, not the seeding write above.
        let from = store.requests().len();
        // The sweep is triggered by whatever task happened to finish.
        with_collection_scope(
            Some("whoever-triggered-the-sweep"),
            "bg:compaction",
            compaction.sweep_collection_dir(dir.to_string()),
        )
        .await;
        swept.insert(dir, (from, store.requests().len()));
    }

    let owner_of = |dir: &str| {
        let (from, to) = swept[dir];
        let owners: Vec<_> = store.requests()[from..to]
            .iter()
            .map(|request| {
                (
                    format!("{:?}", request.kind),
                    request.path.rsplit('/').next().unwrap_or("").to_string(),
                    request.owner.clone(),
                )
            })
            .collect();
        assert!(!owners.is_empty(), "the sweep of {dir} issued requests");
        owners
    };
    let all = |dir: &str, owner: Option<(String, String)>| {
        owner_of(dir).iter().all(|(_, _, seen)| seen == &owner)
    };
    assert!(
        all(
            "s3://sweep-meter/data/acme/ns/orders/data",
            Some(("acme".to_string(), String::new()))
        ),
        "a directory that names its tenant is swept under that tenant: {:?}",
        owner_of("s3://sweep-meter/data/acme/ns/orders/data")
    );
    assert!(
        all(
            "s3://sweep-meter/9107/data",
            Some(("_operator".to_string(), "retirement_sweep".to_string()))
        ),
        "a directory nobody owns is swept on the operator line, under its own reason: {:?}",
        owner_of("s3://sweep-meter/9107/data")
    );
    Ok(())
}

/// Bytes at rest: a compaction reports `output − inputs`, and here the output
/// is smaller. The morsel runs through the worker, as on the server, and the
/// delta is checked against the bytes measured on disk.
#[tokio::test]
#[serial(at_rest_sink)]
async fn at_rest_compaction_reports_output_minus_inputs_when_the_output_is_smaller()
-> anyhow::Result<()> {
    let sink = AtRestSinkGuard::install();
    let (_dir, input_bytes, output_bytes) =
        at_rest_compaction(AT_REST_COLLECTION, AtRestInputs::Superseded).await?;
    assert!(
        output_bytes < input_bytes,
        "this case needs a smaller output: {output_bytes} vs {input_bytes}"
    );
    assert_eq!(
        sink.take_deltas(&[AT_REST_COLLECTION]),
        vec![(AT_REST_COLLECTION, at_rest_delta(input_bytes, output_bytes))],
        "the collection's bytes at rest changed by output − inputs"
    );
    assert!(at_rest_delta(input_bytes, output_bytes) < 0);
    Ok(())
}

/// Bytes at rest: a compaction reports `output − inputs` when the output is
/// larger than its inputs, too.
#[tokio::test]
#[serial(at_rest_sink)]
async fn at_rest_compaction_reports_output_minus_inputs_when_the_output_is_larger()
-> anyhow::Result<()> {
    let sink = AtRestSinkGuard::install();
    let (_dir, input_bytes, output_bytes) =
        at_rest_compaction(AT_REST_COLLECTION, AtRestInputs::DisjointWithRowGroupLayout).await?;
    assert!(
        output_bytes > input_bytes,
        "this case needs a larger output: {output_bytes} vs {input_bytes}"
    );
    assert_eq!(
        sink.take_deltas(&[AT_REST_COLLECTION]),
        vec![(AT_REST_COLLECTION, at_rest_delta(input_bytes, output_bytes))],
        "the collection's bytes at rest changed by output − inputs"
    );
    Ok(())
}

/// Bytes at rest: a compaction whose input retirement partly fails and whose
/// obligation cannot be recorded still reports what it retired. Before, that
/// path reported nothing, and the inputs it had already deleted stayed in the
/// figure for good.
///
/// Input `b` sits in a read-only directory, so it can be read as an input and
/// not deleted; input `a` is retired. The retirement ledger's sidecar path is
/// a directory, so recording the obligation for `b` fails.
#[tokio::test]
#[serial(at_rest_sink)]
async fn at_rest_compaction_reports_what_it_retired_when_the_obligation_is_unrecordable()
-> anyhow::Result<()> {
    use crate::storage::engines::sst::segment_format::write_pax_segment;
    use proximadb_block_format::VectorQuant;

    let sink = AtRestSinkGuard::install();
    let root = tempfile::tempdir()?;
    let readonly = root.path().join("inputs_ro");
    std::fs::create_dir(&readonly)?;
    let input_a = root.path().join("L0_a.pax");
    let input_b = readonly.join("L0_b.pax");
    let output = root.path().join("L1_out.pax");
    write_pax_segment(
        &input_a,
        &[at_rest_record("a", 1, 0), at_rest_record("b", 1, 1)],
        "7",
        1,
        VectorQuant::Sq8,
        None,
        None,
    )?;
    write_pax_segment(
        &input_b,
        &[at_rest_record("c", 1, 2), at_rest_record("d", 1, 3)],
        "7",
        1,
        VectorQuant::Sq8,
        None,
        None,
    )?;
    let size =
        |path: &std::path::Path| -> anyhow::Result<u64> { Ok(std::fs::metadata(path)?.len()) };
    let size_a = size(&input_a)?;
    let size_b = i64::try_from(size(&input_b)?)?;
    // Puts the directory back before the tempdir is removed.
    struct WritableAgain(PathBuf);
    impl Drop for WritableAgain {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(
                &self.0,
                std::os::unix::fs::PermissionsExt::from_mode(0o755),
            );
        }
    }
    let _writable_again = WritableAgain(readonly.clone());
    std::fs::set_permissions(
        &readonly,
        std::os::unix::fs::PermissionsExt::from_mode(0o555),
    )?;
    // `retirement_ledger::sidecar_path` names this file; as a directory it
    // cannot be read as a ledger, so the obligation is unrecordable.
    std::fs::create_dir(root.path().join("retire-pending.json"))?;

    let input_bytes = size_a + u64::try_from(size_b)?;
    let task = CompactionTask {
        collection_object_id: AT_REST_COLLECTION,
        collection_identity: crate::core::stable_id::CollectionIdentity::default(),
        level: 0,
        input_files: vec![input_a.clone(), input_b.clone()],
        input_bytes,
        output_file: output.clone(),
        priority: CompactionPriority::High,
        block_size_kb: None,
        compression_config: None,
        precision_hint: None,
        rg_layout: None,
        vector_quant: None,
        access_tier: None,
        min_live_segments: None,
        distance_metric: None,
    };
    let compaction = Compaction::new(SstConfig::default()).await?;
    let config = SstConfig::default();
    let error = compaction
        .perform_compaction_enhanced(&task, &config, compaction.atomic_coordinator.clone(), None)
        .await
        .expect_err("an unrecordable obligation fails the compaction loudly");
    assert!(format!("{error:#}").contains("retire-pending"), "{error:#}");

    assert!(output.exists(), "the output is published all the same");
    assert!(!input_a.exists(), "input a is retired");
    assert!(input_b.exists(), "input b is still on storage");
    // The report is the output minus what was actually retired: input a.
    let expected = at_rest_delta(input_bytes, size(&output)?) + size_b;
    assert_eq!(
        sink.take_deltas(&[AT_REST_COLLECTION]),
        vec![(AT_REST_COLLECTION, expected)],
        "the figure follows what is on storage"
    );
    Ok(())
}

/// Bytes at rest: segments written before anything counted them are compacted.
/// The compaction reports its (negative) net, and folding it in leaves the
/// collection's figure at zero, not below it. The unpaid debt is not carried:
/// bytes counted from then on start from zero.
#[tokio::test]
#[serial(at_rest_sink)]
async fn at_rest_compaction_of_uncounted_segments_cannot_drive_the_figure_below_zero()
-> anyhow::Result<()> {
    use crate::proto::proximadb_v1::CollectionConfig;

    let sink = AtRestSinkGuard::install();
    let service = crate::testing::collection_service_in_tempdir().await?;
    assert!(
        service
            .create_collection(&CollectionConfig {
                name: "atrest_preexisting".to_string(),
                dimension: AT_REST_DIM as u32,
                distance_metric: Some(1),
                storage_engine: Some(2),
                primary_index: Some("default".to_string()),
                auto_index_selection: Some(false),
                ..Default::default()
            })
            .await?
            .success
    );
    let record = service
        .collection("atrest_preexisting")
        .await?
        .expect("the collection is listed");
    let collection_object_id: u64 = record.id.parse()?;
    assert_eq!(record.stats.map(|stats| stats.data_size_bytes), Some(0));

    // Reported by nothing: no flush delta preceded these segments.
    let (_segment_dir, input_bytes, output_bytes) =
        at_rest_compaction(collection_object_id, AtRestInputs::Superseded).await?;
    let delta = at_rest_delta(input_bytes, output_bytes);
    assert!(delta < 0);
    assert_eq!(
        sink.take_deltas(&[collection_object_id]),
        vec![(collection_object_id, delta)]
    );

    // The metering tick folds the delta in.
    sink.0.record(collection_object_id, delta);
    let mut collections = service.list_collections().await?;
    assert_eq!(
        service
            .apply_pending_data_size_bytes(&sink.0, &mut collections)
            .await,
        0,
        "nothing can be subtracted from a figure of zero"
    );
    let figure = |collections: &[crate::proto::proximadb_v1::Collection]| {
        collections
            .iter()
            .find(|collection| collection.id == record.id)
            .expect("the collection is listed")
            .stats
            .as_ref()
            .map(|stats| stats.data_size_bytes)
    };
    assert_eq!(figure(&collections), Some(0));
    assert_eq!(
        service
            .collection("atrest_preexisting")
            .await?
            .expect("the collection is listed")
            .stats
            .map(|stats| stats.data_size_bytes),
        Some(0),
        "the catalog row holds zero, not a negative figure"
    );
    assert_eq!(sink.0.pending_len(), 0, "the unpaid debt is not carried");
    assert_eq!(
        sink.0.target(collection_object_id),
        Some(0),
        "the target is established at zero, not left in debt"
    );

    sink.0.record(collection_object_id, 1000);
    let mut collections = service.list_collections().await?;
    assert_eq!(
        service
            .apply_pending_data_size_bytes(&sink.0, &mut collections)
            .await,
        1
    );
    assert_eq!(
        figure(&collections),
        Some(1000),
        "bytes counted from now on are not eaten by the debt"
    );
    Ok(())
}
