//! P2.2c (TD-SEAM-2 / TD-SEAM-12): the canonical-WAL truncator composes every
//! consumer's floor and truncates below the minimum — or refuses.
//!
//!   cargo test --test wal_truncator_test

use anyhow::Result;
use proximadb::catalog::{
    CatalogColumn, CatalogManager, CatalogStorageLayout, CatalogTableSchema, TableIdentifier,
};
use proximadb::services::branch_base_store::{BranchBaseStore, BranchBases, MergeBase};
use proximadb::services::canonical_wal::TenantCollection;
use proximadb::services::canonical_wal::WalHistoryTruncated;
use proximadb::services::record_store::{
    DirectWalTableRecordStore, TableRecordStore, TableWalAppender,
};
use proximadb::services::wal_truncator::{
    self, BranchMergeBase, ChangeFeedRetention, FunctionCheckpoint, PublishedSnapshotFloor,
    RankProfileCheckpoint, RecordTierFloor, TableWalPin, TruncationRun, WalFloorSource,
    WalSourceFloor,
};
use proximadb::services::{
    CanonicalWalFunctionStore, CanonicalWalRankProfileStore, FramedTableWalAppender, FunctionStore,
    RankProfileStore, StoredFunction,
};
use proximadb_data_model::ProximaType;
use proximadb_records::ProximaRecord;
use proximadb_storage_common::CanonicalOperation;
use std::sync::Arc;
use tempfile::TempDir;

const PROFILE: &str = "[first_phase]\nexpression = \"1.0\"\nheap_size = 100\n";

fn upsert(oid: &str, branch: Option<&str>) -> CanonicalOperation {
    upsert_in("orders", oid, branch)
}

fn upsert_in(collection: &str, oid: &str, branch: Option<&str>) -> CanonicalOperation {
    CanonicalOperation::RecordUpsert {
        collection_id: collection.to_string(),
        record: Box::new(ProximaRecord {
            oid: oid.to_string(),
            branch_id: branch.map(str::to_string),
            ..ProximaRecord::default()
        }),
        projections: Vec::new(),
    }
}

/// A WAL where every append seals its own segment.
async fn rotating_wal(dir: &TempDir) -> Result<Arc<FramedTableWalAppender>> {
    let wal =
        Arc::new(FramedTableWalAppender::open(dir.path().join("canonical-records.wal")).await?);
    wal.enable_segment_rotation(1);
    Ok(wal)
}

/// A fixed answer, to isolate the composition logic.
struct Fixed(&'static str, Result<Option<u64>, &'static str>);

#[async_trait::async_trait]
impl WalFloorSource for Fixed {
    fn name(&self) -> &str {
        self.0
    }
    async fn floor(&self, _head: u64) -> Result<Option<u64>> {
        self.1.map_err(|reason| anyhow::anyhow!(reason))
    }
}

#[tokio::test]
async fn the_floor_is_the_minimum_and_one_refusal_stops_the_run() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    for i in 1..=10 {
        wal.append_operations(vec![upsert(&format!("r{i}"), None)], None)
            .await?;
    }

    // A refusal deletes nothing, even when another source would allow it.
    let run = wal_truncator::run_once(
        &wal,
        &[
            Arc::new(Fixed("open", Ok(None))),
            Arc::new(Fixed("blocker", Err("not yet"))),
        ],
    )
    .await?;
    assert_eq!(
        run,
        TruncationRun::Refused {
            source: "blocker".into(),
            reason: "not yet".into()
        }
    );
    assert_eq!(wal.retained_from(), 0);

    // The lowest floor wins.
    let run = wal_truncator::run_once(
        &wal,
        &[
            Arc::new(Fixed("a", Ok(Some(8)))),
            Arc::new(Fixed("b", Ok(Some(5)))),
            Arc::new(Fixed("none", Ok(None))),
        ],
    )
    .await?;
    assert!(
        matches!(run, TruncationRun::Truncated { floor: 5, .. }),
        "{run:?}"
    );
    assert_eq!(wal.retained_from(), 5);

    // Change-feed retention keeps the newest N sequences.
    let run = wal_truncator::run_once(&wal, &[Arc::new(ChangeFeedRetention(3))]).await?;
    assert!(
        matches!(run, TruncationRun::Truncated { floor: 8, .. }),
        "{run:?}"
    );
    let seqs: Vec<u64> = wal
        .read_entries()
        .await?
        .iter()
        .map(|e| e.sequence_number)
        .collect();
    assert_eq!(seqs, [8, 9, 10]);

    // Nothing new below the floor is a no-op.
    let run = wal_truncator::run_once(&wal, &[Arc::new(ChangeFeedRetention(3))]).await?;
    assert!(matches!(run, TruncationRun::NothingToDo { .. }), "{run:?}");
    Ok(())
}

/// An appending source (a checkpoint) that counts how often it is asked.
struct CountingCheckpoint(std::sync::atomic::AtomicUsize);

impl CountingCheckpoint {
    fn calls(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl WalFloorSource for CountingCheckpoint {
    fn name(&self) -> &str {
        "counting-checkpoint"
    }
    async fn floor(&self, head: u64) -> Result<Option<u64>> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Some(head.saturating_add(1)))
    }
    fn appends(&self) -> bool {
        true
    }
}

#[tokio::test]
async fn an_appending_source_is_asked_only_when_the_run_can_truncate() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    for i in 1..=4 {
        wal.append_operations(vec![upsert(&format!("r{i}"), None)], None)
            .await?;
    }
    let checkpoint = Arc::new(CountingCheckpoint(Default::default()));
    let asked = || checkpoint.0.load(std::sync::atomic::Ordering::SeqCst);

    // The readers keep everything (an idle server below its retention): the
    // checkpoint must not run, or every scheduled run would grow the WAL.
    // Listed FIRST, to show order in the slice does not matter.
    let run = wal_truncator::run_once(
        &wal,
        &[
            checkpoint.clone() as Arc<dyn WalFloorSource>,
            Arc::new(ChangeFeedRetention(100)),
        ],
    )
    .await?;
    assert!(matches!(run, TruncationRun::NothingToDo { .. }), "{run:?}");
    assert_eq!(asked(), 0);

    // A reader refusal stops the run before it too.
    let run = wal_truncator::run_once(
        &wal,
        &[
            checkpoint.clone() as Arc<dyn WalFloorSource>,
            Arc::new(Fixed("blocker", Err("not yet"))),
        ],
    )
    .await?;
    assert!(matches!(run, TruncationRun::Refused { .. }), "{run:?}");
    assert_eq!(asked(), 0);

    // Once the readers would drop something, it runs.
    let run = wal_truncator::run_once(
        &wal,
        &[
            checkpoint.clone() as Arc<dyn WalFloorSource>,
            Arc::new(ChangeFeedRetention(1)),
        ],
    )
    .await?;
    assert!(matches!(run, TruncationRun::Truncated { .. }), "{run:?}");
    assert_eq!(asked(), 1);
    Ok(())
}

#[tokio::test]
async fn a_branch_floors_truncation_at_its_oldest_entry_and_keeps_its_base() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    for oid in ["r1", "r2", "r3"] {
        wal.append_operations(vec![upsert(oid, None)], None).await?;
    }
    wal.append_operations(vec![upsert("r1", Some("feature"))], None)
        .await?;
    wal.append_operations(vec![upsert("r9", None)], None)
        .await?;
    let base: Arc<dyn WalFloorSource> =
        Arc::new(BranchMergeBase(Arc::new(BranchBaseStore::new(wal.clone()))));

    let run = wal_truncator::run_once(&wal, &[Arc::new(ChangeFeedRetention(0)), base]).await?;
    assert!(
        matches!(run, TruncationRun::Truncated { floor: 4, .. }),
        "history from the branch's first write up stays: {run:?}"
    );

    // The base the merge needs survives as an image, across a restart.
    drop(wal);
    let reopened =
        Arc::new(FramedTableWalAppender::open(dir.path().join("canonical-records.wal")).await?);
    let bases = BranchBases::replay(&reopened.read_entries().await?)?;
    let orders = TenantCollection::new(None, "orders");
    match bases.base_for(&orders, reopened.retained_from())? {
        MergeBase::Image(image) => {
            assert_eq!(image.through, 3);
            let mut oids: Vec<_> = image.records.keys().cloned().collect();
            oids.sort();
            assert_eq!(oids, ["r1", "r2", "r3"]);
        }
        MergeBase::Retained => panic!("orders' history before 4 is gone"),
    }
    Ok(())
}

/// Branches a collection with history below the floor between the merge-base
/// checkpoint and the truncation.
struct BranchRacer(Arc<FramedTableWalAppender>);

#[async_trait::async_trait]
impl WalFloorSource for BranchRacer {
    fn name(&self) -> &str {
        "racer"
    }
    // An appending source runs after the read-only ones, in list order: this
    // one lands between the merge-base checkpoint and the truncation.
    fn appends(&self) -> bool {
        true
    }
    async fn floor(&self, _head: u64) -> Result<Option<u64>> {
        self.0
            .append_operations(vec![upsert_in("late", "x", Some("feature"))], None)
            .await?;
        Ok(None)
    }
}

#[tokio::test]
async fn a_collection_branched_during_a_run_refuses_its_truncation() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    wal.append_operations(vec![upsert_in("late", "x", None)], None)
        .await?;
    wal.append_operations(vec![upsert("r1", None)], None)
        .await?;
    let store = Arc::new(BranchBaseStore::new(wal.clone()));
    let sources: Vec<Arc<dyn WalFloorSource>> = vec![
        Arc::new(ChangeFeedRetention(0)),
        Arc::new(BranchMergeBase(store.clone())),
        Arc::new(BranchRacer(wal.clone())),
    ];
    let run = wal_truncator::run_once(&wal, &sources).await?;
    assert!(
        matches!(&run, TruncationRun::Refused { source, reason }
            if source == "branch-fence" && reason.contains("default/late")),
        "{run:?}"
    );
    assert_eq!(wal.retained_from(), 0, "nothing deleted");

    // The next run images `late` before truncating its history.
    let run = wal_truncator::run_once(
        &wal,
        &[
            Arc::new(ChangeFeedRetention(0)) as Arc<dyn WalFloorSource>,
            Arc::new(BranchMergeBase(store)),
        ],
    )
    .await?;
    assert!(matches!(run, TruncationRun::Truncated { .. }), "{run:?}");
    let bases = BranchBases::replay(&wal.read_entries().await?)?;
    assert!(
        bases
            .image(&TenantCollection::new(None, "late"))
            .is_some_and(|image| image.records.contains_key("x"))
    );
    Ok(())
}

#[tokio::test]
async fn a_memtable_record_tier_refuses() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    let store = Arc::new(DirectWalTableRecordStore::new_partitioned(wal.clone()));
    store
        .replay_wal_entries(vec![
            wal.append_operations(vec![upsert("r1", None)], None)
                .await?
                .remove(0),
        ])
        .await?;
    let run = wal_truncator::run_once(
        &wal,
        &[
            Arc::new(RecordTierFloor(store)),
            Arc::new(ChangeFeedRetention(0)),
        ],
    )
    .await?;
    assert!(
        matches!(&run, TruncationRun::Refused { source, .. } if source == "record-tier"),
        "a memtable partition's rows exist only in memory: {run:?}"
    );
    Ok(())
}

#[tokio::test]
async fn an_empty_catalog_manager_imposes_no_snapshot_floor() -> Result<()> {
    let source = PublishedSnapshotFloor(Arc::new(proximadb::catalog::CatalogManager::new()));
    assert_eq!(source.floor(0).await?, None);
    Ok(())
}

#[tokio::test]
async fn catalog_checkpoints_let_a_run_drop_their_history() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    let profiles: Arc<dyn RankProfileStore> =
        Arc::new(CanonicalWalRankProfileStore::new(wal.clone()));
    let functions: Arc<dyn FunctionStore> = Arc::new(CanonicalWalFunctionStore::new(wal.clone()));
    for _ in 0..3 {
        profiles
            .install("p", PROFILE.to_string(), None, None)
            .await?;
    }
    functions
        .put(StoredFunction {
            name: "double".into(),
            params: vec![("x".into(), ProximaType::Int64)],
            return_ty: ProximaType::Int64,
            body: "x * 2".into(),
            created_at_ms: 0,
        })
        .await?;
    let before_head = wal.last_sequence();

    let run = wal_truncator::run_once(
        &wal,
        &[
            Arc::new(ChangeFeedRetention(0)),
            Arc::new(RankProfileCheckpoint(profiles.clone())),
            Arc::new(FunctionCheckpoint(functions.clone())),
            Arc::new(BranchMergeBase(Arc::new(BranchBaseStore::new(wal.clone())))),
        ],
    )
    .await?;
    // The checkpoints appended after the head the run read, so the floor is
    // the head + 1: every pre-checkpoint entry goes, the checkpoints stay.
    assert!(
        matches!(run, TruncationRun::Truncated { floor, .. } if floor == before_head + 1),
        "{run:?}"
    );

    let entries =
        FramedTableWalAppender::read_entries_from_path(dir.path().join("canonical-records.wal"))
            .await?;
    let profiles_again = CanonicalWalRankProfileStore::from_wal_entries(wal.clone(), &entries);
    let functions_again = CanonicalWalFunctionStore::from_wal_entries(wal.clone(), &entries);
    assert_eq!(profiles_again.get("p").await?.expect("profile").version, 3);
    assert_eq!(functions_again.list_all().await?.len(), 1);
    Ok(())
}

#[tokio::test]
async fn a_snapshot_pin_holds_the_floor_until_dropped() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    for i in 1..=5 {
        wal.append_operations(vec![upsert(&format!("r{i}"), None)], None)
            .await?;
    }
    let (lsn, pin) = wal.pin_history(&|head| head - 2).await?;
    assert_eq!((lsn, pin.floor()), (3, 4));

    // Nothing above the pinned LSN goes, whatever the caller's floor.
    let run = wal_truncator::run_once(&wal, &[Arc::new(ChangeFeedRetention(0))]).await?;
    assert!(
        matches!(&run, TruncationRun::Truncated { report, .. } if report.truncated_through == 3),
        "{run:?}"
    );
    assert_eq!(wal.retained_from(), 4);

    // History below the retained floor can no longer be pinned.
    let err = wal
        .pin_history(&|_| 1)
        .await
        .expect_err("entries after 1 are gone");
    assert!(
        err.downcast_ref::<WalHistoryTruncated>().is_some(),
        "{err:#}"
    );

    drop(pin);
    wal.truncate_below(u64::MAX).await?;
    assert_eq!(wal.retained_from(), 6, "released: the rest can go");
    Ok(())
}

#[tokio::test]
async fn a_snapshot_capture_after_truncation_is_the_head_not_zero() -> Result<()> {
    // Before P2.2c, MATERIALIZE derived its snapshot LSN from the change feed
    // read from 0 and swallowed errors as 0: after a truncation that would
    // record `snapshot_lsn = 0`, which no retained history can serve.
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    for i in 1..=3 {
        wal.append_operations(vec![upsert(&format!("r{i}"), None)], None)
            .await?;
    }
    wal.truncate_below(u64::MAX).await?;
    let store = DirectWalTableRecordStore::new_partitioned(wal.clone());

    let snapshot = store.capture_snapshot_lsn("orders").await?;
    assert_eq!(snapshot.lsn, 3);
    assert_eq!(snapshot.pin.as_ref().map(|p| p.floor()), Some(4));
    assert!(
        store
            .read_changes_since("orders", snapshot.lsn)
            .await?
            .is_empty()
    );
    Ok(())
}

#[tokio::test]
async fn a_branch_fence_refusal_is_reported_as_a_refusal() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal(&dir).await?;
    wal.append_operations(vec![upsert("r1", None)], None)
        .await?;
    wal.append_operations(vec![upsert("r2", None)], None)
        .await?;
    // Armed with nothing recorded: every victim's loss would go unrecorded.
    wal.fence_branches(Default::default(), Default::default());
    let run = wal_truncator::run_once(&wal, &[Arc::new(ChangeFeedRetention(0))]).await?;
    assert!(
        matches!(&run, TruncationRun::Refused { source, .. } if source == "branch-fence"),
        "{run:?}"
    );
    assert_eq!(wal.retained_from(), 0, "nothing deleted");
    Ok(())
}

async fn catalog_with_snapshot_tables(
    dir: &TempDir,
    tables: &[(&str, Option<&str>, Option<&str>)],
) -> Result<Arc<CatalogManager>> {
    let manager = Arc::new(CatalogManager::new());
    let metadata_url = format!("file://{}", dir.path().join("catalog").display());
    let catalog = manager
        .create_native_catalog("default", &metadata_url)
        .await?;
    let mut created_namespaces = std::collections::HashSet::new();
    for (name, tenant_id, snapshot_lsn) in tables {
        let namespace = match tenant_id {
            Some(tenant) => vec![(*tenant).to_string(), "public".to_string()],
            None => vec!["public".to_string()],
        };
        if created_namespaces.insert(namespace.clone()) {
            catalog
                .create_namespace_for_tenant(
                    &namespace,
                    std::collections::HashMap::new(),
                    *tenant_id,
                )
                .await?;
        }
        let mut schema = CatalogTableSchema::new(*name).with_column(CatalogColumn::new(
            1,
            "id",
            ProximaType::Int64,
        ));
        if let Some(lsn) = snapshot_lsn {
            let mut layout = CatalogStorageLayout {
                name: "parquet-snapshot".to_string(),
                ..Default::default()
            };
            layout
                .properties
                .insert("snapshot_lsn".to_string(), (*lsn).to_string());
            schema.storage_layouts.push(layout);
        }
        catalog
            .create_table(&TableIdentifier::new(namespace, *name), schema)
            .await?;
    }
    Ok(manager)
}

async fn rotating_wal_with_records(
    dir: &TempDir,
    count: usize,
) -> Result<Arc<FramedTableWalAppender>> {
    let wal = rotating_wal(dir).await?;
    for i in 1..=count {
        wal.append_operations(vec![upsert(&format!("r{i}"), None)], None)
            .await?;
    }
    Ok(wal)
}

#[tokio::test]
async fn malformed_snapshot_lsn_refuses_truncation_fail_closed() -> Result<()> {
    for bad_value in ["not-a-number", "", " 42 ", "-1", "18446744073709551616"] {
        let dir = TempDir::new()?;
        let wal = rotating_wal_with_records(&dir, 5).await?;
        let manager = catalog_with_snapshot_tables(
            &dir,
            &[
                ("healthy", Some("acme"), Some("4")),
                ("corrupt_tbl", Some("globex"), Some(bad_value)),
            ],
        )
        .await?;

        let source = Arc::new(PublishedSnapshotFloor(manager));
        let (run, audit) = wal_truncator::run_once_audited(
            &wal,
            &[
                Arc::new(ChangeFeedRetention(0)),
                source.clone() as Arc<dyn WalFloorSource>,
            ],
        )
        .await?;
        assert!(
            matches!(
                &run,
                TruncationRun::Refused { source, reason }
                    if source == "published-snapshots"
                        && reason.contains("corrupt_tbl")
                        && reason.contains("globex")
                        && reason.contains(&format!("{bad_value:?}"))
            ),
            "malformed snapshot_lsn {bad_value:?} must refuse fail-closed: {run:?}"
        );
        assert_eq!(audit.pinning_source.as_deref(), Some("published-snapshots"));
        assert_eq!(wal.retained_from(), 0, "no WAL segments may be deleted");
    }
    Ok(())
}

#[tokio::test]
async fn snapshot_pins_are_sorted_lowest_floor_first_with_accurate_lag() -> Result<()> {
    let dir = TempDir::new()?;
    let manager = catalog_with_snapshot_tables(
        &dir,
        &[
            ("fresh", Some("acme"), Some("90")),
            ("orders", Some("globex"), Some("10")),
            ("orders", Some("acme"), Some("10")),
            ("unpublished", Some("acme"), None),
            ("middle", None, Some("45")),
        ],
    )
    .await?;

    let source = PublishedSnapshotFloor(manager);
    let pins = source.snapshot_pins(100).await?;
    assert_eq!(
        pins,
        vec![
            TableWalPin {
                tenant_id: Some("acme".to_string()),
                table_name: "orders".to_string(),
                snapshot_lsn: 10,
                required_floor: 11,
                lag_entries: 90,
            },
            TableWalPin {
                tenant_id: Some("globex".to_string()),
                table_name: "orders".to_string(),
                snapshot_lsn: 10,
                required_floor: 11,
                lag_entries: 90,
            },
            TableWalPin {
                tenant_id: None,
                table_name: "middle".to_string(),
                snapshot_lsn: 45,
                required_floor: 46,
                lag_entries: 55,
            },
            TableWalPin {
                tenant_id: Some("acme".to_string()),
                table_name: "fresh".to_string(),
                snapshot_lsn: 90,
                required_floor: 91,
                lag_entries: 10,
            },
        ]
    );
    assert_eq!(source.floor(100).await?, Some(11));
    Ok(())
}

#[tokio::test]
async fn run_once_audited_reports_pinning_source_and_skips_appenders_when_idle() -> Result<()> {
    let dir = TempDir::new()?;
    let wal = rotating_wal_with_records(&dir, 8).await?;
    let checkpoint = Arc::new(CountingCheckpoint(Default::default()));

    // Reader pins at 1 -> NothingToDo, appending checkpoint is skipped.
    let (run, audit) = wal_truncator::run_once_audited(
        &wal,
        &[
            checkpoint.clone() as Arc<dyn WalFloorSource>,
            Arc::new(Fixed("open", Ok(None))),
            Arc::new(Fixed("reader-pin", Ok(Some(1)))),
            Arc::new(Fixed("higher-reader", Ok(Some(6)))),
        ],
    )
    .await?;
    assert_eq!(run, TruncationRun::NothingToDo { floor: 1 });
    assert_eq!(
        checkpoint.calls(),
        0,
        "appenders must not run when readers pin the WAL"
    );
    assert_eq!(audit.head, 8);
    assert_eq!(audit.retained_from, 0);
    assert_eq!(audit.effective_floor, 1);
    assert_eq!(audit.pinning_source.as_deref(), Some("reader-pin"));
    assert_eq!(
        audit.source_floors,
        vec![
            WalSourceFloor {
                source: "open".to_string(),
                floor: None,
            },
            WalSourceFloor {
                source: "reader-pin".to_string(),
                floor: Some(1),
            },
            WalSourceFloor {
                source: "higher-reader".to_string(),
                floor: Some(6),
            },
        ]
    );

    // Truncation succeeds: lowest-floor source is reported as pinning_source,
    // and the appending checkpoint runs and appears in source_floors.
    let (run, audit) = wal_truncator::run_once_audited(
        &wal,
        &[
            checkpoint.clone() as Arc<dyn WalFloorSource>,
            Arc::new(Fixed("higher-reader", Ok(Some(7)))),
            Arc::new(Fixed("snapshot-pin", Ok(Some(5)))),
            Arc::new(Fixed("open", Ok(None))),
        ],
    )
    .await?;
    assert!(
        matches!(run, TruncationRun::Truncated { floor: 5, .. }),
        "{run:?}"
    );
    assert_eq!(checkpoint.calls(), 1);
    assert_eq!(audit.head, 8);
    assert_eq!(audit.retained_from, 0);
    assert_eq!(audit.effective_floor, 5);
    assert_eq!(audit.pinning_source.as_deref(), Some("snapshot-pin"));
    assert_eq!(
        audit.source_floors,
        vec![
            WalSourceFloor {
                source: "higher-reader".to_string(),
                floor: Some(7),
            },
            WalSourceFloor {
                source: "snapshot-pin".to_string(),
                floor: Some(5),
            },
            WalSourceFloor {
                source: "open".to_string(),
                floor: None,
            },
            WalSourceFloor {
                source: "counting-checkpoint".to_string(),
                floor: Some(9),
            },
        ]
    );
    assert_eq!(wal.retained_from(), 5);

    // Tie at Some(5): first constraining source wins.
    let (_run, tie_audit) = wal_truncator::run_once_audited(
        &wal,
        &[
            Arc::new(Fixed("first-pin", Ok(Some(5)))),
            Arc::new(Fixed("second-pin", Ok(Some(5)))),
        ],
    )
    .await?;
    assert_eq!(tie_audit.effective_floor, 5);
    assert_eq!(tie_audit.pinning_source.as_deref(), Some("first-pin"));

    // Sources returning None or >= head + 1 do not pin below head + 1.
    let head = wal.last_sequence();
    let (_run, unconstrained_audit) = wal_truncator::run_once_audited(
        &wal,
        &[
            Arc::new(Fixed("open", Ok(None))),
            Arc::new(Fixed("caught-up", Ok(Some(head + 1)))),
            Arc::new(Fixed("ahead", Ok(Some(head + 10)))),
        ],
    )
    .await?;
    assert_eq!(unconstrained_audit.effective_floor, head + 1);
    assert_eq!(unconstrained_audit.pinning_source, None);

    Ok(())
}
