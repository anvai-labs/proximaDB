//! P2.2 gate (TD-SEAM-2 / TD-SEAM-3): with Layer A spilling, segment rotation
//! and the scheduled truncator all on, a crash after truncation recovers every
//! row — flushed rows from the spill segments, the rest from the retained WAL —
//! and no delete or update is lost or undone. This is the end-to-end check that
//! must hold before rotation and truncation can default on.
//!
//! A memory-only tombstone holds the floor at its delete's LSN until a flush
//! persists it.
//!
//! The seeded soak below interleaves the same operations at random and checks
//! every restart against a reference model.
//!
//!   cargo test --test wal_truncation_recovery_test

use anyhow::{Context, Result};
use proximadb::services::FramedTableWalAppender;
use proximadb::services::branch_base_store::BranchBaseStore;
use proximadb::services::record_store::{
    DirectWalTableRecordStore, TableRecordMutation, TableRecordMutationKind,
    TableRecordScanRequest, TableRecordStore, TableWalAppender,
};
use proximadb::services::wal_truncator::{
    self, BranchMergeBase, ChangeFeedRetention, RecordTierFloor, TruncationRun, WalFloorSource,
};
use proximadb::storage::tenant::context::StorageTenantContext;
use proximadb_catalog::CatalogTableSchema;
use proximadb_data_model::ProximaValue;
use proximadb_records::{ProximaRecord, ProximaTreeNode};
use proximadb_storage_common::CanonicalOperation;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Once};
use tempfile::TempDir;

/// The table's object id, by which its rows are kept.
const TABLE: &str = "42";

fn table() -> CatalogTableSchema {
    CatalogTableSchema::new("orders").with_object_id(42)
}

/// One untenanted partition (a single-tenant server's only key) and one tenant.
const TENANTS: [&str; 2] = ["", "t1"];

fn upsert(oid: &str, tenant: &str, version: i64) -> CanonicalOperation {
    let mut record = ProximaRecord {
        oid: oid.to_string(),
        tenant_id: tenant.to_string(),
        ..ProximaRecord::default()
    };
    record.props.insert(
        "version".to_string(),
        ProximaTreeNode::Value(ProximaValue::Int64(version)),
    );
    CanonicalOperation::RecordUpsert {
        collection_id: TABLE.to_string(),
        record: Box::new(record),
        projections: Vec::new(),
    }
}

fn delete(oid: &str) -> CanonicalOperation {
    CanonicalOperation::RecordDelete {
        collection_id: TABLE.to_string(),
        oid: oid.to_string(),
        projections: Vec::new(),
    }
}

fn tenant_arg(tenant: &str) -> Option<String> {
    (!tenant.is_empty()).then(|| tenant.to_string())
}

/// Append `op` for `tenant` and apply it — the order every server write uses.
async fn write(
    wal: &FramedTableWalAppender,
    store: &DirectWalTableRecordStore,
    tenant: &str,
    op: CanonicalOperation,
) -> Result<u64> {
    let entries = wal.append_operations(vec![op], tenant_arg(tenant)).await?;
    let lsn = entries[0].sequence_number;
    store.replay_wal_entries(entries).await?;
    Ok(lsn)
}

/// Every visible row of `tenant`'s partition, as `oid → version`.
async fn rows(store: &DirectWalTableRecordStore, tenant: &str) -> Result<BTreeMap<String, i64>> {
    let context = StorageTenantContext::for_tenant_id(tenant);
    #[cfg(feature = "abac-policy")]
    let read_context = proximadb_abac::ReadContext::system(
        proximadb_abac::SystemReadReason::Statistics,
        "wal_truncation_recovery_test",
    );
    let records = store
        .scan_records(
            &table(),
            TableRecordScanRequest {
                table_id: TABLE.to_string(),
                include_props: true,
                ..TableRecordScanRequest::default()
            },
            (!tenant.is_empty()).then_some(&context),
            #[cfg(feature = "abac-policy")]
            &read_context,
        )
        .await?;
    Ok(records
        .into_iter()
        .map(|record| {
            let version = match record.props.get("version") {
                Some(ProximaTreeNode::Value(ProximaValue::Int64(v))) => *v,
                other => panic!("row {} lost its version prop: {other:?}", record.oid),
            };
            (record.oid, version)
        })
        .collect())
}

/// Turn the spill gate on once for the whole binary. A threshold well above
/// any partition's row count, so only explicit flushes spill and each test
/// controls exactly which rows are durable in segments. Set once and never
/// removed: `cargo test` runs these tests concurrently in one process.
fn spill_gate() {
    static GATE: Once = Once::new();
    // SAFETY: inside `call_once`, before any test reads the variable.
    GATE.call_once(|| unsafe {
        std::env::set_var("PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT", "1000")
    });
}

fn truncator_sources(
    wal: &Arc<FramedTableWalAppender>,
    store: &Arc<DirectWalTableRecordStore>,
) -> Vec<Arc<dyn WalFloorSource>> {
    vec![
        Arc::new(ChangeFeedRetention(0)),
        Arc::new(RecordTierFloor(store.clone())),
        Arc::new(BranchMergeBase(Arc::new(BranchBaseStore::new(wal.clone())))),
    ]
}

async fn open(dir: &Path) -> Result<(Arc<FramedTableWalAppender>, DirectWalTableRecordStore)> {
    let wal = Arc::new(FramedTableWalAppender::open(dir.join("canonical-records.wal")).await?);
    // Every append seals its own segment, so truncation can drop any prefix.
    wal.enable_segment_rotation(1);
    let store = DirectWalTableRecordStore::open_for_server(
        wal.clone() as Arc<dyn TableWalAppender>,
        dir.join("record-spill"),
    )
    .await?;
    Ok((wal, store))
}

#[tokio::test]
async fn a_crash_after_truncation_recovers_every_row_from_segments_and_the_wal_tail() -> Result<()>
{
    spill_gate();
    let dir = TempDir::new()?;
    let (wal, store) = open(dir.path()).await?;
    let store = Arc::new(store);

    // Phase 1, made durable in Layer A: r0..r9 at version 1, r0 deleted.
    for tenant in TENANTS {
        for i in 0..10 {
            write(&wal, &store, tenant, upsert(&format!("r{i}"), tenant, 1)).await?;
        }
        write(&wal, &store, tenant, delete("r0")).await?;
    }
    store.flush_partitions().await?;

    let sources = truncator_sources(&wal, &store);

    // Phase 2: a delete of a flushed row, still memory-only. Its tombstone
    // keeps the delete's LSN, so the record tier retains the WAL from there —
    // truncating that entry would resurrect the row on restart — and drops
    // everything before it.
    let mut first_delete = None;
    for tenant in TENANTS {
        let lsn = write(&wal, &store, tenant, delete("r2")).await?;
        first_delete.get_or_insert(lsn);
    }
    let first_delete = first_delete.expect("phase 2 wrote");
    let run = wal_truncator::run_once(&wal, &sources).await?;
    assert!(
        matches!(run, TruncationRun::Truncated { floor, .. } if floor == first_delete),
        "an unpersisted tombstone is a floor at its delete: {run:?}"
    );
    assert_eq!(wal.retained_from(), first_delete);
    store.flush_partitions().await?;

    // Phase 3, only in the WAL and memory: an update and a new row.
    let mut first_unflushed = None;
    for tenant in TENANTS {
        let lsn = write(&wal, &store, tenant, upsert("r1", tenant, 2)).await?;
        first_unflushed.get_or_insert(lsn);
        write(&wal, &store, tenant, upsert("r10", tenant, 1)).await?;
    }
    let first_unflushed = first_unflushed.expect("phase 3 wrote");

    // The truncator drops everything the segments hold and nothing after.
    let run = wal_truncator::run_once(&wal, &sources).await?;
    assert!(
        matches!(run, TruncationRun::Truncated { floor, .. } if floor == first_unflushed),
        "the floor is the oldest unflushed write: {run:?}"
    );
    assert_eq!(wal.retained_from(), first_unflushed);

    let mut expected = BTreeMap::new();
    for i in 1..=10 {
        if i != 2 {
            expected.insert(format!("r{i}"), if i == 1 { 2 } else { 1 });
        }
    }
    for tenant in TENANTS {
        assert_eq!(rows(&store, tenant).await?, expected, "before the crash");
    }

    // Crash: no shutdown flush. Recovery is the server's boot sequence —
    // reopen, replay the retained WAL, serve.
    drop(sources);
    drop(store);
    drop(wal);
    let (wal, store) = open(dir.path()).await?;
    assert_eq!(
        wal.retained_from(),
        first_unflushed,
        "the floor marker survives"
    );
    store.replay_wal_entries(wal.read_entries().await?).await?;
    for tenant in TENANTS {
        assert_eq!(
            rows(&store, tenant).await?,
            expected,
            "after recovery, tenant {tenant:?}: segments + WAL tail, deletes and updates kept"
        );
    }

    // A second truncation after recovery: flush, then everything goes, and a
    // further restart still serves every row from segments alone.
    store.flush_partitions().await?;
    let store = Arc::new(store);
    let run = wal_truncator::run_once(
        &wal,
        &[
            Arc::new(ChangeFeedRetention(0)) as Arc<dyn WalFloorSource>,
            Arc::new(RecordTierFloor(store.clone())),
        ],
    )
    .await?;
    assert!(
        matches!(run, TruncationRun::Truncated { .. }),
        "after the flush nothing pins the WAL: {run:?}"
    );
    drop(store);
    drop(wal);
    let (wal, store) = open(dir.path()).await?;
    assert!(
        wal.read_entries().await?.is_empty(),
        "every WAL entry was truncated"
    );
    for tenant in TENANTS {
        assert_eq!(
            rows(&store, tenant).await?,
            expected,
            "segments alone, tenant {tenant:?}"
        );
    }
    Ok(())
}

/// Seeded interleavings of upserts, deletes (of resident, flushed and absent
/// rows), flushes, truncator runs and crash-restarts over both partitions. Each
/// restart replays the retained WAL over the segments and must reproduce the
/// reference model exactly. Every write carries its LSN, so the record tier
/// must never refuse a run.
#[tokio::test]
async fn seeded_crash_truncate_interleavings_match_a_reference_model() -> Result<()> {
    spill_gate();
    let mut over_pending_delete = 0;
    for seed in 0..8 {
        over_pending_delete += soak(seed, 300)
            .await
            .with_context(|| format!("soak seed {seed}"))?;
    }
    // The case #2132 exists for: a truncation while a memory-only tombstone
    // holds the floor, then a crash. Some seed must have hit it (each such run
    // also checked that the floor did not pass the tombstone's LSN).
    assert!(
        over_pending_delete > 0,
        "no seed truncated while a tombstone was memory-only"
    );
    Ok(())
}

/// Returns how many truncations ran while a memory-only tombstone existed.
async fn soak(seed: u64, steps: usize) -> Result<usize> {
    let mut rng = StdRng::seed_from_u64(seed);
    let dir = TempDir::new()?;
    let (mut wal, store) = open(dir.path()).await?;
    let mut store = Arc::new(store);
    let mut model: BTreeMap<&str, BTreeMap<String, i64>> = TENANTS
        .iter()
        .map(|tenant| (*tenant, BTreeMap::new()))
        .collect();
    let mut version = 0;
    let (mut truncations, mut restarts, mut over_pending_delete) = (0, 0, 0);
    // Exactly the memory-only tombstones the store holds, per tenant as
    // oid → LSN: a delete records one only once its partition has a segment
    // (a flush since the last drop); a repeat delete keeps the earliest LSN;
    // an upsert of the oid clears it (the newer write supersedes the delete);
    // a flush persists them all; a drop clears its tenant's.
    let mut has_segments: BTreeMap<&str, bool> = BTreeMap::new();
    let mut pending_tombstones: BTreeMap<&str, BTreeMap<String, u64>> = BTreeMap::new();

    for step in 0..=steps {
        let tenant = TENANTS[rng.gen_range(0..TENANTS.len())];
        let oid = format!("r{}", rng.gen_range(0..16));
        // The last step is always a restart, so every seed ends verified.
        let roll = if step == steps {
            99
        } else {
            rng.gen_range(0..100)
        };
        match roll {
            0..=52 => {
                version += 1;
                write(&wal, &store, tenant, upsert(&oid, tenant, version)).await?;
                if let Some(tombstones) = pending_tombstones.get_mut(tenant) {
                    tombstones.remove(&oid);
                }
                model.get_mut(tenant).expect("tenant").insert(oid, version);
            }
            53..=72 => {
                let lsn = write(&wal, &store, tenant, delete(&oid)).await?;
                model.get_mut(tenant).expect("tenant").remove(&oid);
                if has_segments.get(tenant).copied().unwrap_or(false) {
                    pending_tombstones
                        .entry(tenant)
                        .or_default()
                        .entry(oid.clone())
                        .or_insert(lsn);
                }
            }
            // DROP TABLE: purges the partition's segments; replay of a
            // retained drop must purge too.
            73..=74 => {
                let drop = CanonicalOperation::RecordPartitionDrop {
                    collection_id: TABLE.to_string(),
                };
                write(&wal, &store, tenant, drop).await?;
                model.get_mut(tenant).expect("tenant").clear();
                has_segments.insert(tenant, false);
                pending_tombstones.remove(tenant);
            }
            75..=84 => {
                store.flush_partitions().await?;
                for tenant in TENANTS {
                    // A flush writes a segment only if the partition held
                    // anything; an emptied one keeps whatever it had.
                    let wrote = !model[tenant].is_empty()
                        || pending_tombstones
                            .get(tenant)
                            .is_some_and(|t| !t.is_empty());
                    if wrote {
                        has_segments.insert(tenant, true);
                    }
                }
                pending_tombstones.clear();
            }
            85..=94 => {
                let run = wal_truncator::run_once(&wal, &truncator_sources(&wal, &store)).await?;
                assert!(
                    !matches!(run, TruncationRun::Refused { .. }),
                    "seed {seed} step {step}: every write is LSN-tracked: {run:?}"
                );
                let oldest_tombstone = pending_tombstones
                    .values()
                    .flat_map(|tombstones| tombstones.values())
                    .min()
                    .copied();
                if let (TruncationRun::Truncated { floor, .. }, Some(oldest)) =
                    (&run, oldest_tombstone)
                {
                    assert!(
                        *floor <= oldest,
                        "seed {seed} step {step}: truncated to {floor}, past the memory-only \
                         tombstone at {oldest}"
                    );
                    over_pending_delete += 1;
                }
                truncations += matches!(run, TruncationRun::Truncated { .. }) as usize;
            }
            _ => {
                for tenant in TENANTS {
                    assert_eq!(
                        rows(&store, tenant).await?,
                        model[tenant],
                        "seed {seed} step {step}: live state, tenant {tenant:?}"
                    );
                }
                // Crash: no shutdown flush.
                drop(store);
                drop(wal);
                let (reopened_wal, reopened) = open(dir.path()).await?;
                reopened
                    .replay_wal_entries(reopened_wal.read_entries().await?)
                    .await?;
                (wal, store) = (reopened_wal, Arc::new(reopened));
                restarts += 1;
                // Replay rebuilt any memory-only tombstone from the WAL.
                for tenant in TENANTS {
                    assert_eq!(
                        rows(&store, tenant).await?,
                        model[tenant],
                        "seed {seed} step {step}: after restart {restarts}, tenant {tenant:?}"
                    );
                }
            }
        }
    }
    assert!(
        truncations > 0 && restarts > 1,
        "seed {seed} exercised too little: {truncations} truncation(s), {restarts} restart(s)"
    );
    Ok(over_pending_delete)
}

/// The production write path (`write_mutations`), not replay: a DELETE there
/// must reach the spill partition with its WAL LSN, so the record tier answers
/// a floor at it. Were the delete applied untracked, the truncator would
/// refuse; were it tracked wrongly, recovery would resurrect the row.
#[tokio::test]
async fn a_delete_through_the_write_path_is_a_truncation_floor_and_recovers() -> Result<()> {
    spill_gate();
    let dir = TempDir::new()?;
    let (wal, store) = open(dir.path()).await?;
    let store = Arc::new(store);
    let schema = table();
    let tenant = StorageTenantContext::for_tenant_id("t1");
    let row = |oid: &str, version: i64| match upsert(oid, "t1", version) {
        CanonicalOperation::RecordUpsert { record, .. } => *record,
        _ => unreachable!(),
    };

    let mutations = (0..4)
        .map(|i| {
            TableRecordMutation::new(TableRecordMutationKind::Upsert, row(&format!("r{i}"), 1))
        })
        .collect();
    store
        .write_mutations(&schema, mutations, Some(&tenant))
        .await?;
    store.flush_partitions().await?;

    store
        .write_mutations(
            &schema,
            vec![TableRecordMutation::new(
                TableRecordMutationKind::Delete,
                row("r1", 1),
            )],
            Some(&tenant),
        )
        .await?;
    let delete_lsn = wal.last_sequence();

    let run = wal_truncator::run_once(&wal, &truncator_sources(&wal, &store)).await?;
    assert!(
        matches!(run, TruncationRun::Truncated { floor, .. } if floor == delete_lsn),
        "the write-path delete is the floor: {run:?}"
    );

    drop(store);
    drop(wal);
    let (wal, store) = open(dir.path()).await?;
    store.replay_wal_entries(wal.read_entries().await?).await?;
    let expected: BTreeMap<String, i64> = ["r0", "r2", "r3"]
        .iter()
        .map(|oid| (oid.to_string(), 1))
        .collect();
    assert_eq!(
        rows(&store, "t1").await?,
        expected,
        "the delete survived the crash"
    );
    Ok(())
}

/// A partition whose apply can fail on demand — AFTER the write is already
/// durable in the WAL, which is the poison condition. Everything else answers
/// as a partition whose rows are all durable elsewhere (`Ok(None)`), so the
/// only mechanism that can protect the poisoned write's WAL entry is the
/// store's poison check — exactly the mechanism under test.
struct FailablePartition {
    fail_apply: std::sync::atomic::AtomicBool,
    applied: std::sync::Mutex<std::collections::BTreeMap<String, ProximaRecord>>,
}

impl Default for FailablePartition {
    fn default() -> Self {
        Self {
            fail_apply: std::sync::atomic::AtomicBool::new(false),
            applied: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        }
    }
}

impl FailablePartition {
    fn arm(&self) {
        self.fail_apply
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

#[async_trait::async_trait]
impl proximadb_records::RecordStore for FailablePartition {
    async fn upsert_record(
        &self,
        record: ProximaRecord,
    ) -> proximadb_records::RecordStoreResult<ProximaRecord> {
        if self.fail_apply.load(std::sync::atomic::Ordering::SeqCst) {
            anyhow::bail!("injected: apply failed after the durable append");
        }
        self.applied
            .lock()
            .expect("applied map")
            .insert(record.oid.clone(), record.clone());
        Ok(record)
    }

    async fn upsert_record_at_lsn(
        &self,
        record: ProximaRecord,
        lsn: u64,
    ) -> proximadb_records::RecordStoreResult<ProximaRecord> {
        // `write_mutations` calls this arm (LSNs are tracked), so this is the
        // failure the store must survive by refusing to answer a floor.
        if self.fail_apply.load(std::sync::atomic::Ordering::SeqCst) {
            anyhow::bail!("injected: apply at lsn {lsn} failed after the durable append");
        }
        let _ = lsn;
        self.applied
            .lock()
            .expect("applied map")
            .insert(record.oid.clone(), record.clone());
        Ok(record)
    }

    async fn get_record(
        &self,
        key: &proximadb_records::RecordKey,
    ) -> proximadb_records::RecordStoreResult<Option<ProximaRecord>> {
        Ok(self
            .applied
            .lock()
            .expect("applied map")
            .get(&key.oid)
            .cloned())
    }

    async fn delete_record(
        &self,
        key: &proximadb_records::RecordKey,
    ) -> proximadb_records::RecordStoreResult<bool> {
        Ok(self
            .applied
            .lock()
            .expect("applied map")
            .remove(&key.oid)
            .is_some())
    }

    /// `Ok(None)`: the fake's rows behave as if durable in a segment, so this
    /// partition contributes no floor of its own. A real spill partition
    /// answers the same after a flush; using the default (refuse) would refuse
    /// truncation for an unrelated reason and mask the mechanism under test.
    async fn min_unflushed_lsn(&self) -> proximadb_records::RecordStoreResult<Option<u64>> {
        Ok(None)
    }
}

#[async_trait::async_trait]
impl proximadb_records::RecordScan for FailablePartition {
    async fn scan_records(
        &self,
        limit: usize,
    ) -> proximadb_records::RecordStoreResult<Vec<ProximaRecord>> {
        Ok(self
            .applied
            .lock()
            .expect("applied map")
            .values()
            .take(limit)
            .cloned()
            .collect())
    }

    async fn scan_records_with_options(
        &self,
        options: proximadb_records::RecordScanOptions,
    ) -> proximadb_records::RecordStoreResult<Vec<ProximaRecord>> {
        let records = self
            .applied
            .lock()
            .expect("applied map")
            .values()
            .filter(|record| options.matches_record(record))
            .take(options.limit.unwrap_or(usize::MAX))
            .cloned()
            .collect();
        Ok(records)
    }
}

/// A write whose WAL entry is durable but whose apply fails poisons the store.
/// Its LSN is in no partition and its in-flight reservation was released when
/// the write returned, so while the store is poisoned the record tier MUST
/// refuse to answer a truncation floor — otherwise, once the WAL head advances
/// past it (other collections keep appending) and the change-feed retention
/// window passes it, the truncator deletes a committed entry and the row is
/// lost on restart.
#[tokio::test]
async fn a_poisoned_store_refuses_wal_truncation_so_its_committed_entry_survives() -> Result<()> {
    let dir = TempDir::new()?;
    let wal_path = dir.path().join("canonical-records.wal");
    let wal = Arc::new(FramedTableWalAppender::open(&wal_path).await?);
    // Every append seals its own segment, so a truncation can drop any prefix.
    wal.enable_segment_rotation(1);
    let partition = Arc::new(FailablePartition::default());
    // The factory form (NOT `new`, which marks the store shared-storage and
    // makes `min_unflushed_lsn` refuse unconditionally — a refusal for the
    // wrong reason that would mask the mechanism under test).
    let factory_partition = partition.clone();
    let store = Arc::new(DirectWalTableRecordStore::with_storage_factory(
        wal.clone() as Arc<dyn TableWalAppender>,
        Arc::new(move |_tenant, _collection| {
            factory_partition.clone() as Arc<dyn proximadb_records::RecordStorage>
        }),
    ));

    let schema = table();
    let tenant = StorageTenantContext::for_tenant_id("t1");
    let row = |oid: &str| match upsert(oid, "t1", 1) {
        CanonicalOperation::RecordUpsert { record, .. } => *record,
        _ => unreachable!(),
    };

    // A healthy write first: the store is not poisoned and nothing is pinned.
    store
        .write_mutations(
            &schema,
            vec![TableRecordMutation::new(
                TableRecordMutationKind::Upsert,
                row("r0"),
            )],
            Some(&tenant),
        )
        .await?;

    // r1: durable in the WAL, apply fails ⇒ the store reports an unknown
    // commit and poisons itself until a restart replays the WAL.
    partition.arm();
    let poisoned = store
        .write_mutations(
            &schema,
            vec![TableRecordMutation::new(
                TableRecordMutationKind::Upsert,
                row("r1"),
            )],
            Some(&tenant),
        )
        .await;
    assert!(
        poisoned.is_err(),
        "the failed apply must surface, not vanish"
    );
    let r1_lsn = wal.last_sequence();
    assert!(r1_lsn > 0, "r1's entry is durable in the WAL at {r1_lsn}");

    // The head advances past the poisoned entry. The store now refuses writes,
    // but the shared WAL keeps growing for other writers.
    wal.append_operations(vec![upsert("r2", "t1", 1)], tenant_arg("t1"))
        .await?;
    let head = wal.last_sequence();
    assert!(head > r1_lsn, "the head must move past the poisoned entry");

    // With the change-feed retention collapsed (0), the record tier is the
    // only floor that can protect r1's durable entry.
    let sources: Vec<Arc<dyn WalFloorSource>> = vec![
        Arc::new(ChangeFeedRetention(0)),
        Arc::new(RecordTierFloor(store.clone())),
        Arc::new(BranchMergeBase(Arc::new(BranchBaseStore::new(wal.clone())))),
    ];
    let run = wal_truncator::run_once(&wal, &sources).await?;
    assert!(
        matches!(&run, TruncationRun::Refused { source, reason } if source == "record-tier"
            && reason.contains("poisoned")),
        "a poisoned record tier must refuse WAL truncation for the poison reason (not, say, a shared-storage or memtable refusal): {run:?}"
    );
    assert_eq!(
        wal.retained_from(),
        0,
        "nothing may be truncated while the poisoned entry is unpinned"
    );

    // Restart: a fresh (unpoisoned) store replays the retained WAL and r1 —
    // whose only durable copy is that WAL entry — must come back.
    drop(store);
    drop(wal);
    let wal = Arc::new(FramedTableWalAppender::open(&wal_path).await?);
    let replayed = Arc::new(FailablePartition::default());
    let factory_partition = replayed.clone();
    let store = DirectWalTableRecordStore::with_storage_factory(
        wal.clone() as Arc<dyn TableWalAppender>,
        Arc::new(move |_tenant, _collection| {
            factory_partition.clone() as Arc<dyn proximadb_records::RecordStorage>
        }),
    );
    store.replay_wal_entries(wal.read_entries().await?).await?;
    let applied: Vec<String> = replayed
        .applied
        .lock()
        .expect("applied map")
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        applied,
        vec!["r0".to_string(), "r1".to_string(), "r2".to_string()],
        "the poisoned write's durable entry must replay after restart — losing it is silent data loss"
    );
    Ok(())
}
