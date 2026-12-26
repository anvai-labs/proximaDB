//! P2.2c (TD-SEAM-2 / TD-SEAM-12): the canonical-WAL truncator — the first
//! caller of [`FramedTableWalAppender::truncate_below`].
//!
//! Truncation is safe only below the minimum of what every WAL consumer still
//! needs. Each consumer is a [`WalFloorSource`]: `Ok(Some(lsn))` — entries at
//! or above `lsn` must stay; `Ok(None)` — no constraint; `Err` — refuse. One
//! refusal stops the whole run; there is no partial answer.
//!
//! Order matters twice:
//!
//! * The WAL head `W` is read FIRST, and the floor never exceeds `W + 1`, so an
//!   entry appended while the floor is being computed is never a candidate.
//! * Sources that only READ run before the checkpoints, which APPEND: a run
//!   that some reader refuses costs no WAL growth. The branch merge-base runs
//!   last, so the branch fence it arms covers the shortest window.
//!
//! On by default (`PROXIMADB_CANONICAL_WAL_TRUNCATE_INTERVAL_SECS`, `0`/`off`
//! disables it). Truncation only ever removes SEALED segments, so the server
//! schedules it only with segment rotation on
//! (`PROXIMADB_CANONICAL_WAL_SEGMENT_BYTES`), and only after a complete WAL
//! recovery.
//!
//! A source that APPENDS ([`WalFloorSource::appends`]) is asked only once the
//! read-only sources' floor would truncate something, so an idle server's runs
//! add nothing to the WAL.

use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;

use crate::services::branch_base_store::BranchBaseStore;
use crate::services::canonical_wal::{BranchFenceRefused, FramedTableWalAppender, WalTruncation};
use crate::services::record_store::DirectWalTableRecordStore;
use crate::services::{FunctionStore, RankProfileStore};

/// Env gate: seconds between truncation runs. Default ON
/// ([`DEFAULT_TRUNCATE_INTERVAL_SECS`](crate::services::storage_format::DEFAULT_TRUNCATE_INTERVAL_SECS));
/// `0` or `off` disables it. See [`crate::services::storage_format`].
pub const TRUNCATE_INTERVAL_ENV: &str = "PROXIMADB_CANONICAL_WAL_TRUNCATE_INTERVAL_SECS";

/// How many of the newest WAL sequences are always kept for change-feed
/// clients, whose cursors the server cannot see. A client further behind gets
/// `410 Gone` and re-syncs from a snapshot.
pub const RETAIN_ENTRIES_ENV: &str = "PROXIMADB_CANONICAL_WAL_RETAIN_ENTRIES";

/// Default for [`RETAIN_ENTRIES_ENV`].
pub const DEFAULT_RETAIN_ENTRIES: u64 = 1_000_000;

/// The configured run interval, or `None` when the truncator is off.
pub fn configured_interval() -> Option<std::time::Duration> {
    crate::services::storage_format::default_on_gate(
        TRUNCATE_INTERVAL_ENV,
        crate::services::storage_format::DEFAULT_TRUNCATE_INTERVAL_SECS,
    )
    .map(std::time::Duration::from_secs)
}

/// Env gate: WAL entries a partition's oldest unflushed row may lag the head
/// before [`RecordTierFloor`] flushes it (TD-USUB-22). Default ON
/// ([`DEFAULT_SPILL_FLUSH_LAG_ENTRIES`](crate::services::storage_format::DEFAULT_SPILL_FLUSH_LAG_ENTRIES));
/// `0` or `off` disables it.
pub const FLUSH_LAG_ENV: &str = "PROXIMADB_RELATIONAL_SPILL_FLUSH_LAG_ENTRIES";

/// The configured flush lag ([`FLUSH_LAG_ENV`]), or `None` when off.
pub fn configured_flush_lag() -> Option<u64> {
    crate::services::storage_format::default_on_gate(
        FLUSH_LAG_ENV,
        crate::services::storage_format::DEFAULT_SPILL_FLUSH_LAG_ENTRIES,
    )
}

/// The configured change-feed retention ([`RETAIN_ENTRIES_ENV`]).
pub fn configured_retain_entries() -> u64 {
    std::env::var(RETAIN_ENTRIES_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_RETAIN_ENTRIES)
}

/// One consumer's answer to "which WAL entries do you still need?".
#[async_trait]
pub trait WalFloorSource: Send + Sync {
    /// Short name, used in logs and refusal reasons.
    fn name(&self) -> &str;
    /// `Ok(Some(lsn))`: entries `>= lsn` must stay. `Ok(None)`: no constraint.
    /// `Err`: do not truncate. `head` is the WAL's last sequence, read before
    /// any source is asked.
    async fn floor(&self, head: u64) -> Result<Option<u64>>;
    /// `true` for a source whose `floor` appends to the WAL (a checkpoint).
    /// Such sources run last, and only when the run can truncate something.
    fn appends(&self) -> bool {
        false
    }
}

/// Outcome of one run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TruncationRun {
    /// A source refused; nothing was deleted.
    Refused { source: String, reason: String },
    /// The floor did not reach past what is already truncated.
    NothingToDo { floor: u64 },
    /// Segments were deleted.
    Truncated { floor: u64, report: WalTruncation },
}

/// Snapshot-based WAL pin held by one published table layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableWalPin {
    pub tenant_id: Option<String>,
    pub table_name: String,
    pub snapshot_lsn: u64,
    pub required_floor: u64,
    pub lag_entries: u64,
}

/// Floor reported by one [`WalFloorSource`] during a truncation run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalSourceFloor {
    pub source: String,
    pub floor: Option<u64>,
}

/// Diagnostic summary of every floor source consulted during a truncation run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalFloorAudit {
    pub head: u64,
    pub retained_from: u64,
    pub effective_floor: u64,
    pub pinning_source: Option<String>,
    pub source_floors: Vec<WalSourceFloor>,
}

/// Compose the floor from `sources` (in order), truncate below it, and return
/// both the outcome and a per-source diagnostic audit.
pub async fn run_once_audited(
    wal: &FramedTableWalAppender,
    sources: &[Arc<dyn WalFloorSource>],
) -> Result<(TruncationRun, WalFloorAudit)> {
    let head = wal.last_sequence();
    let retained_from = wal.retained_from();
    let make_audit = |effective_floor, pinning_source, source_floors| WalFloorAudit {
        head,
        retained_from,
        effective_floor,
        pinning_source,
        source_floors,
    };
    let mut floor = head.saturating_add(1);
    let mut pinning_source: Option<String> = None;
    let mut source_floors = Vec::with_capacity(sources.len());
    let (readers, appenders): (Vec<_>, Vec<_>) =
        sources.iter().partition(|source| !source.appends());
    for (pass, pass_sources) in [readers, appenders].into_iter().enumerate() {
        // Nothing to drop on the readers' answer alone: stop before any
        // appending source grows the WAL for nothing.
        if pass == 1 && floor <= wal.retained_from().max(1) {
            let audit = make_audit(floor, pinning_source, source_floors);
            return Ok((TruncationRun::NothingToDo { floor }, audit));
        }
        for source in pass_sources {
            match source.floor(head).await {
                Ok(Some(source_floor)) => {
                    source_floors.push(WalSourceFloor {
                        source: source.name().to_string(),
                        floor: Some(source_floor),
                    });
                    if source_floor < floor {
                        floor = source_floor;
                        pinning_source = Some(source.name().to_string());
                    }
                }
                Ok(None) => {
                    source_floors.push(WalSourceFloor {
                        source: source.name().to_string(),
                        floor: None,
                    });
                }
                Err(error) => {
                    let source_name = source.name().to_string();
                    let audit = make_audit(floor, Some(source_name.clone()), source_floors);
                    return Ok((
                        TruncationRun::Refused {
                            source: source_name,
                            reason: format!("{error:#}"),
                        },
                        audit,
                    ));
                }
            }
        }
    }
    if floor <= wal.retained_from().max(1) {
        let audit = make_audit(floor, pinning_source, source_floors);
        return Ok((TruncationRun::NothingToDo { floor }, audit));
    }
    let report = match wal.truncate_below(floor).await {
        Ok(report) => report,
        Err(error) => {
            if let Some(refused) = error.downcast_ref::<BranchFenceRefused>() {
                let audit = make_audit(floor, Some("branch-fence".to_string()), source_floors);
                return Ok((
                    TruncationRun::Refused {
                        source: "branch-fence".to_string(),
                        reason: refused.0.clone(),
                    },
                    audit,
                ));
            }
            return Err(error);
        }
    };
    let audit = make_audit(floor, pinning_source, source_floors);
    if report.segments == 0 {
        return Ok((TruncationRun::NothingToDo { floor }, audit));
    }
    Ok((TruncationRun::Truncated { floor, report }, audit))
}

/// Compose the floor from `sources` (in order) and truncate below it.
pub async fn run_once(
    wal: &FramedTableWalAppender,
    sources: &[Arc<dyn WalFloorSource>],
) -> Result<TruncationRun> {
    run_once_audited(wal, sources).await.map(|(run, _)| run)
}

/// Branch merge (TD-SEAM-12 hazard 2): images the main-line base of every
/// branched collection into the WAL, so only the history from the oldest
/// branch-tagged record up must stay ([`BranchBaseStore::checkpoint`]).
/// Refuses when the WAL cannot be read or appended, or an image no longer
/// reaches the retained history.
pub struct BranchMergeBase(pub Arc<BranchBaseStore>);

#[async_trait]
impl WalFloorSource for BranchMergeBase {
    fn name(&self) -> &str {
        "branch-merge-base"
    }
    fn appends(&self) -> bool {
        true
    }
    async fn floor(&self, head: u64) -> Result<Option<u64>> {
        self.0.checkpoint(head).await
    }
}

/// Keep the newest `retain` sequences for change-feed clients.
pub struct ChangeFeedRetention(pub u64);

#[async_trait]
impl WalFloorSource for ChangeFeedRetention {
    fn name(&self) -> &str {
        "change-feed-retention"
    }
    async fn floor(&self, head: u64) -> Result<Option<u64>> {
        Ok(Some(head.saturating_add(1).saturating_sub(self.0)))
    }
}

/// The relational record tier: rows not yet durable in a segment, and writes
/// appended but not yet applied. A memtable partition refuses (its rows exist
/// only in memory), so this source refuses unless every partition spills.
///
/// Before answering it flushes any partition lagging the head by more than
/// [`FLUSH_LAG_ENV`] entries: a partition below the flush threshold otherwise
/// pins the WAL from its first row forever (TD-USUB-22). The flush writes
/// segments, not WAL entries, so this stays a read-only source.
pub struct RecordTierFloor(pub Arc<DirectWalTableRecordStore>);

#[async_trait]
impl WalFloorSource for RecordTierFloor {
    fn name(&self) -> &str {
        "record-tier"
    }
    async fn floor(&self, head: u64) -> Result<Option<u64>> {
        // Never below the change-feed retention: its floor would hold the WAL
        // there anyway, so a flush inside that window frees nothing.
        if let Some(max_lag) = configured_flush_lag() {
            let max_lag = max_lag.max(configured_retain_entries());
            self.0.flush_lagging_partitions(head, max_lag).await;
        }
        let inflight = self.0.inflight_floor();
        let unflushed = self.0.min_unflushed_lsn().await?;
        Ok(match (inflight, unflushed) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        })
    }
}

/// Published OLAP snapshots (ADR-025): the delta merge reads every entry after
/// a table's `snapshot_lsn`, so those must stay. Found by walking every
/// registered catalog; a catalog that cannot be walked or a layout carrying a
/// malformed `snapshot_lsn` refuses (so WAL entries needed by that table's
/// delta-merge are never silently dropped).
pub struct PublishedSnapshotFloor(pub Arc<crate::catalog::CatalogManager>);

impl PublishedSnapshotFloor {
    /// Collect every table layout carrying a `snapshot_lsn` property, sorted
    /// lowest-`required_floor`-first so the worst pinning table is always first.
    ///
    /// Fails closed if any catalog walk fails or any `snapshot_lsn` value fails
    /// to parse as `u64`.
    pub async fn snapshot_pins(&self, head: u64) -> Result<Vec<TableWalPin>> {
        let tables = self
            .0
            .table_schemas_with_namespaces(|_| true)
            .await
            .context("walking the catalogs for published snapshot LSNs")?;
        let mut pins = Vec::new();
        for (namespace, schema) in tables {
            let namespace_tenant = namespace.tenant_id.filter(|t| !t.is_empty());
            let schema_tenant = schema
                .properties
                .get("tenant_id")
                .filter(|t| !t.is_empty())
                .cloned();
            for layout in &schema.storage_layouts {
                let Some(raw_lsn) = layout.properties.get("snapshot_lsn") else {
                    continue;
                };
                let tenant_id = layout
                    .properties
                    .get("tenant_id")
                    .filter(|t| !t.is_empty())
                    .cloned()
                    .or_else(|| schema_tenant.clone())
                    .or_else(|| namespace_tenant.clone());
                let snapshot_lsn = raw_lsn.parse::<u64>().map_err(|err| {
                    let tenant_label = tenant_id.as_deref().unwrap_or("default");
                    anyhow::anyhow!(
                        "malformed snapshot_lsn {raw_lsn:?} on table '{tenant_label}.{}' layout '{}': {err}",
                        schema.name,
                        layout.name,
                    )
                })?;
                pins.push(TableWalPin {
                    tenant_id,
                    table_name: schema.name.clone(),
                    snapshot_lsn,
                    required_floor: snapshot_lsn.saturating_add(1),
                    lag_entries: head.saturating_sub(snapshot_lsn),
                });
            }
        }
        pins.sort_by(|a, b| {
            a.required_floor
                .cmp(&b.required_floor)
                .then_with(|| a.tenant_id.cmp(&b.tenant_id))
                .then_with(|| a.table_name.cmp(&b.table_name))
                .then_with(|| a.snapshot_lsn.cmp(&b.snapshot_lsn))
        });
        Ok(pins)
    }
}

#[async_trait]
impl WalFloorSource for PublishedSnapshotFloor {
    fn name(&self) -> &str {
        "published-snapshots"
    }
    async fn floor(&self, head: u64) -> Result<Option<u64>> {
        let pins = self.snapshot_pins(head).await?;
        let Some(worst) = pins.first() else {
            return Ok(None);
        };
        if worst.lag_entries > configured_retain_entries() {
            tracing::warn!(
                tenant_id = worst.tenant_id.as_deref().unwrap_or("default"),
                table_name = %worst.table_name,
                snapshot_lsn = worst.snapshot_lsn,
                required_floor = worst.required_floor,
                lag_entries = worst.lag_entries,
                head,
                "stale published snapshot is pinning the canonical WAL beyond retain_entries"
            );
        }
        Ok(Some(worst.required_floor))
    }
}

/// Rank profiles: re-append the live set, needing nothing below it.
pub struct RankProfileCheckpoint(pub Arc<dyn RankProfileStore>);

#[async_trait]
impl WalFloorSource for RankProfileCheckpoint {
    fn name(&self) -> &str {
        "rank-profiles"
    }
    fn appends(&self) -> bool {
        true
    }
    async fn floor(&self, _head: u64) -> Result<Option<u64>> {
        self.0.checkpoint().await
    }
}

/// SQL functions: re-append the live set, needing nothing below it.
pub struct FunctionCheckpoint(pub Arc<dyn FunctionStore>);

#[async_trait]
impl WalFloorSource for FunctionCheckpoint {
    fn name(&self) -> &str {
        "sql-functions"
    }
    fn appends(&self) -> bool {
        true
    }
    async fn floor(&self, _head: u64) -> Result<Option<u64>> {
        self.0.checkpoint().await
    }
}

/// Run [`run_once`] every `interval` until the process-wide shutdown fires.
/// Every outcome is logged; a refusal or an error is not fatal — the next run
/// re-evaluates from scratch.
pub fn spawn(
    wal: Arc<FramedTableWalAppender>,
    sources: Vec<Arc<dyn WalFloorSource>>,
    interval: std::time::Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await; // the first tick is immediate; let the server settle
        loop {
            ticker.tick().await;
            match run_once_audited(&wal, &sources).await {
                Ok((TruncationRun::Truncated { floor, report }, audit)) => tracing::info!(
                    floor,
                    segments = report.segments,
                    truncated_through = report.truncated_through,
                    pinning_source = audit.pinning_source.as_deref().unwrap_or("none"),
                    "canonical WAL truncated"
                ),
                Ok((TruncationRun::NothingToDo { floor }, audit)) => tracing::debug!(
                    floor,
                    pinning_source = audit.pinning_source.as_deref().unwrap_or("none"),
                    "canonical WAL truncation: nothing below the floor"
                ),
                Ok((TruncationRun::Refused { source, reason }, _audit)) => {
                    tracing::info!(source, reason, "canonical WAL truncation refused this run")
                }
                Err(error) => tracing::warn!(
                    error = %format!("{error:#}"),
                    "canonical WAL truncation failed this run"
                ),
            }
        }
    })
}
