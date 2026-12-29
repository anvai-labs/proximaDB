/*
 * Copyright 2025 Vijaykumar Singh
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! SST File Compaction for LSM Tree
//!
//! Implements level-based compaction strategy to prevent unbounded growth
//! of SST files. Uses background workers to merge files when thresholds are exceeded.

use super::block_cluster::CollectionModelScope;
use super::block_format::BlockFormat;
use super::compactor_impl::{SstCompactor, ZeroCopyCompactionStats};
use super::retirement_ledger;
use crate::core::search::mvcc_resolution::{DeadWinners, MvccResolver};
use crate::core::{SstConfig, String}; // OPTIMIZED: VectorRecord imported above
use crate::proto::proximadb_v1::VectorRecord; // OPTIMIZED: Added VectorRecord import
use crate::storage::Result;
// Removed ZeroCopyIOSystem - using UnifiedCachingFilesystem instead
use crate::storage::engines::core::formats::arrow_block::{ArrowBlockConfig, ArrowBlockWriter};
use crate::storage::engines::sst::readers::sst_query_engine::UnifiedSstableReader;
use crate::storage::persistence::filesystem::caching_filesystem::UnifiedCachingFilesystem;
use crate::storage::persistence::filesystem::{FilesystemError, FilesystemFactory, FsResult};
use crate::storage::transaction_coordinator::{
    StagingConfig, TransactionCoordinator, TransactionStageType,
};
use proximadb_records::ProximaRecord;
// Quantization now handled by unified compute module
// Import unified level-based compaction framework
use crate::storage::common::compaction_utils::{
    CompactionTaskBuilder, StorageEngineType as CompactionEngineType,
};
use crate::storage::common::*;

/// Temporary compatibility structure for level-based compaction task
#[derive(Debug, Clone)]
pub struct LevelBasedSstCompactionTask {
    pub level: u32,
    pub input_files: Vec<String>,
    pub input_bytes: u64,
    pub target_level: u32,
    pub extension: String,
}
use chrono::Utc;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::{Mutex, Notify, RwLock};
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

/// Backwards-compat alias for [`SstCompactionTask`].
pub type CompactionTask = SstCompactionTask;

/// Stage-boundary process-RSS checkpoints for the unified compaction pipeline
/// (memory-holder triage: the PAX writer's own peak buffer is ~65 MB while the
/// process grows by tens of GB at N=120k, so the holder is an intermediate
/// stage — pin it by measuring, not assuming).
///
/// Zero work unless `PROXIMADB_TRACE_COMPACTION_MEM` is set (read once per
/// process). When enabled, each pipeline stage boundary emits ONE line to both
/// `tracing::info!` and stderr:
///
/// `[COMPACT mem] stage=<name> records=<n> rss_mb=<resident MB> delta_mb=<since previous stage>`
///
/// plus a one-time canonical-record deep-size sample after input collection:
///
/// `[COMPACT mem] sample pr_bytes=<..> emb_count=<..>`
struct CompactionMemTrace {
    /// `Some` only when tracing is enabled (holds the sysinfo handle so the
    /// disabled path allocates nothing and refreshes nothing).
    sys: Option<Box<sysinfo::System>>,
    pid: sysinfo::Pid,
    last_rss_mb: i64,
}

impl CompactionMemTrace {
    fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("PROXIMADB_TRACE_COMPACTION_MEM")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false)
        })
    }

    /// Construct the tracer; captures the baseline RSS when enabled so the
    /// first stage's `delta_mb` is relative to compaction entry.
    fn new() -> Self {
        let pid = sysinfo::Pid::from_u32(std::process::id());
        let mut tracer = Self {
            sys: Self::enabled().then(|| Box::new(sysinfo::System::new())),
            pid,
            last_rss_mb: 0,
        };
        tracer.last_rss_mb = tracer.current_rss_mb().unwrap_or(0);
        tracer
    }

    /// Refresh ONLY the current process (cheap at stage granularity) and
    /// return its resident set in MB. `None` when tracing is disabled.
    fn current_rss_mb(&mut self) -> Option<i64> {
        let sys = self.sys.as_mut()?;
        sys.refresh_process_specifics(self.pid, sysinfo::ProcessRefreshKind::new().with_memory());
        sys.process(self.pid)
            .map(|p| (p.memory() / (1024 * 1024)) as i64)
    }

    /// Emit one stage-boundary checkpoint line. No-op when disabled.
    fn stage(&mut self, stage: &str, records: usize) {
        let Some(rss_mb) = self.current_rss_mb() else {
            return;
        };
        let delta_mb = rss_mb - self.last_rss_mb;
        self.last_rss_mb = rss_mb;
        let line = format!(
            "[COMPACT mem] stage={stage} records={records} rss_mb={rss_mb} delta_mb={delta_mb}"
        );
        tracing::info!("{line}");
        eprintln!("{line}");
    }

    /// One-time serialized deep-size sample of the canonical record. The
    /// compaction pipeline intentionally has no legacy `VectorRecord` copy.
    fn sample_record(&self, pr: &ProximaRecord) {
        if self.sys.is_none() {
            return;
        }
        let pr_bytes = bincode::serialize(pr).map(|b| b.len()).unwrap_or(0);
        let emb_count = pr.embeddings.len();
        let line = format!("[COMPACT mem] sample pr_bytes={pr_bytes} emb_count={emb_count}");
        tracing::info!("{line}");
        eprintln!("{line}");
    }
}

/// Carry the collection owner across the worker queue. A captured query
/// handle may already be closed by the time a worker starts.
struct QueuedCompaction {
    task: SstCompactionTask,
    tenant_id: Option<String>,
}

/// Compaction task to be processed by background workers
#[derive(Debug, Clone)]
pub struct SstCompactionTask {
    /// Globally unique catalog object identity used to re-evaluate
    /// higher-level work after this morsel publishes. Paths and collection
    /// aliases are not authoritative identity sources.
    pub collection_object_id: crate::core::stable_id::CollectionObjectId,
    /// Composite identity (ADR-0083 rev2) for observability — which tenant/ns/coll
    /// this task compacts. The compaction active-map is path-keyed (not u64-keyed),
    /// so this is diagnostic, not a key.
    pub collection_identity: crate::core::stable_id::CollectionIdentity,
    pub level: u8,
    pub input_files: Vec<PathBuf>,
    /// Immutable input bytes used by process-wide weighted memory admission.
    pub input_bytes: u64,
    pub output_file: PathBuf,
    pub priority: CompactionPriority,
    /// Block size in KB for compacted output (uses server default if None)
    pub block_size_kb: Option<u32>,
    /// Compression configuration (uses server default if None)
    pub compression_config: Option<crate::proto::proximadb_v1::CompressionConfig>,
    /// Target embedding precision to enforce before flushing the rewritten
    /// block. When `None`, canonical records keep the precision they carried
    /// into compaction. When `Some(target)`, every embedding is coerced before
    /// either PAX or Arrow writes it.
    ///
    /// The compaction scheduler populates this from
    /// `CanonicalPrecisionResolver::resolve` for the output collection;
    /// callers constructing tasks manually leave it `None`.
    pub precision_hint: Option<proximadb_records::EmbeddingScalarType>,
    /// TD-PAXRG-1: the collection's row-group Region D write switch, resolved
    /// by the task producer from the `pax_rg_layout` tag (precedence tag >
    /// env > default). `None` = follow the env gate
    /// (`PROXIMADB_PAX_WRITE_RG_LAYOUT`, default ON post-flip). The resolved
    /// value is honored at BOTH compaction executors (spill + atomic/in-place)
    /// so an opted-out collection's rewrite output stays intent-matched.
    pub rg_layout: Option<bool>,
    /// TD-READFID-2 review: the collection's base vector quant, resolved by the
    /// task producer with the flush resolver (`resolve_pax_vector_quant`:
    /// kill-switch / `pax_vector_format:off` -> RawF32 > `pax_vector_quant` >
    /// env > RaBitQ). `None` = resolve with no collection config (env > RaBitQ),
    /// exactly what flush does without a config. Compaction used to hardcode
    /// RaBitQ, silently re-encoding an sq8 or RawF32 collection on its first
    /// compaction.
    pub vector_quant: Option<proximadb_block_format::VectorQuant>,
    /// The collection's distance metric, resolved by the task producer; the probe
    /// calibration finds true neighbours with it (TD-RDSTRAT-15). `None` = not
    /// known, and the output is not calibrated.
    pub distance_metric: Option<proximadb_distance_kernel::engine::DistanceMetric>,
    /// TD-TIER-1 SC5: the collection's access tier for the compaction OUTPUT
    /// object, resolved by the task producer from the collection config.
    /// `None` = the account default (also what config-free producers set).
    pub access_tier: Option<proximadb_storage_filesystem_types::ObjectAccessTier>,
    /// TD-COMPACT-15: the live-segment FLOOR a per-request pinned
    /// `target_segments > 1` sets for this task and every follow-up it
    /// spawns. The worker still runs the follow-up chain — including the
    /// layout/training promotion — but bounds each follow-up's inputs so the
    /// chain can never merge below the operator's stop point (#2418 review
    /// round 11: suppressing the chain instead left outputs untrained and
    /// could drop a concurrent flush's training guard).
    pub min_live_segments: Option<usize>,
}

impl SstCompactionTask {
    /// The metric to calibrate the output's probe under: the collection's, when
    /// the server's probe policy reads calibrations and the cascade ranks it.
    fn calibration_metric(&self) -> Option<proximadb_distance_kernel::engine::DistanceMetric> {
        self.distance_metric.filter(|metric| {
            super::segment_format::probe_calibration_requested()
                && super::core::SstEngine::is_pax_cascade_metric(*metric)
        })
    }

    /// The collection's resolved base quant for this task's PAX output.
    fn resolved_vector_quant(&self) -> proximadb_block_format::VectorQuant {
        self.vector_quant
            .unwrap_or_else(|| super::flush::resolve_pax_vector_quant(None))
    }

    /// Base quant and exact-tier decision for this task's PAX output, given
    /// what its inputs declare (the intersection rule). Mirrors flush: a RawF32
    /// base is already exact, so it never adds the duplicate tier. A RawF32
    /// output is only written when every input is exact; otherwise it would
    /// relabel lossy reconstructions as authoritative raw f32, so the output
    /// falls back to the default RaBitQ (no tier). A non-vector compaction
    /// (`carries_vectors == false`) has nothing to tier and logs nothing.
    pub(crate) fn pax_output_encoding(
        &self,
        inputs: &crate::storage::engines::sst::segment_format::PaxCompactionInputTiers,
    ) -> (proximadb_block_format::VectorQuant, bool) {
        use proximadb_block_format::VectorQuant;
        let quant = self.resolved_vector_quant();
        if !inputs.carries_vectors {
            return (quant, false);
        }
        if quant == VectorQuant::RawF32 {
            if inputs.f32_tier {
                return (VectorQuant::RawF32, false);
            }
            warn!(
                output = %self.output_file.display(),
                "compaction: collection resolves a RawF32 base but not every input is exact; \
                 writing RaBitQ instead of relabelling lossy vectors as raw f32"
            );
            return (VectorQuant::RaBitQ, false);
        }
        (quant, inputs.f32_tier)
    }

    /// TD-READFID-2 review: a task derived from this one (the worker's
    /// higher-level follow-up) must carry every collection-intent field the
    /// producer resolved from the catalog meta. `check_compaction_needed` is
    /// config-free and builds tasks with these unset, so without this an sq8
    /// collection's L1->L2 compaction re-encoded as RaBitQ.
    ///
    /// TD-TIER-1 SC5 note (review M1 — stated plainly): under a
    /// `tier_by_level:` policy the follow-up carries the ORIGIN's resolved
    /// tier, and the follow-up's follow-up carries THAT — the resolved scalar
    /// propagates down the whole chain, never re-resolved for the deeper
    /// output's own level. A burst-then-quiesce collection therefore lands
    /// its entire chain at the ORIGIN's level tier: with
    /// `tier_by_level:hot,cool`, every chain-produced deep segment (the
    /// long-lived bytes the policy exists to cool) stays Hot. The
    /// corrections are probabilistic — a NEW enqueue re-resolves, and dedup
    /// adoption upgrades a still-queued task — but neither fires once ingest
    /// stops. This is acceptable ONLY while the tag is default-OFF and
    /// unmeasured; carrying the parsed policy on the task so the worker
    /// re-resolves each follow-up by its own output level is the REQUIRED
    /// fix before any SC6 flip-ON decision.
    pub(crate) fn inherit_collection_intent(&mut self, origin: &SstCompactionTask) {
        self.collection_identity = origin.collection_identity;
        self.rg_layout = origin.rg_layout;
        self.vector_quant = origin.vector_quant;
        self.distance_metric = origin.distance_metric;
        self.precision_hint = origin.precision_hint;
        self.block_size_kb = origin.block_size_kb;
        self.compression_config = origin.compression_config.clone();
        self.access_tier = origin.access_tier;
        // The pinned floor is part of the request's intent: a follow-up's own
        // follow-up must respect it too.
        self.min_live_segments = origin.min_live_segments;
    }
}

/// Why a compaction was deliberately NOT performed. A declined task leaves
/// every input authoritative; it is not an error and is not retried in a loop
/// (the next trigger re-evaluates). Surfaced as
/// `proximadb_compaction_declined_total{reason}` plus a rate-limited warn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionDeclineReason {
    /// The local-spill executor writes coalesced RaBitQ only, and the
    /// collection's base quant (e.g. SQ8) has no exact-preserving spill form.
    SpillBaseQuantUnsupported,
    /// A RawF32 collection's spill output would need every input to be exact
    /// (RaBitQ + exact tier keeps the values); at least one input is lossy.
    SpillInputsNotExact,
}

impl CompactionDeclineReason {
    /// Stable metric label.
    pub fn label(self) -> &'static str {
        match self {
            Self::SpillBaseQuantUnsupported => "spill_base_quant_unsupported",
            Self::SpillInputsNotExact => "spill_inputs_not_exact",
        }
    }
}

/// Result of one compaction attempt that did not fail.
#[derive(Debug, Clone)]
pub enum CompactionOutcome {
    /// The inputs were merged and retired.
    Completed(SstCompactionStats),
    /// The compaction was declined; inputs are untouched.
    Declined(CompactionDeclineReason),
}

impl CompactionOutcome {
    /// The stats of a completed compaction, `None` when declined.
    pub fn completed(self) -> Option<SstCompactionStats> {
        match self {
            Self::Completed(stats) => Some(stats),
            Self::Declined(_) => None,
        }
    }
}

/// Count a declined compaction and warn at most once a minute per process.
fn record_compaction_declined(task: &SstCompactionTask, reason: CompactionDeclineReason) {
    use std::sync::atomic::AtomicI64;
    static LAST_WARN_SECS: AtomicI64 = AtomicI64::new(i64::MIN);
    if let Some(counter) = crate::metrics::operational_metrics::COMPACTION_DECLINED_TOTAL.as_ref() {
        counter.with_label_values(&[reason.label()]).inc();
    }
    let now = Utc::now().timestamp();
    let last = LAST_WARN_SECS.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= 60
        && LAST_WARN_SECS
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        warn!(
            collection_object_id = task.collection_object_id,
            level = task.level,
            input_files = task.input_files.len(),
            reason = reason.label(),
            "compaction declined for collection {}; inputs left authoritative \
             (rate-limited: 1/min process-wide, see compaction_declined_total)",
            task.collection_object_id
        );
    }
}

fn training_follow_up_threshold(
    training_chain_active: bool,
    source_level: u8,
    output_file: &Path,
) -> Option<usize> {
    let writes_trained_pax = source_level == 0
        && output_file
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("pax"));
    (training_chain_active || writes_trained_pax).then_some(1)
}

fn retain_training_guard_for_follow_up(
    training_chain_active: bool,
    scheduled_follow_up_level: Option<u8>,
) -> bool {
    training_chain_active && scheduled_follow_up_level.is_some()
}

/// Priority levels for compaction tasks
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum CompactionPriority {
    Low = 0,
    Medium = 1,
    High = 2,
    Critical = 3, // When storage is nearly full
}

/// Terminal outcome of one scheduled compaction morsel, keyed by its output
/// path; written by the worker, consumed (removed) by the FULL collapse loop
/// so declines and failures surface typed instead of silent. `Completed`
/// carries the morsel's measured bytes so the FULL summary reports real
/// I/O, not estimates.
#[derive(Debug, Clone)]
pub enum PassOutcome {
    Completed { bytes_read: u64, bytes_written: u64 },
    Declined(&'static str),
    Failed(String),
}

/// What retiring a compaction's inputs came to.
struct InputRetirement {
    /// Inputs still on storage after the bounded retries.
    failed: Vec<PathBuf>,
    /// Why `failed` could not be recorded as a durable obligation. `Some`
    /// leaves them on storage with nobody to delete them, and fails the
    /// compaction loudly after its bytes at rest were reported.
    unrecorded: Option<anyhow::Error>,
}

/// Outcome of one FULL collapse request (TD-COMPACT-14).
#[derive(Debug, Clone, Copy)]
pub struct FullCompactionSummary {
    pub segments_before: usize,
    /// ALL live segments after the collapse — compactable PLUS AXIS-pending.
    /// The loop exits on the compactable count alone, so with pending
    /// segments present this can exceed `target` (and `reached_target` be
    /// false) even though the collapse hit the requested count; those
    /// segments were never candidates. `segments_compactable_after` is the
    /// population the loop actually drove (#2418 review round 22).
    pub segments_after: usize,
    /// The segments the collapse could act on — `segments_after` minus the
    /// AXIS-pending ones. This is what the loop's target comparison used.
    pub segments_compactable_after: usize,
    pub passes_executed: usize,
    pub reached_target: bool,
    pub stop_reason: Option<&'static str>,
    pub pending_files: usize,
    /// Measured bytes across the passes THIS request's loop executed
    /// (TD-COMPACT-15 provenance) — a measured LOWER BOUND on the request's
    /// total I/O, for every target: worker follow-ups (merges, merges
    /// bounded by a pinned floor, single-input training rewrites) carry
    /// their own output keys and are not summed here.
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// Wall-clock duration of the whole request, including discovery and
    /// inter-pass quiescence waits.
    pub duration_ms: u64,
    /// Passes that ran but whose journal entry was gone before the loop read
    /// it, so their bytes are NOT in `bytes_read`/`bytes_written` and they are
    /// NOT in `passes_executed`. Non-zero means those three figures are a
    /// lower bound, not a measurement; `segments_before`/`segments_after`/
    /// `reached_target` are unaffected (they come from a fresh discovery).
    /// Reachable only with >64 FULL requests in flight at once, since
    /// eviction skips awaited keys (#2418 review round 22).
    pub unobserved_passes: usize,
}

/// Backwards-compat alias for [`SstCompactionStats`].
pub type CompactionStats = SstCompactionStats;

/// Statistics for compaction operations
#[derive(Debug, Clone, Default)]
pub struct SstCompactionStats {
    pub total_compactions: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub files_merged: u64,
    pub avg_compaction_time_ms: u64,
    pub last_compaction_time: Option<chrono::DateTime<chrono::Utc>>,
    pub expired_records_deleted: u64,
    pub tombstones_removed: u64,
}

/// Enhanced compaction statistics with vector tracking for AXIS integration
#[derive(Debug, Clone, Default)]
pub struct EnhancedSstCompactionStats {
    /// Basic compaction statistics
    pub base_stats: SstCompactionStats,

    /// Vector IDs that were deleted (expired or tombstoned)
    pub deleted_vector_ids: Vec<String>,

    /// Vectors that were merged/updated
    pub merged_vectors: Vec<VectorRecord>,

    /// Whether a full index rebuild is recommended
    pub recommend_full_rebuild: bool,
}

/// Whether a caller needs the legacy AXIS update payload in enhanced stats.
/// Background compaction consumes only `base_stats`, so enabling tracking
/// there would retain a second full corpus until the write completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergedVectorTracking {
    Disabled,
    Enabled,
}

struct CompactionRunningMetricGuard;

impl CompactionRunningMetricGuard {
    fn begin() -> Self {
        crate::metrics::operational_metrics::COMPACTION_RUNNING.inc();
        Self
    }
}

impl Drop for CompactionRunningMetricGuard {
    fn drop(&mut self) {
        crate::metrics::operational_metrics::COMPACTION_RUNNING.dec();
    }
}

struct PreparedCompactionRecords {
    records: Vec<ProximaRecord>,
    deleted_vector_ids: Vec<String>,
    merged_vectors: Vec<VectorRecord>,
    expired_records_count: u64,
    tombstones_removed_count: u64,
}

/// The `L{n}_` level encoded in a compaction output filename (0 when the name
/// carries no level — adoption treats that as "same level", preserving the
/// flat-tier semantics).
fn output_level_of(output_file: &Path) -> u32 {
    let filename = output_file
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    crate::storage::common::compaction_orchestrator::FilenameCodec::new().parse_level(&filename)
}

/// ADR-100 D3: the operator-line `reason` of a retirement sweep over a
/// directory no tenant owns (see [`sweep_owner`]).
pub(crate) const RETIREMENT_SWEEP_OPERATOR_REASON: &str = "retirement_sweep";

/// Who owns the reconciler sweep of one collection directory (ADR-100 D3).
enum SweepOwner {
    Tenant(String),
    Operator,
}

/// ADR-100 D3 (ruling 2026-12-16): the owner of the reconciler sweep of the
/// collection directory at `dir_url`. The retirement sidecar
/// (`retire-pending.json`) is per collection, so its owner is read from the
/// directory's own path through the attribution engine
/// (`storage::object_attribution`), the rule the storage listing bills by: a
/// directory that names a tenant (`data/{tenant}/…`), or that a catalog row
/// claims for one, is that tenant's. Anything else — a directory no tenant
/// owns (`Unattributed`), or one whose owner could not be established
/// (`Unresolved`) — is the operator's, under [`RETIREMENT_SWEEP_OPERATOR_REASON`]:
/// never `ownerless_collection`, which means only a collection that has no
/// owner.
async fn sweep_owner(
    wal_context: Option<&crate::storage::persistence::write_ahead_log::WalContext>,
    dir_url: &str,
) -> SweepOwner {
    use crate::storage::object_attribution::{
        Attribution, BaseRole, CatalogRead, CatalogView, ConfiguredBase, attribute,
    };
    // The directory as a listing sees it: its container and its key.
    let (container, key) = match ConfiguredBase::read_url(dir_url, BaseRole::CollectionStore) {
        Ok(Some(directory)) => (directory.container, directory.key_prefix),
        // A path the object store does not open (a bare local path): no tenant to read.
        Ok(None) | Err(_) => return SweepOwner::Operator,
    };
    let (rows, catalog_read) = match wal_context {
        Some(context) => match context.catalog().await {
            Some(_) => {
                let rows: Vec<_> = context
                    .list_collections_from_catalog()
                    .await
                    .into_iter()
                    .map(|meta| meta.collection)
                    .collect();
                (rows, CatalogRead::Succeeded)
            }
            None => (
                Vec::new(),
                CatalogRead::Failed {
                    error: "no catalog is wired".to_string(),
                },
            ),
        },
        None => (
            Vec::new(),
            CatalogRead::Failed {
                error: "no catalog is wired".to_string(),
            },
        ),
    };
    // The directory's container, at its root: the engine reads a key relative
    // to the base it lies under, and `data/{tenant}/…` names the tenant only
    // when the base is the container root.
    let base = ConfiguredBase::new(container.as_str(), "", BaseRole::CollectionStore);
    let view = CatalogView::build(&[base], &rows, catalog_read);
    match attribute(&container, &key, &view) {
        Attribution::Tenant { tenant, .. } => SweepOwner::Tenant(tenant),
        Attribution::Operator { .. }
        | Attribution::Unattributed { .. }
        | Attribution::Unresolved { .. } => SweepOwner::Operator,
    }
}

/// Manages background compaction of SST files
pub struct Compaction {
    config: SstConfig,
    /// The log state of the engine this compaction belongs to (TD-EMB-4), once the engine
    /// set it: the catalog a collection's owner and schema fingerprint are read from.
    wal_context: std::sync::OnceLock<
        std::sync::Arc<crate::storage::persistence::write_ahead_log::WalContext>,
    >,
    task_queue: Arc<Mutex<VecDeque<QueuedCompaction>>>,
    task_notify: Arc<Notify>,
    /// Background worker join handles. Interior-mutable so `start_workers` can
    /// run via the `self: &Arc<Self>` receiver (workers reuse this persistent
    /// `Compaction` — no per-task `temp_manager` construction).
    worker_handles: std::sync::Mutex<Vec<JoinHandle<()>>>,
    shutdown_signal: Arc<AtomicBool>,
    stats: Arc<RwLock<SstCompactionStats>>,
    active_compactions: Arc<RwLock<HashMap<String, SstCompactionTask>>>,
    #[allow(dead_code)]
    atomic_coordinator: Option<Arc<TransactionCoordinator>>,
    unified_reader: Arc<UnifiedSstableReader>,
    sst_compactor: Option<Arc<SstCompactor>>,
    filesystem_factory: Arc<FilesystemFactory>,
    /// Process-owned local scratch namespace. Present only when spill is
    /// enabled; every task receives a deterministic child with a manifest.
    spill_scratch_owner: Option<crate::storage::engines::sst::compaction_spill::SpillScratchOwner>,
    /// New compaction orchestrator
    #[allow(dead_code)]
    compaction_orchestrator: Option<Arc<CompactionOrchestrator>>,
    /// Journal of finished morsels awaiting collection by
    /// [`Compaction::take_pass_outcome`] (the FULL collapse loop). Bounded;
    /// entries nobody reads are dropped.
    pass_outcomes: Arc<tokio::sync::RwLock<HashMap<String, PassOutcome>>>,
    /// Output keys a FULL loop is currently waiting to read an outcome for.
    ///
    /// The journal is a bounded, process-wide map, so without this the
    /// eviction below could drop the very entry a FULL request was about to
    /// read — reporting a real multi-segment collapse as `passes: 0,
    /// bytes_read: 0` (#2418 review round 22). Eviction skips awaited keys.
    awaited_outcomes: Arc<tokio::sync::RwLock<std::collections::HashSet<String>>>,
    // manifest: Option<Arc<super::SstManifest>>, // Removed - using directory discovery
    /// TD-COMPACT-8 / TD-COMPACT-6 (ADR-076 D1): per-collection
    /// `training_in_flight` guard, shared (same `Arc`) with the `SstEngine`
    /// that owns this `Compaction`. The flush path inserts the collection's
    /// `storage_url` before enqueuing a training compaction; the background
    /// worker removes it after the compaction completes (Ok or Err). This
    /// closes the async gap the inline path did not have: while a training
    /// pass is queued or running, `should_trigger_compaction` skips re-arming
    /// (eliminating the redundant re-training loop). Instances constructed
    /// without `set_training_in_flight` (e.g. the worker's `temp_manager`)
    /// carry a disconnected empty set — correct, since they never arm the guard.
    training_in_flight: Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
    /// TD-DELVEC-2 Step 1: shared per-engine `DeletionVectorStore` linked from
    /// `SstEngine` before `start_workers` so compaction reads live DVs and
    /// evicts retired segments from the engine's in-memory DV store (no stale
    /// orphaned entries after compaction). Falls back to an ad-hoc store when
    /// `Compaction` is constructed standalone in tests.
    #[cfg(feature = "cold-deletion-vectors")]
    deletion_vector_store:
        Option<Arc<crate::storage::engines::sst::deletion_vector_store::DeletionVectorStore>>,
}

impl std::fmt::Debug for Compaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Compaction")
            .field("config", &self.config)
            .field("task_queue", &"<task_queue>")
            .field("task_notify", &"<task_notify>")
            .field(
                "worker_handles",
                &self.worker_handles.lock().map(|h| h.len()).unwrap_or(0),
            )
            .field("shutdown_signal", &self.shutdown_signal)
            .field("stats", &"<stats>")
            .field("active_compactions", &"<active_compactions>")
            .field("atomic_coordinator", &self.atomic_coordinator.is_some())
            .field("unified_reader", &"<unified_reader>")
            .field("sst_compactor", &self.sst_compactor.is_some())
            .field("filesystem_factory", &"<filesystem_factory>")
            .field(
                "spill_scratch_owner",
                &self.spill_scratch_owner.as_ref().map(|owner| owner.path()),
            )
            .finish()
    }
}

/// Decide a compaction output segment's format from its INPUT segments —
/// format-preserving compaction (M1, ADR-049). M1-3: PAX is the only vector
/// write format (the legacy `.sst` streaming write is retired), so `.pax` inputs
/// compact to `.pax` AND legacy `.sst` inputs compact FORWARD to `.pax` (compaction
/// is the migration on-ramp — old segments become PAX at the next merge). Arrow
/// inputs stay Arrow. Mixed inputs consolidate to the richest format present
/// (PAX > Arrow). The flush-side kill-switch / opt-out now select the RawF32
/// quant at flush, so compaction simply follows the resulting PAX inputs.
fn compaction_output_format<P: AsRef<std::path::Path>>(input_files: &[P]) -> BlockFormat {
    if input_files
        .iter()
        .any(|f| f.as_ref().extension().is_some_and(|e| e == "pax"))
    {
        return BlockFormat::PaxBlock;
    }
    if input_files
        .iter()
        .any(|f| f.as_ref().extension().is_some_and(|e| e == "arrow"))
    {
        return BlockFormat::ArrowBlock;
    }
    // M1-3: legacy `.sst` / no-extension inputs compact FORWARD to PAX (the
    // streaming write path is retired; compaction no longer re-emits `.sst`).
    BlockFormat::PaxBlock
}

fn atomic_coordinator_staging(task: &SstCompactionTask) -> Result<StagingConfig> {
    let parent = task.output_file.parent().ok_or_else(|| {
        crate::core::StorageError::SstEngine(
            "local-spill compaction output has no parent".to_string(),
        )
    })?;
    Ok(StagingConfig {
        base_url: parent.to_string_lossy().into_owned(),
        collection_id: None,
        operation_type: TransactionStageType::Compaction,
        skip_uuid_subdir: true,
        ..Default::default()
    })
}

/// How many inputs a follow-up may keep so the chain cannot merge below a
/// pinned live-segment `floor`: merging `g` inputs removes `g - 1` segments,
/// so at most `live - floor + 1`. `None` = do not schedule it — a single-input
/// follow-up is a rewrite, worth running only when it carries the
/// layout/training promotion (TD-COMPACT-15; #2418 review round 11).
fn follow_up_input_cap(
    live: usize,
    floor: usize,
    inputs: usize,
    is_training: bool,
) -> Option<usize> {
    let allowed = live.saturating_sub(floor).saturating_add(1);
    if inputs <= allowed {
        return Some(inputs);
    }
    if allowed < 2 && !is_training {
        return None;
    }
    Some(allowed.max(1))
}

impl Compaction {
    /// Say which engine's log state this compaction reads the catalog through (TD-EMB-4).
    /// `false` when one was set before; that one stays.
    pub fn set_wal_context(
        &self,
        wal_context: std::sync::Arc<crate::storage::persistence::write_ahead_log::WalContext>,
    ) -> bool {
        self.wal_context.set(wal_context).is_ok()
    }

    /// The log state of the engine this compaction belongs to, once it was set.
    fn wal_context(
        &self,
    ) -> Option<&std::sync::Arc<crate::storage::persistence::write_ahead_log::WalContext>> {
        self.wal_context.get()
    }

    /// Filesystem factory as the extracted-port view (TD-DECOMP-82).
    fn filesystem_port(&self) -> std::sync::Arc<dyn proximadb_storage_ports::FilesystemPort> {
        self.filesystem_factory.clone()
    }

    /// Extract collection ID from file paths
    #[allow(dead_code)]
    fn extract_collection_id_from_paths(&self, paths: &[PathBuf]) -> Result<String> {
        if paths.is_empty() {
            return Ok("unknown".to_string());
        }

        // Extract collection ID from path like: /path/to/collection_id/data/level0/file.sst
        if let Some(path) = paths.first()
            && let Some(_parent) = path.parent()
            && let Some(_parent_parent) = _parent.parent()
            && let Some(parent_parent_parent) = _parent_parent.parent()
            && let Some(_collection_id) = parent_parent_parent.file_name()
        {
            return Ok(_collection_id.to_string_lossy().to_string());
        }

        Ok("unknown".to_string())
    }

    /// Create a new compaction manager
    pub async fn new(config: SstConfig) -> Result<Self> {
        Self::with_atomic_coordinator(config, None).await
    }

    /// Create a new compaction manager with atomic coordinator
    pub async fn with_atomic_coordinator(
        config: SstConfig,
        atomic_coordinator: Option<Arc<TransactionCoordinator>>,
    ) -> Result<Self> {
        let spill_scratch_owner = if let Some(compaction_config) = config.compaction_config.as_ref()
            && compaction_config.spill_enabled
        {
            let spill_directory = compaction_config
                .spill_directory
                .as_deref()
                .filter(|path| !path.trim().is_empty())
                .ok_or_else(|| {
                    crate::core::StorageError::SstEngine(
                        "compaction spill is enabled without a local spill_directory".to_string(),
                    )
                })?;
            let owner = crate::storage::engines::sst::compaction_spill::SpillScratchOwner::open(
                Path::new(spill_directory),
            )
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "initialize compaction spill ownership at {spill_directory}: {error}"
                ))
            })?;
            info!(
                path = %owner.path().display(),
                reclaimed_owner_directories = owner.reclaimed_owner_directories(),
                "Compaction local-spill scratch owner initialized"
            );
            Some(owner)
        } else {
            None
        };

        // Create unified reader with filesystem factory
        let filesystem_factory = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(
                crate::storage::persistence::filesystem::FilesystemConfig::default(),
            )
            .await
            .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?,
        );
        // Create unified caching filesystem for compaction
        let base_fs = filesystem_factory.get_filesystem("file://").map_err(|e| {
            crate::core::StorageError::SstEngine(format!("Failed to get base filesystem: {}", e))
        })?;
        let unified_fs = Arc::new(UnifiedCachingFilesystem::new(
            base_fs,
            "compaction".to_string(), // collection_id
            "sst_compaction".to_string(),
        ));
        let unified_reader = Arc::new(UnifiedSstableReader::new(
            filesystem_factory.clone(),
            unified_fs,
            String::from("compaction"),
        ));

        // Initialize zero-copy compactor with proper block size from config
        let sst_compactor = if let Some(ref _coord) = atomic_coordinator {
            // Create MVCC resolver for the compactor
            let mvcc_resolver = Arc::new(MvccResolver::new());
            debug!(
                "🔍 COMPACTION_MANAGER: Creating SstCompactor with block_size_kb: {}",
                config.block_size_kb
            );
            Some(Arc::new(SstCompactor::with_block_size(
                filesystem_factory.clone(),
                Some(mvcc_resolver),
                config.block_size_kb,
            )))
        } else {
            // No atomic coordinator, create compactor without MVCC resolver
            debug!(
                "🔍 COMPACTION_MANAGER: Creating SstCompactor with block_size_kb: {}",
                config.block_size_kb
            );
            Some(Arc::new(SstCompactor::with_block_size(
                filesystem_factory.clone(),
                None,
                config.block_size_kb,
            )))
        };

        // Initialize new compaction orchestrator with SST-specific configuration
        let compaction_config = CompactionConfig {
            level0_threshold: config.compaction_threshold as usize,
            level_threshold: (config.compaction_threshold * 2) as usize,
            max_level: config.level_count as u32,
            max_concurrent_per_collection: 1,
            global_max_concurrent: 4,
            operation_timeout: std::time::Duration::from_secs(3600),
            queue_aware_compaction: true,
            max_queue_wait: std::time::Duration::from_secs(60),
            urgency_threshold: 0.8,
        };

        let orchestrator = Some(Arc::new(CompactionOrchestrator::new(
            filesystem_factory.clone(),
            compaction_config,
        )));

        Ok(Self {
            config,
            wal_context: std::sync::OnceLock::new(),
            task_queue: Arc::new(Mutex::new(VecDeque::new())),
            task_notify: Arc::new(Notify::new()),
            worker_handles: std::sync::Mutex::new(Vec::new()),
            shutdown_signal: Arc::new(AtomicBool::new(false)),
            stats: Arc::new(RwLock::new(SstCompactionStats::default())),
            active_compactions: Arc::new(RwLock::new(HashMap::new())),
            atomic_coordinator,
            pass_outcomes: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            awaited_outcomes: Arc::new(tokio::sync::RwLock::new(std::collections::HashSet::new())),
            unified_reader,
            sst_compactor,
            filesystem_factory,
            spill_scratch_owner,
            compaction_orchestrator: orchestrator,
            // TD-COMPACT-6 D1: disconnected empty set until
            // `set_training_in_flight` links this instance to the owning
            // `SstEngine`'s guard (done in core.rs before `start_workers`).
            training_in_flight: Arc::new(std::sync::Mutex::new(std::collections::HashSet::new())),
            #[cfg(feature = "cold-deletion-vectors")]
            deletion_vector_store: None,
        })
    }

    /// TD-DELVEC-2 Step 1: share the owning `SstEngine`'s `DeletionVectorStore`
    /// with this `Compaction` manager so input retirement evicts compacted-away
    /// segments from the live in-memory DV store (preventing orphaned entries).
    #[cfg(feature = "cold-deletion-vectors")]
    pub fn set_deletion_vector_store(
        &mut self,
        store: Arc<crate::storage::engines::sst::deletion_vector_store::DeletionVectorStore>,
    ) {
        self.deletion_vector_store = Some(store);
    }

    /// Return the linked per-engine `DeletionVectorStore`, or construct a
    /// standalone disk-backed store for unlinked test instances.
    #[cfg(feature = "cold-deletion-vectors")]
    fn dv_store(
        &self,
    ) -> Arc<crate::storage::engines::sst::deletion_vector_store::DeletionVectorStore> {
        self.deletion_vector_store.clone().unwrap_or_else(|| {
            Arc::new(
                crate::storage::engines::sst::deletion_vector_store::DeletionVectorStore::new(
                    self.filesystem_factory.clone(),
                ),
            )
        })
    }

    /// TD-COMPACT-6 (ADR-076 D1): link this `Compaction` to the owning
    /// `SstEngine`'s `training_in_flight` guard by sharing the same `Arc`.
    /// Called once, in core.rs, after construction and before
    /// `start_workers` (so the workers clone the linked handle). Instances
    /// that never call this (e.g. the worker's own `temp_manager`) keep a
    /// private empty set — harmless, since they never arm the guard.
    pub fn set_training_in_flight(
        &mut self,
        guard: Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
    ) {
        self.training_in_flight = guard;
    }

    /// TD-COMPACT-8: is a training compaction in-flight for this collection?
    /// Read by `SstEngine::should_trigger_compaction` (via
    /// `compaction_manager()`) to skip re-arming the TD-COMPACT-5 training
    /// arm while a training pass is queued or running.
    pub fn training_in_flight_for(&self, storage_url: &str) -> bool {
        self.training_in_flight
            .lock()
            .is_ok_and(|guard| guard.contains(storage_url))
    }

    /// TD-COMPACT-8: mark a training compaction in-flight for a collection
    /// (insert before enqueuing). Called by the flush path.
    pub fn mark_training_in_flight(&self, storage_url: &str) {
        if let Ok(mut guard) = self.training_in_flight.lock() {
            guard.insert(storage_url.to_string());
        }
    }

    // TD-COLLNAME-1 review round 2 (F2): the former bare-key precision mirror
    // (`collection_to_table_identifier` + `resolve_precision_hint` + the
    // per-instance/global resolver plumbing) is retired. It had no production
    // callers and resolved the DEFAULT tenant's same-named entry once every
    // entry moved under its tenant key. Admitted flush/compaction work carries
    // the precision from the tenant-resolved collection config
    // (`precision_hint` parameter, stamped in sst/trait_impl.rs and flush/mod.rs).

    // Quantization sorting now handled by unified compute module
    pub async fn with_quantization_sorting(mut self) -> Result<Self> {
        // PQ-based sorting is now integrated directly into the compactor
        // using the unified quantization engine
        if let Some(ref mut _compactor) = self.sst_compactor {
            // Create unified quantization engine for PQ-based sorting
            let distance_compute =
                Arc::new(proximadb_distance_kernel::engine::UnifiedDistanceCompute::default());
            let codebook_store = Arc::new(
                crate::compute::quantization::quantization_engine::InMemoryCodebookStore::new(),
            );
            let unified_engine = Arc::new(
                crate::compute::quantization::quantization_engine::UnifiedQuantizationEngine::new(
                    distance_compute,
                    codebook_store,
                ),
            );
            // Create distance compute engine
            let distance_compute = Arc::new(
                proximadb_distance_kernel::engine::UnifiedDistanceCompute::new(
                    proximadb_distance_kernel::engine::DistanceMetric::Cosine,
                ),
            );
            // Create quantization config
            let quant_config =
                crate::compute::quantization::storage_engine::StorageQuantizationConfig::default();
            let quantization_engine = Arc::new(
                crate::compute::quantization::storage_engine::StorageQuantizationEngine::new(
                    unified_engine,
                    distance_compute,
                    quant_config,
                ),
            );

            let new_compactor = Arc::new(
                SstCompactor::with_block_size(
                    self.filesystem_factory.clone(),
                    self.atomic_coordinator
                        .as_ref()
                        .map(|_coord| Arc::new(MvccResolver::new())),
                    self.config.block_size_kb,
                )
                .with_pq_sorting(quantization_engine),
            );

            self.sst_compactor = Some(new_compactor);

            info!(
                "🎯 Compaction configured with PQ-based similarity sorting for better compression"
            );
        } else {
            warn!("⚠️ Cannot enable PQ sorting: no SST compactor available");
        }

        Ok(self)
    }

    /// ADR-100 D3: the owner of a queued task's provider requests. The owner in
    /// scope at enqueue wins, never a catalog read. A task queued without one
    /// (boot, recovery, an unscoped caller) takes its collection's owner from
    /// the catalog, by id; a collection nobody owns stays ownerless.
    async fn task_owner(
        &self,
        task: &SstCompactionTask,
        captured: Option<String>,
    ) -> Option<String> {
        use crate::observability::io_trace::normalize_owner;
        match captured {
            Some(tenant) if normalize_owner(Some(tenant.as_str()), None).is_some() => Some(tenant),
            _ => match self.wal_context() {
                Some(context) => {
                    context
                        .collection_owner_by_id(&task.collection_object_id.to_string())
                        .await
                }
                None => None,
            },
        }
    }

    /// Start background compaction workers. Takes `self: &Arc<Self>` so each
    /// worker can hold an `Arc<Compaction>` clone and call `perform_compaction`
    /// on THIS persistent instance — reusing its warmed reader/compactor/factory
    /// instead of constructing a cold `temp_manager` per task (which hung on the
    /// read path). Callers must wrap the `Compaction` in `Arc` before starting.
    pub async fn start_workers(self: &Arc<Self>, worker_count: usize) -> Result<()> {
        info!("Starting {} compaction workers", worker_count);

        for worker_id in 0..worker_count {
            let task_queue = Arc::clone(&self.task_queue);
            let task_notify = Arc::clone(&self.task_notify);
            let shutdown_signal = Arc::clone(&self.shutdown_signal);
            let stats = Arc::clone(&self.stats);
            let active_compactions = Arc::clone(&self.active_compactions);
            // TD-COMPACT-6 D1: each worker reuses this persistent Compaction
            // (shared Arc) — no per-task temp_manager construction.
            let compaction = Arc::clone(self);
            let training_in_flight = Arc::clone(&self.training_in_flight);

            let handle = tokio::spawn(async move {
                Self::worker_loop(
                    worker_id,
                    task_queue,
                    task_notify,
                    shutdown_signal,
                    stats,
                    active_compactions,
                    compaction,
                    training_in_flight,
                )
                .await;
            });

            if let Ok(mut handles) = self.worker_handles.lock() {
                handles.push(handle);
            }
        }

        Ok(())
    }

    /// Stop all compaction workers gracefully
    pub async fn stop(&self) -> Result<()> {
        info!("Stopping compaction manager");

        self.shutdown_signal.store(true, Ordering::SeqCst);
        self.task_notify.notify_waiters();

        // Wait for all workers to finish (take the handles out before awaiting
        // so the lock is not held across the await).
        let handles: Vec<JoinHandle<()>> = if let Ok(mut h) = self.worker_handles.lock() {
            std::mem::take(&mut *h)
        } else {
            Vec::new()
        };
        for handle in handles {
            if let Err(e) = handle.await {
                warn!("Compaction worker failed to shutdown cleanly: {}", e);
            }
        }

        // Complete any remaining compactions
        let remaining_tasks = {
            let queue = self.task_queue.lock().await;
            queue.len()
        };

        if remaining_tasks > 0 {
            warn!(
                "Compaction manager stopped with {} pending tasks",
                remaining_tasks
            );
        }

        info!("Compaction manager stopped successfully");
        Ok(())
    }

    /// Schedule a compaction task
    pub async fn schedule_compaction(&self, task: SstCompactionTask) -> Result<bool> {
        debug!(
            "Scheduling compaction for level {} with {} input files",
            task.level,
            task.input_files.len()
        );

        // The output file path is the unique key for active compactions —
        // prevents two compactions writing to the same output file.
        let compaction_key = task.output_file.to_string_lossy().to_string();

        // TD-COMPACT-6 (ADR-076 D1) RACE FIX: do the dedup check AND the
        // active-compaction insert under ONE write lock, at enqueue time
        // (not worker time). The previous code took a read lock for the
        // check and deferred the insert to the worker (~:830) in a separate
        // critical section, so two rapid `schedule_compaction` calls for the
        // same output could both pass the read check before either worker
        // inserted — double-enqueue to the same output. Marking active here,
        // atomically with the dedup, closes that TOCTOU. The worker only
        // removes the entry after completion.
        //
        // TD-TIER-1 SC5 (WAL-recovery residual): a declined enqueue first
        // offers its explicit tier to the queued task that owns the work (see
        // `adopt_incoming_tier_on_queued_owner`) so the collection's current
        // intent is not stranded on an untiered dedup winner.
        {
            let mut active = self.active_compactions.write().await;
            if active.contains_key(&compaction_key) {
                debug!(
                    "Skipping compaction - already active for output file {}",
                    compaction_key
                );
                drop(active);
                self.adopt_incoming_tier_on_queued_owner(&task).await;
                return Ok(false);
            }
            if active.values().any(|active_task| {
                active_task
                    .input_files
                    .iter()
                    .any(|input| task.input_files.contains(input))
            }) {
                debug!(
                    collection_object_id = task.collection_object_id,
                    "Skipping compaction - an input file is already owned by another morsel"
                );
                drop(active);
                self.adopt_incoming_tier_on_queued_owner(&task).await;
                return Ok(false);
            }
            active.insert(compaction_key, task.clone());
        }

        let mut queue = self.task_queue.lock().await;

        // Insert task in priority order
        let insert_pos = queue
            .iter()
            .position(|existing_task| existing_task.task.priority < task.priority)
            .unwrap_or(queue.len()); // Insert at end if no lower priority task found

        queue.insert(
            insert_pos,
            QueuedCompaction {
                task,
                tenant_id: crate::observability::io_trace::current_tenant(),
            },
        );
        crate::metrics::operational_metrics::COMPACTION_QUEUE_DEPTH.inc();
        drop(queue);
        self.task_notify.notify_one();

        debug!(
            "Compaction task queued (position: {}, queue size: {})",
            insert_pos,
            self.task_queue.lock().await.len()
        );

        Ok(true)
    }

    /// TD-TIER-1 SC5 (WAL-recovery residual): an enqueue declined by the dedup
    /// (same output file, or an input file owned by another morsel) must not
    /// strand the collection's CURRENT tier intent on the task that owns the
    /// work — the original case is an untiered recovery-enqueued winner whose
    /// long-lived output would publish at the account default. While the owner
    /// is still QUEUED it adopts the incoming task's explicit tier: the output
    /// PUT has not happened, so the latest collection intent wins (this also
    /// lets an operator tier change reach a queued-but-unstarted compaction).
    /// A task already popped by a worker is in flight and keeps its tier — a
    /// change applies from the next enqueue — and an incoming `None` (e.g. a
    /// recovery flush whose collection record did not resolve) never erases a
    /// resolved tier.
    ///
    /// The queue lock makes the adoption atomic with the worker's pop. No lock
    /// nesting anywhere on this path (the enqueue's active-map guard is always
    /// dropped before the queue lock is taken, and the active-map refresh here
    /// is a best-effort `try_write` that never blocks).
    async fn adopt_incoming_tier_on_queued_owner(&self, incoming: &SstCompactionTask) {
        let Some(incoming_tier) = incoming.access_tier else {
            return;
        };
        // TD-TIER-1 SC5 (level-aware tiering review M2): adoption must never
        // move a tier BETWEEN output levels. A full pass pairs ACROSS levels
        // while its own output is always L1, so a full-vs-background race can
        // pair owners of different levels; under a `tier_by_level:` policy
        // their correct tiers differ, and an unconditional adopt would
        // publish the wrong one. Gate on the output levels (from the `L{n}_`
        // filenames; non-level names parse as 0 and adopt as before — the
        // flat-tier semantics #2404 pinned, where every task of a collection
        // carried the same value).
        let incoming_level = output_level_of(&incoming.output_file);
        let mut adopted_output_keys: Vec<String> = Vec::new();
        {
            let mut queue = self.task_queue.lock().await;
            for QueuedCompaction { task: queued, .. } in queue.iter_mut() {
                let same_output = queued.output_file == incoming.output_file;
                let shares_input = queued
                    .input_files
                    .iter()
                    .any(|input| incoming.input_files.contains(input));
                let same_level = output_level_of(&queued.output_file) == incoming_level;
                if (same_output || shares_input)
                    && same_level
                    && queued.access_tier != Some(incoming_tier)
                {
                    queued.access_tier = Some(incoming_tier);
                    if same_output {
                        adopted_output_keys.push(queued.output_file.to_string_lossy().to_string());
                    }
                }
            }
        }
        // Keep the dedup snapshot consistent with the adopted tier. The
        // snapshot's tier is never read for the publish (the worker uses the
        // popped task); this is bookkeeping only.
        if !adopted_output_keys.is_empty()
            && let Ok(mut active) = self.active_compactions.try_write()
        {
            for key in adopted_output_keys {
                if let Some(active_task) = active.get_mut(&key) {
                    active_task.access_tier = Some(incoming_tier);
                }
            }
        }
    }

    /// TD-TIER-1 SC5 (level-aware tiering, default-OFF): parse the
    /// `tier_by_level:` collection tag — a comma list of tiers indexed by
    /// compaction OUTPUT level (`tier_by_level:hot,cool` ⇒ every L1 output
    /// Hot, L2+ Cool; the list clamps to its last entry). L0/flush output is
    /// untouched: staging stays at the account default (minimum-duration
    /// trap, SC5 review S1), and this policy only ever meets compaction
    /// outputs (always ≥ L1). With the tag absent, the collection's flat
    /// `default_access_tier` semantics are exactly today's behavior.
    /// An unparseable or empty entry refuses the WHOLE policy with a warn —
    /// a misspelt tier must never silently become the account default.
    fn level_tier_policy(
        tags: &[String],
    ) -> Option<Vec<proximadb_storage_filesystem_types::ObjectAccessTier>> {
        // Last match wins — the same convention as every other multi-valued
        // collection tag (compaction_override.rs), not first-wins.
        let raw = tags
            .iter()
            .filter_map(|t| t.strip_prefix("tier_by_level:"))
            .next_back()?;
        let mut tiers = Vec::new();
        for entry in raw.split(',') {
            let parsed =
                crate::services::collection::storage_class::parse_access_tier(entry.trim());
            let canonical = parsed.and_then(|proto| {
                crate::services::collection::storage_class::validate_access_tier_raw(Some(
                    proto as i32,
                ))
            });
            match canonical {
                Ok(Some(tier)) => tiers.push(tier),
                Ok(None) | Err(_) => {
                    tracing::warn!(
                        tier_list = %raw,
                        "TD-TIER-1 SC5: refusing tier_by_level policy — every entry \
                         must name a tier (hot|cool|cold); falling back to the \
                         collection's flat default_access_tier"
                    );
                    return None;
                }
            }
        }
        (!tiers.is_empty()).then_some(tiers)
    }

    /// The tier a compaction OUTPUT carries: the level policy's entry for the
    /// output level (clamping past the list), else the collection's flat tier.
    fn effective_output_tier(
        collection_tier: Option<proximadb_storage_filesystem_types::ObjectAccessTier>,
        policy: Option<&[proximadb_storage_filesystem_types::ObjectAccessTier]>,
        output_level: u32,
    ) -> Option<proximadb_storage_filesystem_types::ObjectAccessTier> {
        match policy {
            Some(tiers) => tiers
                .get(output_level.saturating_sub(1) as usize)
                .copied()
                .or_else(|| tiers.last().copied()),
            None => collection_tier,
        }
    }

    /// Resolve the tier for a built task from its output filename's `L{n}_`
    /// level (the sanctioned `FilenameCodec` inverse — the level lives only
    /// in the filename; `SstCompactionTask.level` is the SOURCE level).
    fn resolve_task_output_tier(
        task: &SstCompactionTask,
        collection_tier: Option<proximadb_storage_filesystem_types::ObjectAccessTier>,
        tags: &[String],
    ) -> Option<proximadb_storage_filesystem_types::ObjectAccessTier> {
        let filename = task
            .output_file
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let output_level = crate::storage::common::compaction_orchestrator::FilenameCodec::new()
            .parse_level(&filename);
        Self::effective_output_tier(
            collection_tier,
            Self::level_tier_policy(tags).as_deref(),
            output_level,
        )
    }

    /// TD-COMPACT-6 (ADR-076 D1): the production flush-path compaction trigger.
    /// Builds the task if a collection has due compaction (L0 ≥ threshold or an
    /// untrained large L0), then **enqueues** it to the background worker pool —
    /// flush returns immediately (~1s after the L0 write, not ~35s blocked on
    /// the re-cluster). This is the producer half of the producer/consumer
    /// rate-control loop; the consumer half is the L0 admission watermarks
    /// (TD-COMPACT-7) at the flush boundary.
    ///
    /// Returns whether a task was enqueued (`false` = nothing was due).
    /// Dedup is `schedule_compaction`'s active-compaction guard (output-file
    /// keyed); the per-collection `training_in_flight` guard (set by the flush
    /// caller) prevents `should_trigger_compaction` from re-arming the training
    /// arm while a pass is queued/running. The worker clears
    /// `training_in_flight` after completion (collection dir derived from
    /// `task.output_file.parent()`).
    ///
    /// The caller treats errors as best-effort — an enqueue failure must never
    /// fail the flush that armed it. Tests that need the merge complete before
    /// asserting use `await_compaction_quiescence`.
    pub async fn enqueue_due_compaction(
        &self,
        collection_object_id: crate::core::stable_id::CollectionObjectId,
        collection_identity: crate::core::stable_id::CollectionIdentity,
        collection_dir: &Path,
        l0_threshold: usize,
        precision_hint: Option<proximadb_records::EmbeddingScalarType>,
        rg_layout: Option<bool>,
        vector_quant: Option<proximadb_block_format::VectorQuant>,
        distance_metric: Option<proximadb_distance_kernel::engine::DistanceMetric>,
        access_tier: Option<proximadb_storage_filesystem_types::ObjectAccessTier>,
        collection_tags: &[String],
    ) -> Result<bool> {
        let Some(mut task) = self
            .check_compaction_needed(
                collection_object_id,
                collection_dir,
                Some(l0_threshold),
                precision_hint,
            )
            .await?
        else {
            return Ok(false);
        };
        task.rg_layout = rg_layout;
        task.vector_quant = vector_quant;
        task.distance_metric = distance_metric;
        // TD-TIER-1 SC5: a `tier_by_level:` tag re-resolves the output tier by
        // the task's OUTPUT level; without it the collection's flat tier is
        // exactly today's behavior.
        task.access_tier = Self::resolve_task_output_tier(&task, access_tier, collection_tags);
        task.collection_identity = collection_identity;
        // TD-COMPACT-6 D1: the worker clears the shared training_in_flight guard
        // for this collection on completion. It derives the collection dir from
        // `task.output_file.parent()` (the output is always generated under the
        // collection dir — see `generate_output_file_path`), so no separate
        // field is needed on the task.
        self.schedule_compaction(task).await
    }

    /// Take (and remove) the recorded outcome of the morsel that wrote
    /// `output_key`, if any.
    pub async fn take_pass_outcome(&self, output_key: &str) -> Option<PassOutcome> {
        self.pass_outcomes.write().await.remove(output_key)
    }

    /// Collapse the collection toward `full_target_segments` — the
    /// per-request target or the config default — with the SMALLEST-FIRST
    /// greedy grouping (TD-COMPACT-15: ~3.6x less write amplification than
    /// largest-first; each pass merges the smallest viable group, capped at
    /// `live - target + 1` inputs so it can never overshoot below the
    /// target), looping passes until the target is reached or a stop
    /// condition fires.
    #[allow(clippy::too_many_arguments)]
    pub async fn compact_collection_full(
        &self,
        collection_object_id: crate::core::stable_id::CollectionObjectId,
        collection_dir: &Path,
        precision_hint: Option<proximadb_records::EmbeddingScalarType>,
        rg_layout: Option<bool>,
        vector_quant: Option<proximadb_block_format::VectorQuant>,
        distance_metric: Option<proximadb_distance_kernel::engine::DistanceMetric>,
        access_tier: Option<proximadb_storage_filesystem_types::ObjectAccessTier>,
        timeout: std::time::Duration,
        collection_tags: &[String],
        target_override: Option<usize>,
    ) -> Result<FullCompactionSummary> {
        use crate::storage::common::compaction_memory::current_compaction_input_budget;
        use crate::storage::common::compaction_utils::CompactionFileDiscovery;

        let started = std::time::Instant::now();
        let cfg = self.config.compaction_config.clone().unwrap_or_default();
        // Per-request override (TD-COMPACT-15 Experiment 3). Rejected, not
        // clamped, at 0: both API surfaces refuse it, and silently turning an
        // internal caller's Some(0) into a successful collapse to 1 is the
        // knob-silently-rewritten class those surfaces exist to prevent
        // (#2418 review round 9).
        if target_override == Some(0) {
            return Err(crate::core::StorageError::SstEngine(
                "target_segments must be >= 1 (got 0)".to_string(),
            ));
        }
        let target = target_override.unwrap_or(cfg.full_target_segments.max(1));
        // Any resolved target > 1 — per-request OR config-level — bounds the
        // follow-up chain. Round 9 exempted config targets because the old
        // SUPPRESSION dropped the training promotion; the floor keeps it (as
        // a single-input rewrite), so the exemption only let a configured
        // full_target_segments = 2 be merged down to 1 behind the operator's
        // back (#2418 review round 13).
        let min_live_segments = (target > 1).then_some(target);
        let max_passes = cfg.full_max_passes.max(1);
        let deadline = started + timeout;
        let (mut total_bytes_read, mut total_bytes_written) = (0u64, 0u64);

        let collection_path = collection_dir.to_string_lossy().to_string();
        let collection_id_text = collection_object_id.to_string();
        let discovery = CompactionFileDiscovery::new(self.filesystem_factory.clone());

        let mut segments_before: Option<usize> = None;
        // ROUNDS bound the loop; PASSES are the measured provenance (observed
        // completions only). Round 20 counted a journal MISS as a pass, but
        // the journal is a shared 64-entry map that evicts an arbitrary key
        // and the pass's OWN follow-up can evict its entry before quiescence
        // returns — so `passes` (and the completed/at_target metric label
        // derived from it) over-reported real merges. A miss is now neither:
        // it does not inflate the provenance and it does not stall the loop
        // (#2418 review round 21).
        let mut rounds = 0usize;
        let mut passes = 0usize;
        // Contention only: three consecutive rounds where a background
        // morsel owned one of our inputs. (Round 21: the journal-miss and
        // live-count paths no longer feed this, so "no_progress" is not a
        // reachable stop reason — the metric doc says so.)
        let mut contended_rounds = 0usize;
        // Passes that ran but whose journal entry was gone before we read it.
        let mut unobserved_passes = 0usize;
        // #2418 review rounds 17+20 on progress detection: a journal miss
        // after quiescence is an EVICTION artifact (the journal is bounded at
        // 64 and shared process-wide) — the pass ran, so it counts. Round 17
        // also broke on a flat LIVE COUNT, but a flat count with passes
        // completing means concurrent ingest is offsetting the merges — the
        // collapse is working and should continue to max_passes/deadline, not
        // stop early with a false no_progress (and that same break shadowed
        // the schedule-time "contended" reason). So: completions (journal or
        // eviction-inferred) reset the contention counter, and only the
        // schedule-false branch produces "contended".
        let stop_reason = loop {
            let files = discovery
                .discover_compactable_files(
                    &collection_id_text,
                    &collection_path,
                    "pax",
                    CompactionEngineType::SST,
                )
                .await
                .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;
            let mut pair: Vec<(String, u64, u32)> = files
                .compactable_files
                .values()
                .flatten()
                .map(|f| (f.path.clone(), f.size_bytes, f.level))
                .collect();
            let pending: usize = files.pending_files.values().map(Vec::len).sum();
            let live = pair.len();
            if segments_before.is_none() {
                segments_before = Some(live + pending);
            }
            if live <= target {
                // At target, but AXIS-pending segments would push past it once
                // their rebuild publishes: report why the count can still move.
                if pending > 0 && live + pending > target {
                    break Some("axis_pending");
                }
                break None;
            }
            if rounds >= max_passes {
                break Some("max_passes");
            }
            if std::time::Instant::now() >= deadline {
                break Some("deadline");
            }
            // TD-COMPACT-15 smallest-first: each pass merges the SMALLEST viable
            // group (3.6× less write amplification than largest-first; the
            // admission budget is never the bottleneck because the smallest
            // always fits; outputs cascade upward naturally).
            pair.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let budget = current_compaction_input_budget(&cfg);
            // saturating: config validation rejects only 0, so a huge stated
            // value must not overflow (debug panic, mandate #4; release wrap
            // to a tiny target).
            let target_file_size = cfg
                .consolidate_target_file_size_mb_or_default()
                .max(1)
                .saturating_mul(1_048_576);
            // TD-COMPACT-15 greedy smallest-first: accumulate segments from
            // the ascending-sorted list until the combined size reaches the
            // target file size (producing uniform segments) or the
            // admission budget is hit. At least 2 segments are needed.
            // The count target CAPS the group: merging g inputs leaves
            // live - g + 1 segments, so taking more than live - target + 1
            // inputs would overshoot BELOW the requested count (more write
            // amplification than the operator asked for). With target=1 the
            // cap is the whole list — the S=1 collapse behavior.
            // `pair` was only re-sorted since the loop-top `live`, never
            // filtered — same count, named once instead of shadowed so the
            // cap math visibly uses the same figure as the loop-target
            // check above (#2418 review round 18).
            let max_group_inputs = live.saturating_sub(target).saturating_add(1);
            let mut group: Vec<(String, u64, u32)> = Vec::new();
            let mut group_bytes: u64 = 0;
            for seg in &pair {
                if group.len() >= max_group_inputs {
                    break;
                }
                let would_exceed = group_bytes + seg.1 > budget.max_input_bytes
                    && !group.is_empty()
                    && !cfg.spill_enabled;
                if would_exceed {
                    break;
                }
                group.push(seg.clone());
                group_bytes += seg.1;
                if group_bytes >= target_file_size {
                    break;
                }
            }
            let pair: Vec<(String, u64, u32)> = if group.len() >= 2 {
                group
            } else if pair.len() >= 2
                && (pair[0].1 + pair[1].1 <= budget.max_input_bytes || cfg.spill_enabled)
            {
                // The greedy group didn't accumulate (the target size is
                // below one segment); take the two smallest IF they fit.
                pair[..2].to_vec()
            } else {
                return Err(crate::core::StorageError::SstEngine(format!(
                    "FULL compaction stalled: no segment group fits the \
                     compaction input budget ({} bytes) and local-spill is \
                     disabled; raise [storage.compaction_config] memory \
                     budget/ceiling or set spill_enabled = true",
                    budget.max_input_bytes
                )));
            };
            let pair_bytes: u64 = pair.iter().map(|(_, size, _)| *size).sum();
            let source_level = pair.iter().map(|(_, _, level)| *level).min().unwrap_or(1);
            let input_files: Vec<PathBuf> = pair
                .iter()
                .map(|(path, _, _)| PathBuf::from(path))
                .collect();
            let output_file = self.generate_output_file_path(
                collection_object_id,
                collection_dir,
                // The level lives only in the `L{n}_` filename; L1 outputs
                // re-pair on the next pass, and re-min with a fresh L0.
                1,
                compaction_output_format(&input_files),
            );
            let task = SstCompactionTask {
                collection_object_id,
                collection_identity: crate::core::stable_id::CollectionIdentity::default(),
                // min input level keeps the training follow-up threshold
                // armed when a pair spans L0.
                level: source_level as u8,
                input_files,
                input_bytes: pair_bytes,
                output_file: output_file.clone(),
                priority: CompactionPriority::High,
                block_size_kb: None,
                compression_config: None,
                // The collection intent MUST ride the task (the config-free
                // task RaBitQ drift bug; see `inherit_collection_intent`).
                precision_hint,
                rg_layout,
                vector_quant,
                distance_metric,
                // TD-TIER-1 SC5: full passes publish L1 outputs by design
                // (re-pairing; see the filename comment above), so a
                // `tier_by_level:` policy always resolves its first entry
                // here; without the tag this is exactly the flat tier.
                access_tier: Self::effective_output_tier(
                    access_tier,
                    Self::level_tier_policy(collection_tags).as_deref(),
                    1,
                ),
                // Bounds the follow-up chain to the per-request stop point.
                min_live_segments,
            };
            let output_key = task.output_file.to_string_lossy().to_string();
            rounds += 1;
            // Registered AFTER the schedule succeeds: on a declined morsel
            // (`Ok(false)`) or a schedule error (`?`), nothing is awaited, and
            // inserting before either path leaked the key into this
            // process-lifetime set forever — one leaked path string per
            // contended round on a server running periodic FULL alongside
            // background compaction (#2418 review round 23). Until the insert,
            // a >64-in-flight eviction could still drop this outcome — the
            // `unobserved_passes` figure reports that honestly if it happens.
            if !self.schedule_compaction(task).await? {
                // A background morsel owns one of our inputs. It is also
                // reducing the segment count; let it finish instead of
                // fighting it.
                contended_rounds += 1;
                if contended_rounds >= 3 {
                    break Some("contended");
                }
                continue;
            }
            self.awaited_outcomes
                .write()
                .await
                .insert(output_key.clone());
            // The REQUEST deadline bounds the total; each pass waits at most
            // what remains of it (full_timeout_ms is not per-pass).
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if !self.await_compaction_quiescence(remaining).await {
                self.awaited_outcomes.write().await.remove(&output_key);
                return Err(crate::core::StorageError::SstEngine(format!(
                    "FULL compaction for {collection_object_id} did not quiesce within the \
                     request deadline ({}ms remaining); a pass may still be in flight",
                    remaining.as_millis()
                )));
            }
            let taken = self.take_pass_outcome(&output_key).await;
            self.awaited_outcomes.write().await.remove(&output_key);
            match taken {
                Some(PassOutcome::Completed {
                    bytes_read,
                    bytes_written,
                }) => {
                    passes += 1;
                    total_bytes_read += bytes_read;
                    total_bytes_written += bytes_written;
                    contended_rounds = 0;
                    // The worker's follow-up chain may have merged more; the
                    // next discovery reflects it.
                }
                Some(PassOutcome::Declined(label)) => {
                    return Err(crate::core::StorageError::SstEngine(format!(
                        "FULL compaction pass declined ({label}); typical causes: \
                         spill_base_quant_unsupported (an SQ8 base has no spill form) or \
                         spill_inputs_not_exact (a RawF32 base paired with a lossy input); \
                         see proximadb_compaction_declined_total"
                    )));
                }
                Some(PassOutcome::Failed(message)) => {
                    return Err(crate::core::StorageError::SstEngine(format!(
                        "FULL compaction pass failed: {message}"
                    )));
                }
                None => {
                    // The journal entry was evicted. Eviction now skips
                    // awaited keys, so this is reachable only when >64 FULL
                    // requests are in flight at once. The pass was scheduled
                    // and the system quiesced, so it is NOT stagnation; it was
                    // never OBSERVED, so it must not inflate `passes` either
                    // (`rounds` bounds the loop, the deadline still applies).
                    // It IS counted here so the summary can say its pass and
                    // byte figures are incomplete rather than present a
                    // silent zero as fact (#2418 review round 22).
                    unobserved_passes += 1;
                    contended_rounds = 0;
                }
            }
        };
        let files = discovery
            .discover_compactable_files(
                &collection_id_text,
                &collection_path,
                "pax",
                CompactionEngineType::SST,
            )
            .await
            .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;
        let after: usize = files.total_files;
        Ok(FullCompactionSummary {
            segments_before: segments_before.unwrap_or(after),
            segments_after: after,
            // The same expression the loop's `live` uses, so the reported
            // population and the one the target compared against cannot drift.
            segments_compactable_after: files.compactable_files.values().flatten().count(),
            passes_executed: passes,
            reached_target: after <= target,
            stop_reason,
            pending_files: files.pending_files.values().map(Vec::len).sum(),
            bytes_read: total_bytes_read,
            bytes_written: total_bytes_written,
            duration_ms: started.elapsed().as_millis() as u64,
            unobserved_passes,
        })
    }

    /// Narrow a follow-up to ONE untrained input worth promoting (the
    /// TD-COMPACT-5 header check and size floor the flush trigger uses), with
    /// `input_bytes` set to that file's real size. Returns false when no input
    /// qualifies — a single-input rewrite of anything else changes nothing.
    /// Needs only per-file reads, so it also serves the path where the
    /// directory LIST failed.
    pub(crate) async fn narrow_to_promotion_candidate(
        &self,
        follow_up: &mut SstCompactionTask,
    ) -> bool {
        let min_bytes = super::flush::training_compaction_min_bytes();
        let mut errored = false;
        // SMALLEST qualifying input, not the first. `input_files` arrives in
        // task order, which `bound_follow_up_to_floor` establishes is
        // timestamp order (oldest first) — and in an LSM the oldest segments
        // have absorbed the most merges, so they are the LARGEST. Taking the
        // first therefore rewrote the biggest candidate, maximising write
        // amplification for a rewrite whose only purpose is to attach a
        // training header; it was the same inversion round 21 fixed for the
        // multi-input path, left in place on this one (#2418 review round 22).
        let mut best: Option<(std::path::PathBuf, u64)> = None;
        for path in &follow_up.input_files {
            let url = path.to_string_lossy();
            match super::flush::untrained_segment_size_on(
                &self.filesystem_factory,
                &url,
                None,
                min_bytes,
            )
            .await
            {
                Ok(Some(size)) => {
                    // Tie-break on path so the choice is deterministic.
                    let better = match &best {
                        Some((best_path, best_size)) => {
                            (size, path.as_path()) < (*best_size, best_path.as_path())
                        }
                        None => true,
                    };
                    if better {
                        best = Some((path.clone(), size));
                    }
                }
                Ok(None) => {}
                // Loud: silently skipping left the caller's "skipped: at the
                // floor" debug! naming the floor as the cause when the real
                // cause was a transient object-store error — the exact
                // misdiagnosis the training-regression fights relied on
                // (#2418 review round 18).
                Err(error) => {
                    errored = true;
                    warn!(
                        segment = %url,
                        "promotion-candidate header check failed: {error}"
                    );
                }
            }
        }
        if let Some((chosen, size)) = best {
            follow_up.input_files = vec![chosen];
            follow_up.input_bytes = size;
            return true;
        }
        if errored {
            warn!("no promotion candidate readable; not narrowing the follow-up");
        }
        false
    }

    /// Bound a follow-up so the chain can never merge below a pinned
    /// live-segment `floor` (TD-COMPACT-15; #2418 review round 11).
    ///
    /// Merging `g` inputs removes `g - 1` live segments, so with `live`
    /// segments a follow-up may take at most `live - floor + 1` inputs. Over
    /// that, the inputs are trimmed (and `input_bytes` recomputed from the
    /// same discovery the FULL loop uses). A follow-up trimmed to ONE input is
    /// a rewrite, which is only worth running when it carries the
    /// layout/training promotion (`is_training`) — that is the case the
    /// previous suppression wrongly dropped. Returns whether to schedule it.
    pub(crate) async fn bound_follow_up_to_floor(
        &self,
        follow_up: &mut SstCompactionTask,
        collection_dir: &Path,
        floor: usize,
        is_training: bool,
    ) -> Result<bool> {
        use crate::storage::common::compaction_utils::CompactionFileDiscovery;
        let collection_id_text = follow_up.collection_object_id.to_string();
        let collection_path = collection_dir.to_string_lossy().to_string();
        let files = CompactionFileDiscovery::new(self.filesystem_factory.clone())
            .discover_compactable_files(
                &collection_id_text,
                &collection_path,
                "pax",
                CompactionEngineType::SST,
            )
            .await
            .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;
        let sizes: std::collections::HashMap<String, u64> = files
            .compactable_files
            .values()
            .flatten()
            .map(|f| (f.path.clone(), f.size_bytes))
            .collect();
        let Some(keep) =
            follow_up_input_cap(sizes.len(), floor, follow_up.input_files.len(), is_training)
        else {
            return Ok(false);
        };
        if keep == follow_up.input_files.len() {
            return Ok(true);
        }
        if keep == 1 {
            // A single-input rewrite is only worth running to PROMOTE an
            // untrained segment worth training: pick one that is, rather than
            // `input_files[0]`, and skip when none is (#2418 review rounds
            // 14-15: same size floor as the flush trigger).
            return Ok(self.narrow_to_promotion_candidate(follow_up).await);
        }
        // Gather the kept sizes BEFORE mutating the task, so an Err leaves
        // it untouched: round 20's truncation-then-lookup left a torn task
        // (truncated inputs + the pre-truncation byte sum) for both caller
        // fallbacks to act on — the retry saw cap == len and scheduled the
        // morsel with the untrimmed sum (admission over-reserved), and the
        // promotion fallback narrowed an already-truncated list that may
        // have lost the untrained input.
        // SMALLEST-first, not first-N: the task's input list arrives sorted
        // by timestamp (oldest first), and in an LSM the oldest segments have
        // absorbed the most merges — i.e. they are the LARGEST. Taking the
        // first `keep` therefore rewrote the biggest segments, inverting the
        // smallest-first policy the FULL loop itself applies (and the ~3.6x
        // write-amp advantage it is built on) — #2418 review round 21.
        //
        // An input ABSENT from this fresh discovery was retired by a
        // concurrent flush/compaction between the task's own discovery and
        // this one: it is not ours to merge, so it is dropped (round 20
        // returned Err, and the retry then re-discovered the same missing
        // path and failed identically — a no-op retry for a deterministic
        // error). Zero bytes is never substituted: that would under-state
        // the input and let admission under-reserve.
        let mut candidates: Vec<(std::path::PathBuf, u64)> = follow_up
            .input_files
            .iter()
            .filter_map(|path| {
                sizes
                    .get(&path.to_string_lossy().to_string())
                    .copied()
                    .map(|size| (path.clone(), size))
            })
            .collect();
        if candidates.len() < 2 {
            // `Ok(false)` ("do not schedule"), NOT `Err`: the inputs were
            // concurrently retired, which a re-discovery reports identically,
            // so the non-promoting caller's one retry would spend a second
            // full object-store LIST to fail the same way. Err is reserved
            // for a genuinely transient LIST error, where the retry can
            // succeed (#2418 review round 22 — the no-op-retry class round 21
            // claimed to remove, reintroduced on this path).
            debug!(
                live_inputs = candidates.len(),
                "floor-bounded follow-up has nothing left to merge; not scheduling"
            );
            return Ok(false);
        }
        candidates.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let keep = keep.min(candidates.len());
        let kept_sizes: Vec<(std::path::PathBuf, u64)> =
            candidates.into_iter().take(keep).collect();
        follow_up.input_files = kept_sizes.iter().map(|(p, _)| p.clone()).collect();
        follow_up.input_bytes = kept_sizes.iter().map(|(_, s)| s).sum();
        Ok(true)
    }

    /// Check if compaction is needed for the given collection and level.
    ///
    /// `l0_threshold_override` (TD-WLP-7 / TD-WLP-2): when `Some`, the L0
    /// file-count threshold the unified builder gates on is replaced with the
    /// per-collection value resolved from the `l0_threshold:` tag, so this stays
    /// consistent with the flush-path `should_trigger_compaction` decision.
    /// `None` uses the deployment `CompactionConfig` default.
    pub async fn check_compaction_needed(
        &self,
        collection_object_id: crate::core::stable_id::CollectionObjectId,
        collection_dir: &Path,
        l0_threshold_override: Option<usize>,
        precision_hint: Option<proximadb_records::EmbeddingScalarType>,
    ) -> Result<Option<SstCompactionTask>> {
        // TD-PAXRG-1: rg resolution happens at the task PRODUCERS (they hold
        // the collection tags); check_compaction_needed stays config-free and
        // defaults the field to env-follow at the write sites.

        debug!(
            "🔍 SST COMPACTION: Delegating to unified framework for collection: {}",
            collection_object_id
        );

        let collection_path = collection_dir.to_string_lossy();
        // The common cross-engine discovery adapter is still string-based.
        // Keep that representation local to the adapter call; the scheduler,
        // task queue, and catalog resolver retain the authoritative u64.
        let collection_id_text = collection_object_id.to_string();

        // Use SST-specific config if available, otherwise use defaults
        let mut compaction_config = self
            .config
            .compaction_config
            .as_ref()
            .cloned()
            .unwrap_or_else(crate::core::config::CompactionConfig::default);

        // TD-WLP-7: honor the per-collection L0 threshold (from the
        // `l0_threshold:` tag) so this agrees with the flush-path
        // `should_trigger_compaction` gate that armed the run.
        if let Some(threshold) = l0_threshold_override {
            compaction_config.l0_file_threshold = threshold;
        }

        // Use unified compaction task builder with configuration.
        // (Was `SstCompactionTaskBuilder` before the
        // disambiguate-rename pass; companion call-site fix-up.)
        // TD-WLP-7: discover `.pax` segments — PAX is the sole vector write
        // format since ADR-049 M1-3 (flush + compaction both emit `.pax`), so
        // the prior `"sst"` extension found nothing and compaction never ran.
        // This matches the `.pax`-aware `discover_sstable_files` gate that arms
        // the run.
        let task_info = CompactionTaskBuilder::check_and_build_compaction_task(
            &collection_id_text,
            &collection_path,
            "pax",
            CompactionEngineType::SST,
            &compaction_config,
            self.filesystem_factory.clone(),
        )
        .await
        .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;

        let unified_task = task_info.map(|info| LevelBasedSstCompactionTask {
            level: info.source_level,
            input_files: info.input_files,
            input_bytes: info.input_bytes,
            target_level: info.target_level,
            extension: info.extension,
        });

        if let Some(task) = unified_task {
            debug!(
                "🔄 SST COMPACTION: Converting unified task to SST-specific format for collection {} level {}",
                collection_object_id, task.level
            );

            // Convert unified task to SST SstCompactionTask
            let input_files: Vec<PathBuf> =
                task.input_files.into_iter().map(PathBuf::from).collect();
            // M1-3 (ADR-049): compaction output format follows the INPUT segments'
            // format — `.pax`/`.sst` → `.pax` (PAX is the only vector write format;
            // legacy inputs compact forward to PAX), `.arrow` → `.arrow` — so the
            // output filename extension matches the writer chosen at the write site.
            let output_block_format = compaction_output_format(&input_files);

            let output_file = self.generate_output_file_path(
                collection_object_id,
                collection_dir,
                task.target_level as u8,
                output_block_format,
            );

            let priority = if input_files.len() >= (self.config.compaction_threshold * 2) as usize {
                CompactionPriority::High
            } else {
                CompactionPriority::Medium
            };

            return Ok(Some(SstCompactionTask {
                collection_object_id,
                collection_identity: crate::core::stable_id::CollectionIdentity::default(),
                level: task.level as u8,
                input_files,
                input_bytes: task.input_bytes,
                output_file,
                priority,
                block_size_kb: None,      // Use server default
                compression_config: None, // Use server default
                precision_hint,
                rg_layout: None,
                vector_quant: None,
                distance_metric: None,
                access_tier: None,
                min_live_segments: None,
            }));
        }

        debug!(
            "📋 COMPACTION: Unified framework reports no compaction needed for collection: {}",
            collection_object_id
        );
        Ok(None)
    }

    /// Get compaction statistics
    pub async fn stats(&self) -> SstCompactionStats {
        self.stats.read().await.clone()
    }

    /// Number of compaction tasks waiting in the queue (not yet picked up by a
    /// worker). Observability + test seam for the TD-COMPACT-6 admission checks.
    pub async fn pending_task_count(&self) -> usize {
        self.task_queue.lock().await.len()
    }

    /// Number of compactions currently in-flight (a worker is processing them).
    /// Populated at enqueue time (the race-fix insertion site).
    pub async fn active_compaction_count(&self) -> usize {
        self.active_compactions.read().await.len()
    }

    /// TD-COMPACT-6 (ADR-076 D1): quiescence barrier for tests + the async
    /// flush path. Returns once the task queue is empty AND no compaction is
    /// active — i.e. every enqueued compaction has been processed by a worker.
    /// The flush path itself never blocks on the worker (it returns ~immediately
    /// after `enqueue_due_compaction`); callers that need the merge complete
    /// before asserting on the post-compaction layout call this. Polls with a
    /// short backoff rather than spinning; `timeout` bounds the wait (returns
    /// `false` on timeout so the caller can fail loudly rather than hang).
    pub async fn await_compaction_quiescence(&self, timeout: std::time::Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let queue_empty = self.task_queue.lock().await.is_empty();
            let active_empty = self.active_compactions.read().await.is_empty();
            if queue_empty && active_empty {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    /// Worker loop for processing compaction tasks. Each worker holds an
    /// `Arc<Compaction>` clone of the persistent instance and calls
    /// `perform_compaction` on it — reusing the warmed reader/compactor/factory
    /// rather than constructing a cold `temp_manager` per task.
    async fn worker_loop(
        worker_id: usize,
        task_queue: Arc<Mutex<VecDeque<QueuedCompaction>>>,
        task_notify: Arc<Notify>,
        shutdown_signal: Arc<AtomicBool>,
        stats: Arc<RwLock<SstCompactionStats>>,
        active_compactions: Arc<RwLock<HashMap<String, SstCompactionTask>>>,
        compaction: Arc<Compaction>,
        // TD-COMPACT-6 D1: shared training_in_flight guard. The worker clears
        // the originating collection's entry once the task is processed (Ok or
        // Err), re-arming `should_trigger_compaction` for that collection.
        training_in_flight: Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
    ) {
        debug!("Compaction worker {} started", worker_id);

        loop {
            if shutdown_signal.load(Ordering::SeqCst) {
                break;
            }

            // Register for notification before checking the queue to avoid lost wakeups.
            let notified = task_notify.notified();

            // Get next task from queue
            let task = {
                let mut queue = task_queue.lock().await;
                queue.pop_front()
            };

            if let Some(QueuedCompaction { task, tenant_id }) = task {
                crate::metrics::operational_metrics::COMPACTION_QUEUE_DEPTH.dec();
                debug!(
                    "Worker {} processing compaction for level {} with {} files -> {}",
                    worker_id,
                    task.level,
                    task.input_files.len(),
                    task.output_file.display()
                );

                // TD-COMPACT-6 D1: the task was marked active at enqueue time
                // (schedule_compaction) — no insert here. We only remove below
                // once the task is processed.
                let compaction_key = task.output_file.to_string_lossy().to_string();
                let training_guard_active = task.output_file.parent().is_some_and(|dir| {
                    let key = dir.to_string_lossy();
                    training_in_flight
                        .lock()
                        .is_ok_and(|guard| guard.contains(key.as_ref()))
                });

                let start_time = std::time::Instant::now();

                let memory_config = compaction
                    .config
                    .compaction_config
                    .as_ref()
                    .cloned()
                    .unwrap_or_default();
                let admission_started = std::time::Instant::now();
                let Some(resource_reservation) = acquire_compaction_resources(
                    task.input_bytes,
                    &memory_config,
                    shutdown_signal.as_ref(),
                )
                .await
                else {
                    Self::release_task_state(
                        &active_compactions,
                        &training_in_flight,
                        &compaction_key,
                        task.output_file.parent(),
                        true,
                    )
                    .await;
                    break;
                };
                let admission_wait = admission_started.elapsed();
                if admission_wait >= std::time::Duration::from_millis(1) {
                    crate::metrics::operational_metrics::COMPACTION_MEMORY_ADMISSION_WAITS_TOTAL
                        .inc();
                }
                crate::metrics::operational_metrics::COMPACTION_MEMORY_RESERVED_BYTES
                    .set(i64::try_from(reserved_compaction_memory_bytes()).unwrap_or(i64::MAX));
                crate::metrics::operational_metrics::COMPACTION_SCRATCH_RESERVED_BYTES
                    .set(i64::try_from(reserved_compaction_scratch_bytes()).unwrap_or(i64::MAX));
                let resource_plan = resource_reservation.plan();
                if resource_plan.mode == CompactionExecutionMode::LocalSpill {
                    crate::metrics::operational_metrics::COMPACTION_SPILL_TOTAL.inc();
                }
                info!(
                    input_bytes = task.input_bytes,
                    mode = ?resource_plan.mode,
                    projected_memory_bytes = resource_plan.memory_bytes,
                    projected_scratch_bytes = resource_plan.scratch_bytes,
                    admission_wait_ms = admission_wait.as_millis(),
                    "Compaction resource reservation admitted"
                );
                let _running_metric = CompactionRunningMetricGuard::begin();

                // ADR-100 D3: the owner in scope at enqueue wins; a task queued
                // without one takes its collection's owner from the catalog.
                let tenant_id = compaction.task_owner(&task, tenant_id).await;

                // Reuse the persistent Compaction instance (shared Arc). The
                // former code built a fresh `Compaction` per task via
                // `with_atomic_coordinator`; that cold instance's read path
                // hung on the worker. `perform_compaction` only reads through
                // the Arc-shared reader/compactor/factory, so concurrent
                // invocation across workers + flush is safe.
                let (succeeded, journal_outcome) =
                    match crate::observability::io_trace::with_collection_scope(
                        tenant_id.as_deref(),
                        "bg:compaction",
                        compaction.perform_compaction_with_plan(&task, resource_plan),
                    )
                    .await
                    {
                        // Declined: inputs untouched, already counted + warned in
                        // `record_compaction_declined`. No follow-up: the level
                        // geometry did not change, so re-evaluating would only
                        // re-decline in a loop.
                        Ok(CompactionOutcome::Declined(reason)) => {
                            debug!(
                                collection_object_id = task.collection_object_id,
                                reason = reason.label(),
                                "Compaction declined for level {}",
                                task.level
                            );
                            (false, Some(PassOutcome::Declined(reason.label())))
                        }
                        Ok(CompactionOutcome::Completed(compaction_stats)) => {
                            info!(
                                "Compaction completed for level {} in {}ms: {} files merged -> {}",
                                task.level,
                                start_time.elapsed().as_millis(),
                                compaction_stats.files_merged,
                                task.output_file.display()
                            );

                            // Update statistics
                            {
                                let mut stats_guard = stats.write().await;
                                stats_guard.total_compactions += 1;
                                stats_guard.bytes_written += compaction_stats.bytes_written;
                                stats_guard.bytes_read += compaction_stats.bytes_read;
                                stats_guard.files_merged += compaction_stats.files_merged;
                                stats_guard.last_compaction_time = Some(Utc::now());

                                // Update average compaction time
                                let elapsed_ms = start_time.elapsed().as_millis() as u64;
                                if stats_guard.total_compactions == 1 {
                                    stats_guard.avg_compaction_time_ms = elapsed_ms;
                                } else {
                                    stats_guard.avg_compaction_time_ms =
                                        (stats_guard.avg_compaction_time_ms + elapsed_ms) / 2;
                                }
                            }
                            (
                                true,
                                Some(PassOutcome::Completed {
                                    bytes_read: compaction_stats.bytes_read,
                                    bytes_written: compaction_stats.bytes_written,
                                }),
                            )
                        }
                        Err(e) => {
                            error!(
                                "Compaction failed for level {} -> {}: {}",
                                task.level,
                                task.output_file.display(),
                                e
                            );
                            (false, Some(PassOutcome::Failed(e.to_string())))
                        }
                    };
                if let Some(outcome) = journal_outcome {
                    let mut journal = compaction.pass_outcomes.write().await;
                    if journal.len() >= 64 {
                        // Bounded. Evict an entry NO FULL loop is waiting on:
                        // dropping an awaited entry would make a real collapse
                        // report `passes: 0, bytes_read: 0` while
                        // `reached_target` says it worked (#2418 review round
                        // 22 — the under-reporting mirror of the over-reporting
                        // round 21 fixed). The round-17 claim that eviction is
                        // "benign for the FULL loop" has not held since round
                        // 21 stopped counting an unobserved pass.
                        let awaited = compaction.awaited_outcomes.read().await;
                        let victim = journal.keys().find(|k| !awaited.contains(*k)).cloned();
                        // `None` = every entry is awaited: keep them all
                        // rather than corrupt one request's provenance. The
                        // map exceeds 64 only while that many FULL requests
                        // are in flight, and each removes its own key when it
                        // takes its outcome.
                        drop(awaited);
                        if let Some(key) = victim {
                            journal.remove(&key);
                        }
                    }
                    journal.insert(compaction_key.clone(), outcome);
                }
                drop(resource_reservation);
                // TD-COMPACT-13: debounced reconciliation sweep (runs on both
                // success and failure paths so a failed retirement is re-driven
                // instead of rotting).
                compaction.sweep_pending_retirements_if_due().await;
                crate::metrics::operational_metrics::COMPACTION_MEMORY_RESERVED_BYTES
                    .set(i64::try_from(reserved_compaction_memory_bytes()).unwrap_or(i64::MAX));
                crate::metrics::operational_metrics::COMPACTION_SCRATCH_RESERVED_BYTES
                    .set(i64::try_from(reserved_compaction_scratch_bytes()).unwrap_or(i64::MAX));

                // A completed morsel changes the level geometry. Re-evaluate
                // it immediately so higher-level compaction does not depend on
                // a future flush that may never arrive after ingest settles.
                // Schedule before releasing the current active marker, keeping
                // the quiescence barrier closed across the hand-off.
                let schedule_follow_up = async {
                    let mut scheduled_follow_up_level = None;
                    let follow_up_threshold = training_follow_up_threshold(
                        training_guard_active,
                        task.level,
                        &task.output_file,
                    );
                    if succeeded
                        && !shutdown_signal.load(Ordering::SeqCst)
                        && let Some(collection_dir) = task.output_file.parent()
                    {
                        match compaction
                            .check_compaction_needed(
                                task.collection_object_id,
                                collection_dir,
                                follow_up_threshold,
                                task.precision_hint,
                            )
                            .await
                        {
                            Ok(Some(mut follow_up)) => {
                                // TD-PAXRG-1 / TD-READFID-2 review: the follow-up
                                // carries the ORIGINAL task's collection intent (rg
                                // layout, base quant, identity, …) — it must not
                                // drift between compaction rounds.
                                follow_up.inherit_collection_intent(&task);
                                let follow_up_level = follow_up.level;
                                // A pinned floor bounds the follow-up instead of
                                // suppressing it: the chain (and its training
                                // promotion) still runs, but can never merge
                                // below the operator's stop point.
                                // Only an L0 follow-up in the training chain is
                                // a promotion: `training_follow_up_threshold` is
                                // Some for EVERY follow-up after an L0-sourced
                                // .pax pass, so on its own it would let the floor
                                // schedule a single-input rewrite of an already
                                // trained L1+ segment — pure write amplification
                                // (#2418 review round 12).
                                let promotes =
                                    follow_up_threshold.is_some() && follow_up.level == 0;
                                let keep = match follow_up.min_live_segments {
                                    None => true,
                                    Some(floor) => match compaction
                                        .bound_follow_up_to_floor(
                                            &mut follow_up,
                                            collection_dir,
                                            floor,
                                            promotes,
                                        )
                                        .await
                                    {
                                        Ok(keep) => keep,
                                        // A transient LIST failure must not drop the
                                        // promotion round 11 exists to keep. Without
                                        // the live count, the only safe follow-up is
                                        // one that cannot reduce it: a single-input
                                        // rewrite. `narrow_to_promotion_candidate`
                                        // sets `input_bytes` to the chosen file's
                                        // REAL size (the old over-estimate claim is
                                        // stale, #2418 review round 16).
                                        Err(error) if promotes => {
                                            // Same picker as the normal path (an
                                            // untrained input worth training, with
                                            // its real size), which needs only
                                            // per-file reads (#2418 review round 15).
                                            let keep = compaction
                                                .narrow_to_promotion_candidate(&mut follow_up)
                                                .await;
                                            warn!(
                                                collection_object_id = task.collection_object_id,
                                                promoting = keep,
                                                "Compaction follow-up floor check failed; promotion falls back to a single-input rewrite of an untrained segment when one exists: {error}"
                                            );
                                            keep
                                        }
                                        Err(first_err) => {
                                            // One retry: a transient object-store
                                            // blip on the floor LIST permanently
                                            // dropped a FLOOR-LEGAL merge on a
                                            // settled bed, where nothing re-drives
                                            // it (#2418 review round 17).
                                            let retried = compaction
                                                .bound_follow_up_to_floor(
                                                    &mut follow_up,
                                                    collection_dir,
                                                    floor,
                                                    promotes,
                                                )
                                                .await;
                                            match retried {
                                                Ok(keep) => keep,
                                                Err(second_err) => {
                                                    warn!(
                                                        collection_object_id = task.collection_object_id,
                                                        first = %first_err,
                                                        second = %second_err,
                                                        "Compaction follow-up floor check failed twice; not scheduling a plain merge"
                                                    );
                                                    false
                                                }
                                            }
                                        }
                                    },
                                };
                                if keep {
                                    match compaction.schedule_compaction(follow_up).await {
                                        Ok(true) => {
                                            scheduled_follow_up_level = Some(follow_up_level);
                                            info!(
                                                collection_object_id = task.collection_object_id,
                                                layout_promotion_chain =
                                                    follow_up_threshold.is_some(),
                                                "Compaction follow-up morsel enqueued after level {}",
                                                task.level
                                            );
                                        }
                                        Ok(false) => {
                                            // Another active task owns this work. Keep
                                            // the training guard when that owner is an
                                            // L0 morsel so it inherits threshold one.
                                            scheduled_follow_up_level = Some(follow_up_level);
                                            debug!(
                                                collection_object_id = task.collection_object_id,
                                                "Compaction follow-up already owned by another morsel"
                                            );
                                        }
                                        Err(error) => warn!(
                                            collection_object_id = task.collection_object_id,
                                            "Compaction follow-up enqueue failed: {error}"
                                        ),
                                    }
                                } else {
                                    debug!(
                                        collection_object_id = task.collection_object_id,
                                        floor = follow_up.min_live_segments,
                                        "Compaction follow-up skipped: at the pinned live-segment floor"
                                    );
                                }
                            }
                            Ok(None) => {}
                            Err(error) => warn!(
                                collection_object_id = task.collection_object_id,
                                "Compaction follow-up discovery failed: {error}"
                            ),
                        }
                    }
                    scheduled_follow_up_level
                };
                let scheduled_follow_up_level =
                    crate::observability::io_trace::with_collection_scope(
                        tenant_id.as_deref(),
                        "bg:compaction_follow_up",
                        schedule_follow_up,
                    )
                    .await;

                // TD-COMPACT-6 D1: release the enqueue-time active marker and the
                // per-collection training guard so the flush path can re-arm.
                // Retain the training guard across the complete follow-up
                // chain, including higher-level spill. A flush can publish a
                // new L0 while that longer task is running; the terminal
                // threshold-one rescan must observe and train that late tail.
                let retain_training_guard = retain_training_guard_for_follow_up(
                    training_guard_active,
                    scheduled_follow_up_level,
                );
                Self::release_task_state(
                    &active_compactions,
                    &training_in_flight,
                    &compaction_key,
                    task.output_file.parent(),
                    !retain_training_guard,
                )
                .await;
            } else {
                // TD-COMPACT-13: while idle, keep the reconciler draining —
                // obligations recorded by earlier tasks (or a previous boot's
                // sidecar) must converge even when no new compaction ever
                // arrives. The sweep is debounced (30s) and bounded; the
                // notified arm wakes immediately on a real task.
                let sweep_tick = tokio::time::sleep(std::time::Duration::from_secs(30));
                tokio::select! {
                    _ = notified => {}
                    _ = sweep_tick => {
                        compaction.sweep_pending_retirements_if_due().await;
                    }
                }
            }
        }

        debug!("Compaction worker {} stopped", worker_id);
    }

    /// TD-COMPACT-6 (ADR-076 D1): drop the per-task bookkeeping once a worker
    /// finishes a task (Ok, Err, or manager-construction failure). Removes the
    /// output-file key from `active_compactions` (re-allowing compaction to the
    /// same output). It normally clears the shared `training_in_flight` guard;
    /// a successfully handed-off L0 training morsel retains it so the bounded
    /// chain cannot lose its threshold-one reason. Shared by every worker exit
    /// path so the guard can never leak.
    async fn release_task_state(
        active_compactions: &Arc<RwLock<HashMap<String, SstCompactionTask>>>,
        training_in_flight: &Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
        compaction_key: &str,
        collection_dir: Option<&Path>,
        clear_training_guard: bool,
    ) {
        {
            let mut active = active_compactions.write().await;
            active.remove(compaction_key);
        }
        if clear_training_guard && let Some(dir) = collection_dir {
            let key = dir.to_string_lossy();
            if let Ok(mut guard) = training_in_flight.lock() {
                guard.remove(key.as_ref());
            }
        }
    }

    /// Perform the actual compaction operation on a task, using this
    /// persistent instance's config + atomic coordinator. Called by the
    /// background workers (which hold an `Arc<Compaction>` clone).
    async fn perform_compaction(&self, task: &SstCompactionTask) -> Result<CompactionOutcome> {
        let config = self
            .config
            .compaction_config
            .as_ref()
            .cloned()
            .unwrap_or_default();
        let plan = CompactionResourcePlan {
            mode: CompactionExecutionMode::InMemory,
            memory_bytes: projected_compaction_memory_bytes(task.input_bytes, &config),
            scratch_bytes: 0,
        };
        self.perform_compaction_with_plan(task, plan).await
    }

    async fn perform_compaction_with_plan(
        &self,
        task: &SstCompactionTask,
        plan: CompactionResourcePlan,
    ) -> Result<CompactionOutcome> {
        if plan.mode == CompactionExecutionMode::LocalSpill {
            return Ok(
                match self.perform_local_spill_compaction(task, plan).await? {
                    Ok(stats) => CompactionOutcome::Completed(stats.base_stats),
                    Err(reason) => {
                        record_compaction_declined(task, reason);
                        CompactionOutcome::Declined(reason)
                    }
                },
            );
        }
        let enhanced_stats = self
            .perform_unified_canonical_compaction(
                task,
                &self.config,
                self.atomic_coordinator.clone(),
                None,
                MergedVectorTracking::Disabled,
            )
            .await?;
        Ok(CompactionOutcome::Completed(enhanced_stats.base_stats))
    }

    /// Retire immutable inputs only after their replacement is published (or
    /// after MVCC proves the replacement is empty). Cache and deletion-vector
    /// invalidation share the same boundary so no path can leave dead segment
    /// state resident merely because it used the spill executor.
    /// TD-COMPACT-13: ONE delete attempt per input (warm-cache purge + DV
    /// removal on success). Returns the inputs that failed this attempt.
    async fn delete_inputs_attempt(&self, inputs: &[PathBuf]) -> Vec<PathBuf> {
        // A LIST after publication can cache both replacement and inputs.
        // Cover every exit after deletion, including partial retirement and
        // cancellation at a later await. The reconciler shares this path and
        // must invalidate before it removes pending-path suppression.
        struct InvalidateListingsOnExit<'a> {
            filesystem: &'a FilesystemFactory,
            inputs: &'a [PathBuf],
        }
        impl Drop for InvalidateListingsOnExit<'_> {
            fn drop(&mut self) {
                let directories: std::collections::HashSet<_> = self
                    .inputs
                    .iter()
                    .filter_map(|input| input.parent())
                    .collect();
                for directory in directories {
                    crate::storage::engines::sst::search::invalidate_segment_listing_cache(
                        self.filesystem,
                        &directory.to_string_lossy(),
                    );
                }
            }
        }
        let _listing_invalidation = InvalidateListingsOnExit {
            filesystem: self.filesystem_factory.as_ref(),
            inputs,
        };
        let warm_caches = crate::storage::engines::sst::core::get_warm_tier_caches();
        #[cfg(feature = "cold-deletion-vectors")]
        let dv_store = self.dv_store();
        let mut failed = Vec::new();
        for input_file in inputs {
            let input_path = input_file.to_string_lossy();
            match retire_compaction_input(&self.filesystem_factory, &input_path).await {
                Err(error) => {
                    warn!(file = %input_path, %error, "input retirement attempt failed");
                    failed.push(input_file.clone());
                }
                Ok(()) => {
                    purge_retired_segment_cache_entries(&input_path, warm_caches.as_ref()).await;
                    #[cfg(feature = "cold-deletion-vectors")]
                    if let Err(error) = dv_store.remove(&input_path).await {
                        warn!("compaction DV retire: failed to remove {input_path}.dv: {error:?}");
                    }
                }
            }
        }
        failed
    }

    /// TD-COMPACT-13: bounded-retry retirement. Residual failures are recorded
    /// as a durable obligation (sidecar + pending set + gauge) so the
    /// reconciler can drain them across restarts; the superseded paths are
    /// filtered from query discovery immediately. Returns the still-failed
    /// inputs (empty on full success); `Err` only when the obligation itself
    /// cannot be recorded.
    async fn retire_inputs_with_retry(&self, output: &Path, inputs: &[PathBuf]) -> InputRetirement {
        let mut failed = self.delete_inputs_attempt(inputs).await;
        for attempt in 1..3u32 {
            if failed.is_empty() {
                break;
            }
            crate::metrics::operational_metrics::PAX_RETIREMENT_RETRIES_TOTAL
                .inc_by(failed.len() as u64);
            tokio::time::sleep(std::time::Duration::from_millis(if attempt == 1 {
                100
            } else {
                300
            }))
            .await;
            failed = self.delete_inputs_attempt(&failed).await;
        }
        if failed.is_empty() {
            return InputRetirement {
                failed,
                unrecorded: None,
            };
        }
        let collection_dir = output.parent().unwrap_or(Path::new(""));
        let dir_url = collection_dir.to_string_lossy();
        let failed_urls: Vec<String> = failed
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let fs = match self.filesystem_factory.get_filesystem(&dir_url) {
            Ok(fs) => fs,
            Err(error) => {
                let err = anyhow::anyhow!(
                    "resolve filesystem for retire-pending ledger {dir_url}: {error}"
                );
                retirement_ledger::mark_pending(&failed_urls);
                error!(
                    output = %output.display(),
                    %err,
                    "retirement obligation UNRECORDABLE — failing the compaction loudly"
                );
                return InputRetirement {
                    failed,
                    unrecorded: Some(err),
                };
            }
        };
        retirement_ledger::register_collection_dir_with_fs(fs.as_ref(), &dir_url).await;
        // Reported, not returned: the caller reports the bytes at rest first,
        // with what this left on storage, and then fails on this error.
        if let Err(error) = retirement_ledger::record_pending_with_fs(
            fs.as_ref(),
            &dir_url,
            &output.to_string_lossy(),
            &failed_urls,
        )
        .await
        {
            error!(
                output = %output.display(),
                %error,
                "retirement obligation UNRECORDABLE — failing the compaction loudly"
            );
            return InputRetirement {
                failed,
                unrecorded: Some(error),
            };
        }
        error!(
            output = %output.display(),
            pending = failed.len(),
            "compaction inputs pending retirement — obligation recorded; superseded \
             files are filtered from query discovery until the reconciler drains them"
        );
        InputRetirement {
            failed,
            unrecorded: None,
        }
    }

    /// Bytes of the compaction inputs whose retirement failed: still on
    /// storage. One metadata request per input, so this runs only on that
    /// failure path. An input that cannot be sized is left out, which reports
    /// its bytes as retired and leaves the figure low by them.
    async fn bytes_still_present(&self, inputs: &[PathBuf]) -> u64 {
        let mut present = 0u64;
        for input in inputs {
            match self
                .filesystem_factory
                .metadata(&input.to_string_lossy())
                .await
            {
                Ok(metadata) => present += metadata.size,
                Err(error) => warn!(
                    file = %input.display(),
                    %error,
                    "compaction input neither retired nor sizeable; its bytes are reported as retired"
                ),
            }
        }
        present
    }

    /// What a PAX output takes over from its inputs and its collection: the shred
    /// spec and schema fingerprint (TD-FPRUNE-1 A1), and the shared cell model to
    /// classify with (TD-PAXDIR-1 D3).
    async fn pax_output_inheritance(
        &self,
        task: &CompactionTask,
        collection_id: &str,
    ) -> (
        Vec<proximadb_block_format::ShredColumn>,
        u64,
        Option<Arc<proximadb_storage_common::centroid_directory::SharedCellSpace>>,
    ) {
        let (shred_spec, schema_fingerprint) =
            Self::extract_shred_spec_and_fingerprint_from_inputs(
                self.wal_context().map(std::sync::Arc::as_ref),
                &self.filesystem_port(),
                &task.input_files,
                collection_id,
            )
            .await;
        let collection_model = self.shared_collection_model(task).await;
        (shred_spec, schema_fingerprint, collection_model)
    }

    /// TD-PAXDIR-1 D3: the collection's shared cell space for an output in
    /// `output`'s directory — the space covering the most rows in the newest
    /// valid centroid directory — when `PROXIMADB_PAX_WRITE_SHARED_MODEL` is
    /// on. It needs a published directory, so it also requires the directory
    /// write gate (no LIST or GET otherwise). `None` trains as before; the
    /// writer still retrains on drift, growth, a dimension mismatch, or a model
    /// narrower than the width floor that this output replaces.
    async fn shared_collection_model(
        &self,
        task: &CompactionTask,
    ) -> Option<Arc<proximadb_storage_common::centroid_directory::SharedCellSpace>> {
        use super::centroid_directory_publisher::{
            centroid_directory_write_enabled, load_newest_directory,
        };
        if !super::block_cluster::shared_model_enabled() || !centroid_directory_write_enabled() {
            return None;
        }
        let dir_url = task.output_file.parent()?.to_string_lossy().into_owned();
        let fs = self.filesystem_factory.get_filesystem(&dir_url).ok()?;
        let retiring: Vec<&str> = task
            .input_files
            .iter()
            .filter_map(|input| input.file_name()?.to_str())
            .collect();
        load_newest_directory(fs.as_ref(), &dir_url)
            .await?
            .collection_model_for_compaction(&retiring)
            .map(Arc::new)
    }

    /// TD-PAXDIR-1 D1: bring the collection centroid directory up to date with
    /// the live set once the output is published and the inputs retired. The
    /// directory is a projection, so a failure is logged and never fails the
    /// compaction.
    async fn refresh_centroid_directory(&self, output: &Path) {
        use super::centroid_directory_publisher::{
            centroid_directory_write_enabled, publication_has_owner, publish_centroid_directory,
        };
        if !centroid_directory_write_enabled() {
            return;
        }
        let Some(dir) = output.parent() else {
            return;
        };
        let dir_url = dir.to_string_lossy();
        if !publication_has_owner(&dir_url) {
            return;
        }
        let fs = match self.filesystem_factory.get_filesystem(&dir_url) {
            Ok(fs) => fs,
            Err(error) => {
                warn!(dir = %dir_url, %error, "PAX centroid directory not published");
                return;
            }
        };
        let result = publish_centroid_directory(fs.as_ref(), &dir_url).await;
        match result {
            Ok(Some(generation)) => {
                debug!(dir = %dir_url, generation, "published PAX centroid directory");
                // TD-TIER-1 SC4-5: queries read the newest directory on every
                // cold query; a granted collection makes it resident at once
                // (detached; inert without a grant).
                crate::storage::engines::sst::segment_io::spawn_warm_object(
                    fs,
                    format!(
                        "{dir_url}/{}",
                        proximadb_storage_common::centroid_directory::object_name(generation)
                    ),
                );
            }
            Ok(None) => {}
            Err(error) => warn!(dir = %dir_url, %error, "PAX centroid directory not published"),
        }
    }

    /// TD-COMPACT-13 reconciler sweep (debounced 30s): drain recorded
    /// obligations for every known collection dir.
    async fn sweep_pending_retirements_if_due(&self) {
        if !retirement_ledger::sweep_due() {
            return;
        }
        for dir in retirement_ledger::known_collection_dirs() {
            self.sweep_collection_dir(dir).await;
        }
    }

    /// One collection directory of the reconciler sweep. A sweep spans
    /// unrelated collections, including pre-restart obligations with no owner
    /// in the durable sidecar, so it is never billed to the task that happened
    /// to trigger the sweep: it takes the directory's own owner, read from its
    /// path (see [`sweep_owner`]).
    async fn sweep_collection_dir(&self, dir: String) {
        let drain = self.drain_pending_for_dir(Path::new(&dir));
        match sweep_owner(self.wal_context().map(std::sync::Arc::as_ref), &dir).await {
            SweepOwner::Tenant(tenant) => {
                let _ = crate::observability::io_trace::with_collection_scope(
                    Some(tenant.as_str()),
                    "bg:retirement_sweep",
                    drain,
                )
                .await;
            }
            SweepOwner::Operator => {
                let _ = crate::observability::io_trace::instrument_operator(
                    RETIREMENT_SWEEP_OPERATOR_REASON,
                    "bg:retirement_sweep",
                    drain,
                )
                .await;
            }
        }
    }

    /// Drain one collection dir's recorded obligations (reconciler pass).
    async fn drain_pending_for_dir(&self, collection_data_dir: &Path) -> Result<()> {
        let dir_url = collection_data_dir.to_string_lossy();
        let fs = self
            .filesystem_factory
            .get_filesystem(&dir_url)
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "resolve filesystem for retire-pending ledger {dir_url}: {error}"
                ))
            })?;
        // Hold the ledger lock across this whole load-modify-save sequence.
        let _ledger_guard = retirement_ledger::ledger_lock().await;
        let ledger = retirement_ledger::load_ledger_with_fs(fs.as_ref(), &dir_url)
            .await
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "load retire-pending ledger for {dir_url}: {error:#}"
                ))
            })?;
        if ledger.pending.is_empty() {
            return Ok(());
        }
        let mut drained_inputs = std::collections::HashSet::new();
        let mut still_failed_inputs = std::collections::HashSet::new();
        for entry in &ledger.pending {
            let inputs: Vec<PathBuf> = entry.inputs.iter().map(PathBuf::from).collect();
            let failed_set: std::collections::HashSet<String> = self
                .delete_inputs_attempt(&inputs)
                .await
                .into_iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            let entry_drained: Vec<String> = entry
                .inputs
                .iter()
                .filter(|p| !failed_set.contains(*p))
                .cloned()
                .collect();
            if !entry_drained.is_empty() {
                retirement_ledger::mark_drained(&entry_drained);
                drained_inputs.extend(entry_drained);
            }
            still_failed_inputs.extend(failed_set);
        }
        retirement_ledger::apply_drain_results_with_fs(
            fs.as_ref(),
            &dir_url,
            &drained_inputs,
            &still_failed_inputs,
        )
        .await
        .map_err(|error| {
            crate::core::StorageError::SstEngine(format!(
                "save retire-pending ledger for {dir_url}: {error:#}"
            ))
        })
    }

    /// Retire a compaction's inputs once its `output_bytes` replacement is
    /// published, then report the change to the collection's bytes at rest.
    /// Both executors (in-memory and local-spill) and both spill outcomes
    /// (a published output, or an empty merge that retires its inputs and writes
    /// nothing, `output_bytes == 0`) come through here.
    async fn retire_task_inputs(&self, task: &SstCompactionTask, output_bytes: u64) -> Result<()> {
        // TD-COMPACT-13: shared bounded-retry path; residual failures are
        // recorded as durable obligations and the task succeeds (the output is
        // published and correct — failing here only killed the follow-up chain
        // that re-drives retirement, the exact unrecoverable-defect mechanism).
        let retirement = self
            .retire_inputs_with_retry(&task.output_file, &task.input_files)
            .await;
        let failed = retirement.failed;

        // Bytes at rest, applied where the replacement is real: the output is
        // durable (both executors call this only after their commit returned).
        // Both sizes are final here — `output_bytes` is the upload count and
        // `task.input_bytes` was fixed when the task was built.
        //
        // The report is of what is on storage when this returns, on every
        // path. The output counts. Inputs whose retirement failed and whose
        // obligation was recorded are subtracted as if gone: the reconciler
        // deletes them later and reports nothing, so this is the one place
        // they leave the figure. Inputs whose obligation could NOT be recorded
        // stay on storage with nobody to delete them, so they are sized and
        // kept. Before, the unrecordable path reported nothing at all, and
        // the inputs it had already deleted stayed in the figure for good.
        let output_bytes = i64::try_from(output_bytes).unwrap_or(i64::MAX);
        let input_bytes = i64::try_from(task.input_bytes).unwrap_or(i64::MAX);
        let retired_bytes = if retirement.unrecorded.is_some() {
            let present = self.bytes_still_present(&failed).await;
            input_bytes.saturating_sub(i64::try_from(present).unwrap_or(i64::MAX))
        } else {
            input_bytes
        };
        crate::storage::at_rest::record_collection_bytes(
            task.collection_object_id,
            output_bytes.saturating_sub(retired_bytes),
        );

        self.refresh_centroid_directory(&task.output_file).await;
        // `retire_inputs_with_retry` already reported the pending inputs and,
        // when it happened, the unrecordable obligation.
        if let Some(error) = retirement.unrecorded {
            return Err(error.into());
        }
        Ok(())
    }

    /// Execute the bounded construction selected by dual-resource admission.
    /// Inputs remain authoritative until the final PAX has been uploaded and
    /// atomically published; every scratch owner is RAII-cleaned on error.
    /// Local-spill executor entry. The spill writer emits coalesced RaBitQ, so
    /// the collection's base quant decides admission BEFORE any scratch work:
    /// * RaBitQ: compact; the exact tier follows the intersection rule.
    /// * RawF32 (`pax_vector_format:off` / kill-switch): compact to RaBitQ +
    ///   the exact tier when every input is exact — the values stay exact and
    ///   only the encoding cost changes; otherwise decline.
    /// * anything else (e.g. SQ8): decline — there is no spill form that keeps
    ///   the collection's chosen base quant.
    ///
    /// A declined task is `Ok(Err(reason))` (typed, not an error); an input the
    /// tier probe cannot read aborts with `Err` and keeps the inputs.
    #[cfg(test)]
    pub(crate) async fn test_perform_local_spill_compaction(
        &self,
        task: &SstCompactionTask,
    ) -> Result<std::result::Result<EnhancedSstCompactionStats, CompactionDeclineReason>> {
        let plan = CompactionResourcePlan {
            mode: CompactionExecutionMode::LocalSpill,
            memory_bytes: 16 * 1024 * 1024,
            scratch_bytes: 16 * 1024 * 1024,
        };
        self.perform_local_spill_compaction(task, plan).await
    }

    async fn perform_local_spill_compaction(
        &self,
        task: &SstCompactionTask,
        plan: CompactionResourcePlan,
    ) -> Result<std::result::Result<EnhancedSstCompactionStats, CompactionDeclineReason>> {
        use proximadb_block_format::VectorQuant;
        if compaction_output_format(&task.input_files) != BlockFormat::PaxBlock
            || task
                .input_files
                .iter()
                .any(|path| path.extension().and_then(|value| value.to_str()) != Some("pax"))
        {
            return Err(crate::core::StorageError::SstEngine(
                "local-spill compaction currently requires PAX-only inputs".to_string(),
            ));
        }
        let input_tiers = crate::storage::engines::sst::segment_format::pax_compaction_input_tiers(
            &self.filesystem_port(),
            &task.input_files,
        )
        .await
        .map_err(|error| {
            crate::core::StorageError::SstEngine(format!(
                "local-spill compaction aborted, inputs kept: {error}"
            ))
        })?;
        let f32_tier = match task.resolved_vector_quant() {
            VectorQuant::RaBitQ => input_tiers.f32_tier,
            VectorQuant::RawF32 if input_tiers.f32_tier => true,
            // Delete markers only: there is no vector to keep exact.
            VectorQuant::RawF32 if !input_tiers.carries_vectors => false,
            VectorQuant::RawF32 => return Ok(Err(CompactionDeclineReason::SpillInputsNotExact)),
            _ => return Ok(Err(CompactionDeclineReason::SpillBaseQuantUnsupported)),
        };
        self.perform_local_spill_compaction_admitted(task, plan, f32_tier)
            .await
            .map(Ok)
    }

    async fn perform_local_spill_compaction_admitted(
        &self,
        task: &SstCompactionTask,
        plan: CompactionResourcePlan,
        f32_tier: bool,
    ) -> Result<EnhancedSstCompactionStats> {
        use crate::storage::engines::sst::compaction_spill::{
            ExternalClusterOutput, ExternalMvccOutput, SpillTaskScratch, cluster_external_mvcc,
            resolve_external_mvcc_from_segments,
        };

        enum SpillOrdering {
            Ivf(Box<ExternalClusterOutput>),
            Mvcc(ExternalMvccOutput),
        }

        if compaction_output_format(&task.input_files) != BlockFormat::PaxBlock
            || task
                .input_files
                .iter()
                .any(|path| path.extension().and_then(|value| value.to_str()) != Some("pax"))
        {
            return Err(crate::core::StorageError::SstEngine(
                "local-spill compaction currently requires PAX-only inputs".to_string(),
            ));
        }
        let scratch_owner = self.spill_scratch_owner.as_ref().ok_or_else(|| {
            crate::core::StorageError::SstEngine(
                "local-spill execution has no process-owned scratch namespace".to_string(),
            )
        })?;
        let start_time = std::time::Instant::now();
        let mut memtrace = CompactionMemTrace::new();
        let cache_on_write = std::env::var("PROXIMADB_CACHE_ON_WRITE")
            .ok()
            .and_then(|value| crate::core::config::CacheOnWritePolicy::parse(&value))
            .unwrap_or(self.config.cache_on_write);
        let run_buffer_bytes = (plan.memory_bytes / 4).clamp(1024 * 1024, 64 * 1024 * 1024);
        let merge_fan_in = 32usize;
        let input_paths = task
            .input_files
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        let output_path = task.output_file.to_string_lossy().into_owned();
        let direct_remote_publication =
            crate::storage::engines::sst::staged_write::StagedSegmentWrite::is_remote_target(
                &output_path,
            );
        if direct_remote_publication {
            let output_filesystem = self
                .filesystem_factory
                .get_filesystem(&output_path)
                .map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "resolve local-spill publication backend: {error}"
                    ))
                })?;
            if !output_filesystem.supports_bounded_local_file_write() {
                return Err(crate::core::StorageError::SstEngine(format!(
                    "{} backend does not guarantee bounded local-file publication for {output_path}",
                    output_filesystem.filesystem_type()
                )));
            }
        }
        let mut task_scratch = SpillTaskScratch::begin(
            scratch_owner.path(),
            task.collection_object_id,
            task.level,
            &input_paths,
            task.input_bytes,
            &output_path,
            plan.memory_bytes,
            plan.scratch_bytes,
        )
        .map_err(|error| {
            crate::core::StorageError::SstEngine(format!(
                "initialize local-spill task scratch: {error}"
            ))
        })?;
        let scratch_root = task_scratch.path().to_path_buf();

        #[cfg(feature = "cold-deletion-vectors")]
        let dv_store = self.dv_store();
        #[cfg(feature = "cold-deletion-vectors")]
        let deleted_positions = {
            let mut all = Vec::with_capacity(input_paths.len());
            for path in &input_paths {
                dv_store.reload(path).await.map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "local-spill compaction DV reload failed for {path}; refusing to compact without authoritative DV: {error}"
                    ))
                })?;
                let positions = if let Some(vector) = dv_store.get(path).await {
                    vector.deleted_positions().into_iter().collect()
                } else {
                    std::collections::HashSet::new()
                };
                all.push(positions);
            }
            all
        };
        #[cfg(not(feature = "cold-deletion-vectors"))]
        let deleted_positions: Vec<std::collections::HashSet<u32>> = Vec::new();

        let (winners, input_stats) = resolve_external_mvcc_from_segments(
            self.filesystem_factory.as_ref(),
            &input_paths,
            &scratch_root,
            run_buffer_bytes,
            merge_fan_in,
            Self::current_time_ns(),
            self.dead_winners(task).await,
            &[],
            &[],
            None,
            &deleted_positions,
        )
        .await
        .map_err(|error| {
            crate::core::StorageError::SstEngine(format!(
                "local-spill ranged MVCC pass failed: {error}"
            ))
        })?;
        let mvcc_stats = *winners.stats();
        memtrace.stage(
            "spill_mvcc_resolved",
            usize::try_from(mvcc_stats.output_records).unwrap_or(usize::MAX),
        );
        task_scratch
            .update_phase("mvcc-resolved", Some(&input_stats.source_sizes))
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "update local-spill MVCC manifest: {error}"
                ))
            })?;
        if mvcc_stats.output_records == 0 {
            task_scratch
                .update_phase("empty-retirement", None)
                .map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "update empty local-spill manifest: {error}"
                    ))
                })?;
            self.retire_task_inputs(task, 0).await?;
            {
                use crate::metrics::operational_metrics as metrics;
                metrics::COMPACTIONS_TOTAL.inc();
                metrics::COMPACTION_BYTES_READ_TOTAL.inc_by(task.input_bytes);
                metrics::COMPACTION_SECONDS.observe(start_time.elapsed().as_secs_f64());
            }
            return Ok(EnhancedSstCompactionStats {
                base_stats: SstCompactionStats {
                    total_compactions: 1,
                    bytes_written: 0,
                    bytes_read: task.input_bytes,
                    files_merged: task.input_files.len() as u64,
                    avg_compaction_time_ms: start_time.elapsed().as_millis() as u64,
                    last_compaction_time: Some(Utc::now()),
                    expired_records_deleted: 0,
                    tombstones_removed: 0,
                },
                deleted_vector_ids: Vec::new(),
                merged_vectors: Vec::new(),
                recommend_full_rebuild: false,
            });
        }

        let use_ivf = crate::storage::engines::sst::block_cluster::block_cluster_enabled()
            && crate::storage::engines::sst::block_cluster::ivf_probe_enabled()
            // Kept markers have no vector to train on.
            && mvcc_stats.records_with_vector >= 64;
        let ordering = if use_ivf {
            task_scratch
                .update_phase("ivf-ordering", None)
                .map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "update local-spill IVF manifest: {error}"
                    ))
                })?;
            // TD-PAXDIR-1 D3: classify with the collection's shared model.
            let collection_model = self.shared_collection_model(task).await;
            let model_scope =
                CollectionModelScope::enter(collection_model, task.calibration_metric());
            let clustered = cluster_external_mvcc(
                winners,
                &scratch_root,
                run_buffer_bytes,
                merge_fan_in,
                plan.memory_bytes,
                task.output_file.to_str(),
            );
            drop(model_scope);
            SpillOrdering::Ivf(Box::new(clustered.map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "local-spill IVF ordering failed: {error}"
                ))
            })?))
        } else {
            SpillOrdering::Mvcc(winners)
        };
        memtrace.stage(
            "spill_ordering_ready",
            usize::try_from(mvcc_stats.output_records).unwrap_or(usize::MAX),
        );
        task_scratch
            .update_phase("pax-construction", None)
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "update local-spill PAX manifest: {error}"
                ))
            })?;
        // The spill writer already owns a complete local PAX. Object-store
        // multipart uploads keep parts invisible until their final block-list
        // commit, so uploading that file once to its unique final key is the
        // atomic publication boundary. A remote `__compact` upload followed by
        // COPY adds another full-object operation; the Azure fallback also
        // materializes the entire multi-GiB object in process. Local files keep
        // the coordinator's staging + atomic rename path.
        let staging_config = atomic_coordinator_staging(task)?;
        let atomic_operation = if let Some(coordinator) = &self.atomic_coordinator {
            Some(
                if direct_remote_publication {
                    coordinator
                        .begin_zero_copy_managed_operation(&staging_config)
                        .await
                } else {
                    coordinator.begin_atomic_operation(&staging_config).await
                }
                .and_then(|operation| {
                    // TD-TIER-1 SC5: the move to the final key carries the tier.
                    coordinator
                        .set_operation_access_tier(&operation.operation_id, task.access_tier)?;
                    Ok(operation)
                })
                .map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "begin local-spill atomic publication: {error}"
                    ))
                })?,
            )
        } else {
            None
        };
        let publication_target = if direct_remote_publication {
            output_path.clone()
        } else if let Some(operation) = &atomic_operation {
            let filename = task
                .output_file
                .file_name()
                .and_then(|value| value.to_str())
                .ok_or_else(|| {
                    crate::core::StorageError::SstEngine(
                        "local-spill output has no UTF-8 filename".to_string(),
                    )
                })?;
            format!(
                "{}/{}",
                operation.staging_url.trim_end_matches('/'),
                filename
            )
        } else {
            output_path.clone()
        };

        let write_result: Result<(
            u64,
            crate::storage::engines::sst::staged_write::StagedSegmentWrite,
        )> = async {
            let staged = crate::storage::engines::sst::staged_write::StagedSegmentWrite::begin_in(
                &publication_target,
                &scratch_root,
            )
            .await
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "prepare local-spill publication: {error}"
                ))
            })?
            // TD-TIER-1 SC5: a direct remote publication uploads to the FINAL
            // key, so the upload itself carries the tier; a staged upload
            // keeps the account default (the move applies it).
            .with_access_tier(if direct_remote_publication {
                task.access_tier
            } else {
                None
            });
            let target_block = task
                .block_size_kb
                .and_then(|kilobytes| usize::try_from(kilobytes).ok())
                .and_then(|kilobytes| kilobytes.checked_mul(1024));
            let collection_id = task.collection_identity.collection_id.to_string();
            let model = match &ordering {
                SpillOrdering::Ivf(output) => Some(output.model().clone()),
                SpillOrdering::Mvcc(_) => None,
            };
            // TD-PAXRG-1 / TD-READFID-2: the exact tier was resolved by the
            // spill entry from the inputs (intersection rule, port reads).
            // Resolve schema_fingerprint via catalog lookup or bounded 64-byte
            // ranged header reads (NEVER full-object read_object_bytes in spill).
            let port = self.filesystem_port();
            let schema_fingerprint =
                crate::storage::engines::sst::segment_format::resolve_compaction_schema_fingerprint_bounded(
                    self.wal_context().map(std::sync::Arc::as_ref),
                    &port,
                    &task.input_files,
                    &collection_id,
                )
                .await;
            let shred_spec =
                if crate::storage::engines::sst::segment_format::filter_region_write_enabled() {
                    Self::extract_shred_spec_from_inputs(&port, &task.input_files).await
                } else {
                    Vec::new()
                };
            let mut writer =
                crate::storage::engines::sst::segment_format::pax_spill_compaction_writer(
                    Path::new(staged.local_path()),
                    &scratch_root,
                    &collection_id,
                    schema_fingerprint,
                    1,
                    proximadb_block_format::VectorQuant::Sq8,
                    f32_tier,
                    // TD-PAXRG-1: honour the producer-resolved rg switch
                    // (tag > env > default), as the canonical arms now do.
                    task.rg_layout.unwrap_or_else(
                        crate::storage::engines::sst::segment_format::rg_layout_enabled,
                    ),
                    target_block,
                    usize::try_from(mvcc_stats.output_records).map_err(|_| {
                        crate::core::StorageError::SstEngine(
                            "local-spill output row count exceeds usize".to_string(),
                        )
                    })?,
                    mvcc_stats.records_with_vector > 0,
                    shred_spec,
                    model,
                )
                .map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "create disk-backed PAX writer: {error}"
                    ))
                })?;
            let mut append = |mut record: ProximaRecord| {
                if let Some(target) = task.precision_hint {
                    for embedding in &mut record.embeddings {
                        embedding.coerce_to_precision(target);
                    }
                }
                writer.add_record(&record).map_err(|error| {
                    crate::storage::engines::sst::error::SstError::Compaction(format!(
                        "append local-spill PAX row: {error}"
                    ))
                })
            };
            match &ordering {
                SpillOrdering::Ivf(output) => output.for_each_record(&mut append),
                SpillOrdering::Mvcc(output) => {
                    output.for_each_record(|item| append(item.into_record()))
                }
            }
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "stream local-spill rows into PAX: {error}"
                ))
            })?;
            writer.finish().map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "finish disk-backed PAX segment: {error}"
                ))
            })?;
            task_scratch
                .update_phase("uploading", None)
                .map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "update local-spill upload manifest: {error}"
                    ))
                })?;
            // Direct uploads publish here; coordinator-managed staging is
            // covered by the finalization guard below.
            let _publication_invalidation = if direct_remote_publication
                || atomic_operation.is_none()
            {
                guard_compaction_publication(self.filesystem_factory.as_ref(), &task.output_file)
            } else {
                None
            };
            let bytes = staged
                .upload_bounded_retaining_local(&self.filesystem_port())
                .await
                .map_err(|error| {
                    crate::core::StorageError::SstEngine(format!(
                        "upload local-spill PAX segment: {error}"
                    ))
                })?;
            Ok((bytes, staged))
        }
        .await;

        let (bytes_written, staged) = match write_result {
            Ok(output) => output,
            Err(error) => {
                if let (Some(coordinator), Some(operation)) =
                    (&self.atomic_coordinator, &atomic_operation)
                {
                    let _ = coordinator
                        .abort_atomic_operation(
                            &operation.operation_id,
                            "local-spill construction or upload failed",
                        )
                        .await;
                }
                return Err(error);
            }
        };
        memtrace.stage(
            "spill_pax_uploaded",
            usize::try_from(mvcc_stats.output_records).unwrap_or(usize::MAX),
        );
        let publication_invalidation =
            guard_compaction_publication(self.filesystem_factory.as_ref(), &task.output_file);
        if let (Some(coordinator), Some(operation)) = (&self.atomic_coordinator, &atomic_operation)
            && let Err(error) = coordinator
                .finalize_atomic_operation(&operation.operation_id)
                .await
        {
            let _ = coordinator
                .abort_atomic_operation(
                    &operation.operation_id,
                    "local-spill atomic publication failed",
                )
                .await;
            return Err(crate::core::StorageError::SstEngine(format!(
                "publish local-spill PAX segment: {error}"
            )));
        }
        drop(publication_invalidation);
        #[cfg(test)]
        publication_checkpoint().await;
        if let Err(error) = task_scratch.update_phase("published", None) {
            warn!(%error, "Local-spill publication committed but manifest update failed");
        }

        // D6 for the disk-backed writer: promote from the retained local PAX
        // only after the final path is visible. Cloud scratch still exists at
        // `staged.local_path()`; a local atomic rename moves that file to the
        // task output, so select whichever path remains present.
        if cache_on_write.includes_invariants()
            && let Some((invariants, survivor)) =
                crate::storage::engines::sst::core::get_warm_tier_caches()
        {
            // The retained scratch file if it survives (cloud outputs keep
            // it); otherwise the published file, but only when the output is
            // local. An object-store output has no local path to fall back to
            // (string-stripping its URL yields an `az://...` "path"), so skip.
            let retained_path = Path::new(staged.local_path());
            let cache_source = if retained_path.exists() {
                Some(retained_path)
            } else {
                crate::storage::engines::sst::staged_write::StagedSegmentWrite::local_path_of(
                    &output_path,
                )
                .map(Path::new)
            };
            match cache_source {
                None => debug!(
                    output = %output_path,
                    "post-publication cache promotion skipped: no local copy of a remote output"
                ),
                Some(cache_source) => match
                    crate::storage::engines::sst::segment_format::install_pax_cache_seed_from_local_file(
                        &output_path,
                        cache_source,
                        cache_on_write.includes_survivors(),
                        Some(&invariants),
                        Some(&survivor),
                    )
                    .await
                {
                    Ok(seeded_to_disk) => info!(
                        output = %output_path,
                        source = %cache_source.display(),
                        seeded_to_disk,
                        include_survivors = cache_on_write.includes_survivors(),
                        "post-publication local-spill cache promotion completed"
                    ),
                    Err(error) => warn!(
                        output = %output_path,
                        source = %cache_source.display(),
                        %error,
                        "post-publication local-spill cache promotion failed"
                    ),
                },
            }
        }
        // TD-TIER-1 SC4-4: a grant covering this collection makes the output
        // resident in full from the retained local file (no GET),
        // independent of the cache-on-write policy. Inert without a grant.
        {
            let retained_path = Path::new(staged.local_path());
            let source = if retained_path.exists() {
                Some(retained_path)
            } else {
                crate::storage::engines::sst::staged_write::StagedSegmentWrite::local_path_of(
                    &output_path,
                )
                .map(Path::new)
            };
            match source {
                None => debug!(
                    output = %output_path,
                    "TD-TIER-1 SC4: residency seed skipped: no local copy of a remote output"
                ),
                Some(source) => {
                    if let Err(error) =
                        crate::storage::engines::sst::segment_io::seed_object_from_local_file(
                            &output_path,
                            source,
                        )
                        .await
                    {
                        warn!(output = %output_path, %error, "TD-TIER-1 SC4: output residency seed failed");
                    }
                }
            }
        }
        drop(staged);

        self.retire_task_inputs(task, bytes_written)
            .await
            .map_err(|error| {
                crate::core::StorageError::SstEngine(format!(
                    "local-spill compaction published {} but input retirement failed: {error}",
                    task.output_file.display()
                ))
            })?;
        if let Err(error) = task_scratch.update_phase("retired", None) {
            warn!(%error, "Local-spill retirement committed but manifest update failed");
        }
        memtrace.stage(
            "spill_inputs_retired",
            usize::try_from(mvcc_stats.output_records).unwrap_or(usize::MAX),
        );

        let elapsed = start_time.elapsed();
        let cluster_stats = match &ordering {
            SpillOrdering::Ivf(output) => Some(*output.stats()),
            SpillOrdering::Mvcc(_) => None,
        };
        info!(
            input_files = task.input_files.len(),
            input_bytes = task.input_bytes,
            output_bytes = bytes_written,
            input_records = mvcc_stats.input_records,
            output_records = mvcc_stats.output_records,
            mvcc_scratch_bytes = mvcc_stats.scratch_bytes_written,
            input_range_reads = input_stats.block_range_reads + input_stats.sq8_range_reads,
            largest_input_range_bytes = input_stats.largest_range_bytes,
            ivf_scratch_bytes = cluster_stats.map_or(0, |stats| stats.scratch_bytes_written),
            elapsed_ms = elapsed.as_millis(),
            "Local-spill compaction completed"
        );
        {
            use crate::metrics::operational_metrics as metrics;
            metrics::COMPACTIONS_TOTAL.inc();
            metrics::COMPACTION_BYTES_READ_TOTAL.inc_by(task.input_bytes);
            metrics::COMPACTION_BYTES_WRITTEN_TOTAL.inc_by(bytes_written);
            metrics::COMPACTION_SECONDS.observe(elapsed.as_secs_f64());
        }
        Ok(EnhancedSstCompactionStats {
            base_stats: SstCompactionStats {
                total_compactions: 1,
                bytes_written,
                bytes_read: task.input_bytes,
                files_merged: task.input_files.len() as u64,
                avg_compaction_time_ms: elapsed.as_millis() as u64,
                last_compaction_time: Some(Utc::now()),
                expired_records_deleted: 0,
                tombstones_removed: 0,
            },
            deleted_vector_ids: Vec::new(),
            merged_vectors: Vec::new(),
            recommend_full_rebuild: false,
        })
    }

    /// Unified canonical-record compaction path.
    pub async fn perform_compaction_enhanced(
        &self,
        task: &SstCompactionTask,
        _config: &SstConfig,
        atomic_coordinator: Option<Arc<TransactionCoordinator>>,
        // M1-3 (ADR-049): compression only applied to the retired ProximaBlocks
        // streaming writer; PAX/Arrow compaction don't take it. Kept on the
        // signature for API stability and still logged below.
        compression_config: Option<crate::proto::proximadb_v1::CompressionConfig>,
    ) -> Result<EnhancedSstCompactionStats> {
        debug!(
            "🚀 UNIFIED COMPACTION: Single optimized path for {} files at level {}",
            task.input_files.len(),
            task.level
        );

        // Single canonical path: no legacy DTO conversion between reader,
        // MVCC resolution, and writer.
        self.perform_unified_canonical_compaction(
            task,
            _config,
            atomic_coordinator,
            compression_config,
            MergedVectorTracking::Enabled,
        )
        .await
    }

    /// Convert zero-copy stats to enhanced stats format
    #[allow(dead_code)]
    fn convert_zero_copy_stats_to_enhanced(
        &self,
        stats: ZeroCopyCompactionStats,
    ) -> EnhancedSstCompactionStats {
        // For zero-copy compaction, we don't have VectorRecords but we DO have counts
        // Create placeholder VectorRecords just for counting purposes
        let merged_vectors = (0..stats.records_written)
            .map(|_| VectorRecord::default())
            .collect();

        EnhancedSstCompactionStats {
            base_stats: SstCompactionStats {
                total_compactions: 1,
                bytes_written: stats.bytes_written,
                bytes_read: stats.bytes_read,
                files_merged: stats.files_compacted as u64,
                avg_compaction_time_ms: stats.compaction_time_ms,
                last_compaction_time: Some(chrono::Utc::now()),
                expired_records_deleted: stats.records_deleted,
                tombstones_removed: stats.tombstoned_ids.len() as u64,
            },
            deleted_vector_ids: stats.deleted_vector_ids,
            merged_vectors, // Use placeholder records for accurate counting
            recommend_full_rebuild: stats.recommend_index_rebuild,
        }
    }

    /// TD-DELVEC-1 WI-6: collect the oids deleted (DV bit set) across the input
    /// segments, so the compaction merge can physically drop them. Reads each
    /// input's DV (`{input}.dv`, disk-authoritative) + the segment's OID resolver
    /// footer region (position → oid). The canonical merge loses each record's
    /// source segment/position, so this is computed up front from the inputs.
    /// Feature-gated.
    #[cfg(all(test, feature = "cold-deletion-vectors"))]
    pub(crate) async fn build_deleted_oids(
        filesystem: &crate::storage::persistence::filesystem::FilesystemFactory,
        dv_store: &crate::storage::engines::sst::deletion_vector_store::DeletionVectorStore,
        input_files: &[std::path::PathBuf],
    ) -> std::collections::HashSet<String> {
        use crate::storage::engines::sst::oid_resolve::read_segment_resolver;
        let mut deleted = std::collections::HashSet::new();
        for input in input_files {
            let path = input.to_string_lossy().into_owned();
            // Absent `.dv` → no deletes for this segment (load is a no-op).
            let _ = dv_store.load(&path).await;
            let Some(vdv) = dv_store.get(&path).await else {
                continue;
            };
            let positions = vdv.deleted_positions();
            if positions.is_empty() {
                continue;
            }
            let Ok(Some(resolver)) = read_segment_resolver(filesystem, &path).await else {
                continue;
            };
            for pos in positions {
                if let Some(oid) = resolver.oid_at(pos) {
                    deleted.insert(oid.to_string());
                }
            }
        }
        deleted
    }

    /// Canonical compaction path: `ProximaRecord` ownership flows from the
    /// mixed-format reader through MVCC into the PAX/Arrow writer.
    async fn perform_unified_canonical_compaction(
        &self,
        task: &SstCompactionTask,
        config: &SstConfig,
        atomic_coordinator: Option<Arc<TransactionCoordinator>>,
        compression_config: Option<crate::proto::proximadb_v1::CompressionConfig>,
        merged_vector_tracking: MergedVectorTracking,
    ) -> Result<EnhancedSstCompactionStats> {
        debug!(
            "🚀 UNIFIED COMPACTION: canonical record path with compression: {:?}",
            compression_config
                .as_ref()
                .map(|c| format!("algorithm={}, level={:?}", c.algorithm, c.level))
        );
        let start_time = std::time::Instant::now();

        // Stage-boundary RSS checkpoints (env-gated, PROXIMADB_TRACE_COMPACTION_MEM).
        let mut memtrace = CompactionMemTrace::new();

        // Canonical ownership from reader through writer. The former legacy
        // VectorRecord pivot cloned vectors/properties, dropped record-envelope
        // fields, and then re-expanded the same corpus for MVCC and writing.
        let mut all_records: Vec<ProximaRecord> = Vec::new();
        let mut bytes_read = 0u64;

        debug!(
            "🚀 UNIFIED: Merging {} input files for level {} (canonical record path)",
            task.input_files.len(),
            task.level
        );

        #[cfg(feature = "cold-deletion-vectors")]
        let dv_store = self.dv_store();

        for input_file in &task.input_files {
            let input_path = input_file.to_string_lossy();

            match self.read_all_records_from_file_unified(&input_path).await {
                Ok(records) => {
                    // Per-file checkpoint: catches reader-side residue (decoded
                    // blocks, whole-file byte copies) accumulating across files.
                    memtrace.stage("input_file_read", records.len());
                    info!(
                        "✅ Extracted {} canonical records from {}",
                        records.len(),
                        input_path
                    );
                    // TD-COMPACT-1 S2: resolve metadata from the URL's backend.
                    // A task may contain `az://`, `s3://`, or `file://` inputs;
                    // pinning this call to the local filesystem made cloud
                    // throughput report zero even though the read succeeded.
                    match self.filesystem_factory.metadata(&input_path).await {
                        Ok(metadata) => bytes_read += metadata.size,
                        Err(error) => warn!(
                            "compaction throughput: cannot size input {input_path}: {error} \
                             (bytes_read will under-report)"
                        ),
                    }

                    if records.is_empty() {
                        warn!("No records extracted from SST file: {}", input_path);
                    }

                    // TD-DELVEC-1 WI-6 + TD-DELVEC-2 Step 1: filter DV-deleted
                    // rows PER-SEGMENT BY ROW POSITION (never globally by OID).
                    // Under supersede-on-upsert, an older segment S1 has v1's
                    // position marked deleted while newer segment S2 holds live
                    // v2 with the same OID; global OID filtering would destroy
                    // live v2. Positional filtering drops only S1's superseded
                    // row while keeping S2's live v2 intact.
                    #[cfg(feature = "cold-deletion-vectors")]
                    let records = {
                        dv_store.reload(&input_path).await.map_err(|error| {
                            crate::core::StorageError::SstEngine(format!(
                                "canonical compaction DV reload failed for {input_path}; refusing to compact without authoritative DV: {error}"
                            ))
                        })?;
                        if let Some(vdv) = dv_store.get(&input_path).await {
                            let positions: std::collections::HashSet<u32> =
                                vdv.deleted_positions().into_iter().collect();
                            if !positions.is_empty() {
                                let mut kept = Vec::with_capacity(records.len());
                                for (pos, record) in records.into_iter().enumerate() {
                                    if !positions.contains(&(pos as u32)) {
                                        kept.push(record);
                                    }
                                }
                                kept
                            } else {
                                records
                            }
                        } else {
                            records
                        }
                    };

                    all_records.extend(records);
                }
                Err(e) => {
                    // TD-COMPACT-13: FAIL CLOSED. A partial merge that publishes
                    // and then retires ALL inputs would delete the only copy of
                    // the unread rows. Failing leaves every input intact (and,
                    // post- ledger, loud). Poison-input lockout is accepted as
                    // strictly better than silent loss (TD-COMPACT-13
                    // follow-up).
                    return Err(crate::core::StorageError::SstEngine(format!(
                        "input unreadable; refusing to publish a partial merge of {}                          (failed input: {}): {e}",
                        task.output_file.display(),
                        input_path
                    )));
                }
            }
        }

        memtrace.stage("all_records_extended", all_records.len());
        info!(
            "✅ Collected {} canonical records from {} input files",
            all_records.len(),
            task.input_files.len()
        );

        if let Some(record) = all_records.first() {
            memtrace.sample_record(record);
        }

        let mut prepared = Self::prepare_canonical_records(
            all_records,
            Self::current_time_ns(),
            self.dead_winners(task).await,
            merged_vector_tracking,
        );
        memtrace.stage("mvcc_resolved_in_place", prepared.records.len());
        info!(
            "🔍 UNIFIED COMPACTION: MVCC resolution retained {} canonical records",
            prepared.records.len()
        );

        let expired_records_count = prepared.expired_records_count;
        let tombstones_removed_count = prepared.tombstones_removed_count;
        // Do NOT emit DV-dropped OIDs into `deleted_vector_ids`: under
        // TD-DELVEC-2 supersede-on-upsert, a DV bit on an input segment means
        // either "deleted" OR "superseded by a live newer version" that may
        // reside in a segment outside `task.input_files` or in the WAL
        // memtable. Emitting DV-dropped OIDs from a partial-subset compaction
        // would falsely remove live updated vectors from AXIS indexes (matching
        // `perform_local_spill_compaction`, which also omits them).
        let deleted_vector_ids = std::mem::take(&mut prepared.deleted_vector_ids);
        let merged_vectors = std::mem::take(&mut prepared.merged_vectors);
        let mut records = prepared.records;

        // Log cleanup statistics
        if expired_records_count > 0 || tombstones_removed_count > 0 {
            info!(
                "🧹 LSM COMPACTION CLEANUP: {} expired records deleted, {} old tombstones removed",
                expired_records_count, tombstones_removed_count
            );
        }

        // Precision is a writer-boundary policy and applies uniformly to PAX
        // and Arrow. Canonical input already preserves non-fp32 payloads; the
        // hint only coerces when the collection policy explicitly requests it.
        if let Some(target) = task.precision_hint {
            for record in &mut records {
                for cell in &mut record.embeddings {
                    cell.coerce_to_precision(target);
                }
            }
        }

        let records_len = records.len();

        // Handle empty records case - return early without writing SSTable
        if records.is_empty() {
            info!(
                "📋 SST COMPACTION: No records to compact after merging. Returning without writing SSTable."
            );
            return Ok(EnhancedSstCompactionStats {
                base_stats: SstCompactionStats {
                    total_compactions: 1,
                    bytes_written: 0,
                    bytes_read,
                    files_merged: task.input_files.len() as u64,
                    avg_compaction_time_ms: start_time.elapsed().as_millis() as u64,
                    last_compaction_time: Some(chrono::Utc::now()),
                    expired_records_deleted: expired_records_count,
                    tombstones_removed: tombstones_removed_count,
                },
                merged_vectors,
                deleted_vector_ids,
                recommend_full_rebuild: false,
            });
        }

        memtrace.stage("pre_write", records.len());

        // M1-3 (ADR-049): the legacy ProximaBlocks write arms (which needed a
        // block size + a writer-local filesystem factory + compression config)
        // are retired — compaction re-emits PAX (`write_pax_segment_compacted`) or
        // Arrow (`ArrowBlockWriter`), neither of which takes those.

        let cache_on_write = std::env::var("PROXIMADB_CACHE_ON_WRITE")
            .ok()
            .and_then(|value| crate::core::config::CacheOnWritePolicy::parse(&value))
            .unwrap_or(config.cache_on_write);
        let mut pax_cache_seed: Option<proximadb_storage_common::pax_block::PaxCacheSeed> = None;

        let bytes_written = if let Some(ref coordinator) = atomic_coordinator {
            // Use atomic operations for compaction
            info!("🔒 LSM COMPACTION: Using atomic operations for compaction_info");

            // Create staging configuration
            // Don't include collection_id in StagingConfig - the base_url already points to the final location
            let staging_config = StagingConfig {
                base_url: task
                    .output_file
                    .parent()
                    .ok_or_else(|| {
                        crate::core::StorageError::SstEngine("Invalid output file path".to_string())
                    })?
                    .to_string_lossy()
                    .to_string(),
                collection_id: None, // Don't add /collections/{id} structure
                operation_type: TransactionStageType::Compaction,
                skip_uuid_subdir: true, // Use simple __compact directory without UUID subdirectory
                ..Default::default()
            };

            // Begin atomic operation
            let atomic_op = coordinator
                .begin_atomic_operation(&staging_config)
                .await
                .map_err(|e| {
                    crate::core::StorageError::SstEngine(format!(
                        "Failed to begin atomic operation: {}",
                        e
                    ))
                })?;

            // TD-TIER-1 SC5: the move to the final key carries the tier.
            coordinator
                .set_operation_access_tier(&atomic_op.operation_id, task.access_tier)
                .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;

            debug!(
                "Started atomic operation {} for compaction_info",
                atomic_op.operation_id
            );

            // Get the staging filename
            let staging_filename = task
                .output_file
                .file_name()
                .ok_or_else(|| {
                    crate::core::StorageError::SstEngine("Invalid output filename".to_string())
                })?
                .to_string_lossy()
                .to_string();

            // Write the merged segment via a staged write (TD-OBJSTORE-4
            // defect-6 class): the writers below are LOCAL-file writers, and a
            // CLOUD staging URL string-stripped into a "path" writes the output
            // to a literal local `az:...` directory — the promote then stages
            // nothing, compaction false-succeeds, and the INPUT segments (the
            // only copies) get deleted. Stage locally, upload on finalize.
            let staging_file_url = format!(
                "{}/{}",
                atomic_op.staging_url.trim_end_matches('/'),
                staging_filename
            );
            let staged = crate::storage::engines::sst::staged_write::StagedSegmentWrite::begin(
                &staging_file_url,
            )
            .await
            .map_err(|e| {
                crate::core::StorageError::SstEngine(format!("staged compaction write: {e}"))
            })?;
            let staging_file_path = PathBuf::from(staged.local_path());
            debug!("Writing to staging path: {}", staging_file_path.display());

            // Check block format and use appropriate writer
            let block_format = compaction_output_format(&task.input_files);
            debug!("🔍 COMPACTION: Using block format: {:?}", block_format);

            match block_format {
                // M1-3 (ADR-049): ProximaBlocks is folded into PaxBlock — the
                // legacy `.sst` streaming write is retired, so compaction always
                // re-emits PAX for non-Arrow output (unreachable here anyway, since
                // `compaction_output_format` never returns ProximaBlocks).
                BlockFormat::PaxBlock | BlockFormat::ProximaBlocks => {
                    // P3 Phase E: compact to a `.pax` segment, re-encoding the merged
                    // records with RaBitQ. Mixed-read-safe — source segments may be
                    // legacy `.sst` or `.pax` (canonical records already merged them); the
                    // rewrite emits the configured PAX format. The output filename is
                    // format-aware (`.pax`) via `generate_output_file_path`, so
                    // discovery + the cascade dispatch route it correctly.
                    let collection_id = self
                        .extract_collection_id_from_paths(&task.input_files)
                        .unwrap_or_else(|_| "default".to_string());
                    if let Some(parent) = staging_file_path.parent() {
                        std::fs::create_dir_all(parent)
                            .map_err(crate::core::StorageError::DiskIO)?;
                    }
                    // TD-READFID-2: the exact tier (intersection rule) and the
                    // source tier-2 rerank quant (SQ8/FP16/f32) are read from the
                    // inputs through the filesystem port — inputs are storage
                    // URLs, which `std::fs` cannot open.
                    // A probe READ failure aborts here, before any output is
                    // written or any input retired: classifying it as "not
                    // exact" would publish a tierless output and delete the
                    // only exact copies (TD-READFID-2 review).
                    let input_tiers = crate::storage::engines::sst::segment_format::pax_compaction_input_tiers_for_records(
                        &self.filesystem_port(),
                        &task.input_files,
                        &records,
                    )
                    .await
                    .map_err(|error| {
                        crate::core::StorageError::SstEngine(format!(
                            "compaction aborted, inputs kept: {error}"
                        ))
                    })?;
                    let rerank_quant = input_tiers.rerank_quant;
                    // TD-READFID-2 review: the collection's base quant, resolved
                    // exactly as flush resolves it (never a hardcoded RaBitQ).
                    let (base_quant, f32_tier) = task.pax_output_encoding(&input_tiers);
                    // TD-COMPACT-2 root cause: this argument is the collection's
                    // embedding-MODALITY count, not the record count. Passing
                    // `records.len()` made the block writer allocate one embedding
                    // column buffer PER RECORD (105k columns for a 105k-record
                    // compaction → ~40 GB of untracked per-block row buffers and
                    // ~42 s/block serializing all-null stripes). Derive it from the
                    // merged records (compaction has no collection config in hand).
                    let embedding_count = records
                        .iter()
                        .map(|r| r.embeddings.len())
                        .max()
                        .unwrap_or(1)
                        .max(1);
                    // TD-FPRUNE-1 A1: preserve the shredded filterable-tag columns
                    // across compaction. Rebuild the P-Shred spec from an input
                    // segment's SELF-DESCRIBING footer `shred_field_map` (no catalog
                    // / schema in hand at compaction). The merged records keep their
                    // `props` (ADR-055), so re-shred with the same spec reproduces
                    // the columns. Empty (legacy/non-shredded inputs) ⇒ byte-identical.
                    let (shred_spec, schema_fingerprint, collection_model) =
                        self.pax_output_inheritance(task, &collection_id).await;
                    // Scoped to the synchronous write below.
                    let model_scope =
                        CollectionModelScope::enter(collection_model, task.calibration_metric());
                    if cache_on_write.includes_invariants() {
                        let write = crate::storage::engines::sst::segment_format::
                            write_pax_segment_compacted_with_cache_seed_shredded_with_fingerprint(
                                &staging_file_path,
                                &records,
                                &collection_id,
                                schema_fingerprint,
                                embedding_count,
                                base_quant,
                                rerank_quant,
                                f32_tier,
                                None,
                                cache_on_write.includes_survivors(),
                                &shred_spec,
                                task.output_file.to_str(),
                                task.rg_layout)
                            .map_err(|e| {
                                crate::core::StorageError::SstEngine(format!(
                                    "PAX compaction write failed: {e}"
                                ))
                            })?;
                        pax_cache_seed = write.cache_seed;
                    } else {
                        crate::storage::engines::sst::segment_format::write_pax_segment_compacted_shredded_with_fingerprint(
                            &staging_file_path,
                            &records,
                            &collection_id,
                            schema_fingerprint,
                            embedding_count,
                            base_quant,
                            rerank_quant,
                            f32_tier,
                            None,
                            &shred_spec,
                            task.output_file.to_str(),
                            task.rg_layout)
                        .map_err(|e| {
                            crate::core::StorageError::SstEngine(format!(
                                "PAX compaction write failed: {e}"
                            ))
                        })?;
                    }
                    drop(model_scope);
                    info!(
                        "✅ COMPACTION: Wrote {} records to PAX segment",
                        records.len()
                    );
                }
                BlockFormat::ArrowBlock => {
                    // Use ArrowBlockWriter for Arrow IPC format
                    debug!("🔍 COMPACTION: Using ArrowBlockWriter for Arrow format");

                    // Infer dimension from first record
                    let dimension = records
                        .first()
                        .and_then(|record| record.embeddings.first())
                        .map_or(128, |embedding| embedding.dim);

                    // Ensure parent directory exists
                    if let Some(parent) = staging_file_path.parent() {
                        std::fs::create_dir_all(parent)
                            .map_err(crate::core::StorageError::DiskIO)?;
                    }

                    let config = ArrowBlockConfig::new(dimension);
                    let mut writer = ArrowBlockWriter::new(&staging_file_path, config)
                        .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;

                    writer
                        .write_block(&records)
                        .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;
                    writer
                        .finalize()
                        .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;

                    info!(
                        "✅ COMPACTION: Wrote {} records to Arrow block",
                        records.len()
                    );
                }
            }

            // Promote the locally staged merged segment to the (possibly remote)
            // staging URL so the atomic commit has a real file to move.
            // finalize returns the byte count — do NOT probe the scratch path
            // afterwards (finalize removes it; the old post-finalize local
            // metadata probe made cloud compaction fail at 100%).
            let written_bytes = staged
                .finalize(&self.filesystem_port())
                .await
                .map_err(|e| {
                    crate::core::StorageError::SstEngine(format!(
                        "upload staged compaction segment: {e}"
                    ))
                })?;

            let publication_invalidation =
                guard_compaction_publication(self.filesystem_factory.as_ref(), &task.output_file);
            // Finalize atomic operation - this moves the file from staging to final location
            coordinator
                .finalize_atomic_operation(&atomic_op.operation_id)
                .await
                .map_err(|e| {
                    crate::core::StorageError::SstEngine(format!(
                        "Failed to finalize atomic operation: {}",
                        e
                    ))
                })?;

            drop(publication_invalidation);
            #[cfg(test)]
            publication_checkpoint().await;

            info!(
                "✅ LSM COMPACTION: Atomic operation {} completed successfully",
                atomic_op.operation_id
            );
            debug!("File should be at final location: {}", atomic_op.final_url);

            written_bytes
        } else {
            // Fallback to direct write (non-atomic)
            debug!("Writing directly to: {}", task.output_file.display());

            // Check block format and use appropriate writer
            let block_format = compaction_output_format(&task.input_files);
            debug!(
                "🔍 COMPACTION (non-atomic): Using block format: {:?}",
                block_format
            );

            match block_format {
                // M1-3 (ADR-049): ProximaBlocks is folded into PaxBlock — see the
                // atomic arm above (legacy `.sst` streaming write retired).
                BlockFormat::PaxBlock | BlockFormat::ProximaBlocks => {
                    // P3 Phase E: compact to a `.pax` segment (re-encode RaBitQ).
                    // See the atomic arm above; this is the non-atomic direct-write path.
                    let collection_id = self
                        .extract_collection_id_from_paths(&task.input_files)
                        .unwrap_or_else(|_| "default".to_string());
                    if let Some(parent) = task.output_file.parent() {
                        std::fs::create_dir_all(parent)
                            .map_err(crate::core::StorageError::DiskIO)?;
                    }
                    // TD-READFID-2: the exact tier (intersection rule) and the
                    // source tier-2 rerank quant (SQ8/FP16/f32) are read from the
                    // inputs through the filesystem port — inputs are storage
                    // URLs, which `std::fs` cannot open.
                    // A probe READ failure aborts here, before any output is
                    // written or any input retired: classifying it as "not
                    // exact" would publish a tierless output and delete the
                    // only exact copies (TD-READFID-2 review).
                    let input_tiers = crate::storage::engines::sst::segment_format::pax_compaction_input_tiers_for_records(
                        &self.filesystem_port(),
                        &task.input_files,
                        &records,
                    )
                    .await
                    .map_err(|error| {
                        crate::core::StorageError::SstEngine(format!(
                            "compaction aborted, inputs kept: {error}"
                        ))
                    })?;
                    let rerank_quant = input_tiers.rerank_quant;
                    // TD-READFID-2 review: the collection's base quant, resolved
                    // exactly as flush resolves it (never a hardcoded RaBitQ).
                    let (base_quant, f32_tier) = task.pax_output_encoding(&input_tiers);
                    // TD-COMPACT-2 root cause: embedding-MODALITY count, not the
                    // record count — see the atomic-path call above.
                    let embedding_count = records
                        .iter()
                        .map(|r| r.embeddings.len())
                        .max()
                        .unwrap_or(1)
                        .max(1);
                    // TD-FPRUNE-1 A1: preserve shredded filterable-tag columns across
                    // compaction (see the atomic arm above) — rebuild the spec from an
                    // input segment's self-describing footer.
                    let (shred_spec, schema_fingerprint, collection_model) =
                        self.pax_output_inheritance(task, &collection_id).await;
                    // Scoped to the synchronous write below.
                    let model_scope =
                        CollectionModelScope::enter(collection_model, task.calibration_metric());
                    if cache_on_write.includes_invariants() {
                        let write = crate::storage::engines::sst::segment_format::
                            write_pax_segment_compacted_with_cache_seed_shredded_with_fingerprint(
                                &task.output_file,
                                &records,
                                &collection_id,
                                schema_fingerprint,
                                embedding_count,
                                base_quant,
                                rerank_quant,
                                f32_tier,
                                None,
                                cache_on_write.includes_survivors(),
                                &shred_spec,
                                task.output_file.to_str(),
                                task.rg_layout)
                            .map_err(|e| {
                                crate::core::StorageError::SstEngine(format!(
                                    "PAX compaction write failed: {e}"
                                ))
                            })?;
                        pax_cache_seed = write.cache_seed;
                    } else {
                        crate::storage::engines::sst::segment_format::write_pax_segment_compacted_shredded_with_fingerprint(
                            &task.output_file,
                            &records,
                            &collection_id,
                            schema_fingerprint,
                            embedding_count,
                            base_quant,
                            rerank_quant,
                            f32_tier,
                            None,
                            &shred_spec,
                            task.output_file.to_str(),
                            task.rg_layout)
                        .map_err(|e| {
                            crate::core::StorageError::SstEngine(format!(
                                "PAX compaction write failed: {e}"
                            ))
                        })?;
                    }
                    drop(model_scope);
                    info!(
                        "✅ COMPACTION (non-atomic): Wrote {} records to PAX segment",
                        records.len()
                    );
                }
                BlockFormat::ArrowBlock => {
                    // Use ArrowBlockWriter for Arrow IPC format
                    debug!("🔍 COMPACTION (non-atomic): Using ArrowBlockWriter for Arrow format");

                    // Infer dimension from first record
                    let dimension = records
                        .first()
                        .and_then(|record| record.embeddings.first())
                        .map_or(128, |embedding| embedding.dim);

                    // Ensure parent directory exists
                    if let Some(parent) = task.output_file.parent() {
                        std::fs::create_dir_all(parent)
                            .map_err(crate::core::StorageError::DiskIO)?;
                    }

                    let config = ArrowBlockConfig::new(dimension);
                    let mut writer = ArrowBlockWriter::new(&task.output_file, config)
                        .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;

                    writer
                        .write_block(&records)
                        .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;
                    writer
                        .finalize()
                        .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?;

                    info!(
                        "✅ COMPACTION (non-atomic): Wrote {} records to Arrow block",
                        records.len()
                    );
                }
            }

            drop(guard_compaction_publication(
                self.filesystem_factory.as_ref(),
                &task.output_file,
            ));
            #[cfg(test)]
            publication_checkpoint().await;

            // TD-COMPACT-1 S2: size the output through its URL-selected
            // backend, and never fail the already-durable compaction over a
            // metric probe.
            let output_path = task.output_file.to_string_lossy();
            match self.filesystem_factory.metadata(&output_path).await {
                Ok(metadata) => metadata.size,
                Err(error) => {
                    warn!(
                        "compaction throughput: cannot size output {output_path}: {error} \
                         (bytes_written will report 0)"
                    );
                    0
                }
            }
        };
        memtrace.stage("write_done", records_len);

        debug!(
            "Wrote {} bytes to output file {}",
            bytes_written,
            task.output_file.display()
        );

        // NOTE: Manifest removed - using directory-based discovery instead
        // Files are automatically discovered by scanning collection directories
        debug!(
            "Compaction completed - files will be discovered automatically by directory scanning"
        );

        // D6: populate only after the output is published at its final path.
        // A staged/failed write must never become visible through the warm tier.
        let warm_caches = crate::storage::engines::sst::core::get_warm_tier_caches();
        if let (Some(seed), Some((invariants, survivor))) = (pax_cache_seed, &warm_caches) {
            crate::storage::engines::sst::segment_format::install_pax_cache_seed(
                &task.output_file.to_string_lossy(),
                seed,
                Some(invariants),
                Some(survivor),
            )
            .await;
        }
        // TD-TIER-1 SC4-4: a grant covering this collection makes the output
        // resident in full (one GET, detached — never adds to compaction
        // latency). Inert without a grant.
        {
            let output = task.output_file.to_string_lossy().to_string();
            if let Ok(fs) = self.filesystem_factory.get_filesystem(&output) {
                crate::storage::engines::sst::segment_io::spawn_warm_object(fs, output);
            }
        }

        // Remove input files after successful compaction using plugin filesystem
        // TD-CACHE-2 S2d: evict the warm-tier cache entries for each deleted
        // input file — correctness is structural (UUID-unique outputs, old
        // paths never queried again), but without eviction the dead entries
        // squat in the invariants/survivor budgets until recency ages them out.
        // TD-COMPACT-13: shared bounded-retry retirement; residual failures are
        // recorded as durable obligations (sidecar + pending set + gauge) and
        // the task SUCCEEDS — the output is published and correct, and failing
        // here only killed the follow-up chain that re-drives retirement (the
        // exact mechanism that made the campaign defect unrecoverable).
        // The same seam reports the collection's net bytes at rest.
        self.retire_task_inputs(task, bytes_written).await?;

        // DETAILED COMPACTION PERFORMANCE ANALYSIS
        let total_time = start_time.elapsed();
        let input_files_count = task.input_files.len();
        let compression_ratio = if bytes_read > 0 {
            bytes_written as f64 / bytes_read as f64
        } else {
            1.0
        };
        let read_throughput_mb_sec =
            (bytes_read as f64 / 1024.0 / 1024.0) / total_time.as_secs_f64();
        let write_throughput_mb_sec =
            (bytes_written as f64 / 1024.0 / 1024.0) / total_time.as_secs_f64();

        tracing::info!(
            "🗜️ [LSM COMPACTION] Level {} complete: {} files → 1 file in {:?}",
            task.level,
            input_files_count,
            total_time
        );

        // Print absolute bytes alongside the rate: a long stall (e.g. the
        // TD-COMPACT-2 swap storm) makes a real ~28 MB compaction print as
        // "0.0MB/s" at one decimal, which reads as "metric broken" (the
        // original TD-COMPACT-1 S2 misdiagnosis).
        tracing::info!(
            "⚡ [LSM COMPACTION PERFORMANCE] Read: {:.1}MB ({:.2}MB/s), Write: {:.1}MB ({:.2}MB/s), Compression: {:.1}x",
            bytes_read as f64 / 1024.0 / 1024.0,
            read_throughput_mb_sec,
            bytes_written as f64 / 1024.0 / 1024.0,
            write_throughput_mb_sec,
            compression_ratio
        );

        // TD-COMPACT-1 S2: event-sourced compaction counters (default
        // prometheus registry → /metrics/prometheus).
        {
            use crate::metrics::operational_metrics as om;
            om::COMPACTIONS_TOTAL.inc();
            om::COMPACTION_BYTES_READ_TOTAL.inc_by(bytes_read);
            om::COMPACTION_BYTES_WRITTEN_TOTAL.inc_by(bytes_written);
            om::COMPACTION_SECONDS.observe(total_time.as_secs_f64());
        }

        // COMPACTION PERFORMANCE WARNINGS (compaction can be slower than flush)
        if total_time.as_millis() > 5000 {
            // >5s is very slow for compaction
            tracing::warn!(
                "⚠️ SLOW LSM COMPACTION: {}ms for {} files. Consider:",
                total_time.as_millis(),
                input_files_count
            );
            tracing::warn!("   • Moving compaction to dedicated background process");
            tracing::warn!("   • Using faster storage for compaction temp files");
            tracing::warn!("   • Reducing compaction scope/frequency");
        }

        if read_throughput_mb_sec < 50.0 {
            // <50MB/s read is slow
            tracing::warn!(
                "⚠️ LSM COMPACTION READ WARNING: {:.1}MB/s below target 50MB/s",
                read_throughput_mb_sec
            );
        }

        if write_throughput_mb_sec < 30.0 {
            // <30MB/s write is slow
            tracing::warn!(
                "⚠️ LSM COMPACTION WRITE WARNING: {:.1}MB/s below target 30MB/s",
                write_throughput_mb_sec
            );
        }

        // DESIGN INSIGHT: Comparison with flush performance
        if total_time.as_millis() > 1000 {
            tracing::info!(
                "💡 DESIGN INSIGHT: LSM compaction ({}ms) much slower than the flush target (<200ms) - async compaction recommended",
                total_time.as_millis()
            );
        }

        debug!(
            "🗜️ LSM compaction stats: {}MB read, {}MB written, {:.1}x compression, {} records merged, {} expired deleted, {} tombstones removed",
            bytes_read / 1024 / 1024,
            bytes_written / 1024 / 1024,
            compression_ratio,
            records_len,
            expired_records_count,
            tombstones_removed_count
        );

        Ok(EnhancedSstCompactionStats {
            base_stats: SstCompactionStats {
                total_compactions: 1,
                bytes_written,
                bytes_read,
                files_merged: task.input_files.len() as u64,
                avg_compaction_time_ms: start_time.elapsed().as_millis() as u64,
                last_compaction_time: Some(Utc::now()),
                expired_records_deleted: expired_records_count,
                tombstones_removed: tombstones_removed_count,
            },
            deleted_vector_ids,
            merged_vectors,
            recommend_full_rebuild: false,
        })
    }

    /// Get SST files organized by level using unified framework
    #[allow(dead_code)]
    async fn get_sst_files_by_level(
        &self,
        collection_dir: &Path,
    ) -> Result<HashMap<u8, Vec<PathBuf>>> {
        debug!(
            "🔍 COMPACTION: Using unified framework to discover SST files in: {}",
            collection_dir.display()
        );

        let _collection_path = collection_dir.to_string_lossy();

        // Use new orchestrator if available, otherwise fall back to direct file discovery
        let unified_files = if let Some(ref orchestrator) = self.compaction_orchestrator {
            orchestrator
                .registry
                .discover_files(&orchestrator.filesystem, &_collection_path, "sst")
                .await
                .map_err(|e| crate::core::StorageError::SstEngine(e.to_string()))?
        } else {
            // Fallback to empty result if no orchestrator
            HashMap::new()
        };

        // Convert from unified format to legacy format for compatibility
        let mut files_by_level = HashMap::new();
        for (level, metadata_list) in unified_files {
            let paths: Vec<PathBuf> = metadata_list
                .into_iter()
                .map(|metadata| PathBuf::from(&metadata.path))
                .collect();

            if !paths.is_empty() {
                files_by_level.insert(level as u8, paths);
            }
        }

        debug!(
            "📊 COMPACTION: Found SST files by level using unified framework: {:?}",
            files_by_level
                .iter()
                .map(|(level, files)| (*level, files.len()))
                .collect::<Vec<_>>()
        );

        Ok(files_by_level)
    }

    /// Generate output file path for compacted file
    /// Uses unified FilenameCodec for consistency with compaction framework
    /// Respects the configured block_format setting for file extension
    fn generate_output_file_path(
        &self,
        _collection_object_id: crate::core::stable_id::CollectionObjectId,
        collection_dir: &Path,
        level: u8,
        block_format: BlockFormat,
    ) -> PathBuf {
        use crate::storage::common::compaction_orchestrator::FilenameCodec;

        let codec = FilenameCodec::new();
        let extension = match block_format {
            BlockFormat::ArrowBlock => "arrow",
            BlockFormat::ProximaBlocks => "sst",
            BlockFormat::PaxBlock => "pax",
        };
        let filename = codec.generate(level as u32, extension);
        collection_dir.join(filename)
    }

    /// TD-FPRUNE-1 A1: rebuild the P-Shred `(name, col-id)` spec from the input
    /// segments' SELF-DESCRIBING footer `shred_field_map` so compaction preserves
    /// the shredded filterable-tag user-columns (footer filter-pruning survives
    /// L1/L2). Compaction has no catalog/schema in hand — the segment footer is
    /// the authority. Reads input footers in order and takes the FIRST non-empty
    /// map (all L0 flushes of one collection share the same filterable schema; a
    /// full union across inputs is a robustness follow-up for cross-flush schema
    /// evolution). Any read/parse failure ⇒ empty spec (byte-identical, no shred),
    /// never a compaction failure.
    async fn extract_shred_spec_from_inputs(
        factory: &Arc<dyn proximadb_storage_ports::FilesystemPort>,
        input_files: &[PathBuf],
    ) -> Vec<proximadb_block_format::ShredColumn> {
        use crate::storage::engines::sst::segment_format::read_coalesced_segment_footer;

        for input in input_files {
            if let Ok(Some(footer)) =
                read_coalesced_segment_footer(factory, &input.to_string_lossy()).await
                && !footer.shred_field_map.is_empty()
            {
                // Preserve declared types for residual tails. Older maps
                // provide untyped columns and keep the complete tail.
                return footer.shred_field_map;
            }
        }
        Vec::new()
    }

    async fn extract_shred_spec_and_fingerprint_from_inputs(
        wal_context: Option<&crate::storage::persistence::write_ahead_log::WalContext>,
        factory: &Arc<dyn proximadb_storage_ports::FilesystemPort>,
        input_files: &[PathBuf],
        collection_id: &str,
    ) -> (Vec<proximadb_block_format::ShredColumn>, u64) {
        use crate::storage::engines::sst::segment_format::{
            merge_input_schema_fingerprints, read_pax_schema_fingerprint_bounded,
        };
        let shred_spec = Self::extract_shred_spec_from_inputs(factory, input_files).await;
        let mut fingerprints = Vec::with_capacity(input_files.len());
        for input in input_files {
            let url = input.to_string_lossy();
            if let Ok(fp) = read_pax_schema_fingerprint_bounded(factory, &url).await {
                fingerprints.push(fp);
            }
        }
        // Inspect ALL inputs for agreement: if evolved inputs carry differing
        // non-zero fingerprints, resolve the authoritative fingerprint from the
        // catalog or fall back to 0 (never stamp an older stale fingerprint).
        let schema_fingerprint = match merge_input_schema_fingerprints(fingerprints) {
            Some(fp) => fp,
            None => match wal_context {
                Some(context) => context
                    .resolve_collection_meta_by_id_from_catalog(collection_id)
                    .await
                    .map(|meta| meta.schema_fingerprint)
                    .unwrap_or(0),
                None => 0,
            },
        };
        (shred_spec, schema_fingerprint)
    }

    /// 🚀 NEW: Read all records from SSTable using unified reader with compaction optimizations
    async fn read_all_records_from_file_unified(
        &self,
        file_path: &str,
    ) -> Result<Vec<ProximaRecord>> {
        info!(
            "🔥 COMPACTION UNIFIED: Reading {} with optimized strategy",
            file_path
        );

        // Mixed-read: decode a PAX segment via the canonical inverse
        // (`read_segment_records` — handles the legacy-block, coalesced v1
        // AND two-level v3 layouts, including the Region-B vector overlay).
        // The unified SSTable reader below predates the coalesced layout
        // ("Invalid SSTable magic marker"), which made the ARMED compaction of
        // coalesced `.pax` L0s a silent no-op: 0 records collected, the
        // empty-merge early return reported success, inputs stayed unmerged —
        // caught by the TD-RDSTRAT-8 production-trigger route proof. Non-PAX
        // inputs fall through to the unified reader unchanged.
        //
        // Bytes come through the sanctioned URL→bytes boundary (#1082
        // `read_object_bytes`), so a cloud-hosted `.pax` L0 reads through the
        // FileSystem — never `tokio::fs::read` on a raw scheme path (the
        // URL-string-strip class #1082 removed; would be silent data loss here
        // since false-success compaction deletes the input segments).
        if file_path.ends_with(proximadb_storage_common::pax_block::PAX_SEGMENT_EXT)
            && let Ok(bytes) = crate::storage::engines::sst::staged_write::read_object_bytes(
                &self.filesystem_port(),
                file_path,
            )
            .await
            && crate::storage::engines::sst::segment_format::SegmentFormat::detect(&bytes)
                == crate::storage::engines::sst::segment_format::SegmentFormat::Pax
        {
            let records = crate::storage::engines::sst::segment_format::read_segment_records(
                &bytes,
                &[],
                &[],
                None,
            )
            .map_err(|e| {
                crate::core::StorageError::SstEngine(format!(
                    "PAX compaction read failed for {file_path}: {e}"
                ))
            })?;
            info!(
                "✅ COMPACTION UNIFIED: Read {} records from PAX segment {}",
                records.len(),
                file_path
            );
            return Ok(records);
        }

        // Use compaction-optimized reading strategy
        match self
            .unified_reader
            .read_all_records_for_compaction(&[file_path.to_string()])
            .await
        {
            Ok(records) => {
                info!(
                    "✅ COMPACTION UNIFIED: Successfully read {} records from {}",
                    records.len(),
                    file_path
                );

                // Debug: print sample records
                for (i, record) in records.iter().take(3).enumerate() {
                    debug!(
                        "  UNIFIED Record {}: id={:?}, vector_len={}, metadata_len={}",
                        i,
                        record.oid,
                        record
                            .embeddings
                            .first()
                            .map_or(0, |embedding| embedding.values.len()),
                        record.props.len()
                    );
                }

                Ok(records)
            }
            Err(e) => {
                warn!("❌ COMPACTION UNIFIED: Failed to read {}: {}", file_path, e);
                Err(crate::core::StorageError::SstEngine(format!(
                    "Unified reader failed for {}: {}",
                    file_path, e
                )))
            }
        }
    }

    /// What `task` does with an id whose newest copy is dead (TD-MVCCRES-3). Only a compaction of every
    /// published segment may drop it. If the segments cannot be listed, it is kept.
    async fn dead_winners(&self, task: &SstCompactionTask) -> DeadWinners {
        use crate::storage::common::compaction_orchestrator::TieredFileRegistry;

        let directory = task.output_file.parent().unwrap_or(Path::new(""));
        let listed = TieredFileRegistry::new()
            .published_segments(&self.filesystem_factory, &directory.to_string_lossy())
            .await;
        let read = |name: &String| {
            task.input_files.iter().any(|input| {
                input
                    .file_name()
                    .is_some_and(|input| input == name.as_str())
            })
        };
        match listed {
            // An object store lists a prefix that it does not know as empty.
            Ok(names) if names.len() == task.input_files.len() && names.iter().all(read) => {
                DeadWinners::Drop
            }
            Ok(_) => DeadWinners::Keep,
            Err(error) => {
                warn!("SST compaction keeps its delete markers: listing {directory:?}: {error}");
                DeadWinners::Keep
            }
        }
    }

    fn prepare_canonical_records(
        records: Vec<ProximaRecord>,
        current_time_ns: i64,
        dead: DeadWinners,
        merged_vector_tracking: MergedVectorTracking,
    ) -> PreparedCompactionRecords {
        use proximadb_records::is_record_dead;
        const TOMBSTONE_RETENTION_NS: i64 = 60 * 60 * 1_000_000_000;

        let mut expired_records_count = 0u64;
        let mut tombstones_removed_count = 0u64;
        let mut deleted_vector_ids = Vec::new();
        for record in &records {
            if !is_record_dead(record.valid_to_ns, current_time_ns) {
                continue;
            }

            deleted_vector_ids.push(record.oid.clone());
            if dead == DeadWinners::Keep {
                continue;
            }
            if record.embeddings.is_empty() {
                let age_ns = current_time_ns.saturating_sub(record.created_at_ns);
                if age_ns >= TOMBSTONE_RETENTION_NS {
                    tombstones_removed_count += 1;
                }
            } else {
                expired_records_count += 1;
            }
        }
        deleted_vector_ids.sort_unstable();
        deleted_vector_ids.dedup();

        let resolver = MvccResolver::with_timestamp_ns(current_time_ns);
        let records = resolver.resolve_sorted_batch(records, dead);
        // An id whose newest copy is live was written again after it expired.
        deleted_vector_ids.retain(|oid| {
            records
                .binary_search_by(|record| record.oid.as_str().cmp(oid))
                .map_or(true, |index| {
                    is_record_dead(records[index].valid_to_ns, current_time_ns)
                })
        });
        let merged_vectors = match merged_vector_tracking {
            MergedVectorTracking::Disabled => Vec::new(),
            MergedVectorTracking::Enabled => records
                .iter()
                .filter(|record| !record.embeddings.is_empty())
                .map(VectorRecord::from)
                .collect(),
        };

        PreparedCompactionRecords {
            records,
            deleted_vector_ids,
            merged_vectors,
            expired_records_count,
            tombstones_removed_count,
        }
    }

    fn current_time_ns() -> i64 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        nanos.min(i64::MAX as u128) as i64
    }

    fn epoch_millis(timestamp: i64) -> i64 {
        let abs = timestamp.unsigned_abs();
        if timestamp == 0 {
            0
        } else if abs < 10_000_000_000 {
            timestamp * 1000
        } else if abs > 10_000_000_000_000_000 {
            timestamp / 1_000_000
        } else if abs > 10_000_000_000_000 {
            timestamp / 1000
        } else {
            timestamp
        }
    }
}

fn guard_compaction_publication<'a>(
    filesystem: &'a FilesystemFactory,
    output: &Path,
) -> Option<crate::storage::engines::sst::search::SegmentListingPublicationGuard<'a>> {
    output.parent().map(|directory| {
        crate::storage::engines::sst::search::SegmentListingPublicationGuard::new(
            filesystem,
            &directory.to_string_lossy(),
        )
    })
}

type WarmTierCachePair = (
    Arc<crate::storage::engines::sst::segment_format::SegmentInvariantsCache>,
    Arc<crate::storage::engines::sst::survivor_range_cache::SurvivorRangeCache>,
);

#[cfg(test)]
tokio::task_local! {
    /// Scoped to one compaction future so unrelated tests cannot block here.
    static PUBLICATION_CHECKPOINT: (Arc<Notify>, Arc<Notify>);
}

#[cfg(test)]
async fn publication_checkpoint() {
    if let Ok(resume) = PUBLICATION_CHECKPOINT.try_with(|(published, resume)| {
        published.notify_one();
        resume.clone()
    }) {
        resume.notified().await;
    }
}

/// Retire one immutable compaction input through the backend selected by its
/// URL. A missing input is an idempotent success: another already-running
/// morsel may have completed retirement after this task took its discovery
/// snapshot. Every other backend error is surfaced so the worker cannot report
/// a false-success or schedule a follow-up over still-live inputs.
async fn retire_compaction_input(factory: &FilesystemFactory, path: &str) -> FsResult<()> {
    match factory.delete(path).await {
        Ok(()) | Err(FilesystemError::NotFound(_)) => Ok(()),
        Err(error) => Err(error),
    }
}

/// Purge immutable bytes for one retired compaction input.
///
/// The compaction loop invokes this only after the backing filesystem confirms
/// deletion. A failed delete therefore keeps acceleration bytes for a
/// still-discoverable segment.
async fn purge_retired_segment_cache_entries(
    path: &str,
    warm_caches: Option<&WarmTierCachePair>,
) -> usize {
    // TD-DELVEC-1 C2: invalidate the OID resolver cache entry for this retired
    // segment — BEFORE the warm_caches guard, so it fires even when the warm-tier
    // pair is None (independent cache). Miss-safe (no-op if the resolver was never
    // loaded for this path).
    if let Some(cache) = crate::storage::engines::sst::core::get_global_oid_resolver_cache() {
        cache.invalidate(path);
    }
    // TD-TIER-1 SC4-4: the whole-object resident copy goes with the segment
    // (independent of the warm-tier pair, like the OID cache above).
    crate::storage::engines::sst::segment_io::forget_object(path);
    let Some((invariants, survivor)) = warm_caches else {
        return 0;
    };
    invariants.invalidate_all(path).await;
    survivor.purge_path(path).await
}

impl Drop for Compaction {
    fn drop(&mut self) {
        self.shutdown_signal.store(true, Ordering::SeqCst);

        // Abort remaining worker handles
        if let Ok(handles) = self.worker_handles.lock() {
            for handle in handles.iter() {
                handle.abort();
            }
        }
    }
}

// Test module for vector tracking during compaction
// Deferred: Missing test file - compaction_vector_tracking_tests.rs
// #[cfg(test)]
// #[path = "compaction_vector_tracking_tests.rs"]
// mod vector_tracking_tests;

#[cfg(test)]
#[cfg_attr(test, path = "compaction_tests.rs")]
mod tests;

#[cfg(test)]
mod compaction_format_tests {
    use super::BlockFormat;
    use super::compaction_output_format;
    use super::{CompactionPriority, SstCompactionTask};
    use std::path::PathBuf;

    fn quant_task(vector_quant: Option<proximadb_block_format::VectorQuant>) -> SstCompactionTask {
        SstCompactionTask {
            collection_object_id: 7,
            collection_identity: crate::core::stable_id::CollectionIdentity::default(),
            level: 0,
            input_files: Vec::new(),
            input_bytes: 0,
            output_file: PathBuf::from("/tmp/out.pax"),
            priority: CompactionPriority::Medium,
            block_size_kb: None,
            compression_config: None,
            precision_hint: None,
            rg_layout: None,
            vector_quant,
            access_tier: None,
            min_live_segments: None,
            distance_metric: None,
        }
    }

    /// TD-TIER-1 SC5: a follow-up task (the next level of the cascade)
    /// keeps the collection's tier — config-free producers build it unset.
    #[test]
    fn follow_up_tasks_inherit_the_access_tier() {
        let mut origin = quant_task(None);
        origin.access_tier = Some(proximadb_storage_filesystem_types::ObjectAccessTier::Cool);
        let mut follow_up = quant_task(None);
        follow_up.inherit_collection_intent(&origin);
        assert_eq!(
            follow_up.access_tier,
            Some(proximadb_storage_filesystem_types::ObjectAccessTier::Cool)
        );
    }

    /// TD-READFID-2 review: the PAX output encoding follows the collection's
    /// resolved base quant, never a hardcoded RaBitQ — and a RawF32 output is
    /// only written when every input is exact, so lossy reconstructions are
    /// never relabelled as authoritative raw f32.
    #[test]
    fn pax_output_encoding_follows_the_resolved_base_quant() {
        use proximadb_block_format::VectorQuant;
        let tiers =
            |exact: bool| crate::storage::engines::sst::segment_format::PaxCompactionInputTiers {
                f32_tier: exact,
                rerank_quant: VectorQuant::Sq8,
                carries_vectors: true,
            };
        assert_eq!(
            quant_task(Some(VectorQuant::Sq8)).pax_output_encoding(&tiers(true)),
            (VectorQuant::Sq8, true)
        );
        assert_eq!(
            quant_task(Some(VectorQuant::Sq8)).pax_output_encoding(&tiers(false)),
            (VectorQuant::Sq8, false)
        );
        assert_eq!(
            quant_task(Some(VectorQuant::RaBitQ)).pax_output_encoding(&tiers(true)),
            (VectorQuant::RaBitQ, true)
        );
        // RawF32 is already exact: no duplicate tier.
        assert_eq!(
            quant_task(Some(VectorQuant::RawF32)).pax_output_encoding(&tiers(true)),
            (VectorQuant::RawF32, false)
        );
        // Lossy inputs must not be relabelled exact.
        assert_eq!(
            quant_task(Some(VectorQuant::RawF32)).pax_output_encoding(&tiers(false)),
            (VectorQuant::RaBitQ, false)
        );
        // Non-vector compactions have nothing to tier (and must not warn).
        let non_vector = crate::storage::engines::sst::segment_format::PaxCompactionInputTiers {
            f32_tier: false,
            rerank_quant: VectorQuant::Sq8,
            carries_vectors: false,
        };
        assert_eq!(
            quant_task(Some(VectorQuant::RawF32)).pax_output_encoding(&non_vector),
            (VectorQuant::RawF32, false)
        );
    }

    /// M1-3 (ADR-049): compaction output format follows the INPUT segments' format
    /// — PAX is the only vector write format, so `.pax` inputs compact to `.pax`
    /// AND legacy `.sst` inputs compact FORWARD to `.pax` (compaction is the
    /// migration on-ramp). Arrow inputs stay Arrow. Mixed `.sst`+`.pax` → PAX.
    #[test]
    fn compaction_output_format_preserves_input_format() {
        // PAX input → PAX.
        assert_eq!(
            compaction_output_format(&["/c/x.pax".to_string()]),
            BlockFormat::PaxBlock
        );
        // Legacy `.sst` input → compact FORWARD to PAX (streaming retired).
        assert_eq!(
            compaction_output_format(&["/c/x.sst".to_string()]),
            BlockFormat::PaxBlock
        );
        // Mixed `.sst` + `.pax` → consolidate to PAX.
        assert_eq!(
            compaction_output_format(&["/c/a.sst".to_string(), "/c/b.pax".to_string()]),
            BlockFormat::PaxBlock
        );
        // Arrow input → Arrow.
        assert_eq!(
            compaction_output_format(&["/c/x.arrow".to_string()]),
            BlockFormat::ArrowBlock
        );
        // No recognized inputs (no extension) → PAX (the default vector format).
        assert_eq!(
            compaction_output_format(&[] as &[String]),
            BlockFormat::PaxBlock
        );
    }
}

#[cfg(test)]
mod compaction_cache_retirement_tests {
    use super::{purge_retired_segment_cache_entries, retire_compaction_input};
    use crate::storage::engines::sst::segment_format::{SegmentInvariants, SegmentInvariantsCache};
    use crate::storage::engines::sst::survivor_range_cache::SurvivorRangeCache;
    use crate::storage::persistence::filesystem::{FilesystemError, FilesystemFactory};
    use proximadb_cache::PersistentByteStore;
    use std::sync::Arc;

    /// TD-DELVEC-1 C2: compaction retire invalidates the OID resolver cache entry
    /// for the retired segment, even when the warm-tier pair is None (the resolver
    /// cache is independent of the warm caches).
    #[cfg(feature = "cold-deletion-vectors")]
    #[tokio::test]
    async fn retire_invalidates_oid_resolver_cache_even_when_warm_caches_none() {
        use crate::storage::engines::sst::core::set_global_oid_resolver_cache_for_tests;
        use crate::storage::engines::sst::oid_resolver_cache::OidResolverCache;
        use proximadb_storage_common::oid_position_resolver::OidPositionResolver;

        let path = "c2://test/retired-segment.pax";
        let cache = Arc::new(OidResolverCache::new(1024 * 1024));
        set_global_oid_resolver_cache_for_tests(cache.clone());
        cache.put(
            path.to_string(),
            Arc::new(OidPositionResolver::from_stream_order(vec![
                "oid-a".to_string(),
            ])),
        );
        assert!(cache.get(path).is_some(), "precondition: entry present");

        // None warm_caches deliberately — proves the invalidate fires before the
        // warm_caches guard (the resolver cache is independent).
        let _ = purge_retired_segment_cache_entries(path, None).await;

        assert!(
            cache.get(path).is_none(),
            "retire must invalidate the entry"
        );
        assert!(cache.is_empty(), "cache should be empty after retire");
    }

    #[tokio::test]
    async fn input_retirement_routes_by_url_scheme_and_never_falls_back_to_local() {
        let factory = FilesystemFactory::create_default()
            .await
            .expect("create filesystem factory");
        let error =
            retire_compaction_input(&factory, "retirement-spy://bucket/collection/L0_input.pax")
                .await
                .expect_err("unknown object-store scheme must not be treated as a local path");

        assert!(
            matches!(error, FilesystemError::UnsupportedScheme(ref scheme)
                if scheme == "retirement-spy"),
            "unexpected routing error: {error}"
        );
    }

    #[tokio::test]
    async fn input_retirement_deletes_local_file_and_is_idempotent() {
        let directory = tempfile::tempdir().expect("retirement tempdir");
        let input = directory.path().join("L0_input.pax");
        std::fs::write(&input, b"segment").expect("write retirement fixture");
        let input_url = format!("file://{}", input.display());
        let factory = FilesystemFactory::create_default()
            .await
            .expect("create filesystem factory");

        retire_compaction_input(&factory, &input_url)
            .await
            .expect("retire existing input");
        assert!(!input.exists(), "input must be deleted");

        retire_compaction_input(&factory, &input_url)
            .await
            .expect("retiring an absent immutable input is idempotent");
    }

    #[tokio::test]
    async fn retired_input_purges_dram_and_both_persistent_namespaces() {
        let directory = tempfile::tempdir().expect("cache tempdir");
        let store = Arc::new(
            PersistentByteStore::open(directory.path(), 1 << 20).expect("persistent cache store"),
        );
        let invariants = Arc::new(SegmentInvariantsCache::with_l2(1 << 20, store.clone()));
        let survivor = Arc::new(SurvivorRangeCache::with_resolver_and_l2(
            1 << 20,
            None,
            Some(store.clone()),
        ));
        let path = "file:///tenant-a/collection-a/L1_retired.pax";
        invariants
            .put_with_l2(
                path.to_string(),
                Arc::new(SegmentInvariants {
                    header_bytes: vec![1, 2, 3],
                    region_bytes: Some(Arc::from(&b"region-a"[..])),
                    footer_bytes: vec![4, 5],
                    a0_bytes: None,
                    rabitq_header_bytes: None,
                }),
            )
            .await;
        survivor
            .seed_parent_region(path, 1_000, Arc::from(&b"sq8-region"[..]))
            .await
            .expect("seed survivor parent");

        let pair = (invariants.clone(), survivor);
        purge_retired_segment_cache_entries(path, Some(&pair)).await;

        assert!(invariants.get(path).is_none(), "invariant DRAM entry");
        assert!(
            store
                .get(&format!(
                    "invariants/control/{}",
                    proximadb_cache::canonical_location(path)
                ))
                .await
                .expect("read invariant L2")
                .is_none(),
            "invariant persistent entry"
        );
        assert!(
            store
                .get(&format!(
                    "survivor-parent/{}:{}:{}",
                    proximadb_cache::canonical_location(path),
                    1_000,
                    b"sq8-region".len()
                ))
                .await
                .expect("read survivor L2")
                .is_none(),
            "survivor persistent parent"
        );
    }

    #[tokio::test]
    async fn collection_prefix_retirement_preserves_similarly_named_sibling() {
        let directory = tempfile::tempdir().expect("cache tempdir");
        let store = Arc::new(
            PersistentByteStore::open(directory.path(), 1 << 20).expect("persistent cache store"),
        );
        let invariants = SegmentInvariantsCache::with_l2(1 << 20, store.clone());
        let survivor = SurvivorRangeCache::with_resolver_and_l2(1 << 20, None, Some(store.clone()));
        let retired_root = "file:///tenant-a/collection-12";
        let retired_path = "file:///tenant-a/collection-12/L1.pax";
        let sibling_path = "file:///tenant-a/collection-123/L1.pax";

        for path in [retired_path, sibling_path] {
            invariants
                .put_with_l2(
                    path.to_string(),
                    Arc::new(SegmentInvariants {
                        header_bytes: vec![1],
                        region_bytes: Some(Arc::from(&b"region"[..])),
                        footer_bytes: vec![2],
                        a0_bytes: None,
                        rabitq_header_bytes: None,
                    }),
                )
                .await;
            survivor
                .seed_parent_region(path, 100, Arc::from(&b"sq8"[..]))
                .await
                .expect("seed survivor parent");
        }

        assert!(invariants.invalidate_prefix_all(retired_root).await > 0);
        assert!(survivor.purge_prefix(retired_root).await > 0);
        assert!(invariants.get(retired_path).is_none());
        assert!(
            invariants.get(sibling_path).is_some(),
            "separator-aware prefix retirement must preserve collection-123"
        );
        assert!(
            store
                .get(&format!(
                    "survivor-parent/{}:100:3",
                    proximadb_cache::canonical_location(retired_path)
                ))
                .await
                .expect("retired persistent lookup")
                .is_none()
        );
        assert!(
            store
                .get(&format!(
                    "survivor-parent/{}:100:3",
                    proximadb_cache::canonical_location(sibling_path)
                ))
                .await
                .expect("sibling persistent lookup")
                .is_some()
        );
    }
}
