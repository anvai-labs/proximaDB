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

// The engine was extracted from the root crate (which carries these crate-level
// clippy allows); mirror them so the moved code lints identically.
#![allow(clippy::type_complexity)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_docs_in_private_items)]
#![allow(clippy::result_large_err)]

//! # ORION Graph Engine - PRODUCTION READY
//!
//! ORION is ProximaDB's production-grade in-memory graph traversal engine featuring:
//! - CSR (Compressed Sparse Row) projection for fast traversal
//! - Arc-based zero-copy memory sharing
//! - WAL persistence for legacy/compatibility operation logs
//! - DashMap concurrent access
//!
//! In the canonical convergence architecture, ORION is a topology projection
//! and traversal cache over durable `ProximaRecord` node/edge records. It must
//! be rebuildable from canonical edge records or adjacency projections and must
//! not grow independent durable semantics for graph facts.
//!
//! ## Production Status
//!
//! **ORION is the default and recommended graph engine for all workloads.**
//!
//! Use ORION for:
//! - Real-time knowledge graph queries
//! - Low-latency recommendation systems
//! - Social network analysis
//! - Entity relationship management
//!
//! ## Performance Characteristics
//!
//! - **Traversal Speed**: 1M+ edges/second
//! - **Node Lookup**: < 1us (O(1) DashMap access)
//! - **Edge Traversal**: O(degree) with cache-friendly sequential access
//! - **Memory Overhead**: < 100 bytes/node
//!
//! ## Key Features
//!
//! - **CSR Format**: Compressed Sparse Row for memory-efficient edge traversal
//! - **Zero-Copy Memory**: Arc-based sharing eliminates data duplication
//! - **WAL Persistence**: Compatibility operation logging for non-canonical paths
//! - **Concurrent Access**: DashMap provides lock-free concurrent reads
//! - **Graph Algorithms**: PageRank, community detection, centrality metrics
//! - **Label Indexes**: O(1) lookup for nodes by label
//!
//! ## CSR Projection Benefits
//!
//! - **Memory Efficiency**: 60% reduction vs adjacency matrix
//! - **Cache Friendly**: Sequential access patterns for traversal
//! - **Parallel Access**: Multiple threads can traverse simultaneously
//! - **SIMD Optimization**: Vectorized operations on edge arrays
//!
//! ## Architecture
//!
//! ```text
//! +------------------------------------------+
//! |              ORION Engine                |
//! +------------------------------------------+
//! |  Nodes: DashMap<NodeId, Arc<Node>>       |
//! +------------------------------------------+
//! |  CSR Outgoing Edges:                     |
//! |  +-------------+-------------+           |
//! |  |   Offsets   |   Targets   |           |
//! |  | [0,2,5,8..] | [1,3,2,4..] |           |
//! |  +-------------+-------------+           |
//! +------------------------------------------+
//! |  CSR Incoming Edges:                     |
//! |  +-------------+-------------+           |
//! |  |   Offsets   |   Sources   |           |
//! |  | [0,1,3,6..] | [0,2,1,3..] |           |
//! |  +-------------+-------------+           |
//! +------------------------------------------+
//! |  WAL Persistence (Optional)              |
//! |  - Synchronous writes for durability     |
//! |  - Automatic recovery on startup         |
//! +------------------------------------------+
//! ```
//!
//! ## Usage
//!
//! ```rust,ignore
//! use proximadb::graph::engines::orion::OrionGraphEngine;
//!
//! // Create a new ORION engine (in-memory only)
//! let engine = OrionGraphEngine::new();
//!
//! // Create with WAL persistence for durability (inject a graph WAL factory)
//! let engine = OrionGraphEngine::with_persistence(
//!     "/path/to/data",
//!     true,
//!     proximadb::graph::unified_wal_factory(),
//! )
//! .await?;
//!
//! // Insert nodes and edges
//! engine.insert_node(node).await?;
//! engine.insert_edge(edge).await?;
//!
//! // Traverse graph
//! let neighbors = engine.get_neighbors(&node_id, Some("KNOWS"))?;
//! ```

pub mod algorithms;
pub mod compaction;
pub mod disk_storage;
pub mod index;
pub mod memory_pool;
pub mod persistence;
pub mod storage;
pub mod traversal;
pub use memory_pool::GraphMemoryPool;
pub use memory_pool::property_value_to_string;

use proximadb_kernel::error::ProximaDBError;
type Result<T> = std::result::Result<T, ProximaDBError>;
use dashmap::DashMap;
use proximadb_graph_engine_traits::GraphEngine;
use proximadb_graph_model::{Edge, EdgeId, Node, NodeId};
use std::path::Path;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// ORION Graph Engine with CSR format for high-performance traversal
/// Implements Clone via Arc pointer copies (cheap, O(1))
#[derive(Debug, Clone)]
pub struct OrionGraphEngine {
    /// Shared memory pool for Arc-based zero-copy architecture
    pub memory_pool: Arc<GraphMemoryPool>,

    /// CSR storage for outgoing edges (node -> targets)
    /// Using std::sync::RwLock for sync trait compatibility and better performance
    /// (CSR reads are fast array operations that don't need async overhead)
    /// Public for algorithm access (centrality, community detection, etc.)
    pub csr_outgoing: Arc<RwLock<storage::CsrStorage>>,

    /// CSR storage for incoming edges (node <- sources)
    /// Public for algorithm access (centrality, community detection, etc.)
    pub csr_incoming: Arc<RwLock<storage::CsrStorage>>,

    /// Edge metadata storage (edge_id -> edge_data)
    pub edge_metadata: Arc<DashMap<EdgeId, Arc<Edge>>>,

    /// Node ID to CSR index mapping (for fast CSR access)
    pub node_to_index: Arc<DashMap<NodeId, usize>>,
    /// Index to node ID mapping for reverse lookups
    /// Public for algorithm access (centrality, community detection, etc.)
    pub index_to_node: Arc<RwLock<Vec<NodeId>>>,

    /// Engine statistics
    stats: Arc<RwLock<OrionEngineStats>>,

    /// Persistence manager (optional)
    persistence: Option<Arc<persistence::OrionPersistence>>,

    /// When set, `add_edge_to_csr` accumulates into the CSR temp buffer and
    /// skips the per-edge rebuild, leaving one explicit `rebuild_csr` to the
    /// caller. A rebuild is O(V+E), so paying it per edge makes a bulk apply
    /// O(E^2); WAL replay knows its whole frame set up front and has no reader
    /// to serve until it finishes, so it can defer. Mirrors the `replaying`
    /// flag that suppresses WAL re-appends over the same scope.
    /// `Arc` because the engine is `Clone` and every clone must observe the
    /// same deferral: replay sets it on one handle while inserts may run
    /// through another.
    csr_rebuild_deferred: Arc<std::sync::atomic::AtomicBool>,

    /// The tasks the writes run in. A clone of the engine shares them.
    writes: proximadb_io_trace::write_tasks::WriteTasks,
}

/// Backwards-compat alias for [`OrionEngineStats`].
pub type EngineStats = OrionEngineStats;

/// Engine performance statistics tracking cumulative operation counts.
#[derive(Debug, Default)]
pub struct OrionEngineStats {
    /// Total number of nodes inserted since engine creation.
    pub nodes_created: u64,
    /// Total number of edges inserted since engine creation.
    pub edges_created: u64,
    /// Total number of node update operations.
    pub nodes_updated: u64,
    /// Total number of edge update operations.
    pub edges_updated: u64,
    /// Total number of node deletions.
    pub nodes_deleted: u64,
    /// Total number of edge deletions.
    pub edges_deleted: u64,
    /// Total number of traversal operations executed.
    pub traversals_performed: u64,
    /// Cumulative traversal time in microseconds across all operations.
    pub total_traversal_time_microseconds: u64,
}

impl OrionGraphEngine {
    fn read_lock<'a, T>(lock: &'a RwLock<T>, lock_name: &str) -> Result<RwLockReadGuard<'a, T>> {
        lock.read()
            .map_err(|_| ProximaDBError::Internal(format!("{lock_name} read lock poisoned")))
    }

    fn write_lock<'a, T>(lock: &'a RwLock<T>, lock_name: &str) -> Result<RwLockWriteGuard<'a, T>> {
        lock.write()
            .map_err(|_| ProximaDBError::Internal(format!("{lock_name} write lock poisoned")))
    }

    /// Create a new ORION graph engine
    pub fn new() -> Self {
        Self {
            memory_pool: Arc::new(GraphMemoryPool::new()),
            csr_outgoing: Arc::new(RwLock::new(storage::CsrStorage::new())),
            csr_incoming: Arc::new(RwLock::new(storage::CsrStorage::new())),
            edge_metadata: Arc::new(DashMap::new()),
            node_to_index: Arc::new(DashMap::new()),
            index_to_node: Arc::new(RwLock::new(Vec::new())),
            stats: Arc::new(RwLock::new(OrionEngineStats::default())),
            csr_rebuild_deferred: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            writes: Default::default(),
            persistence: None,
        }
    }

    /// Create a new ORION graph engine with shared memory pool
    pub fn with_memory_pool(memory_pool: Arc<GraphMemoryPool>) -> Self {
        Self {
            memory_pool,
            ..Self::new()
        }
    }

    /// Create ORION engine with persistence enabled
    pub async fn with_persistence(
        base_path: impl AsRef<Path>,
        enable_wal: bool,
        wal_factory: Arc<dyn proximadb_storage_ports::GraphWalFactory>,
    ) -> Result<Self> {
        // Use default base URL if path is provided
        let base_url = format!("file:///{}", base_path.as_ref().display());
        let graph_id = "default".to_string(); // Default graph for backward compatibility

        let persistence = Arc::new(
            persistence::OrionPersistence::new(graph_id, base_url, enable_wal, wal_factory).await?,
        );

        Ok(Self {
            persistence: Some(persistence),
            ..Self::new()
        })
    }

    /// Create ORION engine with persistence for a specific graph
    pub async fn with_persistence_for_graph(
        graph_id: String,
        base_url: String,
        enable_wal: bool,
        wal_factory: Arc<dyn proximadb_storage_ports::GraphWalFactory>,
    ) -> Result<Self> {
        Self::with_persistence_for_graph_and_canonical_wal(
            graph_id,
            base_url,
            enable_wal,
            None,
            wal_factory,
        )
        .await
    }

    /// Create ORION engine with persistence AND a shared canonical WAL
    /// path for the TD-066 (c) recovery hook. When
    /// `canonical_wal_path` is `Some`, `OrionPersistence` will scan
    /// the canonical WAL on recovery and log the latest checkpoint
    /// LSN for this graph (read-side observability only; recovery
    /// behavior is unchanged in Part 1). When `None`, behavior is
    /// identical to [`Self::with_persistence_for_graph`].
    pub async fn with_persistence_for_graph_and_canonical_wal(
        graph_id: String,
        base_url: String,
        enable_wal: bool,
        canonical_wal_path: Option<std::path::PathBuf>,
        wal_factory: Arc<dyn proximadb_storage_ports::GraphWalFactory>,
    ) -> Result<Self> {
        let mut persistence =
            persistence::OrionPersistence::new(graph_id, base_url, enable_wal, wal_factory).await?;
        if let Some(path) = canonical_wal_path {
            persistence = persistence.with_canonical_wal_path(path);
        }
        let persistence = Arc::new(persistence);

        Ok(Self {
            persistence: Some(persistence),
            ..Self::new()
        })
    }

    /// Load engine from persistent snapshot
    pub async fn load_from_snapshot(
        snapshot_path: impl AsRef<Path>,
        base_path: impl AsRef<Path>,
        enable_wal: bool,
        wal_factory: Arc<dyn proximadb_storage_ports::GraphWalFactory>,
    ) -> Result<Self> {
        let engine = Self::with_persistence(base_path, enable_wal, wal_factory).await?;

        if let Some(persistence) = &engine.persistence {
            persistence.load_snapshot(&engine, snapshot_path).await?;
        }

        Ok(engine)
    }

    /// Access the optional persistence layer. Returns `None` for in-memory
    /// engines constructed via [`Self::new`]. Exposed for read-side
    /// observability tests (TD-066 (c) Part 1) and ADR-020 recovery hooks.
    pub fn persistence(&self) -> Option<&Arc<persistence::OrionPersistence>> {
        self.persistence.as_ref()
    }

    /// Load engine from persistent snapshot for a specific graph
    pub async fn load_from_snapshot_for_graph(
        snapshot_path: impl AsRef<Path>,
        graph_id: String,
        base_url: String,
        enable_wal: bool,
        wal_factory: Arc<dyn proximadb_storage_ports::GraphWalFactory>,
    ) -> Result<Self> {
        let engine =
            Self::with_persistence_for_graph(graph_id, base_url, enable_wal, wal_factory).await?;

        if let Some(persistence) = &engine.persistence {
            persistence.load_snapshot(&engine, snapshot_path).await?;
        }

        Ok(engine)
    }

    /// Get engine statistics
    pub async fn get_stats(&self) -> OrionEngineStats {
        let stats = match self.stats.read() {
            Ok(stats) => stats,
            Err(poisoned) => {
                tracing::warn!("stats read lock poisoned; using inner state");
                poisoned.into_inner()
            }
        };
        OrionEngineStats {
            nodes_created: stats.nodes_created,
            edges_created: stats.edges_created,
            nodes_updated: stats.nodes_updated,
            edges_updated: stats.edges_updated,
            nodes_deleted: stats.nodes_deleted,
            edges_deleted: stats.edges_deleted,
            traversals_performed: stats.traversals_performed,
            total_traversal_time_microseconds: stats.total_traversal_time_microseconds,
        }
    }

    /// Get shared memory pool (for integration with vector engines)
    pub fn memory_pool(&self) -> Arc<GraphMemoryPool> {
        Arc::clone(&self.memory_pool)
    }

    /// Existence check that is correct when payloads are cold — `true` if the node
    /// is known to the engine regardless of whether its payload is RAM-resident.
    /// The cold-payload tier (TD-168) keeps topology (`node_to_index`) resident
    /// while payloads may be cold, so traversal **liveness** must be checked here,
    /// NOT via [`get_node`] (which is `None` for a cold payload and would make a
    /// live node look "deleted" and halt expansion).
    ///
    /// Checks BOTH: the CSR index (every edge-participating node, resident even
    /// when cold) AND the payload pool (an **isolated**, edge-less node only exists
    /// there). An edge-less node whose payload is also cold is the one case this
    /// can't see without a cold-fetch — a degenerate input (an isolated node has no
    /// traversal), accepted as a known limitation.
    pub fn contains_node(&self, id: &NodeId) -> bool {
        self.node_to_index.contains_key(id) || self.memory_pool.get_node(id).is_some()
    }

    /// Get or create CSR index for a node
    async fn get_or_create_node_index(&self, node_id: &NodeId) -> Result<usize> {
        // Check if node index already exists
        if let Some(index) = self.node_to_index.get(node_id) {
            return Ok(*index);
        }

        // Create new index
        let mut index_to_node = Self::write_lock(&self.index_to_node, "index_to_node")?;
        let new_index = index_to_node.len();
        index_to_node.push(node_id.clone());

        self.node_to_index.insert(node_id.clone(), new_index);

        Ok(new_index)
    }

    /// Add edge to CSR structures
    async fn add_edge_to_csr(&self, edge: &Edge) -> Result<()> {
        let from_index = self.get_or_create_node_index(&edge.from_node_id).await?;
        let to_index = self.get_or_create_node_index(&edge.to_node_id).await?;

        // `rebuild()` commits temp_edges into the main structure and is O(V+E),
        // so a caller inserting E edges one at a time pays O(E^2). When the
        // caller has told us it will rebuild once at the end (WAL replay), skip
        // it here: `add_edge` alone is O(1) and `remove_edge` sees temp entries,
        // so the deferred window stays correct — only reads are stale, and the
        // deferring caller has no reader until it finishes.
        let defer = self
            .csr_rebuild_deferred
            .load(std::sync::atomic::Ordering::Acquire);

        // Add to outgoing CSR (from -> to)
        {
            let mut csr_out = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
            csr_out.add_edge(from_index, to_index, edge.id.clone())?;
            if !defer {
                csr_out.rebuild()?;
            }
        }

        // Add to incoming CSR (to <- from)
        {
            let mut csr_in = Self::write_lock(&self.csr_incoming, "CSR incoming")?;
            csr_in.add_edge(to_index, from_index, edge.id.clone())?;
            if !defer {
                csr_in.rebuild()?;
            }
        }

        Ok(())
    }

    /// Accumulate CSR edits without rebuilding until [`Self::rebuild_csr`].
    ///
    /// Only safe where the caller serves no reads for the duration: edges added
    /// while deferred live in the temp buffer and are invisible to traversal
    /// until the rebuild lands. WAL replay is the intended caller — it runs
    /// before the server binds a listener.
    pub fn set_csr_rebuild_deferred(&self, deferred: bool) {
        self.csr_rebuild_deferred
            .store(deferred, std::sync::atomic::Ordering::Release);
    }

    /// Commit every deferred CSR edit in one pass. Cheap when nothing is
    /// pending — `rebuild()` returns immediately on an empty temp buffer — so
    /// callers may invoke it unconditionally on their exit paths.
    pub fn rebuild_csr(&self) -> Result<()> {
        {
            let mut csr_out = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
            csr_out.rebuild()?;
        }
        {
            let mut csr_in = Self::write_lock(&self.csr_incoming, "CSR incoming")?;
            csr_in.rebuild()?;
        }
        Ok(())
    }

    /// Add multiple edges to CSR in a single rebuild pass (reduces per-edge overhead)
    #[allow(dead_code)]
    async fn add_edges_to_csr_batch(&self, edges: &[(usize, usize, EdgeId)]) -> Result<()> {
        if edges.is_empty() {
            return Ok(());
        }

        {
            let mut csr_out = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
            for (from_index, to_index, edge_id) in edges {
                csr_out.add_edge(*from_index, *to_index, edge_id.clone())?;
            }
            csr_out.rebuild()?;
        }

        {
            let mut csr_in = Self::write_lock(&self.csr_incoming, "CSR incoming")?;
            for (from_index, to_index, edge_id) in edges {
                csr_in.add_edge(*to_index, *from_index, edge_id.clone())?;
            }
            csr_in.rebuild()?;
        }

        Ok(())
    }

    /// Remove edge from CSR structures
    async fn remove_edge_from_csr(&self, edge: &Edge) -> Result<()> {
        if let Some(from_index) = self.node_to_index.get(&edge.from_node_id)
            && let Some(to_index) = self.node_to_index.get(&edge.to_node_id)
        {
            // Remove from outgoing CSR
            {
                let mut csr_out = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
                csr_out.remove_edge(*from_index, *to_index, &edge.id)?;
            }

            // Remove from incoming CSR
            {
                let mut csr_in = Self::write_lock(&self.csr_incoming, "CSR incoming")?;
                csr_in.remove_edge(*to_index, *from_index, &edge.id)?;
            }
        }

        Ok(())
    }

    /// Get outgoing edge targets for a node
    pub async fn get_outgoing_targets(&self, node_id: &NodeId) -> Result<Vec<NodeId>> {
        if let Some(node_index) = self.node_to_index.get(node_id) {
            let csr = Self::read_lock(&self.csr_outgoing, "CSR outgoing")?;
            let target_indices = csr.get_neighbors(*node_index)?;

            let index_to_node = Self::read_lock(&self.index_to_node, "index_to_node")?;
            let mut targets = Vec::with_capacity(target_indices.len());

            for &target_index in target_indices {
                if let Some(target_node_id) = index_to_node.get(target_index) {
                    targets.push(target_node_id.clone());
                }
            }

            Ok(targets)
        } else {
            Ok(Vec::new())
        }
    }

    /// Get incoming edge sources for a node
    pub async fn get_incoming_sources(&self, node_id: &NodeId) -> Result<Vec<NodeId>> {
        if let Some(node_index) = self.node_to_index.get(node_id) {
            let csr = Self::read_lock(&self.csr_incoming, "CSR incoming")?;
            let source_indices = csr.get_neighbors(*node_index)?;

            let index_to_node = Self::read_lock(&self.index_to_node, "index_to_node")?;
            let mut sources = Vec::with_capacity(source_indices.len());

            for &source_index in source_indices {
                if let Some(source_node_id) = index_to_node.get(source_index) {
                    sources.push(source_node_id.clone());
                }
            }

            Ok(sources)
        } else {
            Ok(Vec::new())
        }
    }

    /// Recover graph from snapshots and WAL
    ///
    /// This method should be called during server startup to restore the graph state
    /// from persistent storage. It will:
    /// 1. Load the latest snapshot (if available)
    /// 2. Replay WAL operations since the snapshot
    pub async fn recover(&self) -> Result<()> {
        if let Some(ref persistence) = self.persistence {
            tracing::info!("🔄 Starting ORION graph recovery...");

            // TD-066 (c) Part 1: read-side observability of the canonical
            // WAL checkpoint. If a shared canonical WAL path is wired
            // through, log the latest checkpoint LSN for this graph so
            // operators can confirm the durability authority's state.
            // Recovery BEHAVIOR is unchanged in Part 1 — Part 2 (Option A
            // of the LSN-correlation design) will use this LSN to scope
            // engine WAL replay.
            let checkpoint_with_ts = persistence.canonical_checkpoint_with_timestamp().await;
            let (canonical_checkpoint_lsn, checkpoint_ts_ms) = match checkpoint_with_ts {
                Some((lsn, ts)) => (Some(lsn), Some(ts)),
                None => (None, None),
            };
            tracing::info!(
                graph_id = persistence.graph_id(),
                canonical_checkpoint_lsn = ?canonical_checkpoint_lsn,
                "ORION recovery: canonical checkpoint scan (read-side observability; \
                 recovery behavior unchanged — TD-066 (c) Part 1)"
            );
            // TD-066 (c) Part 2 Option E: emit metrics so operators can
            // detect "is canonical emission + production wiring healthy?"
            // without depending on log scraping. See
            // `docs/12-design/TD_066_PART2_LSN_CORRELATION_DESIGN_2026_05_28.adoc`.
            if let Some(m) = proximadb_storage_ports::orion_metrics() {
                m.record_recovery_checkpoint_observation(
                    persistence.graph_id(),
                    canonical_checkpoint_lsn,
                    checkpoint_ts_ms,
                );
            }

            // Step 1: load the newest snapshot. Its checkpoint deleted the log before it, so
            // without it the rest of the log is not the graph: a failure ends the recovery.
            // `PROXIMADB_GRAPH_CANONICAL_REPLAY_SCOPE` decides whether checkpoints are
            // written, not whether an existing one is read. Its LSN scopes the replay.
            let snapshot_lsn = match persistence.latest_snapshot_path().await? {
                Some(path) => {
                    let lsn = persistence.load_snapshot(self, &path).await.map_err(|e| {
                        ProximaDBError::Internal(format!(
                            "the snapshot {path} cannot be read: {e}. It was not changed. What to \
                             do: {}",
                            proximadb_storage_ports::UNREADABLE_WAL_PAGE
                        ))
                    })?;
                    tracing::info!(
                        graph_id = persistence.graph_id(),
                        snapshot_checkpoint_lsn = lsn,
                        "loaded engine snapshot for scoped WAL replay"
                    );
                    Some(lsn)
                }
                None => None,
            };

            // Step 2: Replay WAL operations (scoped to the snapshot if loaded).
            persistence.replay_wal(self, snapshot_lsn).await?;

            tracing::info!(
                "✅ ORION graph recovery complete: {} nodes, {} edges",
                self.memory_pool.nodes.len(),
                self.edge_metadata.len()
            );
        } else {
            tracing::warn!("⚠️  No persistence configured for ORION graph");
        }

        Ok(())
    }

    /// Rebuild all CSR state from a provided slice of edges.
    ///
    /// This clears `node_to_index`, `index_to_node`, `csr_outgoing`, and
    /// `csr_incoming`, then re-adds every edge in a single batch rebuild.
    /// Use this when canonical edge records (or an adjacency projection snapshot)
    /// are the authoritative source and the in-memory CSR needs to be
    /// cold-started or refreshed — for example after restart before WAL replay,
    /// or when the caller detects a stale epoch via `service.edge_epoch()`.
    ///
    /// Edges are added in the order provided; the CSR is rebuilt once after all
    /// edges have been staged.
    pub async fn rebuild_csr_from_edges(&self, edges: &[Arc<Edge>]) -> Result<()> {
        // Phase 1: Resolve all node indices before taking CSR locks.
        // This preserves lock order: index_to_node → csr_outgoing/csr_incoming,
        // matching the order used by add_edge_to_csr to prevent deadlocks.
        self.node_to_index.clear();
        let mut resolved: Vec<(usize, usize, EdgeId)> = Vec::with_capacity(edges.len());
        {
            let mut idx = Self::write_lock(&self.index_to_node, "index_to_node")?;
            idx.clear();

            for edge in edges {
                let from_idx = if let Some(i) = self.node_to_index.get(&edge.from_node_id) {
                    *i
                } else {
                    let i = idx.len();
                    idx.push(edge.from_node_id.clone());
                    self.node_to_index.insert(edge.from_node_id.clone(), i);
                    i
                };
                let to_idx = if let Some(i) = self.node_to_index.get(&edge.to_node_id) {
                    *i
                } else {
                    let i = idx.len();
                    idx.push(edge.to_node_id.clone());
                    self.node_to_index.insert(edge.to_node_id.clone(), i);
                    i
                };
                resolved.push((from_idx, to_idx, edge.id.clone()));
            }
        } // index_to_node write lock released

        // Phase 2: Reset and populate CSR with resolved indices.
        {
            let mut csr_out = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
            *csr_out = storage::CsrStorage::with_capacity(edges.len() * 2, edges.len());
        }
        {
            let mut csr_in = Self::write_lock(&self.csr_incoming, "CSR incoming")?;
            *csr_in = storage::CsrStorage::with_capacity(edges.len() * 2, edges.len());
        }
        {
            let mut csr_out = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
            let mut csr_in = Self::write_lock(&self.csr_incoming, "CSR incoming")?;

            for (from_idx, to_idx, edge_id) in &resolved {
                // Silently ignore duplicates during batch rebuild.
                let _ = csr_out.add_edge(*from_idx, *to_idx, edge_id.clone());
                let _ = csr_in.add_edge(*to_idx, *from_idx, edge_id.clone());
            }

            csr_out.rebuild()?;
            csr_in.rebuild()?;
        }

        tracing::debug!(
            "ORION CSR rebuilt from {} edges ({} nodes indexed)",
            edges.len(),
            self.node_to_index.len()
        );
        Ok(())
    }

    // Convenience alias methods for persistence module compatibility

    /// Create a node in the graph (alias for `insert_node` used by persistence layer).
    pub async fn create_node(&self, node: Node) -> Result<Arc<Node>> {
        self.insert_node(node).await
    }

    /// Create an edge in the graph (alias for `insert_edge` used by persistence layer).
    pub async fn create_edge(&self, edge: Edge) -> Result<Arc<Edge>> {
        self.insert_edge(edge).await
    }

    /// Delete a node by ID, returning the removed node if it existed.
    pub async fn delete_node(&self, node_id: &NodeId) -> Result<Option<Arc<Node>>> {
        GraphEngine::delete_node(self, node_id).await
    }

    /// Delete an edge by ID, returning the removed edge if it existed.
    pub async fn delete_edge(&self, edge_id: &EdgeId) -> Result<Option<Arc<Edge>>> {
        GraphEngine::delete_edge(self, edge_id).await
    }

    /// Insert edge without validation for callers that have already performed
    /// graph-level validation.
    pub async fn insert_edge_unchecked(&self, edge: Edge) -> Result<Arc<Edge>> {
        let engine = self.clone();
        self.to_end(async move { engine.insert_edge_unchecked_to_end(edge).await })
            .await
    }

    /// Both nodes of the edge exist.
    fn check_endpoints(&self, edge: &Edge) -> Result<()> {
        for (end, id) in [("Source", &edge.from_node_id), ("Target", &edge.to_node_id)] {
            if self.memory_pool.get_node(id).is_none() {
                return Err(ProximaDBError::InvalidInput(format!(
                    "{end} node {id} does not exist"
                )));
            }
        }
        Ok(())
    }

    /// Put an edge that is in the log into memory.
    async fn place_edge(&self, edge: Edge) -> Result<Arc<Edge>> {
        let edge_arc = self.memory_pool.insert_edge(edge.clone());
        tracing::debug!("Edge {} inserted into memory pool", edge.id);

        // Add to CSR structures SYNCHRONOUSLY (critical for query correctness!)
        self.add_edge_to_csr(&edge).await?;

        // Store edge metadata for quick access
        self.edge_metadata
            .insert(edge.id.clone(), Arc::clone(&edge_arc));

        // Update stats (can be async, non-critical)
        tokio::spawn({
            let stats = Arc::clone(&self.stats);
            async move {
                if let Ok(mut stats) = stats.write() {
                    stats.edges_created += 1;
                } else {
                    tracing::warn!("stats write lock poisoned; skipping edges_created update");
                }
            }
        });

        Ok(edge_arc)
    }
}

/// The writes, each the log and then memory. Every caller reaches them through the method of
/// the same name without `_to_end`, which runs them to their end.
impl OrionGraphEngine {
    /// Run a write to its end whether or not its caller still waits (`WriteTasks`).
    async fn to_end<T: Send + 'static>(
        &self,
        write: impl std::future::Future<Output = Result<T>> + Send + 'static,
    ) -> Result<T> {
        self.writes
            .run_to_end(write)
            .await
            .map_err(|lost| ProximaDBError::Internal(lost.to_string()))?
    }

    async fn insert_edge_unchecked_to_end(&self, edge: Edge) -> Result<Arc<Edge>> {
        tracing::debug!("insert_edge_unchecked called for edge: {}", edge.id);

        // Write to WAL SYNCHRONOUSLY if persistence is enabled. The turn of this write is held
        // until the edge is in memory, so memory changes in the order of the log.
        let _turn = match &self.persistence {
            Some(persistence) => {
                tracing::debug!("Persistence is enabled, calling write_edge_operation");
                let turn = persistence.write_edge_operation(edge.clone()).await?;
                tracing::debug!("write_edge_operation completed successfully");
                turn
            }
            None => {
                tracing::warn!(
                    "Persistence is None - WAL writes disabled for edge {}",
                    edge.id
                );
                None
            }
        };

        self.place_edge(edge).await
    }

    async fn insert_node_to_end(&self, node: Node) -> Result<Arc<Node>> {
        tracing::debug!("insert_node called for node: {}", node.id);

        // Write to WAL SYNCHRONOUSLY if persistence is enabled
        // This ensures durability - method only returns after WAL write completes.
        // The turn of this write is held until the node is in memory, so memory changes in the
        // order of the log.
        let _turn = match &self.persistence {
            Some(persistence) => {
                tracing::debug!("Persistence is enabled, calling write_node_operation");
                let turn = persistence.write_node_operation(node.clone()).await?;
                tracing::debug!("write_node_operation completed successfully");
                turn
            }
            None => {
                tracing::warn!(
                    "Persistence is None - WAL writes disabled for node {}",
                    node.id
                );
                None
            }
        };

        // Insert into memory pool
        let node_arc = self.memory_pool.insert_node(node.clone());
        tracing::debug!("Node {} inserted into memory pool", node.id);

        // Update stats (non-critical, can be async)
        tokio::spawn({
            let stats = Arc::clone(&self.stats);
            async move {
                if let Ok(mut stats) = stats.write() {
                    stats.nodes_created += 1;
                } else {
                    tracing::warn!("stats write lock poisoned; skipping nodes_created update");
                }
            }
        });

        Ok(node_arc)
    }

    async fn update_node_to_end(&self, node: Node) -> Result<Arc<Node>> {
        let node_id = node.id.clone();
        tracing::debug!("update_node called for node: {}", node_id);

        // The turn of this write is held until the node is changed in memory, so memory changes
        // in the order of the log.
        let _turn = match &self.persistence {
            Some(persistence) => {
                tracing::debug!("Persistence is enabled, calling write_update_node_operation");
                let turn = persistence
                    .write_update_node_operation(node.clone())
                    .await?;
                tracing::debug!("write_update_node_operation completed successfully");
                turn
            }
            None => {
                tracing::warn!(
                    "Persistence is None - WAL writes disabled for node update {}",
                    node_id
                );
                None
            }
        };

        // One step: a read beside this update finds the node as it was or as it is.
        let (node_arc, _replaced) = self.memory_pool.replace_node(node);

        // Update stats
        tokio::spawn({
            let stats = Arc::clone(&self.stats);
            async move {
                if let Ok(mut stats) = stats.write() {
                    stats.nodes_updated += 1;
                } else {
                    tracing::warn!("stats write lock poisoned; skipping nodes_updated update");
                }
            }
        });

        Ok(node_arc)
    }

    async fn delete_node_to_end(&self, id: &NodeId) -> Result<Option<Arc<Node>>> {
        tracing::debug!("delete_node called for node: {}", id);

        // The turn of this write is held until the node is gone from memory, so memory changes
        // in the order of the log.
        let _turn = match &self.persistence {
            Some(persistence) => {
                tracing::debug!("Persistence is enabled, calling write_delete_node_operation");
                let turn = persistence.write_delete_node_operation(id).await?;
                tracing::debug!("write_delete_node_operation completed successfully");
                turn
            }
            None => {
                tracing::warn!(
                    "Persistence is None - WAL writes disabled for node delete {}",
                    id
                );
                None
            }
        };

        let removed = self.memory_pool.remove_node(id);

        if removed.is_some() {
            // Update stats
            tokio::spawn({
                let stats = Arc::clone(&self.stats);
                async move {
                    if let Ok(mut stats) = stats.write() {
                        stats.nodes_deleted += 1;
                    } else {
                        tracing::warn!("stats write lock poisoned; skipping nodes_deleted update");
                    }
                }
            });
        }

        Ok(removed)
    }

    async fn bulk_insert_nodes_to_end(&self, nodes: Vec<Node>) -> Result<Vec<Arc<Node>>> {
        if nodes.is_empty() {
            return Ok(Vec::new());
        }

        // One frame and one flush for the batch: it is durable before it is in memory.
        // TEST MODE: Set PROXIMADB_DISABLE_WAL=1 to skip WAL writes for benchmarking
        let disable_wal = std::env::var("PROXIMADB_DISABLE_WAL").unwrap_or_default() == "1";
        // The turn of this write is held until the nodes are in memory, so memory changes in
        // the order of the log.
        let _turn = if !disable_wal {
            match &self.persistence {
                Some(persistence) => {
                    let turn = persistence.write_node_batch_operation(&nodes).await?;
                    tracing::debug!("WAL write for {} nodes completed", nodes.len());
                    turn
                }
                None => {
                    tracing::warn!(
                        "Persistence is None - WAL writes disabled for batch node insert"
                    );
                    None
                }
            }
        } else {
            tracing::warn!("TEST MODE: WAL writes disabled via PROXIMADB_DISABLE_WAL=1");
            None
        };

        // Insert into memory pool
        let mut inserted_nodes = Vec::with_capacity(nodes.len());
        for node in &nodes {
            let node_arc = self.memory_pool.insert_node(node.clone());
            inserted_nodes.push(node_arc);
        }

        // Update stats (non-blocking)
        let stats = Arc::clone(&self.stats);
        let inserted_count = inserted_nodes.len() as u64;
        tokio::spawn(async move {
            if let Ok(mut stats) = stats.write() {
                stats.nodes_created += inserted_count;
            } else {
                tracing::warn!("stats write lock poisoned; skipping bulk nodes_created update");
            }
        });

        Ok(inserted_nodes)
    }

    async fn insert_edge_to_end(&self, edge: Edge) -> Result<Arc<Edge>> {
        tracing::debug!("insert_edge called for edge: {}", edge.id);

        self.check_endpoints(&edge)?;

        // The log first, then memory: `insert_edge_unchecked` writes the log and holds the turn
        // of that write until the edge is in memory, so memory changes in the order of the log.
        self.insert_edge_unchecked(edge).await
    }

    async fn bulk_insert_edges_to_end(&self, edges: Vec<Edge>) -> Result<Vec<Arc<Edge>>> {
        let total_start = std::time::Instant::now();

        if edges.is_empty() {
            return Ok(Vec::new());
        }

        // Validate endpoints first to avoid partial batch inserts
        let validate_start = std::time::Instant::now();
        for edge in &edges {
            self.check_endpoints(edge)?;
        }
        let validate_time = validate_start.elapsed();

        // One frame and one flush for the batch: it is durable before it is in memory.
        // TEST MODE: Set PROXIMADB_DISABLE_WAL=1 to skip WAL writes for benchmarking
        let wal_start = std::time::Instant::now();
        let disable_wal = std::env::var("PROXIMADB_DISABLE_WAL").unwrap_or_default() == "1";
        // The turn of this write is held until the edges are in memory, so memory changes in
        // the order of the log.
        let _turn = if !disable_wal {
            match &self.persistence {
                Some(persistence) => {
                    let turn = persistence.write_edge_batch_operation(&edges).await?;
                    tracing::debug!("WAL write for {} edges completed", edges.len());
                    turn
                }
                None => {
                    tracing::warn!(
                        "Persistence is None - WAL writes disabled for batch edge insert"
                    );
                    None
                }
            }
        } else {
            tracing::warn!("TEST MODE: WAL writes disabled via PROXIMADB_DISABLE_WAL=1");
            None
        };
        let wal_time = wal_start.elapsed();

        // Insert into memory pool + metadata
        let mempool_start = std::time::Instant::now();
        let mut inserted_edges = Vec::with_capacity(edges.len());
        for edge in &edges {
            let edge_arc = self.memory_pool.insert_edge(edge.clone());
            self.edge_metadata
                .insert(edge.id.clone(), Arc::clone(&edge_arc));
            inserted_edges.push(edge_arc);
        }
        let mempool_time = mempool_start.elapsed();

        // Build CSR in batch to avoid per-edge rebuild cost
        // OPTIMIZATION: Batch create all node indexes first to avoid repeated write lock acquisition
        let index_start = std::time::Instant::now();
        {
            use std::collections::HashSet;
            let mut unique_nodes: HashSet<&NodeId> = HashSet::with_capacity(edges.len() * 2);
            for edge in &edges {
                unique_nodes.insert(&edge.from_node_id);
                unique_nodes.insert(&edge.to_node_id);
            }

            // Acquire write lock ONCE and create all missing indexes
            let mut index_to_node = Self::write_lock(&self.index_to_node, "index_to_node")?;
            for node_id in unique_nodes {
                if !self.node_to_index.contains_key(node_id) {
                    let new_index = index_to_node.len();
                    index_to_node.push(node_id.clone());
                    self.node_to_index.insert(node_id.clone(), new_index);
                }
            }
        }
        let index_time = index_start.elapsed();

        // OPTIMIZATION: Add edges to temp buffer (O(1) per edge, no rebuild yet)
        // Background compaction will rebuild CSR asynchronously
        let csr_start = std::time::Instant::now();
        {
            let mut csr_out = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
            let mut csr_in = Self::write_lock(&self.csr_incoming, "CSR incoming")?;

            for edge in &edges {
                let from_index = *self.node_to_index.get(&edge.from_node_id).ok_or_else(|| {
                    ProximaDBError::InvalidInput(format!("Node {} not found", edge.from_node_id))
                })?;
                let to_index = *self.node_to_index.get(&edge.to_node_id).ok_or_else(|| {
                    ProximaDBError::InvalidInput(format!("Node {} not found", edge.to_node_id))
                })?;

                // Add to temp storage (no rebuild)
                csr_out.add_edge(from_index, to_index, edge.id.clone())?;
                csr_in.add_edge(to_index, from_index, edge.id.clone())?;
            }

            // Check if background compaction should be triggered (threshold-based)
            const COMPACTION_THRESHOLD: usize = 5000; // Trigger compaction after 5K temp edges
            let temp_count = csr_out.temp_edge_count();

            if temp_count >= COMPACTION_THRESHOLD {
                tracing::info!(
                    "Background compaction triggered: {} temp edges >= threshold {}",
                    temp_count,
                    COMPACTION_THRESHOLD
                );

                // Spawn background compaction task (non-blocking)
                let csr_out_clone = Arc::clone(&self.csr_outgoing);
                let csr_in_clone = Arc::clone(&self.csr_incoming);

                tokio::spawn(async move {
                    tracing::debug!("Background compaction starting...");
                    let start = std::time::Instant::now();

                    // Rebuild both CSRs
                    {
                        let mut csr = match csr_out_clone.write() {
                            Ok(csr) => csr,
                            Err(_) => {
                                tracing::error!(
                                    "Background compaction failed: CSR outgoing write lock poisoned"
                                );
                                return;
                            }
                        };
                        if let Err(e) = csr.rebuild() {
                            tracing::error!("Background compaction failed for outgoing CSR: {}", e);
                            return;
                        }
                    }
                    {
                        let mut csr = match csr_in_clone.write() {
                            Ok(csr) => csr,
                            Err(_) => {
                                tracing::error!(
                                    "Background compaction failed: CSR incoming write lock poisoned"
                                );
                                return;
                            }
                        };
                        if let Err(e) = csr.rebuild() {
                            tracing::error!("Background compaction failed for incoming CSR: {}", e);
                            return;
                        }
                    }

                    tracing::info!("Background compaction completed in {:?}", start.elapsed());
                });
            }
        }

        let csr_time = csr_start.elapsed();

        // Log timing breakdown for performance analysis (debug level)
        let total_time = total_start.elapsed();
        if edges.len() >= 100 {
            tracing::debug!(
                "bulk_insert_edges timing for {} edges: validate={:?} wal={:?} mempool={:?} index={:?} csr={:?} total={:?}",
                edges.len(),
                validate_time,
                wal_time,
                mempool_time,
                index_time,
                csr_time,
                total_time
            );
        }

        // Update stats (non-blocking)
        let stats = Arc::clone(&self.stats);
        let inserted_count = inserted_edges.len() as u64;
        tokio::spawn(async move {
            if let Ok(mut stats) = stats.write() {
                stats.edges_created += inserted_count;
            } else {
                tracing::warn!("stats write lock poisoned; skipping bulk edges_created update");
            }
        });

        Ok(inserted_edges)
    }

    async fn update_edge_to_end(&self, edge: Edge) -> Result<Arc<Edge>> {
        tracing::debug!("update_edge called for edge: {}", edge.id);
        self.check_endpoints(&edge)?;

        // First the log: if that fails, the old edge stays. The turn of this write is held
        // until the edge is changed in memory, so memory changes in the order of the log.
        let _turn = match &self.persistence {
            Some(persistence) => persistence.write_update_edge_operation(&edge).await?,
            None => None,
        };

        // One step for a read by id: the edge is replaced where it is read from, never taken
        // out first. The adjacency holds only the two ends and the id, so it changes only
        // when an end does (or when the edge was not there).
        let (edge_arc, replaced) = self.memory_pool.replace_edge(edge);
        self.edge_metadata
            .insert(edge_arc.id.clone(), Arc::clone(&edge_arc));
        let same_ends = replaced.as_ref().is_some_and(|old| {
            old.from_node_id == edge_arc.from_node_id && old.to_node_id == edge_arc.to_node_id
        });
        if !same_ends {
            if let Some(old_edge) = &replaced {
                self.remove_edge_from_csr(old_edge).await?;
            }
            self.add_edge_to_csr(&edge_arc).await?;
        }
        if let Ok(mut stats) = self.stats.write() {
            stats.edges_updated += 1;
        }
        Ok(edge_arc)
    }

    async fn delete_edge_to_end(&self, id: &EdgeId) -> Result<Option<Arc<Edge>>> {
        tracing::debug!("delete_edge called for edge: {}", id);

        // Write to WAL SYNCHRONOUSLY if persistence is enabled
        // This ensures durability - method only returns after WAL write completes.
        // The turn of this write is held until the edge is gone from memory, so memory changes
        // in the order of the log.
        let _turn = match &self.persistence {
            Some(persistence) => {
                tracing::debug!("Persistence is enabled, calling write_delete_edge_operation");
                let turn = persistence.write_delete_edge_operation(id).await?;
                tracing::debug!("write_delete_edge_operation completed successfully");
                turn
            }
            None => {
                tracing::warn!(
                    "Persistence is None - WAL writes disabled for edge delete {}",
                    id
                );
                None
            }
        };

        let removed = self.memory_pool.remove_edge(id);

        if let Some(ref edge) = removed {
            // Remove from CSR SYNCHRONOUSLY (critical for query correctness!)
            self.remove_edge_from_csr(edge).await?;

            self.edge_metadata.remove(id);

            // Update stats (can be async, non-critical)
            tokio::spawn({
                let stats = Arc::clone(&self.stats);
                async move {
                    if let Ok(mut stats) = stats.write() {
                        stats.edges_deleted += 1;
                    } else {
                        tracing::warn!("stats write lock poisoned; skipping edges_deleted update");
                    }
                }
            });
        }

        Ok(removed)
    }
}

#[async_trait::async_trait]
impl GraphEngine for OrionGraphEngine {
    async fn insert_node(&self, node: Node) -> Result<Arc<Node>> {
        let engine = self.clone();
        self.to_end(async move { engine.insert_node_to_end(node).await })
            .await
    }

    fn get_node(&self, id: &NodeId) -> Result<Option<Arc<Node>>> {
        Ok(self.memory_pool.get_node(id))
    }

    async fn update_node(&self, node: Node) -> Result<Arc<Node>> {
        let engine = self.clone();
        self.to_end(async move { engine.update_node_to_end(node).await })
            .await
    }

    async fn delete_node(&self, id: &NodeId) -> Result<Option<Arc<Node>>> {
        let engine = self.clone();
        let id = id.clone();
        self.to_end(async move { engine.delete_node_to_end(&id).await })
            .await
    }

    async fn bulk_insert_nodes(&self, nodes: Vec<Node>) -> Result<Vec<Arc<Node>>> {
        let engine = self.clone();
        self.to_end(async move { engine.bulk_insert_nodes_to_end(nodes).await })
            .await
    }

    async fn insert_edge(&self, edge: Edge) -> Result<Arc<Edge>> {
        let engine = self.clone();
        self.to_end(async move { engine.insert_edge_to_end(edge).await })
            .await
    }

    async fn bulk_insert_edges(&self, edges: Vec<Edge>) -> Result<Vec<Arc<Edge>>> {
        let engine = self.clone();
        self.to_end(async move { engine.bulk_insert_edges_to_end(edges).await })
            .await
    }

    fn get_edge(&self, id: &EdgeId) -> Result<Option<Arc<Edge>>> {
        Ok(self.edge_metadata.get(id).map(|entry| Arc::clone(&entry)))
    }

    async fn update_edge(&self, edge: Edge) -> Result<Arc<Edge>> {
        let engine = self.clone();
        self.to_end(async move { engine.update_edge_to_end(edge).await })
            .await
    }

    async fn delete_edge(&self, id: &EdgeId) -> Result<Option<Arc<Edge>>> {
        let engine = self.clone();
        let id = id.clone();
        self.to_end(async move { engine.delete_edge_to_end(&id).await })
            .await
    }

    fn get_outgoing_edges(
        &self,
        node_id: &NodeId,
        edge_type: Option<&str>,
    ) -> Result<Vec<Arc<Edge>>> {
        // OPTIMIZED: Use CSR for O(degree) lookup instead of O(E) iteration
        // This is a critical performance fix - previously iterated ALL edges!

        // Get node index for CSR lookup
        let node_index = match self.node_to_index.get(node_id) {
            Some(idx) => *idx,
            None => return Ok(Vec::new()), // Node doesn't exist
        };

        // LAZY REBUILD: Trigger rebuild if temp edges exist (first read after writes)
        {
            let mut csr = Self::write_lock(&self.csr_outgoing, "CSR outgoing")?;
            csr.rebuild_if_needed()?;
        }

        // Get edge IDs from CSR (O(degree) operation, pure CSR query after rebuild)
        let csr = Self::read_lock(&self.csr_outgoing, "CSR outgoing")?;
        let edge_ids = csr.get_edge_ids(node_index)?;

        // Look up edge metadata for each edge ID (O(degree) hash lookups)
        let mut edges = Vec::with_capacity(edge_ids.len());
        for edge_id in edge_ids {
            if let Some(edge) = self.edge_metadata.get(edge_id) {
                // Filter by edge type if specified
                if let Some(filter_type) = edge_type {
                    if edge.edge_type == filter_type {
                        edges.push(Arc::clone(&*edge));
                    }
                } else {
                    edges.push(Arc::clone(&*edge));
                }
            }
        }

        Ok(edges)
    }

    fn get_incoming_edges(
        &self,
        node_id: &NodeId,
        edge_type: Option<&str>,
    ) -> Result<Vec<Arc<Edge>>> {
        // OPTIMIZED: Use CSR for O(degree) lookup instead of O(E) iteration
        // This is a critical performance fix - previously iterated ALL edges!

        // Get node index for CSR lookup
        let node_index = match self.node_to_index.get(node_id) {
            Some(idx) => *idx,
            None => return Ok(Vec::new()), // Node doesn't exist
        };

        // LAZY REBUILD: Trigger rebuild if temp edges exist (first read after writes)
        {
            let mut csr = Self::write_lock(&self.csr_incoming, "CSR incoming")?;
            csr.rebuild_if_needed()?;
        }

        // Get edge IDs from CSR (O(degree) operation, pure CSR query after rebuild)
        let csr = Self::read_lock(&self.csr_incoming, "CSR incoming")?;
        let edge_ids = csr.get_edge_ids(node_index)?;

        // Look up edge metadata for each edge ID (O(degree) hash lookups)
        let mut edges = Vec::with_capacity(edge_ids.len());
        for edge_id in edge_ids {
            if let Some(edge) = self.edge_metadata.get(edge_id) {
                // Filter by edge type if specified
                if let Some(filter_type) = edge_type {
                    if edge.edge_type == filter_type {
                        edges.push(Arc::clone(&*edge));
                    }
                } else {
                    edges.push(Arc::clone(&*edge));
                }
            }
        }

        Ok(edges)
    }

    fn get_neighbors(&self, node_id: &NodeId, edge_type: Option<&str>) -> Result<Vec<Arc<Node>>> {
        let outgoing_edges = self.get_outgoing_edges(node_id, edge_type)?;
        let mut neighbors = Vec::new();

        for edge in outgoing_edges {
            if let Some(neighbor) = self.memory_pool.get_node(&edge.to_node_id) {
                neighbors.push(neighbor);
            }
        }

        Ok(neighbors)
    }

    fn get_nodes_by_label(&self, label: &str) -> Result<Vec<Arc<Node>>> {
        if let Some(node_ids) = self.memory_pool.label_indexes.get(label) {
            let mut nodes = Vec::new();
            for node_id in node_ids.iter() {
                if let Some(node) = self.memory_pool.get_node(node_id) {
                    nodes.push(node);
                }
            }
            Ok(nodes)
        } else {
            Ok(Vec::new())
        }
    }

    fn node_count(&self) -> Result<usize> {
        Ok(self.memory_pool.node_count())
    }

    fn edge_count(&self) -> Result<usize> {
        Ok(self.memory_pool.edge_count())
    }

    fn get_all_nodes(&self) -> Result<Vec<Arc<Node>>> {
        let mut nodes = Vec::new();
        for entry in self.memory_pool.nodes.iter() {
            nodes.push(Arc::clone(&*entry));
        }
        Ok(nodes)
    }

    fn get_all_edges(&self) -> Result<Vec<Arc<Edge>>> {
        let mut edges = Vec::new();
        for entry in self.memory_pool.edges.iter() {
            edges.push(Arc::clone(&*entry));
        }
        Ok(edges)
    }
}

impl Default for OrionGraphEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_graph_model::{PropertyValue, property_value};

    fn node_of(id: &str, labels: &[&str], v: i64) -> Node {
        Node {
            id: id.to_string(),
            labels: labels.iter().map(|l| l.to_string()).collect(),
            properties: std::collections::HashMap::from([(
                "v".to_string(),
                PropertyValue {
                    value: Some(property_value::Value::IntValue(v)),
                },
            )]),
            embedding: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        }
    }

    fn edge_of(id: &str, from: &str, to: &str, weight: f64) -> Edge {
        Edge {
            id: id.to_string(),
            from_node_id: from.to_string(),
            to_node_id: to.to_string(),
            edge_type: "KNOWS".to_string(),
            properties: std::collections::HashMap::new(),
            weight: Some(weight),
            created_at_ms: 0,
            updated_at_ms: 0,
        }
    }

    /// Reads `read` on a thread of its own until `updates` have run, and gives back how many
    /// reads found nothing.
    async fn reads_that_found_nothing(
        engine: Arc<OrionGraphEngine>,
        read: impl Fn(&OrionGraphEngine) -> bool + Send + 'static,
        updates: impl std::future::Future<Output = ()>,
    ) -> (u64, u64) {
        use std::sync::atomic::{AtomicBool, Ordering};
        let stop = Arc::new(AtomicBool::new(false));
        let reading = Arc::new(AtomicBool::new(false));
        let reader = std::thread::spawn({
            let (engine, stop) = (Arc::clone(&engine), Arc::clone(&stop));
            let reading = Arc::clone(&reading);
            move || {
                let (mut reads, mut nothing) = (0u64, 0u64);
                while !stop.load(Ordering::Acquire) {
                    reads += 1;
                    if !read(&engine) {
                        nothing += 1;
                    }
                    reading.store(true, Ordering::Release);
                }
                (reads, nothing)
            }
        });
        // The updates start only when the reader has read once, so every update runs beside it.
        while !reading.load(Ordering::Acquire) && !reader.is_finished() {
            tokio::task::yield_now().await;
        }
        updates.await;
        stop.store(true, Ordering::Release);
        reader.join().expect("the reader does not panic")
    }

    /// TD-GRAPHREAD-1: an update replaces a node in one step, so a read beside it finds the
    /// node as it was or as it is, never no node.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_during_an_update_of_a_node_finds_the_node() {
        let engine = Arc::new(OrionGraphEngine::new());
        engine
            .insert_node(node_of("n", &["Person"], 0))
            .await
            .expect("the node is inserted");

        let (reads, nothing) = reads_that_found_nothing(
            Arc::clone(&engine),
            |engine| matches!(engine.get_node(&"n".to_string()), Ok(Some(_))),
            async {
                for v in 1..=20_000 {
                    engine
                        .update_node(node_of("n", &["Person"], v))
                        .await
                        .expect("the node is updated");
                }
            },
        )
        .await;

        assert!(reads > 0, "the reader ran");
        assert_eq!(
            nothing, 0,
            "{nothing} of {reads} reads found no node n while it was only being updated"
        );
    }

    /// The same for an edge: a read beside an update finds the edge.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_during_an_update_of_an_edge_finds_the_edge() {
        let engine = Arc::new(OrionGraphEngine::new());
        for id in ["a", "b"] {
            engine
                .insert_node(node_of(id, &["Person"], 0))
                .await
                .expect("the node is inserted");
        }
        engine
            .insert_edge(edge_of("e", "a", "b", 0.0))
            .await
            .expect("the edge is inserted");

        let (reads, nothing) = reads_that_found_nothing(
            Arc::clone(&engine),
            |engine| matches!(engine.get_edge(&"e".to_string()), Ok(Some(_))),
            async {
                for step in 1..=2_000 {
                    engine
                        .update_edge(edge_of("e", "a", "b", f64::from(step)))
                        .await
                        .expect("the edge is updated");
                }
            },
        )
        .await;

        assert!(reads > 0, "the reader ran");
        assert_eq!(
            nothing, 0,
            "{nothing} of {reads} reads found no edge e while it was only being updated"
        );
    }

    /// An update that takes a label away takes the node out of that label's index, and one
    /// that moves an edge moves it in the adjacency.
    #[tokio::test]
    async fn an_update_leaves_the_indexes_as_the_new_value_says() {
        let engine = OrionGraphEngine::new();
        for id in ["a", "b", "c"] {
            engine
                .insert_node(node_of(id, &["Person", "Admin"], 0))
                .await
                .expect("the node is inserted");
        }
        engine
            .update_node(node_of("a", &["Person"], 7))
            .await
            .expect("the node is updated");

        let ids = |label: &str| -> Vec<String> {
            let mut ids: Vec<String> = engine
                .get_nodes_by_label(label)
                .expect("the label index answers")
                .iter()
                .map(|node| node.id.clone())
                .collect();
            ids.sort();
            ids
        };
        assert_eq!(ids("Admin"), ["b", "c"]);
        assert_eq!(ids("Person"), ["a", "b", "c"]);

        engine
            .insert_edge(edge_of("e", "a", "b", 0.0))
            .await
            .expect("the edge is inserted");
        engine
            .update_edge(edge_of("e", "a", "b", 1.0))
            .await
            .expect("the edge is updated in place");
        assert_eq!(
            engine
                .get_outgoing_targets(&"a".to_string())
                .await
                .expect("a's targets"),
            ["b"]
        );
        engine
            .update_edge(edge_of("e", "a", "c", 2.0))
            .await
            .expect("the edge is moved");
        assert_eq!(
            engine
                .get_outgoing_targets(&"a".to_string())
                .await
                .expect("a's targets"),
            ["c"]
        );
        let edge = engine
            .get_edge(&"e".to_string())
            .expect("the edge is read")
            .expect("the edge is there");
        assert_eq!((edge.to_node_id.as_str(), edge.weight), ("c", Some(2.0)));
        let sources = |id: &str| {
            let id = id.to_string();
            let engine = &engine;
            async move { engine.get_incoming_sources(&id).await.expect("the sources") }
        };
        assert_eq!(sources("c").await, ["a"]);
        assert!(sources("b").await.is_empty(), "b lost its incoming edge");

        // An update of an edge that is not there puts it there, adjacency included.
        engine
            .update_edge(edge_of("f", "b", "c", 3.0))
            .await
            .expect("the absent edge is written");
        assert!(matches!(engine.get_edge(&"f".to_string()), Ok(Some(_))));
        assert_eq!(
            engine
                .get_outgoing_targets(&"b".to_string())
                .await
                .expect("b's targets"),
            ["c"]
        );

        // The three edge updates were counted as updates.
        let stats = engine.get_stats().await;
        assert_eq!(stats.edges_updated, 3);

        // The property indexes hold the node under its new value only, once.
        let pool = &engine.memory_pool;
        let under = |value: &str| -> Vec<String> {
            pool.node_property_indexes
                .get("v")
                .and_then(|by_value| by_value.get(value).map(|ids| ids.clone()))
                .unwrap_or_default()
                .into_iter()
                .filter(|id| id == "a")
                .collect()
        };
        assert!(under("0").is_empty(), "a left the entry of its old value");
        assert_eq!(under("7"), ["a"]);
        let numeric = |value: i64| -> usize {
            pool.node_property_num_indexes
                .get("v")
                .map(|map| {
                    map.read()
                        .get(&value)
                        .map_or(0, |ids| ids.iter().filter(|id| *id == "a").count())
                })
                .unwrap_or(0)
        };
        assert_eq!((numeric(0), numeric(7)), (0, 1));

        // An insert of an id that is there replaces it too: one entry under the label.
        engine
            .insert_node(node_of("a", &["Person"], 8))
            .await
            .expect("the node is inserted again");
        assert_eq!(ids("Person"), ["a", "b", "c"]);
        assert_eq!((numeric(7), numeric(8)), (0, 1));
    }

    #[tokio::test]
    async fn test_orion_engine_creation() {
        let engine = OrionGraphEngine::new();
        assert_eq!(engine.node_count().expect("node_count should not fail"), 0);
        assert_eq!(engine.edge_count().expect("edge_count should not fail"), 0);
    }

    #[tokio::test]
    async fn test_node_operations() {
        let engine = OrionGraphEngine::new();

        let node = Node {
            id: "node1".to_string(),
            labels: vec!["Person".to_string()],
            properties: std::collections::HashMap::from([(
                "name".to_string(),
                PropertyValue {
                    value: Some(property_value::Value::StringValue("Alice".to_string())),
                },
            )]),
            embedding: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        };

        // Insert node
        let inserted = engine
            .insert_node(node)
            .await
            .expect("insert_node should succeed");
        assert_eq!(engine.node_count().expect("node_count should not fail"), 1);

        // Get node
        let retrieved = engine
            .get_node(&"node1".to_string())
            .expect("get_node should succeed")
            .expect("node should exist");
        assert!(Arc::ptr_eq(&inserted, &retrieved));

        // Get by label
        let by_label = engine
            .get_nodes_by_label("Person")
            .expect("get_nodes_by_label should succeed");
        assert_eq!(by_label.len(), 1);
        assert_eq!(by_label[0].id, "node1");
    }

    #[tokio::test]
    async fn test_edge_operations() {
        let engine = OrionGraphEngine::new();

        // Create nodes first
        let node1 = Node {
            id: "node1".to_string(),
            labels: vec!["Person".to_string()],
            properties: std::collections::HashMap::new(),
            embedding: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        };

        let node2 = Node {
            id: "node2".to_string(),
            labels: vec!["Person".to_string()],
            properties: std::collections::HashMap::new(),
            embedding: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        };

        engine
            .insert_node(node1)
            .await
            .expect("insert_node node1 should succeed");
        engine
            .insert_node(node2)
            .await
            .expect("insert_node node2 should succeed");

        // Create edge
        let edge = Edge {
            id: "edge1".to_string(),
            from_node_id: "node1".to_string(),
            to_node_id: "node2".to_string(),
            edge_type: "KNOWS".to_string(),
            properties: std::collections::HashMap::new(),
            weight: Some(1.0),
            created_at_ms: 0,
            updated_at_ms: 0,
        };

        // Insert edge
        let _inserted_edge = engine
            .insert_edge(edge)
            .await
            .expect("insert_edge should succeed");
        assert_eq!(engine.edge_count().expect("edge_count should not fail"), 1);

        // Give time for async CSR update
        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

        // Get outgoing edges
        let outgoing = engine
            .get_outgoing_edges(&"node1".to_string(), None)
            .expect("get_outgoing_edges should succeed");
        assert_eq!(outgoing.len(), 1);
        assert_eq!(outgoing[0].edge_type, "KNOWS");

        // Get neighbors
        let neighbors = engine
            .get_neighbors(&"node1".to_string(), None)
            .expect("get_neighbors should succeed");
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0].id, "node2");
    }

    // --- Deferred CSR rebuild (#1673) ------------------------------------
    //
    // `add_edge_to_csr` committed every edge with a full `rebuild()`, which is
    // O(V+E). Applying E edges therefore cost O(E^2), and WAL replay — which
    // applies every frame through this path — inherited it: a 177k-edge graph
    // never finished reopening. These tests pin the deferral contract rather
    // than a wall-clock number, which would be flaky and machine-dependent.

    fn test_node(id: &str) -> Node {
        Node {
            id: id.to_string(),
            labels: vec!["Symbol".to_string()],
            properties: std::collections::HashMap::new(),
            embedding: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        }
    }

    fn test_edge(id: &str, from: &str, to: &str) -> Edge {
        Edge {
            id: id.to_string(),
            from_node_id: from.to_string(),
            to_node_id: to.to_string(),
            edge_type: "CALLS".to_string(),
            properties: std::collections::HashMap::new(),
            weight: Some(1.0),
            created_at_ms: 0,
            updated_at_ms: 0,
        }
    }

    async fn engine_with_hub(edge_count: usize) -> (OrionGraphEngine, Vec<String>) {
        let engine = OrionGraphEngine::new();
        engine
            .insert_node(test_node("hub"))
            .await
            .expect("insert hub");
        let mut targets = Vec::new();
        for i in 0..edge_count {
            let target = format!("callee_{i}");
            engine
                .insert_node(test_node(&target))
                .await
                .expect("insert target");
            targets.push(target);
        }
        (engine, targets)
    }

    fn pending_temp_edges(engine: &OrionGraphEngine) -> usize {
        engine
            .csr_outgoing
            .read()
            .expect("csr_outgoing read lock")
            .temp_edge_count()
    }

    #[tokio::test]
    async fn undeferred_inserts_commit_each_edge_immediately() {
        // The default path must keep committing per edge: a reader may arrive
        // between two writes, so nothing may sit uncommitted in the temp buffer.
        let (engine, targets) = engine_with_hub(3).await;

        for (i, target) in targets.iter().enumerate() {
            engine
                .insert_edge(test_edge(&format!("e{i}"), "hub", target))
                .await
                .expect("insert_edge");
            assert_eq!(
                pending_temp_edges(&engine),
                0,
                "edge {i} left work uncommitted without deferral"
            );
        }
    }

    #[tokio::test]
    async fn deferred_inserts_accumulate_and_commit_once() {
        // The fix: with deferral on, every edge stays in the temp buffer, so
        // exactly one rebuild is paid for the whole batch. Before the fix this
        // asserted 0 after each insert, because each one rebuilt.
        let edges = 8;
        let (engine, targets) = engine_with_hub(edges).await;

        engine.set_csr_rebuild_deferred(true);
        for (i, target) in targets.iter().enumerate() {
            engine
                .insert_edge(test_edge(&format!("e{i}"), "hub", target))
                .await
                .expect("insert_edge");
        }
        assert_eq!(
            pending_temp_edges(&engine),
            edges,
            "deferral should leave every edge pending exactly one rebuild"
        );

        engine.set_csr_rebuild_deferred(false);
        engine.rebuild_csr().expect("rebuild_csr");
        assert_eq!(
            pending_temp_edges(&engine),
            0,
            "rebuild must drain the buffer"
        );
    }

    #[tokio::test]
    async fn deferred_and_undeferred_reach_identical_topology() {
        // Deferral is an ordering change, not a semantic one. Whatever the walk
        // sees afterwards must match what per-edge commits would have produced.
        let edges = 6;

        let (eager, targets) = engine_with_hub(edges).await;
        for (i, target) in targets.iter().enumerate() {
            eager
                .insert_edge(test_edge(&format!("e{i}"), "hub", target))
                .await
                .expect("eager insert");
        }
        let mut eager_targets = eager
            .get_outgoing_targets(&"hub".to_string())
            .await
            .expect("eager targets");
        eager_targets.sort();

        let (deferred, targets) = engine_with_hub(edges).await;
        deferred.set_csr_rebuild_deferred(true);
        for (i, target) in targets.iter().enumerate() {
            deferred
                .insert_edge(test_edge(&format!("e{i}"), "hub", target))
                .await
                .expect("deferred insert");
        }
        deferred.set_csr_rebuild_deferred(false);
        deferred.rebuild_csr().expect("rebuild_csr");
        let mut deferred_targets = deferred
            .get_outgoing_targets(&"hub".to_string())
            .await
            .expect("deferred targets");
        deferred_targets.sort();

        assert_eq!(eager_targets.len(), edges);
        assert_eq!(deferred_targets, eager_targets);
    }

    #[tokio::test]
    async fn rebuild_csr_is_safe_to_call_with_nothing_pending() {
        // Callers invoke it unconditionally on their exit paths, so a no-op
        // rebuild must not error or disturb committed topology.
        let (engine, targets) = engine_with_hub(2).await;
        for (i, target) in targets.iter().enumerate() {
            engine
                .insert_edge(test_edge(&format!("e{i}"), "hub", target))
                .await
                .expect("insert_edge");
        }

        engine.rebuild_csr().expect("first rebuild");
        engine.rebuild_csr().expect("second rebuild");

        let found = engine
            .get_outgoing_targets(&"hub".to_string())
            .await
            .expect("targets");
        assert_eq!(found.len(), 2);
    }
}
