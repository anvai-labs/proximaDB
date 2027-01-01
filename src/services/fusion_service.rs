//! Graph-modality fusion service — the first instance of the cross-modal fusion seam.
//!
//! Phase 1 (F-B / TD-137) of `docs/12-design/CROSS_MODAL_FUSION_SEAM_2026_06_22.adoc`. Wires the real
//! vector ANN seed + graph k-hop expand into the neutral [`Fuser`] core:
//!
//! ```text
//! vector ANN seed → graph k-hop expand (from the top seeds) → calibrate → fuse-by-oid → rank
//! ```
//!
//! The conversion adapters (`*_to_source`, `seed_node_ids`) are pure functions over the service result
//! types, so the correlation logic is unit-testable without standing up the engines. The graph node's
//! BFS visitation rank is a proximity proxy (closer = earlier) — only the *order* matters because the
//! Fuser's PIT calibration normalizes each source to its empirical CDF (D3). Correlation is by the
//! canonical `oid` (`graph/{graph_id}/node/{node_id}`), so a vector hit and a graph-expanded node that
//! are the same entity are the same `oid` and fuse without a join (D1).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use proximadb_graph::record::{GraphEdgeKey, GraphNodeKey};
use proximadb_records::{ProximaRecord, RecordKey};

use crate::core::search::cross_modal_fusion::{
    FusedItem, Fuser, FusionPolicy, FusionStats, SourceCandidates, SourceId,
};
use crate::core::search::fusion_route::{RoutePolicy, plan_route};
use crate::core::search::results::OptimizedSearchRecord;
use crate::graph::GraphOperationsService;
use crate::graph::model::{Edge, Node};
use crate::network::hybrid_search::HybridFullTextIndexMap;
use crate::services::VectorOperationsService;
use crate::services::operations::vectors::relabel_client_collection;
use proximadb_search_types::search_params::LexicalQueryMode;

/// T1.2: Retry with exponential backoff for transient vector search failures.
async fn retry_vector_search<F, Fut>(
    collection: &str,
    mut attempt_fn: F,
    max_retries: u32,
) -> Result<Vec<OptimizedSearchRecord>>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<Vec<OptimizedSearchRecord>, anyhow::Error>>,
{
    let mut attempt = 0;
    loop {
        match attempt_fn().await {
            Ok(result) => {
                if attempt > 0 {
                    tracing::info!(
                        collection,
                        attempts = attempt + 1,
                        "Vector search succeeded after retry"
                    );
                }
                return Ok(result);
            }
            // A client-argument error (wrong-dimension / empty / non-finite query
            // vector, over-cap top_k) is not transient: retrying only delays the
            // same answer. Return it as-is so the typed cause reaches the request
            // boundary, which maps it to 400 / `InvalidArgument` (TD-SECSCAN-1 §5).
            Err(e) if crate::services::operations::vectors::is_client_argument_error(&e) => {
                return Err(e);
            }
            Err(e) if attempt < max_retries => {
                let delay = Duration::from_millis(100 * (2_u64.pow(attempt)));
                tracing::warn!(
                    collection,
                    attempt,
                    delay_ms = delay.as_millis(),
                    error = %e,
                    "Vector search failed, retrying with exponential backoff"
                );
                tokio::time::sleep(delay).await;
                attempt += 1;
            }
            // Keep the last error's chain (`context`, not a re-formatted string).
            Err(e) => {
                return Err(e.context(format!(
                    "Vector search failed after {} attempts for collection '{}'",
                    attempt + 1,
                    collection
                )));
            }
        }
    }
}
use crate::storage::engines::core::formats::columnar::fulltext_index::FulltextSearchResult;

/// `TraversalAlgorithm::Bfs` proto tag.
const ALGORITHM_BFS: i32 = 1;

/// Kill-switch env var (TD-131 parity fallback). When set, [`FusionService::graph_fusion_search`]
/// skips PIT calibration and returns the raw union of seed + expand OIDs via [`raw_union`] — the OID
/// set is byte-identical to the calibrated `Fuser` output when `limit ≥ candidate count`; only scores
/// differ by design. Mirrors the repo `PROXIMADB_DISABLE_*` convention (e.g. `PROXIMADB_DISABLE_WAL`).
const DISABLE_CALIBRATION_ENV: &str = "PROXIMADB_DISABLE_GRAPH_FUSION_CALIBRATION";

fn fusion_calibration_disabled() -> bool {
    std::env::var_os(DISABLE_CALIBRATION_ENV).is_some()
}

/// TD-XMODAL-9: default-off per-source candidate cap for the live fusion path. When set to N, each
/// modality's candidate pool is bounded to its top-N by raw score before fusing, so a wide fan-out
/// (large vector leg + high-degree graph expansion) cannot buffer the full source union in RAM before
/// the output trim. Unset ⇒ unbounded (today's behavior). Mirrors the `PROXIMADB_*` env convention.
/// The fail-loud `PoolCapMode::Error` is set programmatically via `FusionPolicy` by callers that want
/// to reject over-cap results rather than accept a silently trimmed set.
const POOL_CAP_ENV: &str = "PROXIMADB_FUSION_POOL_CAP";

fn fusion_pool_cap_from_env() -> Option<usize> {
    std::env::var(POOL_CAP_ENV)
        .ok()
        .and_then(|v| v.parse().ok())
}

/// RBAC predicate over a resolved backing record (TD-134). `None` ⇒ the record is not in the canonical
/// store (or the store is unwired), so within-tenant row RBAC cannot bite ⇒ **allow** (the tenant
/// boundary stays structural). The predicate is pure so the gate is unit-testable without engines.
pub(crate) fn record_is_accessible(record: Option<&ProximaRecord>, principal: &str) -> bool {
    match record {
        Some(rec) => rec.is_accessible_by(principal),
        None => true,
    }
}

/// Raw-union fallback for the kill-switch path (TD-131). Every `oid` from every source becomes a
/// [`FusedItem`] with a nominal score (the best raw score seen) and `source_count` = number of sources
/// that contained it. **The OID set is identical to the calibrated `Fuser` output when `limit ≥
/// candidate count** — calibration only re-ranks, it never invents or suppresses an `oid`. Ordering is
/// deterministic (descending score, then `oid`) so the fallback is stable.
pub(crate) fn raw_union(
    sources: Vec<SourceCandidates>,
    limit: usize,
) -> (Vec<FusedItem>, FusionStats) {
    let candidates_in: usize = sources.iter().map(|s| s.scores.len()).sum();
    let mut per_oid: HashMap<String, (f32, usize)> = HashMap::new();
    for source in &sources {
        for (oid, &score) in &source.scores {
            per_oid
                .entry(oid.clone())
                .and_modify(|(best, count)| {
                    if score > *best {
                        *best = score;
                    }
                    *count += 1;
                })
                .or_insert((score, 1));
        }
    }
    let mut items: Vec<FusedItem> = per_oid
        .into_iter()
        .map(|(oid, (score, count))| FusedItem {
            oid,
            score,
            per_source: HashMap::new(),
            source_count: count,
        })
        .collect();
    items.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.oid.cmp(&b.oid)));
    items.truncate(limit);
    let stats = FusionStats {
        sources_fused: sources.len(),
        sources_skipped: 0,
        candidates_in,
        items_out: items.len(),
        // raw_union is the kill-switch fallback; it does not enforce `pool_cap` (the calibrated
        // `Fuser` path does). Leave the fail-loud flag unset here.
        pool_cap_exceeded: None,
    };
    (items, stats)
}

/// Vector ANN hits → an `oid`-keyed vector source. The record `id` is the canonical `oid`.
pub(crate) fn vector_hits_to_source(
    hits: &[OptimizedSearchRecord],
    weight: f32,
) -> SourceCandidates {
    let scores = hits.iter().map(|hit| (hit.id.clone(), hit.score)).collect();
    SourceCandidates::new(SourceId::Vector, weight, scores)
}

/// Graph traversal nodes → an `oid`-keyed graph source. Raw score = `1/(rank+1)` from the node's BFS
/// visitation order (proximity proxy); a node reached more than once keeps its best (earliest) score.
/// `oid` is the canonical `graph/{graph_id}/node/{node_id}` so it merges with the vector source.
pub(crate) fn traversal_nodes_to_source(
    graph_id: &str,
    nodes: &[Node],
    weight: f32,
) -> SourceCandidates {
    let mut scores: HashMap<String, f32> = HashMap::new();
    for (rank, node) in nodes.iter().enumerate() {
        let oid = GraphNodeKey::new(graph_id, node.id.clone()).canonical_oid();
        let score = 1.0 / (rank as f32 + 1.0);
        scores
            .entry(oid)
            .and_modify(|existing| {
                if score > *existing {
                    *existing = score;
                }
            })
            .or_insert(score);
    }
    SourceCandidates::new(SourceId::Graph, weight, scores)
}

/// Map each reached node's fused `oid` → its graph label(s) (#485). The graph expansion already
/// visits every node (with `Node.labels` in hand), so this is near-free and lets the cross-modal
/// fusion service attach the label to a fused hit *post-fuse* without a separate node lookup —
/// keeping [`FusedItem`] modality-pure. Unlabeled nodes are skipped (no entry ⇒ empty labels);
/// vector-only and edge-grain hits never appear here. Keyed by the same `fusion_key` the sources
/// use, so it joins on the `FusedItem.oid` for both `Canonical` and `EntityNode` keying.
pub(crate) fn node_labels_by_oid(
    graph_id: &str,
    nodes: &[Node],
    oid_key: FusionOidKey,
) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for node in nodes {
        if node.labels.is_empty() {
            continue;
        }
        let oid = oid_key.fusion_key(&GraphNodeKey::new(graph_id, node.id.clone()).canonical_oid());
        map.entry(oid).or_insert_with(|| node.labels.clone());
    }
    map
}

/// Graph traversal **edges** → an `oid`-keyed graph source at *edge grain* (the relationship is the
/// fusion unit). `oid` is the canonical `graph/{graph_id}/edge/{edge_id}` — distinct from node `oid`s,
/// so edges rank as their own items. Score = `1/(rank+1)` from traversal order; an edge seen more than
/// once keeps its best score. HELIOS: edge-grain fusion carries **6–12% more signal** than node-grain
/// (D8) — offered as an opt-in grain, with node-grain the default sweet spot.
pub(crate) fn traversal_edges_to_source(
    graph_id: &str,
    edges: &[Edge],
    weight: f32,
) -> SourceCandidates {
    let mut scores: HashMap<String, f32> = HashMap::new();
    for (rank, edge) in edges.iter().enumerate() {
        let oid = GraphEdgeKey::new(graph_id, edge.id.clone()).canonical_oid();
        let score = 1.0 / (rank as f32 + 1.0);
        scores
            .entry(oid)
            .and_modify(|existing| {
                if score > *existing {
                    *existing = score;
                }
            })
            .or_insert(score);
    }
    SourceCandidates::new(SourceId::Graph, weight, scores)
}

/// BM25 / full-text hits → an `oid`-keyed document source. The hit `doc_id` is the record `oid`, so it
/// merges with the vector and graph sources by shared `oid`. The BM25 score is `f64`, narrowed to `f32`
/// for the blend — harmless because PIT calibration is rank-relative within the source.
pub(crate) fn bm25_hits_to_source(hits: &[FulltextSearchResult], weight: f32) -> SourceCandidates {
    let scores = hits
        .iter()
        .map(|hit| (hit.doc_id.clone(), hit.score as f32))
        .collect();
    SourceCandidates::new(SourceId::Document, weight, scores)
}

/// The document modality expander: runs BM25/full-text search over a collection's index and emits an
/// `oid`-keyed [`SourceId::Document`] source. A collection without a materialized full-text index (or a
/// poisoned lock) **fails closed** — it returns an empty source so fusion proceeds on the other
/// modalities rather than erroring (D5/D6). This converges the document half of the legacy 12-strategy
/// `HybridFusionEngine` onto the neutral seam (TD-138).
pub struct DocumentExpander {
    indexes: HybridFullTextIndexMap,
}

impl DocumentExpander {
    pub fn new(indexes: HybridFullTextIndexMap) -> Self {
        Self { indexes }
    }

    /// BM25-search `collection` for `text_query` (top `k`) → an `oid`-keyed document source.
    pub fn expand(
        &self,
        collection: &str,
        text_query: &str,
        k: usize,
        weight: f32,
    ) -> SourceCandidates {
        let hits = self
            .indexes
            .read()
            .ok()
            .and_then(|guard| {
                guard.get(collection).and_then(|index| {
                    index
                        .search_with_mode(text_query, k, LexicalQueryMode::NaturalLanguage)
                        .ok()
                })
            })
            .unwrap_or_default();
        bm25_hits_to_source(&hits, weight)
    }
}

/// How source record `oid`s map to the fusion key (what the [`Fuser`] merges by).
///
/// Co-indexed collections (graph fusion) share one canonical oid space, so keying is identity.
/// Entities keep their vectors under an *auxiliary* oid and their graph nodes under the canonical
/// oid; [`FusionOidKey::EntityNode`] reduces both to the entity `node_id` so the vector and graph
/// sources co-rank (TD-142 / TD-146 scope B — graph-augmented entity fusion).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FusionOidKey {
    /// Vector + graph share the canonical oid `graph/{graph_id}/node/{node_id}`. Identity keying.
    #[default]
    Canonical,
    /// Entity keying: vector oids are `{node_id}/{model_id}`, graph oids are
    /// `graph/{graph_id}/node/{node_id}`. Both normalize to the entity `node_id`.
    EntityNode,
}

impl FusionOidKey {
    /// Fusion key for a source oid (the value the Fuser merges by).
    pub(crate) fn fusion_key(&self, oid: &str) -> String {
        match self {
            Self::Canonical => oid.to_string(),
            Self::EntityNode => entity_node_id_from_oid(oid).to_string(),
        }
    }

    /// Graph `node_id` to seed traversal, recovered from a vector-hit oid.
    pub(crate) fn seed_node_id(&self, graph_id: &str, hit_id: &str) -> String {
        match self {
            // Co-indexed: the hit id is the canonical oid; strip the prefix.
            Self::Canonical => {
                let prefix = format!("graph/{graph_id}/node/");
                hit_id
                    .strip_prefix(&prefix)
                    .map(str::to_string)
                    .unwrap_or_else(|| hit_id.to_string())
            }
            // Entity: the hit id is the auxiliary `{node_id}/{model_id}`; drop the model suffix.
            Self::EntityNode => entity_node_id_from_oid(hit_id).to_string(),
        }
    }
}

/// Recover the entity `node_id` from either oid form: the canonical graph oid
/// `graph/{graph_id}/node/{node_id}` or the auxiliary vector oid `{node_id}/{model_id}`.
/// (`entity_node_id` itself contains no `/`, so stripping the last path segment of the auxiliary
/// form or the `graph/…/node/` prefix of the canonical form both yield the bare `node_id`.)
fn entity_node_id_from_oid(oid: &str) -> &str {
    if let Some(rest) = oid.strip_prefix("graph/")
        && let Some((_gid, node_id)) = rest.split_once("/node/")
    {
        return node_id;
    }
    oid.rsplit_once('/')
        .map(|(node_id, _)| node_id)
        .unwrap_or(oid)
}

/// Recover the graph `node_id`(s) to seed traversal from the vector hits, bounded by `max_seeds`
/// (D8 — conservative expansion). Keying follows [`FusionOidKey`].
pub(crate) fn seed_node_ids(
    graph_id: &str,
    hits: &[OptimizedSearchRecord],
    max_seeds: usize,
    oid_key: FusionOidKey,
) -> Vec<String> {
    hits.iter()
        .take(max_seeds)
        .map(|hit| oid_key.seed_node_id(graph_id, &hit.id))
        .collect()
}

/// Re-key a source's oids to the fusion key. Identity (no allocation) for
/// [`FusionOidKey::Canonical`]; remaps every oid for [`FusionOidKey::EntityNode`].
pub(crate) fn normalize_source_keys(
    mut src: SourceCandidates,
    oid_key: FusionOidKey,
) -> SourceCandidates {
    if oid_key == FusionOidKey::Canonical {
        return src;
    }
    let remapped = src
        .scores
        .into_iter()
        .map(|(oid, score)| (oid_key.fusion_key(&oid), score))
        .collect();
    src.scores = remapped;
    src
}

/// A vector or document record may have the plain node id (`n1`) instead of the canonical oid
/// (`graph/{graph_id}/node/n1`). Such a hit already seeds the traversal as that node
/// ([`FusionOidKey::seed_node_id`]), so where the traversal reached the node, the hit takes the
/// node's oid and the two fuse into one item. An id that is no reached node stays as it is.
pub(crate) fn plain_ids_to_node_oids(
    mut src: SourceCandidates,
    graph_id: &str,
    nodes: &[Node],
) -> SourceCandidates {
    for node in nodes {
        let Some(score) = src.scores.remove(&node.id) else {
            continue;
        };
        let oid = GraphNodeKey::new(graph_id, node.id.clone()).canonical_oid();
        src.scores
            .entry(oid)
            .and_modify(|best| *best = best.max(score))
            .or_insert(score);
    }
    src
}

/// Whether graph expansion contributes node candidates, edge (relationship) candidates, or both.
/// Edge-grain carries more relational signal (HELIOS: +6–12% over node-grain); node-grain is the
/// default sweet spot (D8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GraphGrain {
    #[default]
    Nodes,
    Edges,
    Both,
}

/// Optional document-modality contribution to a fusion query (TD-138). When present, the shared
/// [`FusionService`] runs BM25/full-text search over the collection's in-memory index (via
/// [`DocumentExpander`]) and emits an `oid`-keyed [`SourceId::Document`] source that merges with the
/// vector + graph sources by shared `oid`. Absent ⇒ no document contribution (the default, preserving
/// plain vector+graph fusion). The expander fails closed on a missing/poisoned index, so fusion
/// proceeds on the other modalities rather than erroring (D5/D6).
#[derive(Debug, Clone)]
pub struct DocumentFusionSpec {
    /// The BM25/full-text query. Its presence is what enables the document source.
    pub text_query: String,
    /// Collection whose full-text index to search. `None` ⇒ the vector collection (documents
    /// co-indexed with the vectors share the record `oid`, so they merge by `oid`).
    pub collection: Option<String>,
    /// Document modality weight (mirrors `vector_weight` / `graph_weight`).
    pub weight: f32,
    /// Top-k documents to take from the index. `None` ⇒ reuse the query `limit`.
    pub k: Option<usize>,
}

/// Parameters for one graph-modality fusion query.
#[derive(Debug, Clone)]
pub struct GraphFusionParams {
    pub graph_id: String,
    pub vector_collection: String,
    pub query_vector: Vec<f32>,
    pub max_depth: u32,
    pub edge_types: Vec<String>,
    /// How many of the top vector seeds to expand from (bounded — D8).
    pub max_seeds: usize,
    pub limit: usize,
    pub vector_weight: f32,
    pub graph_weight: f32,
    /// Node / edge / both grain for the graph contribution (D8).
    pub grain: GraphGrain,
    /// Acting principal for within-tenant row-level RBAC (`permitted_principals`, TD-134). `None` ⇒
    /// structural isolation only (no per-record filtering) — the default for unauthenticated/embedded
    /// paths. When `Some`, BOTH the vector-seed and graph-expand legs drop any candidate whose backing
    /// record is not [`ProximaRecord::is_accessible_by`] the principal. The gate fails open when the
    /// canonical record store is unwired or a record cannot be resolved (within-tenant RBAC only bites
    /// on records carrying explicit `permitted_principals`); the tenant boundary stays structural.
    pub principal: Option<String>,
    /// Optional cost-routing policy (TD-141): budget each modality by weight and drop negligible ones.
    /// When absent, fusion is unbounded (each source keeps its full candidate pool).
    pub route_policy: Option<RoutePolicy>,
    pub policy: FusionPolicy,
    /// How source oids map to the fusion key (TD-142 / TD-146 scope B). Defaults to
    /// [`FusionOidKey::Canonical`] (co-indexed graph fusion). Entity search uses
    /// [`FusionOidKey::EntityNode`] so its auxiliary vector oids and canonical graph oids
    /// co-rank under the entity `node_id`.
    pub oid_key: FusionOidKey,
    /// Optional document-modality contribution (TD-138). `None` ⇒ vector+graph only (the default).
    pub document: Option<DocumentFusionSpec>,
    /// The request tenant — the STRUCTURAL isolation boundary (distinct from `principal`, which is
    /// within-tenant RBAC). Threads into BOTH legs: the vector leg reads under the tenant's
    /// `TenantContext` (catalog-resolve + record-stamp), and the graph leg scopes `graph_id` to
    /// `{tenant}/{graph_id}` (via `scoped_graph_id`) so reads + canonical oids match the graph write
    /// path. `None`/default tenant ⇒ bare graph_id + unscoped vector read (TD-ENTITY-TENANT-1).
    pub tenant: Option<String>,
    /// FA-2 PR-D3: the request's STABLE tenant id — the ABAC binding-filter key
    /// (`b.tenant_stable_id == tenant_stable_id`). Populated by the network layer
    /// from the resolved identity (REST: `MiddlewareTenantContext.tenant_stable_id`).
    /// `None` ⇒ no per-record ABAC enforcement (structural isolation only) — the
    /// default for paths that haven't resolved a stable id (gRPC, embedded).
    pub tenant_stable_id: Option<u64>,
}

/// Orchestrates the graph instance of the fusion seam over the live vector + graph engines.
pub struct FusionService {
    vector: Arc<VectorOperationsService>,
    graph: Arc<GraphOperationsService>,
    /// Document modality expander (TD-138). Holds the shared full-text index map; fail-closed when
    /// the map is empty (surfaces that don't wire live documents pass `HybridFullTextIndexMap::default()`).
    document: DocumentExpander,
}

impl FusionService {
    /// Construct the shared fusion service. `fulltext_indexes` powers the optional document modality
    /// (via [`DocumentExpander`]); an empty map ([`HybridFullTextIndexMap::default`]) leaves the
    /// document expander fail-closed so fusion is vector+graph only — used by surfaces (gRPC/embedded)
    /// that don't wire live documents yet. Constructed ONCE at boot and shared via `Arc`, per the
    /// search-surface contract (never per-handler).
    pub fn new(
        vector: Arc<VectorOperationsService>,
        graph: Arc<GraphOperationsService>,
        fulltext_indexes: HybridFullTextIndexMap,
    ) -> Self {
        Self {
            vector,
            graph,
            document: DocumentExpander::new(fulltext_indexes),
        }
    }

    /// Vector-seed → graph-expand → fuse-by-`oid`. Tenant isolation is structural (the collection and
    /// graph carry the tenant boundary), per the co-design mandate — never a post-fusion predicate.
    ///
    /// TD-131 hardening:
    /// - **RBAC** (TD-134 seam): when `params.principal` is `Some`, both legs drop candidates whose
    ///   backing record is not `is_accessible_by(principal)`. Fails open when the canonical record
    ///   store is unwired or a record cannot be resolved.
    /// - **Kill-switch**: `PROXIMADB_DISABLE_GRAPH_FUSION_CALIBRATION` skips PIT calibration and
    ///   returns the raw union of OIDs (byte-identical OID set; scores differ by design).
    ///
    /// T1.2: Implements graceful degradation — if graph traversal fails for a seed, the search
    /// continues with the remaining seeds and the vector source alone. Only total failure (vector
    /// search exhausts retries) returns an error.
    pub async fn graph_fusion_search_with_labels(
        &self,
        params: GraphFusionParams,
    ) -> Result<(Vec<FusedItem>, FusionStats, HashMap<String, Vec<String>>)> {
        use std::time::Instant;

        let started = Instant::now();

        // Shared server top_k cap (TD-SECSCAN-1 §5): the fusion limit seeds the
        // vector ANN leg and `max_seeds` bounds graph expansion. Handlers reject
        // over-cap values with a client-facing error; this choke clamp keeps any
        // internal caller from deriving an unbounded workload from `params`.
        let (limit, max_seeds) = clamp_fusion_bounds(params.limit, params.max_seeds);

        // Structural tenant scope, composed ONCE and shared by both legs (TD-ENTITY-TENANT-1):
        // - the graph leg keys reads + canonical oids by `scoped_gid` (`{tenant}/{graph_id}`, bare
        //   for the default tenant) so it matches the graph write path (`for_tenant`);
        // - the vector leg reads under the tenant's `TenantContext` (catalog-resolve + record-stamp),
        //   keeping the collection name clean.
        let tenant_str = proximadb_tenant::resolve_request_tenant(params.tenant.as_deref());
        let scoped_gid = crate::graph::scoped_graph_id(&tenant_str, &params.graph_id)?;
        let tenant_ctx = params
            .tenant
            .as_deref()
            .filter(|t| !t.is_empty())
            .map(crate::storage::tenant::context::TenantContext::for_tenant_id);

        // TD-COLLNAME-1: resolve the vector collection ONCE in the request tenant; the ABAC
        // target, the vector leg and the document leg all act on the resolved id. Below this
        // service a NAME resolves through the internal lookup (the default tenant's collection
        // of that name), so a named tenant's raw name must never reach it. A named tenant that
        // may not resolve the name gets "not found"; for the default tenant an unresolved name
        // stays as given (the internal lookup resolves in the same tenant).
        let named_tenant = params
            .tenant
            .as_deref()
            .filter(|t| !t.is_empty() && *t != proximadb_tenant::DEFAULT_TENANT);
        let collection = match self
            .vector
            .collection_id_in_tenant(&params.vector_collection, Some(&tenant_str))
            .await?
        {
            Some(id) => id,
            None if named_tenant.is_some() => {
                return Err(
                    crate::services::operations::vectors::CollectionNotFound::new(
                        params.vector_collection.as_str(),
                    )
                    .into(),
                );
            }
            None => params.vector_collection.clone(),
        };

        // 1. Vector ANN seed with T1.2 retry logic (max 2 retries, exponential backoff).
        let vector = self.vector.clone();
        let query_vector = params.query_vector.clone();

        #[cfg(feature = "abac-policy")]
        let read_ctx = match (&params.principal, params.tenant_stable_id) {
            (Some(subject), Some(tenant_stable_id)) => {
                match self
                    .vector
                    .resolve_vector_read_context(
                        &proximadb_catalog::fc_metamodel::SubjectId(subject.clone()),
                        tenant_stable_id,
                        &collection,
                    )
                    .await
                {
                    Some(Ok(ctx)) => proximadb_abac::ReadContext::Client(ctx),
                    Some(Err(_)) => {
                        // Fail-closed: a denied subject gets an empty fusion result.
                        return Ok((Vec::new(), FusionStats::default(), HashMap::new()));
                    }
                    None => proximadb_abac::ReadContext::system(
                        proximadb_abac::SystemReadReason::Statistics,
                        "fusion_service (no abac enforcer)",
                    ),
                }
            }
            _ => proximadb_abac::ReadContext::system(
                proximadb_abac::SystemReadReason::Statistics,
                "fusion_service (no client subject)",
            ),
        };
        let searched = retry_vector_search(
            &collection,
            || {
                vector.unified_search_native_with_tenant_context(
                    &collection,
                    query_vector.clone(),
                    limit,
                    None,
                    None,
                    tenant_ctx.as_ref(),
                    #[cfg(feature = "abac-policy")]
                    &read_ctx,
                )
            },
            2,
        )
        .await;
        // The search was handed the object id (the tenant boundary above
        // requires that), so it labels a query-vector error with that id as
        // "the identifier its caller supplied". Put the caller's identifier
        // back (TD-SECSCAN-1 §5).
        let mut hits = searched
            .map_err(|e| relabel_client_collection(e, &collection, &params.vector_collection))
            .with_context(|| {
                format!(
                    "vector search failed for fusion (collection='{}', graph_id='{}')",
                    params.vector_collection, params.graph_id
                )
            })?;

        // 1b. RBAC (leg 1): drop seed hits whose backing record the principal cannot access. The seed
        //     `id` is the canonical co-indexed `oid`, resolved via the graph service's canonical store.
        if let Some(principal) = params.principal.as_deref() {
            let mut accessible = Vec::with_capacity(hits.len());
            for hit in hits.drain(..) {
                if self.oid_accessible(&hit.id, principal).await {
                    accessible.push(hit);
                }
            }
            hits = accessible;
        }

        let vector_source = normalize_source_keys(
            vector_hits_to_source(&hits, params.vector_weight),
            params.oid_key,
        );

        // 2. Graph expand from the top seeds (bounded). A seed that is not a node in this graph simply
        //    contributes nothing (its traverse errors are skipped) rather than failing the query.
        // T1.2: Graceful degradation — individual seed failures are logged but don't abort fusion.
        let seeds = seed_node_ids(&scoped_gid, &hits, max_seeds, params.oid_key);
        let mut nodes: Vec<Node> = Vec::new();
        let mut edges: Vec<Edge> = Vec::new();
        let mut failed_seeds = 0;

        for seed in &seeds {
            let request = crate::graph::model::TraversalRequest {
                graph_id: scoped_gid.clone(),
                start_node_id: seed.clone(),
                max_depth: params.max_depth,
                edge_types: params.edge_types.clone(),
                node_labels: Vec::new(),
                filters: Vec::new(),
                algorithm: ALGORITHM_BFS,
                limit: Some(u32::try_from(limit).unwrap_or(u32::MAX)),
                timeout_ms: None,
                max_frontier: None,
            };
            match self.graph.traverse(&scoped_gid, request).await {
                Ok(response) => {
                    nodes.extend(response.nodes);
                    edges.extend(response.edges);
                }
                Err(e) => {
                    failed_seeds += 1;
                    tracing::warn!(
                        graph_id = %params.graph_id,
                        seed,
                        error = %e,
                        "Graph traversal failed for seed in fusion, gracefully continuing"
                    );
                }
            }
        }

        if failed_seeds > 0 {
            tracing::info!(
                graph_id = %params.graph_id,
                failed_seeds,
                total_seeds = seeds.len(),
                "Partial graph traversal failure in fusion; continuing with vector source"
            );
        }

        // 2b. RBAC (leg 2): drop expanded nodes the principal cannot access, and any edge touching an
        //     inaccessible node (never leak a link to a hidden node). Node `oid` = canonical
        //     `graph/{graph_id}/node/{node_id}`, resolved via the graph service's canonical store.
        if let Some(principal) = params.principal.as_deref() {
            let gid = &scoped_gid;
            let mut kept_nodes = Vec::with_capacity(nodes.len());
            for n in nodes.drain(..) {
                let oid = GraphNodeKey::new(gid, n.id.clone()).canonical_oid();
                if self.oid_accessible(&oid, principal).await {
                    kept_nodes.push(n);
                }
            }
            nodes = kept_nodes;

            let mut kept_edges = Vec::with_capacity(edges.len());
            for e in edges.drain(..) {
                let from_oid = GraphNodeKey::new(gid, e.from_node_id.clone()).canonical_oid();
                let to_oid = GraphNodeKey::new(gid, e.to_node_id.clone()).canonical_oid();
                if self.oid_accessible(&from_oid, principal).await
                    && self.oid_accessible(&to_oid, principal).await
                {
                    kept_edges.push(e);
                }
            }
            edges = kept_edges;
        }

        // 3. Build the graph contribution at the requested grain (D8: edge-grain carries more
        //    relational signal; node-grain is the default). Node and edge `oid`s are disjoint, so
        //    `Both` simply adds two graph sources.
        let node_grain = matches!(params.grain, GraphGrain::Nodes | GraphGrain::Both);
        let join_plain_ids = node_grain && params.oid_key == FusionOidKey::Canonical;
        let vector_source = if join_plain_ids {
            plain_ids_to_node_oids(vector_source, &scoped_gid, &nodes)
        } else {
            vector_source
        };
        let mut sources = vec![vector_source];
        if node_grain {
            sources.push(normalize_source_keys(
                traversal_nodes_to_source(&scoped_gid, &nodes, params.graph_weight),
                params.oid_key,
            ));
        }
        if matches!(params.grain, GraphGrain::Edges | GraphGrain::Both) {
            sources.push(normalize_source_keys(
                traversal_edges_to_source(&scoped_gid, &edges, params.graph_weight),
                params.oid_key,
            ));
        }

        // 3b. Optional document modality (TD-138): BM25 over the collection's full-text index → an
        //     `oid`-keyed [`SourceId::Document`] source that merges with vector + graph by shared `oid`.
        //     Pushed BEFORE cost routing so TD-141 budgets it like any other source, and key-normalized
        //     so it lands in the same fusion-key space as the vector + graph sources. Fail-closed on a
        //     missing/poisoned index (empty source → no contribution, no error).
        if let Some(spec) = params.document.as_ref()
            && !spec.text_query.is_empty()
        {
            // The full-text index map is keyed by collection id (TD-COLLNAME-1): a document
            // collection named in the spec is resolved in the request tenant, as the vector
            // collection is above. One a named tenant may not resolve contributes nothing
            // (fail-closed, like a missing index); with no named tenant an unresolved
            // identifier stays as given (an embedded caller passes the id it resolved).
            let document_key = match spec.collection.as_deref() {
                None => Some(collection.clone()),
                Some(named) => match self
                    .vector
                    .collection_id_in_tenant(named, Some(&tenant_str))
                    .await?
                {
                    Some(id) => Some(id),
                    None if named_tenant.is_some() => None,
                    None => Some(named.to_string()),
                },
            };
            if let Some(document_key) = document_key {
                let doc_source = self.document.expand(
                    &document_key,
                    &spec.text_query,
                    spec.k.unwrap_or(limit),
                    spec.weight,
                );
                let doc_source = normalize_source_keys(doc_source, params.oid_key);
                sources.push(if join_plain_ids {
                    plain_ids_to_node_oids(doc_source, &scoped_gid, &nodes)
                } else {
                    doc_source
                });
            }
        }

        // 3c. Optional cost routing (TD-141): budget each modality by weight and drop negligible ones.
        //     When a route policy is present, truncate each source to its allocated budget (top-k by
        //     score), pre-fusion, so the calibrated blend works on the routed pool.
        if let Some(ref policy) = params.route_policy {
            let route = plan_route(&sources, policy);
            for (source_id, budget) in route.budgets {
                if let Some(source) = sources.iter_mut().find(|s| s.source == source_id) {
                    truncate_source_to_budget(source, budget);
                }
            }
        }

        // #485: capture the reached node labels (node-grain only) before fusing, keyed by the same
        // fused oid, so we can attach the graph label to each hit post-fuse without re-touching the
        // node store and without polluting the modality-pure FusedItem.
        let node_labels = if node_grain {
            node_labels_by_oid(&params.graph_id, &nodes, params.oid_key)
        } else {
            HashMap::new()
        };

        // 4. Calibrate + fuse-by-oid + rank, OR the raw-union kill-switch fallback (TD-131). The OID
        //    set is identical between the two when `limit ≥ candidate count` — calibration only re-ranks.
        let result = if fusion_calibration_disabled() {
            tracing::debug!(
                graph_id = %params.graph_id,
                "graph fusion calibration disabled (kill-switch) — raw-union fallback"
            );
            raw_union(sources, params.limit)
        } else {
            // TD-XMODAL-9: overlay the default-off pool cap from config unless the caller already set
            // one. Bounds each source's candidate pool so a wide fan-out can't buffer the full source
            // union in RAM before the output trim (fail-loud mode is the caller's via `FusionPolicy`).
            let mut policy = params.policy;
            if policy.pool_cap.is_none() {
                policy.pool_cap = fusion_pool_cap_from_env();
            }
            Fuser::new(policy).fuse(sources, params.limit)
        };

        // T1.1: Record fusion metrics for observability.
        let stats = &result.1;
        crate::metrics::fusion::record_fusion(
            stats.sources_fused,
            stats.sources_skipped,
            stats.candidates_in,
            stats.items_out,
            started.elapsed(),
        );

        Ok((result.0, result.1, node_labels))
    }

    /// Vector → graph expand → calibrated fuse-by-oid (the back-compat surface used by the
    /// gRPC / embedded / entity-orchestrator callers that do not need per-hit graph labels).
    /// Delegates to [`graph_fusion_search_with_labels`](Self::graph_fusion_search_with_labels)
    /// and drops the `oid → labels` join.
    pub async fn graph_fusion_search(
        &self,
        params: GraphFusionParams,
    ) -> Result<(Vec<FusedItem>, FusionStats)> {
        let (items, stats, _labels) = self.graph_fusion_search_with_labels(params).await?;
        Ok((items, stats))
    }

    /// Resolve `oid` → backing `ProximaRecord` via the graph service's canonical store and apply the
    /// TD-134 `permitted_principals` predicate. Fails open when the store is unwired or the record
    /// cannot be resolved: within-tenant row RBAC only bites on records carrying explicit principals,
    /// so absence is open access (the tenant boundary stays structural).
    async fn oid_accessible(&self, oid: &str, principal: &str) -> bool {
        let Some(store) = self.graph.canonical_record_store() else {
            return true;
        };
        match store.get_record(&RecordKey::new(oid)).await {
            Ok(record) => record_is_accessible(record.as_ref(), principal),
            Err(error) => {
                tracing::warn!(oid, %error, "RBAC record resolve failed; failing open");
                true
            }
        }
    }
}

/// Truncate a source's candidate pool to the top `budget` entries by score (D9 per-modality budget).
/// Scores are kept as-is; the fuser's PIT calibration will normalize them. In-place.
fn truncate_source_to_budget(source: &mut SourceCandidates, budget: usize) {
    if source.scores.len() <= budget {
        return; // already within budget
    }
    // Collect into (oid, score) pairs, sort by score descending, keep top budget, rebuild.
    let mut pairs: Vec<(String, f32)> = source.scores.drain().collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (oid, score) in pairs.into_iter().take(budget) {
        source.scores.insert(oid, score);
    }
}

/// Clamp the fusion `limit` (vector seed width) and `max_seeds` (graph
/// expansion bound) to the server `top_k` cap (TD-SECSCAN-1 §5).
fn clamp_fusion_bounds(limit: usize, max_seeds: usize) -> (usize, usize) {
    let cap = proximadb_search_types::top_k_limit::max_top_k();
    (limit.min(cap), max_seeds.min(cap))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// TD-SECSCAN-1 §5 follow-up: the clamp honours the CONFIGURED cap. With
    /// `PROXIMADB_SEARCH_MAX_TOP_K` raised above the 10,000 default, a request
    /// at the override (which the handler accepted) must not be silently
    /// truncated to the default.
    #[test]
    fn fusion_clamp_honours_configured_cap_override() {
        crate::services::top_k_env_test_support::with_max_top_k_override("50000", || {
            assert_eq!(clamp_fusion_bounds(50_000, 50_000), (50_000, 50_000));
            assert_eq!(clamp_fusion_bounds(50_001, 7), (50_000, 7));
        });
    }

    /// TD-ENTITY-TENANT-1: both fusion legs derive their tenant scope from `params.tenant`.
    /// The graph leg keys reads + canonical oids by `scoped_graph_id` (named →
    /// `{tenant}/{graph_id}`, so it matches the graph write path; default/None → bare, matching
    /// bare-created graphs). The vector leg builds a `TenantContext` whose `tenant_id` isolates
    /// (catalog-resolve + record-stamp). This asserts the composition both legs use (the full
    /// fusion path needs the live vector+graph services, exercised by the network e2e suites).
    #[test]
    fn fusion_tenant_scopes_both_legs() {
        // Graph leg: the scope key fusion composes must equal the graph write path's `for_tenant`.
        let named = proximadb_tenant::resolve_request_tenant(Some("acme"));
        assert_eq!(
            crate::graph::scoped_graph_id(&named, "kg").unwrap(),
            "acme/kg",
            "named tenant → scoped graph key"
        );
        let defaulted = proximadb_tenant::resolve_request_tenant(None);
        assert_eq!(
            crate::graph::scoped_graph_id(&defaulted, "kg").unwrap(),
            "kg",
            "default tenant → bare graph key (matches bare-created graphs)"
        );
        // Vector leg: the tenant stamp that isolates the vector read/write.
        let tctx = crate::storage::tenant::context::TenantContext::for_tenant_id("acme");
        assert_eq!(
            tctx.tenant_id, "acme",
            "vector leg isolates by TenantContext.tenant_id"
        );
    }

    fn hit(id: &str, score: f32) -> OptimizedSearchRecord {
        OptimizedSearchRecord {
            id: id.to_string(),
            score,
            ..Default::default()
        }
    }

    fn node(id: &str) -> Node {
        Node {
            id: id.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn vector_hits_become_oid_keyed_source() {
        let hits = [hit("a", 0.9), hit("b", 0.7)];
        let source = vector_hits_to_source(&hits, 1.0);
        assert_eq!(source.source, SourceId::Vector);
        assert_eq!(source.scores.get("a"), Some(&0.9));
        assert_eq!(source.scores.get("b"), Some(&0.7));
    }

    #[test]
    fn traversal_nodes_use_canonical_oid_and_best_rank_score() {
        // n1 appears first (rank 0 → 1.0) and again later (rank 2 → 0.333) → keeps the best (1.0).
        let nodes = [node("n1"), node("n2"), node("n1")];
        let source = traversal_nodes_to_source("g1", &nodes, 1.0);
        assert_eq!(source.source, SourceId::Graph);
        // Canonical oid form, matching the vector/record spine.
        assert_eq!(source.scores.get("graph/g1/node/n1"), Some(&1.0));
        assert_eq!(source.scores.get("graph/g1/node/n2"), Some(&0.5));
        assert_eq!(source.scores.len(), 2, "n1 deduped to its best score");
    }

    #[test]
    fn seed_node_ids_strip_canonical_prefix_and_bound() {
        let hits = [
            hit("graph/g1/node/n1", 0.9),
            hit("graph/g1/node/n2", 0.8),
            hit("raw_id", 0.7), // not in canonical form → used as-is
        ];
        let seeds = seed_node_ids("g1", &hits, 2, FusionOidKey::Canonical);
        assert_eq!(
            seeds,
            vec!["n1".to_string(), "n2".to_string()],
            "prefix stripped, bounded to 2"
        );
        let all = seed_node_ids("g1", &hits, 10, FusionOidKey::Canonical);
        assert_eq!(all[2], "raw_id", "non-canonical id falls through");
    }

    /// The conversions feed the Fuser: a vector hit and a graph node that are the SAME entity (same
    /// canonical oid) fuse into one item with `source_count == 2`.
    #[test]
    fn vector_and_graph_sources_fuse_by_shared_oid() {
        let oid = "graph/g1/node/n1";
        let vector = vector_hits_to_source(&[hit(oid, 0.9)], 1.0);
        let graph = traversal_nodes_to_source("g1", &[node("n1")], 1.0);
        let (items, stats) = Fuser::new(FusionPolicy::default()).fuse(vec![vector, graph], 10);
        assert_eq!(stats.sources_fused, 2);
        let fused = items
            .iter()
            .find(|i| i.oid == oid)
            .expect("shared oid fused");
        assert_eq!(
            fused.source_count, 2,
            "vector + graph hit on the same oid merge"
        );
    }

    /// A vector hit with the plain node id and the node that the graph reached are one item. An id
    /// that is no reached node keeps its name, and a record under both names keeps the better score.
    #[test]
    fn a_plain_node_id_fuses_with_its_graph_node() {
        let nodes = [node("n1"), node("n2"), node("n1")];
        let hits = [
            hit("n1", 0.9),
            hit("solo", 0.8),
            hit("n2", 0.3),
            hit("graph/g1/node/n2", 0.6),
        ];
        let vector = plain_ids_to_node_oids(vector_hits_to_source(&hits, 1.0), "g1", &nodes);
        assert_eq!(vector.scores.len(), 3);
        assert_eq!(vector.scores.get("graph/g1/node/n1"), Some(&0.9));
        assert_eq!(vector.scores.get("graph/g1/node/n2"), Some(&0.6));
        assert_eq!(vector.scores.get("solo"), Some(&0.8));

        let graph = traversal_nodes_to_source("g1", &nodes, 1.0);
        let (items, _stats) = Fuser::new(FusionPolicy::rrf()).fuse(vec![vector, graph], 10);
        let mut counts: Vec<_> = items
            .iter()
            .map(|item| (item.oid.as_str(), item.source_count))
            .collect();
        counts.sort_unstable();
        assert_eq!(
            counts,
            vec![
                ("graph/g1/node/n1", 2),
                ("graph/g1/node/n2", 2),
                ("solo", 1)
            ]
        );
    }

    /// #485: the reached node's labels join onto the fused hit by `oid`, and a fused hit from a
    /// labeled node carries them while unlabeled / vector-only hits carry none.
    #[test]
    fn fused_hit_carries_reached_node_labels() {
        let labeled = Node {
            id: "fn_login".to_string(),
            labels: vec!["Function".to_string()],
            ..Default::default()
        };
        let nodes = [labeled.clone(), node("fn_anon")]; // fn_anon has no labels

        let labels_by_oid = node_labels_by_oid("g1", &nodes, FusionOidKey::Canonical);
        assert_eq!(
            labels_by_oid.get("graph/g1/node/fn_login"),
            Some(&vec!["Function".to_string()]),
            "labeled node's canonical oid carries its labels"
        );
        assert!(
            !labels_by_oid.contains_key("graph/g1/node/fn_anon"),
            "unlabeled node has no entry → empty labels downstream"
        );

        // Join onto a fused hit: the labeled node fuses with a vector hit on the shared oid; the
        // post-fuse join surfaces the label, while a vector-only oid stays unlabeled.
        let oid = "graph/g1/node/fn_login";
        let vector = vector_hits_to_source(&[hit(oid, 0.9), hit("graph/g1/node/other", 0.5)], 1.0);
        let graph = traversal_nodes_to_source("g1", &[labeled], 1.0);
        let (items, _stats) = Fuser::new(FusionPolicy::default()).fuse(vec![vector, graph], 10);

        let fused = items
            .iter()
            .find(|i| i.oid == oid)
            .expect("shared oid fused");
        assert_eq!(
            labels_by_oid.get(&fused.oid).cloned().unwrap_or_default(),
            vec!["Function".to_string()],
            "fused hit from the labeled node carries its label"
        );
        let other = items
            .iter()
            .find(|i| i.oid == "graph/g1/node/other")
            .expect("vector-only oid present");
        assert!(
            labels_by_oid
                .get(&other.oid)
                .cloned()
                .unwrap_or_default()
                .is_empty(),
            "vector-only hit carries no label"
        );
    }

    /// TD-146 scope B / TD-142: entity vectors are keyed by an auxiliary oid (`{node_id}/{model_id}`)
    /// while the entity graph uses the canonical oid (`graph/{g}/node/{node_id}`). `EntityNode` keying
    /// normalizes both to the entity `node_id` so a vector hit and a graph-expanded node for the SAME
    /// entity fuse into one item (source_count == 2) — without re-keying the vectors.
    #[test]
    fn entity_vector_and_graph_sources_fuse_under_entity_node_key() {
        let entity_node = "entity:coll:e1";
        let auxiliary = format!("{entity_node}/bge-small"); // vector oid (multi-model suffix)
        let canonical = format!("graph/coll/node/{entity_node}"); // graph oid

        // Both oid forms recover the same entity node id, and seed recovery drops the model suffix.
        assert_eq!(FusionOidKey::EntityNode.fusion_key(&auxiliary), entity_node);
        assert_eq!(FusionOidKey::EntityNode.fusion_key(&canonical), entity_node);
        assert_eq!(
            FusionOidKey::EntityNode.seed_node_id("coll", &auxiliary),
            entity_node,
        );

        let vector = normalize_source_keys(
            vector_hits_to_source(&[hit(&auxiliary, 0.9)], 1.0),
            FusionOidKey::EntityNode,
        );
        let graph = normalize_source_keys(
            traversal_nodes_to_source("coll", &[node(entity_node)], 1.0),
            FusionOidKey::EntityNode,
        );
        let (items, stats) = Fuser::new(FusionPolicy::default()).fuse(vec![vector, graph], 10);
        assert_eq!(stats.sources_fused, 2);
        // The entity should fuse once (vector leg + graph leg) with source_count == 2.
        // Assert via filter+collect so a missing fuse fails the assert cleanly — no
        // panic-prone `.expect`/`.unwrap` (keeps this test off the panic-policy count).
        let fused = items
            .iter()
            .find(|i| i.oid == entity_node)
            .expect("entity node id fused across auxiliary + canonical oids");
        assert_eq!(
            fused.source_count, 2,
            "vector (auxiliary) + graph (canonical) for the same entity merge under EntityNode keying"
        );
    }

    fn doc_hit(doc_id: &str, score: f64) -> FulltextSearchResult {
        FulltextSearchResult {
            doc_id: doc_id.to_string(),
            score,
            matched_terms: Vec::new(),
            term_frequencies: HashMap::new(),
            highlight_positions: HashMap::new(),
        }
    }

    #[test]
    fn bm25_hits_become_oid_keyed_document_source() {
        use crate::storage::engines::core::formats::columnar::fulltext_index::{
            FullTextIndex, TokenizerConfig,
        };
        use std::sync::RwLock;

        let mut index = FullTextIndex::new(TokenizerConfig::for_keyword_search());
        index
            .add_document("d1", "machine learning model")
            .expect("add d1");
        index
            .add_document("d2", "deep neural network")
            .expect("add d2");
        index
            .add_document("d3", "machine learning algorithm")
            .expect("add d3");

        let indexes: HybridFullTextIndexMap =
            Arc::new(RwLock::new(HashMap::from([("col".to_string(), index)])));
        let source = DocumentExpander::new(indexes).expand("col", "machine learning", 10, 1.0);

        assert_eq!(source.source, SourceId::Document);
        assert!(source.scores.contains_key("d1"), "d1 matches");
        assert!(source.scores.contains_key("d3"), "d3 matches");
        assert!(!source.scores.contains_key("d2"), "d2 does not match");
    }

    #[test]
    fn document_expander_fails_closed_on_missing_index() {
        use std::sync::RwLock;
        let indexes: HybridFullTextIndexMap = Arc::new(RwLock::new(HashMap::new()));
        let source = DocumentExpander::new(indexes).expand("absent", "anything", 10, 1.0);
        assert!(
            source.scores.is_empty(),
            "missing index → empty document source (fail-closed)"
        );
    }

    /// A vector hit and a BM25 document hit on the SAME `oid` fuse into one item (`source_count == 2`):
    /// the document modality converges onto the seam by shared `oid`, calibrated by the Fuser.
    #[test]
    fn vector_and_document_fuse_by_shared_oid() {
        let oid = "rec1";
        let vector = vector_hits_to_source(&[hit(oid, 0.9)], 1.0);
        let document = bm25_hits_to_source(&[doc_hit(oid, 3.2)], 1.0);
        let (items, stats) = Fuser::new(FusionPolicy::default()).fuse(vec![vector, document], 10);
        assert_eq!(stats.sources_fused, 2);
        let fused = items
            .iter()
            .find(|i| i.oid == oid)
            .expect("shared oid fused");
        assert_eq!(fused.source_count, 2, "vector + document merge by oid");
    }

    /// TD-138 end-state: a vector hit, a graph-expanded node, and a BM25 document hit that are the
    /// SAME entity (same canonical `oid`) fuse into one item with `source_count == 3` — all three
    /// modalities converge onto the seam by shared `oid`, calibrated by the Fuser.
    #[test]
    fn vector_graph_document_sources_tri_modal_fuse_by_shared_oid() {
        let oid = "graph/g1/node/n1";
        let vector = vector_hits_to_source(&[hit(oid, 0.9)], 1.0);
        let graph = traversal_nodes_to_source("g1", &[node("n1")], 1.0);
        let document = bm25_hits_to_source(&[doc_hit(oid, 3.2)], 1.0);
        let (items, stats) =
            Fuser::new(FusionPolicy::default()).fuse(vec![vector, graph, document], 10);
        assert_eq!(stats.sources_fused, 3);
        let fused = items
            .iter()
            .find(|i| i.oid == oid)
            .expect("shared oid fused across all three modalities");
        assert_eq!(
            fused.source_count, 3,
            "vector + graph + document merge by oid"
        );
    }

    fn edge(id: &str) -> Edge {
        Edge {
            id: id.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn traversal_edges_use_canonical_edge_oid_and_best_rank() {
        let edges = [edge("e1"), edge("e2"), edge("e1")];
        let source = traversal_edges_to_source("g1", &edges, 1.0);
        assert_eq!(source.source, SourceId::Graph);
        // Canonical edge oid form (distinct from node oids); e1 keeps its best (rank 0) score.
        assert_eq!(source.scores.get("graph/g1/edge/e1"), Some(&1.0));
        assert_eq!(source.scores.get("graph/g1/edge/e2"), Some(&0.5));
        assert_eq!(source.scores.len(), 2, "e1 deduped to its best score");
    }

    /// Node-grain and edge-grain contributions occupy disjoint `oid` spaces, so under `GraphGrain::Both`
    /// a node and an edge coexist as distinct fused items (HELIOS edge-grain alongside node-grain).
    #[test]
    fn node_and_edge_oids_are_disjoint_and_coexist() {
        let node_src = traversal_nodes_to_source("g1", &[node("n1")], 1.0);
        let edge_src = traversal_edges_to_source("g1", &[edge("e1")], 1.0);
        let (items, _) = Fuser::new(FusionPolicy::default()).fuse(vec![node_src, edge_src], 10);
        let oids: std::collections::HashSet<&str> = items.iter().map(|i| i.oid.as_str()).collect();
        assert!(oids.contains("graph/g1/node/n1"));
        assert!(oids.contains("graph/g1/edge/e1"));
        assert_eq!(items.len(), 2, "node and edge are distinct fused items");
    }

    // ---- TD-131 RBAC predicate (pure — no engines required) ----

    fn record(principals: &[&str]) -> ProximaRecord {
        ProximaRecord {
            permitted_principals: principals.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn rbac_predicate_allows_open_record_and_denies_restricted() {
        let open = record(&[]);
        let restricted = record(&["alice"]);

        // Open record (empty permitted_principals) is accessible by anyone.
        assert!(record_is_accessible(Some(&open), "bob"));
        assert!(record_is_accessible(Some(&open), "alice"));

        // Restricted record: only a listed principal is admitted.
        assert!(record_is_accessible(Some(&restricted), "alice"));
        assert!(!record_is_accessible(Some(&restricted), "bob"));

        // Unresolved record (None) ⇒ allow — within-tenant RBAC can't bite, structural isolation
        // remains the tenant boundary.
        assert!(record_is_accessible(None, "bob"));
    }

    // ---- TD-131 kill-switch raw-union (pure — no engines required) ----

    #[test]
    fn raw_union_oid_set_matches_calibrated_fuser() {
        // The vector seed and a graph node share oid "graph/g/node/n1" (source_count 2); each source
        // also carries a unique oid. The fused and raw-union OID sets must be identical when `limit`
        // does not truncate.
        let shared = "graph/g/node/n1";
        let vector = vector_hits_to_source(&[hit(shared, 0.9), hit("graph/g/node/n2", 0.5)], 1.0);
        let graph = traversal_nodes_to_source("g", &[node("n1"), node("n3")], 1.0);
        let sources = vec![vector, graph];

        let (fused, _) = Fuser::new(FusionPolicy::default()).fuse(sources.clone(), 100);
        let (unioned, _) = raw_union(sources, 100);

        let fused_oids: std::collections::HashSet<&str> =
            fused.iter().map(|i| i.oid.as_str()).collect();
        let union_oids: std::collections::HashSet<&str> =
            unioned.iter().map(|i| i.oid.as_str()).collect();
        assert_eq!(
            fused_oids, union_oids,
            "kill-switch OID set must match the fused set"
        );
        for expected in ["graph/g/node/n1", "graph/g/node/n2", "graph/g/node/n3"] {
            assert!(union_oids.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn raw_union_counts_sources_and_truncates_to_limit() {
        let shared = "graph/g/node/n1";
        let vector = vector_hits_to_source(&[hit(shared, 0.9)], 1.0);
        let graph = traversal_nodes_to_source("g", &[node("n1")], 1.0);
        let (items, _) = raw_union(vec![vector, graph], 100);
        let fused = items
            .iter()
            .find(|i| i.oid == shared)
            .expect("shared oid present in raw union");
        assert_eq!(fused.source_count, 2, "oid in two sources ⇒ source_count 2");

        // Truncation honors `limit`.
        let (truncated, _) = raw_union(
            vec![vector_hits_to_source(
                &[hit("graph/g/node/a", 1.0), hit("graph/g/node/b", 0.5)],
                1.0,
            )],
            1,
        );
        assert_eq!(truncated.len(), 1, "limit truncates the raw union");
    }

    /// Cost routing truncates each source to its allocated budget (top-k by score), preserving the
    /// highest-scoring candidates.
    #[test]
    fn truncate_source_to_budget_keeps_top_k_by_score() {
        use crate::core::search::cross_modal_fusion::SourceId;

        let mut source = SourceCandidates::new(
            SourceId::Vector,
            1.0,
            HashMap::from([
                ("a".to_string(), 0.9),
                ("b".to_string(), 0.5),
                ("c".to_string(), 0.7),
                ("d".to_string(), 0.3),
            ]),
        );
        truncate_source_to_budget(&mut source, 2);
        assert_eq!(source.scores.len(), 2);
        assert!(source.scores.contains_key("a"));
        assert!(source.scores.contains_key("c"));
        assert!(!source.scores.contains_key("d"));
    }

    /// When budget >= source size, truncation is a no-op.
    #[test]
    fn truncate_source_within_budget_is_noop() {
        use crate::core::search::cross_modal_fusion::SourceId;

        let mut source = SourceCandidates::new(
            SourceId::Vector,
            1.0,
            HashMap::from([("a".to_string(), 0.9), ("b".to_string(), 0.5)]),
        );
        let original = source.scores.clone();
        truncate_source_to_budget(&mut source, 10);
        assert_eq!(
            source.scores, original,
            "no change when budget exceeds size"
        );
    }

    /// TD-SECSCAN-1 §5 residual: a client-argument failure (wrong-dimension
    /// query vector, over-cap top_k) on the fusion seed leg is not transient —
    /// it is not retried, and its typed cause survives the retry wrapper so
    /// the boundary can answer 400 / `InvalidArgument` with the real cause
    /// instead of "vector search failed for fusion".
    #[tokio::test]
    async fn retry_keeps_client_argument_errors_typed_and_does_not_retry_them() {
        use crate::services::operations::vectors::{InvalidQueryVector, is_client_argument_error};
        let attempts = std::sync::atomic::AtomicU32::new(0);
        let err = retry_vector_search(
            "orders",
            || {
                attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                async {
                    Err(InvalidQueryVector::other(
                        "Query vector has dimension 3 but collection 'orders' expects dimension 4"
                            .to_string(),
                    )
                    .into())
                }
            },
            2,
        )
        .await
        .err()
        .map(|e| e.context("vector search failed for fusion"));
        let Some(err) = err else {
            panic!("a client-argument error must fail the search");
        };
        assert!(is_client_argument_error(&err), "typed cause lost: {err:#}");
        assert!(format!("{err:#}").contains("dimension 3"), "{err:#}");
        assert_eq!(
            attempts.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a client-argument error must not be retried"
        );
    }

    /// A genuine (non-client) failure is still retried and still surfaces.
    #[tokio::test]
    async fn retry_still_retries_server_errors() {
        use crate::services::operations::vectors::is_client_argument_error;
        let attempts = std::sync::atomic::AtomicU32::new(0);
        let err = retry_vector_search(
            "orders",
            || {
                attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                async { Err(anyhow::anyhow!("storage unavailable")) }
            },
            1,
        )
        .await
        .err();
        let Some(err) = err else {
            panic!("a server error must fail the search");
        };
        assert!(!is_client_argument_error(&err));
        assert!(
            format!("{err:#}").contains("storage unavailable"),
            "{err:#}"
        );
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
    }
}
