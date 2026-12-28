// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Shared relational result-cache ownership and tenant-scoped invalidation.

use once_cell::sync::Lazy;
use std::sync::Arc;

use crate::query::cache::invalidation_coordinator::CacheInvalidationCoordinator;
use crate::query::cache::query_result_cache::QueryResultCache;
use crate::query::execution::{ExecutionPipelineResult, normalize_table_key};

/// Master switch for the pgwire OLAP result cache. **Default-OFF.** Set
/// `PROXIMADB_QUERY_RESULT_CACHE` to a truthy token (`1`/`true`/`on`/`yes`,
/// case-insensitive) to enable structurally tenant-keyed caching of OLAP SELECT
/// results with Strong LSN-pinned freshness. Pure + split out so it is
/// unit-testable without mutating the process environment.
fn olap_result_cache_on(var: Option<&str>) -> bool {
    match var.map(str::trim) {
        Some(v) => matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"),
        None => false,
    }
}

fn olap_result_cache_enabled() -> bool {
    olap_result_cache_on(
        std::env::var("PROXIMADB_QUERY_RESULT_CACHE")
            .ok()
            .as_deref(),
    )
}

/// Process-wide OLAP result cache, keyed structurally on
/// `(tenant, namespace, query)`. Shared across the query surfaces.
pub static GLOBAL_OLAP_RESULT_CACHE: Lazy<Arc<QueryResultCache<ExecutionPipelineResult>>> =
    Lazy::new(|| Arc::new(QueryResultCache::with_defaults()));

/// Process-wide invalidation coordinator with the OLAP result cache attached,
/// so writes/DDL drop tenant-scoped entries in one fan-out call (mandate #16b).
///
/// Only the `result_cache` arm is attached, deliberately:
/// - **PlanCache** is already invalidated *lazily* — every
///   `invalidate_collection` call bumps `CorpusVersionRegistry`, and `PlanCache`
///   consults that version on lookup → stale entries already miss. An eager
///   `with_plan_cache` arm would only free memory slightly sooner.
/// - **BatchGroupCache** has no production instance (test-only) and is keyed on
///   `(batch_id, group_id)`, not `(tenant, collection)` — there's no
///   `(tenant, collection) → batch_id` mapping to drive it. Wire it when a live
///   batch registry lands.
pub static GLOBAL_OLAP_CACHE_COORDINATOR: Lazy<Arc<CacheInvalidationCoordinator>> =
    Lazy::new(|| {
        Arc::new(
            CacheInvalidationCoordinator::empty()
                .with_result_cache(GLOBAL_OLAP_RESULT_CACHE.clone()),
        )
    });

/// Returns the shared OLAP result cache only when the feature is enabled
/// (default-OFF).
pub fn olap_result_cache() -> Option<Arc<QueryResultCache<ExecutionPipelineResult>>> {
    if olap_result_cache_enabled() {
        Some(GLOBAL_OLAP_RESULT_CACHE.clone())
    } else {
        None
    }
}

/// The shared invalidation coordinator (always reachable; its result-cache arm
/// is a no-op when the flag is off because nothing was ever inserted).
pub fn olap_cache_coordinator() -> Arc<CacheInvalidationCoordinator> {
    GLOBAL_OLAP_CACHE_COORDINATOR.clone()
}

pub(crate) fn enabled_olap_cache_coordinator() -> Option<Arc<CacheInvalidationCoordinator>> {
    olap_result_cache_enabled().then(olap_cache_coordinator)
}

/// Tenant-scoped invalidation of the OLAP result cache after a write/DDL. Drops
/// every cached entry registered under `(tenant, olap_dependency_key(table))`, the
/// form in which a read registers its tables, so callers can pass the raw parsed name.
/// Default-OFF: a cheap no-op when the cache flag is unset.
pub async fn invalidate_olap_result_cache_for(tenant: &str, table: &str) {
    if let Some(coordinator) = enabled_olap_cache_coordinator() {
        invalidate_olap_dependency(&coordinator, tenant, table).await;
    }
}

/// The name a cached result depends on: the table without its namespace, because a
/// commit knows only that. A write to one of two tables of one name drops the results
/// over both, never too few.
pub(crate) fn olap_dependency_key(table: &str) -> String {
    let key = normalize_table_key(table);
    match key.strip_suffix('"').and_then(|k| k.rfind('"')) {
        Some(quote) => key[quote..].to_owned(),
        None => key.rsplit('.').next().unwrap_or(&key).to_owned(),
    }
}

pub(crate) async fn invalidate_olap_dependency(
    coordinator: &CacheInvalidationCoordinator,
    tenant: &str,
    table: &str,
) {
    coordinator
        .invalidate_collection(tenant, &olap_dependency_key(table), &[])
        .await;
}
