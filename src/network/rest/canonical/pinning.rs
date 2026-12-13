/*
 * Copyright 2025 Vijaykumar Singh
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

//! REST endpoints for per-collection pinning (Phase 6 control surface).
//!
//! Matches the operator UX turbopuffer documents at
//! `/docs/pinning`: `PATCH /v1/namespaces/:namespace/metadata` returns
//! immediately with the new pin state; physical data movement happens
//! out of band (the access-pattern engine reads the registry on its
//! next evaluation).
//!
//! Routes:
//!
//! * `PATCH /api/v2/collections/:collection_id/pin` — set or clear a
//!   pin. Body: `{ "pinned": true, "target": "nvme_ssd", "replicas": 1 }`
//!   or `{ "pinned": false }`.
//! * `GET /api/v2/collections/:collection_id/pin` — read current pin
//!   state. 200 with state when pinned; 200 with `{"status":"unpinned"}`
//!   when not pinned.
//! * `GET /api/v2/collections/pinning` — list all pinned collections.

use axum::{
    Extension, Json,
    extract::{Path, State},
    http::StatusCode,
};
use serde::{Deserialize, Serialize};

use crate::network::middleware::tenant::TenantContext;
use crate::network::rest::canonical::handlers::AppState;
use crate::storage::collection_pinning::{CollectionPinTarget, PinState};

/// Registry entries are shared by all tenants. Resolve a name once and
/// use only the canonical id for reads, mutations and listings.
pub(crate) async fn request_collection_id(
    state: &AppState,
    tenant: &TenantContext,
    collection_id: &str,
) -> Result<String, (StatusCode, String)> {
    match state
        .collection_service
        .collection_for_tenant(collection_id, Some(&tenant.tenant_id))
        .await
    {
        Ok(Some(collection)) if !collection.id.is_empty() => Ok(collection.id),
        _ => Err((
            StatusCode::NOT_FOUND,
            format!("Collection '{collection_id}' not found"),
        )),
    }
}

/// The ids of every collection visible to the request tenant, for
/// filtering registry listings down to the tenant's own entries.
pub(crate) async fn visible_collection_ids(
    state: &AppState,
    tenant: &TenantContext,
) -> std::collections::HashSet<String> {
    let ctx = state
        .collection_service
        .request_tenant_context(Some(&tenant.tenant_id))
        .ok()
        .flatten();
    state
        .collection_service
        .list_collections_with_tenant_context(ctx.as_ref())
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|collection| collection.id)
        .filter(|key| !key.is_empty())
        .collect()
}

/// PATCH body. Two shapes supported:
///
/// ```json
/// { "pinned": true, "target": "nvme_ssd", "replicas": 2 }
/// { "pinned": false }
/// ```
#[derive(Debug, Deserialize)]
pub struct PinRequest {
    /// Whether to pin (`true`) or unpin (`false`).
    pub pinned: bool,
    /// Required when `pinned` is true; ignored otherwise.
    #[serde(default)]
    pub target: Option<CollectionPinTarget>,
    /// Optional when `pinned` is true; defaults to 1 if omitted.
    #[serde(default)]
    pub replicas: Option<u32>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PinResponse {
    Pinned {
        collection_id: String,
        target: CollectionPinTarget,
        replicas: u32,
        pinned_at_ns: i64,
    },
    Unpinned {
        collection_id: String,
        /// Echoed when the request unpinned a previously-pinned
        /// collection; helpful for operator audit logs.
        was_pinned: bool,
    },
}

impl PinResponse {
    fn pinned(collection_id: String, state: &PinState) -> Self {
        Self::Pinned {
            collection_id,
            target: state.target,
            replicas: state.replicas,
            pinned_at_ns: state.pinned_at_ns,
        }
    }
}

/// `PATCH /api/v2/collections/:collection_id/pin`
pub async fn patch_pin(
    State(state): State<AppState>,
    Extension(tenant): Extension<TenantContext>,
    Path(collection_id): Path<String>,
    Json(body): Json<PinRequest>,
) -> Result<(StatusCode, Json<PinResponse>), (StatusCode, String)> {
    let collection_id = request_collection_id(&state, &tenant, &collection_id).await?;
    let registry = &state.pin_registry;

    if body.pinned {
        let target = body.target.ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "`target` is required when `pinned` is true".to_string(),
            )
        })?;
        let replicas = body.replicas.unwrap_or(1);
        let new_state = registry.pin(collection_id.clone(), target, replicas);
        Ok((
            StatusCode::OK,
            Json(PinResponse::pinned(collection_id, &new_state)),
        ))
    } else {
        let was_pinned = registry.unpin(&collection_id).is_some();
        Ok((
            StatusCode::OK,
            Json(PinResponse::Unpinned {
                collection_id,
                was_pinned,
            }),
        ))
    }
}

/// `GET /api/v2/collections/:collection_id/pin`
pub async fn get_pin(
    State(state): State<AppState>,
    Extension(tenant): Extension<TenantContext>,
    Path(collection_id): Path<String>,
) -> Result<Json<PinResponse>, (StatusCode, String)> {
    let collection_id = request_collection_id(&state, &tenant, &collection_id).await?;
    let registry = &state.pin_registry;

    match registry.get(&collection_id) {
        Some(s) => Ok(Json(PinResponse::pinned(collection_id, &s))),
        None => Ok(Json(PinResponse::Unpinned {
            collection_id,
            was_pinned: false,
        })),
    }
}

#[derive(Debug, Serialize)]
pub struct PinListItem {
    pub collection_id: String,
    pub target: CollectionPinTarget,
    pub replicas: u32,
    pub pinned_at_ns: i64,
}

#[derive(Debug, Serialize)]
pub struct PinListResponse {
    pub count: usize,
    pub items: Vec<PinListItem>,
}

/// `GET /api/v2/collections/pinning` — the pinned collections visible to the
/// request tenant.
pub async fn list_pins(
    State(state): State<AppState>,
    Extension(tenant): Extension<TenantContext>,
) -> Result<Json<PinListResponse>, (StatusCode, String)> {
    let registry = &state.pin_registry;
    let visible = visible_collection_ids(&state, &tenant).await;

    let items: Vec<PinListItem> = registry
        .list()
        .into_iter()
        .filter(|(collection_id, _)| visible.contains(collection_id))
        .map(|(collection_id, state)| PinListItem {
            collection_id,
            target: state.target,
            replicas: state.replicas,
            pinned_at_ns: state.pinned_at_ns,
        })
        .collect();
    let count = items.len();
    Ok(Json(PinListResponse { count, items }))
}
