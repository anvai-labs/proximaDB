// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Consolidated geospatial subsystem for ProximaDB.
//!
//! Unifies the five horizontal geospatial modules into a single crate:
//! - [`types`] — coordinate and geometry DTOs (`GeoPoint`, `GeoBoundingBox`,
//!   `GeoCircle`, `GeoPolygon`, `GeoDistanceUnit`, `GeoError`).
//! - [`geohash`] — base32 geohash encoding/decoding, neighbor lookup, and
//!   bounding-box coverage.
//! - [`queries`] — geospatial query definitions and result builders
//!   (`GeoQuery`, `GeoQueryBuilder`, `GeoQueryResult`).
//! - [`spatial_index`] — thread-safe geohash-partitioned secondary index
//!   (`GeoIndex`, `GeoIndexConfig`, `GeoIndexEntry`, `GeoIndexStats`).
//! - [`document_index`] — document-field geohash index for `{lat, lon}` fields
//!   (re-exported at top level as `DocumentGeoIndex` / `DocumentGeoPoint` to
//!   avoid collisions with [`spatial_index::GeoIndex`] and [`types::GeoPoint`]).

pub mod document_index;
pub mod geohash;
pub mod queries;
pub mod spatial_index;
pub mod types;

pub use document_index::{GeoIndex as DocumentGeoIndex, GeoPoint as DocumentGeoPoint};
pub use geohash::{
    GeoHash, decode_geohash, decode_geohash_bounds, encode_geohash, geohash_neighbors,
    geohashes_in_bbox, is_valid_geohash, precision_for_area,
};
pub use queries::{GeoQuery, GeoQueryBuilder, GeoQueryResult};
pub use spatial_index::{GeoIndex, GeoIndexConfig, GeoIndexEntry, GeoIndexStats};
pub use types::{
    EARTH_RADIUS_KM, EARTH_RADIUS_MILES, GeoBoundingBox, GeoCircle, GeoDistanceUnit, GeoError,
    GeoPoint, GeoPolygon,
};
