//! Catalog ⇄ proto `Collection` mapping (Slice D).
//!
//! Bidirectional conversion between the catalog's `CatalogTableSchema`/
//! `TableIdentifier` and the v1 proto `Collection`. It lives in the storage
//! metadata layer — not in `services` — because it is driven from the storage
//! WAL recovery path and round-trips through the storage-owned neutral config
//! serialization in [`super::catalog_config`]; the collection service calls
//! *down* into it. Moved verbatim from `CollectionService` (behaviour-neutral)
//! so `src/storage` no longer reaches up into `crate::services::collection`.

use anyhow::{Context, Result};

use proximadb_catalog::{
    CatalogAuthorityMode, CatalogColumn, CatalogIndex, CatalogIndexType, CatalogPhysicalFormat,
    CatalogProjection, CatalogProjectionKind, CatalogStorageLayout, CatalogStorageLayoutKind,
    CatalogStorageSpecialization, CatalogTableSchema, CatalogWorkloadProfile, OwnedPrefixKind,
    OwnedStoragePrefix, ProjectionFreshness, PropsAutoPromotionPolicy, TableIdentifier,
};
use proximadb_data_model::ProximaType;

use crate::proto::proximadb_v1::{
    Collection, CollectionConfig, CollectionStats, FilterableColumnSpec, FilterableDataType,
    IndexConfig, IndexingAlgorithm, StorageAssignment, StorageEngine,
};

const TYPED_ACCOUNT_ID_LAYOUT_PROPERTY: &str = "typed_account_id";
const TYPED_NAMESPACE_ID_LAYOUT_PROPERTY: &str = "typed_namespace_id";
const TYPED_COLLECTION_ID_LAYOUT_PROPERTY: &str = "typed_collection_id";

/// Compute the exact storage prefix entries ProximaDB owns for a collection
/// under `base` (`{base}/{collection_id}` and, when a typed identity is present,
/// `{base}/accounts/{a}/{n}/{c}`).
///
/// Guards against both unsafe leaf ids (`""`, `"."`, `".."`, path separators)
/// and the TD-OBJSTORE-7 `storage_path` tenant-directory aliasing bug (a `base`
/// ending in `tenants` could alias a tenant directory named by `collection_id`).
pub(crate) fn collection_owned_prefixes(
    base: &str,
    collection_id: &str,
    identity: Option<crate::core::stable_id::CollectionIdentity>,
    authority: CatalogAuthorityMode,
) -> Vec<OwnedStoragePrefix> {
    if matches!(collection_id, "" | "." | "..") || collection_id.contains(['/', '\\']) {
        return Vec::new();
    }
    if proximadb_catalog::is_unusable_collection_base(base)
        || proximadb_catalog::base_ends_with_tenants_segment(base)
    {
        return Vec::new();
    }
    let trimmed_base = proximadb_catalog::normalize_owned_prefix(base);
    let mut prefixes = vec![OwnedStoragePrefix::new(
        format!("{trimmed_base}/{collection_id}"),
        authority,
        OwnedPrefixKind::CollectionRoot,
    )];
    if identity.is_some()
        && let Some(root) =
            crate::storage::trait_components::path_resolver::collection_data_path_typed(
                &trimmed_base,
                collection_id,
                identity,
            )
            .strip_suffix("/data")
    {
        prefixes.push(OwnedStoragePrefix::new(
            root,
            authority,
            OwnedPrefixKind::TypedCollectionRoot,
        ));
    }
    prefixes
}

/// Attach only a collection's physical address to an existing SQL layout.
/// DDL owns the layout kind, format, capabilities, indexes and projections.
/// Logical table ids and the collection's physical ids need not coincide.
pub(crate) fn install_backing_storage(
    table: &mut CatalogTableSchema,
    backing: &CatalogTableSchema,
) -> Result<()> {
    let physical = backing
        .storage_layouts
        .first()
        .context("missing backing layout")?;
    let location = physical.location.as_ref().or(backing.location.as_ref());
    if let Some(primary) = table.storage_layouts.first_mut() {
        // A federated or external table keeps its original origin and layout
        // contract untouched, while ProximaDB records the backing collection's
        // own prefixes as RebuildableProjection so DROP TABLE removes them
        // without touching the external primary location (ADR-106 D1).
        if !primary.authority.is_proxima_authoritative() {
            for owned in &backing.owned_prefixes {
                table.record_owned_prefix(OwnedStoragePrefix::new(
                    owned.prefix.clone(),
                    CatalogAuthorityMode::RebuildableProjection,
                    owned.kind,
                ));
            }
            return Ok(());
        }
        for key in [
            "collection_id",
            "storage_engine",
            TYPED_ACCOUNT_ID_LAYOUT_PROPERTY,
            TYPED_NAMESPACE_ID_LAYOUT_PROPERTY,
            TYPED_COLLECTION_ID_LAYOUT_PROPERTY,
        ] {
            let value = physical.properties.get(key);
            anyhow::ensure!(
                primary
                    .properties
                    .get(key)
                    .is_none_or(|old| Some(old) == value),
                "conflicting backing layout property {key}"
            );
            if let Some(value) = value {
                primary.properties.insert(key.into(), value.clone());
            }
        }
        anyhow::ensure!(
            primary.location.is_none() || primary.location.as_ref() == location,
            "conflicting backing layout location"
        );
        primary.location = location.cloned();
    } else {
        let mut layout = physical.clone();
        layout.location = location.cloned();
        table.storage_layouts.push(layout);
    }
    for owned in &backing.owned_prefixes {
        table.record_owned_prefix(owned.clone());
    }
    // schema.location is the SQL warehouse prefix used by bulk append.
    // It must never inherit a shared collection storage root.
    Ok(())
}

/// Catalog-asset property key holding the canonical ProximaType columns
/// (ADR-047 / TD-TBL-1). The narrow v1 `CollectionConfig` cannot represent the
/// full `ProximaType` vocabulary (UInt/Struct/Map/Sparse/BinaryVector …), so the
/// canonical `Vec<CollectionSchemaColumn>` is persisted as a neutral JSON sidecar
/// here — the authority for rich types, with the narrow config remaining the
/// legacy read view. Written by `CollectionService::set_collection_schema_columns`,
/// preserved across unrelated `upsert_collection_catalog_asset` rebuilds.
pub(crate) const CANONICAL_SCHEMA_PROPERTY: &str = "collection.canonical_schema";

/// ADR-048: column-id base for canonical schema columns. The v1-derived
/// `catalog_schema_from_collection` reserves ids 0–199 (system 0/1/2/3/8,
/// embedding 20, v1 filterable 100+); canonical ProximaType columns live at
/// 200+ so they never collide and stay invisible to the v1 read path (which
/// reconstructs `filterable_columns` from `id >= 100`).
pub(crate) const CANONICAL_COLUMN_ID_BASE: i32 = 200;

/// Catalog-asset property holding a collection's bytes at rest (the proto
/// `CollectionStats::data_size_bytes`). The per-tenant storage snapshot sums
/// it, so its writers are system-only: `CollectionService`'s bytes-at-rest
/// pass (`apply_pending_data_size_bytes`) writes each metering tick's target
/// into it with one field-level `Catalog::set_table_property`.
pub(crate) const DATA_SIZE_BYTES_PROPERTY: &str = "stats.data_size_bytes";

/// A schema declaration the caller got wrong — a duplicate, a system column, an
/// `embedding` that does not match the collection, a type the filterable column
/// cannot hold. A client error: surfaces map it to HTTP 400 / gRPC
/// `INVALID_ARGUMENT`, never to an internal error (TD-RESTGET-1). Anything else
/// the schema update fails with stays a server error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaDeclarationRejected(pub String);

impl std::fmt::Display for SchemaDeclarationRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SchemaDeclarationRejected {}

/// The declaration rejection anywhere in `error`'s chain, if the update failed
/// because of the caller's schema rather than the server.
pub fn schema_declaration_rejection(error: &anyhow::Error) -> Option<&SchemaDeclarationRejected> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<SchemaDeclarationRejected>())
}

fn rejected(message: String) -> anyhow::Error {
    SchemaDeclarationRejected(message).into()
}

/// ADR-048 P1: map canonical `CollectionSchemaColumn`s to typed `CatalogColumn`s
/// in the 200+ band. `name`/`data_type`/`nullable` become the typed column; the
/// per-column hints (indexed/filterable/text_storage/max_length) round-trip via
/// the column's `properties` — the declared per-column extension surface (D7).
pub(crate) fn collection_schema_columns_to_catalog_columns(
    columns: &[proximadb_runtime::CollectionSchemaColumn],
) -> Vec<CatalogColumn> {
    columns
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut col = CatalogColumn::new(
                CANONICAL_COLUMN_ID_BASE + i as i32,
                c.name.clone(),
                c.data_type.clone(),
            )
            .nullable(c.nullable);
            col.properties
                .insert("proxima.indexed".to_string(), c.indexed.to_string());
            col.properties
                .insert("proxima.filterable".to_string(), c.filterable.to_string());
            if let Some(ts) = c.text_storage {
                col.properties.insert(
                    "proxima.text_storage".to_string(),
                    match ts {
                        proximadb_runtime::CollectionTextStorage::Inline => "Inline",
                        proximadb_runtime::CollectionTextStorage::Large => "Large",
                    }
                    .to_string(),
                );
            }
            if let Some(ml) = c.max_length {
                col.properties
                    .insert("proxima.max_length".to_string(), ml.to_string());
            }
            // Catalog validation (schema.rs) requires vector columns to carry a
            // "dimension" property. DenseVector/BinaryVector carry theirs;
            // SparseVector has no fixed dim → 0 (unused on read-back, which reads
            // the dim from the ProximaType itself).
            match &c.data_type {
                ProximaType::DenseVector { dim, .. } | ProximaType::BinaryVector { dim } => {
                    col.properties
                        .insert("dimension".to_string(), dim.to_string());
                }
                ProximaType::SparseVector { .. } => {
                    col.properties
                        .insert("dimension".to_string(), "0".to_string());
                }
                _ => {}
            }
            col
        })
        .collect()
}

/// Reserved-band ids below this are ProximaDB system columns (`oid`, `tenant_id`,
/// `created_at_ns`, `updated_at_ns`, `props`); the `embedding` column is 20.
const SYSTEM_COLUMN_ID_LIMIT: i32 = 20;
const EMBEDDING_COLUMN_ID: i32 = 20;
/// On a reserved column: the declared canonical column that folded into it
/// (JSON `CollectionSchemaColumn`) and its position in the declared list.
const DECLARED_COLUMN_PROPERTY: &str = "proxima.declared";
const DECLARED_ORDINAL_PROPERTY: &str = "proxima.declared_ordinal";

/// Merge the declared canonical columns into a schema whose reserved band is
/// already in place, without ever producing a duplicate column name.
///
/// TD-GRPCCREATE-1: appending a canonical column that repeats a reserved
/// column's name (the v1 `embedding` column, a v1 filterable column) made the
/// schema invalid after the caller had dropped the catalog table, so the
/// collection was lost. Now a colliding column that is *compatible* folds into
/// the reserved column (which is what storage reads), recording the declaration
/// on it so the typed catalog columns stay the one authority for the declared
/// schema (ADR-048); an incompatible one is rejected before anything is dropped:
///
/// * a system column name (`oid`, `tenant_id`, `props`, timestamps) — rejected;
/// * `embedding` — a dense vector whose dimension equals the collection's;
/// * a filterable column — a declared type that narrows to the stored
///   filterable type (`int32` folds into an `Int64` filterable column).
///
/// `canonical` must be the full declared list; earlier fold markers on the
/// reserved band are cleared first.
pub(crate) fn merge_canonical_band(
    schema: &mut CatalogTableSchema,
    canonical: Vec<CatalogColumn>,
) -> Result<()> {
    for column in schema
        .columns
        .iter_mut()
        .filter(|c| c.id < CANONICAL_COLUMN_ID_BASE)
    {
        column.properties.remove(DECLARED_COLUMN_PROPERTY);
        column.properties.remove(DECLARED_ORDINAL_PROPERTY);
    }
    let mut seen = std::collections::HashSet::new();
    for column in canonical {
        // The catalog reserves this prefix and would reject it later as a
        // plain error (a 500); it is the caller's declaration (TD-RESTGET-1).
        if proximadb_catalog::system_columns::is_reserved_column_name(&column.name) {
            return Err(rejected(format!(
                "column '{}' uses a name reserved for ProximaDB system metadata",
                column.name
            )));
        }
        if !seen.insert(column.name.clone()) {
            return Err(rejected(format!(
                "column '{}' is declared more than once",
                column.name
            )));
        }
        let Some(reserved) = schema
            .columns
            .iter_mut()
            .find(|c| c.id < CANONICAL_COLUMN_ID_BASE && c.name == column.name)
        else {
            schema.columns.push(column);
            continue;
        };
        if reserved.id < SYSTEM_COLUMN_ID_LIMIT {
            return Err(rejected(format!(
                "column '{}' is a ProximaDB system column and cannot be declared in a schema",
                column.name
            )));
        }
        if reserved.id == EMBEDDING_COLUMN_ID {
            let collection_dim = reserved
                .properties
                .get("dimension")
                .and_then(|d| d.parse::<usize>().ok());
            match (&column.data_type, collection_dim) {
                (ProximaType::DenseVector { dim, .. }, Some(expected)) if *dim == expected => {}
                (ProximaType::DenseVector { dim, .. }, Some(expected)) => {
                    return Err(rejected(format!(
                        "column 'embedding' has dimension {dim}, which conflicts with the \
                         collection dimension {expected}"
                    )));
                }
                (other, _) => {
                    return Err(rejected(format!(
                        "column 'embedding' must be a dense vector matching the collection, not \
                         {other:?}"
                    )));
                }
            }
        } else {
            // A column with no filterable projection (Struct, Map,
            // SparseVector, UInt, …) cannot be stored in the filterable column
            // and is rejected rather than silently accepted. The mapping is
            // the ONE shared one (TD-CATREPLACE-1), so what folds here is what
            // the narrow view renders.
            let filterable =
                match proximadb_data_model::proxima_type_to_filterable_type(&column.data_type) {
                    Some(data_type) => data_type,
                    None => {
                        return Err(rejected(format!(
                            "column '{}' is declared as {:?}, which cannot be stored in its \
                             filterable column",
                            column.name, column.data_type
                        )));
                    }
                };
            let narrowed = catalog_data_type(filterable);
            if reserved.data_type != narrowed {
                return Err(rejected(format!(
                    "column '{}' is declared as {:?}, which conflicts with its filterable type {:?}",
                    column.name, column.data_type, reserved.data_type
                )));
            }
        }
        let declared = typed_band_columns(std::slice::from_ref(&column));
        let (_, declared) = declared
            .first()
            .ok_or_else(|| anyhow::anyhow!("column '{}' is not a canonical column", column.name))?;
        let ordinal = column
            .id
            .checked_sub(CANONICAL_COLUMN_ID_BASE)
            .ok_or_else(|| anyhow::anyhow!("column '{}' is not a canonical column", column.name))?;
        reserved.properties.insert(
            DECLARED_COLUMN_PROPERTY.to_string(),
            serde_json::to_string(declared)?,
        );
        reserved
            .properties
            .insert(DECLARED_ORDINAL_PROPERTY.to_string(), ordinal.to_string());
    }
    schema.refresh_fingerprint();
    Ok(())
}

/// The declared canonical columns a schema holds, as `CatalogColumn`s in the
/// 200+ band: the typed band itself plus the declarations folded into reserved
/// columns (TD-GRPCCREATE-1), each at `CANONICAL_COLUMN_ID_BASE + ordinal`.
/// Used to carry the declared schema across a rebuild of the reserved band.
pub(crate) fn declared_canonical_columns(columns: &[CatalogColumn]) -> Vec<CatalogColumn> {
    let mut out: Vec<CatalogColumn> = columns
        .iter()
        .filter(|c| c.id >= CANONICAL_COLUMN_ID_BASE)
        .cloned()
        .collect();
    for (ordinal, declared) in folded_declarations(columns) {
        if let Some(mut column) =
            collection_schema_columns_to_catalog_columns(std::slice::from_ref(&declared)).pop()
        {
            column.id = CANONICAL_COLUMN_ID_BASE + ordinal;
            out.push(column);
        }
    }
    out.sort_by_key(|c| c.id);
    out
}

fn folded_declarations(
    columns: &[CatalogColumn],
) -> Vec<(i32, proximadb_runtime::CollectionSchemaColumn)> {
    columns
        .iter()
        .filter(|c| c.id < CANONICAL_COLUMN_ID_BASE)
        .filter_map(|c| {
            let ordinal = c.properties.get(DECLARED_ORDINAL_PROPERTY)?.parse().ok()?;
            let declared = serde_json::from_str::<proximadb_runtime::CollectionSchemaColumn>(
                c.properties.get(DECLARED_COLUMN_PROPERTY)?,
            )
            .map_err(|error| {
                tracing::warn!(
                    "corrupt proxima.declared marker on column '{}'; dropping it: {error}",
                    c.name
                );
                error
            })
            .ok()?;
            Some((ordinal, declared))
        })
        .collect()
}

/// ADR-048 P1: reverse — read the canonical schema from the typed 200+ columns
/// (reserved v1 columns are excluded). Returns an empty vec when no canonical
/// columns exist (legacy collection → caller falls back to the transitional
/// sidecar read).
pub(crate) fn catalog_columns_to_collection_schema_columns(
    columns: &[CatalogColumn],
) -> Vec<proximadb_runtime::CollectionSchemaColumn> {
    // TD-GRPCCREATE-1: declarations folded into reserved columns are part of
    // the declared schema; return them in declared order with the typed band.
    let mut ordered: Vec<(i32, proximadb_runtime::CollectionSchemaColumn)> =
        typed_band_columns(columns);
    ordered.extend(folded_declarations(columns));
    ordered.sort_by_key(|(ordinal, _)| *ordinal);
    ordered.into_iter().map(|(_, column)| column).collect()
}

fn typed_band_columns(
    columns: &[CatalogColumn],
) -> Vec<(i32, proximadb_runtime::CollectionSchemaColumn)> {
    columns
        .iter()
        .filter(|c| c.id >= CANONICAL_COLUMN_ID_BASE)
        .map(|c| {
            let bool_prop = |k: &str| c.properties.get(k).is_some_and(|v| v == "true");
            let column = proximadb_runtime::CollectionSchemaColumn {
                name: c.name.clone(),
                data_type: c.data_type.clone(),
                nullable: c.nullable,
                indexed: bool_prop("proxima.indexed"),
                filterable: bool_prop("proxima.filterable"),
                text_storage: c.properties.get("proxima.text_storage").and_then(|s| {
                    match s.as_str() {
                        "Inline" => Some(proximadb_runtime::CollectionTextStorage::Inline),
                        "Large" => Some(proximadb_runtime::CollectionTextStorage::Large),
                        _ => None,
                    }
                }),
                max_length: c
                    .properties
                    .get("proxima.max_length")
                    .and_then(|s| s.parse().ok()),
            };
            (c.id - CANONICAL_COLUMN_ID_BASE, column)
        })
        .collect()
}

pub(crate) fn collection_from_catalog_schema(
    table_id: &TableIdentifier,
    schema: &CatalogTableSchema,
) -> Result<Option<Collection>> {
    // A catalog asset is readable as a collection when it is either a pure
    // collection asset (`asset.kind == "collection"`) OR a table that gained
    // vector capability via `upsert_collection_catalog_asset`'s adopt branch
    // (`asset.capability.vector == "true"`). That branch deliberately
    // preserves the existing `asset.kind` (e.g. an agentic_mixed DDL table)
    // and signals vector usability through the capability flag, so gating on
    // `asset.kind` alone hides such tables from `get_collection`, breaking
    // DML INSERT into agentic-DDL tables. `collection.id` below still gates.
    let is_collection_asset = schema
        .properties
        .get("asset.kind")
        .is_some_and(|kind| kind == "collection");
    let is_vector_capable = schema
        .properties
        .get("asset.capability.vector")
        .is_some_and(|flag| flag == "true");
    if !is_collection_asset && !is_vector_capable {
        return Ok(None);
    }

    let Some(id) = schema.properties.get("collection.id").cloned() else {
        return Ok(None);
    };
    // Only an entry the collection writer recorded is a collection: it carries
    // the provenance marker (which no client-facing write path can set), or —
    // for entries written before the marker — its object id is the collection
    // id (the writer adopts the collection id as the entry's object id).
    let written_by_collection_writer = schema
        .properties
        .get(proximadb_catalog::table_properties::COLLECTION_PROVENANCE_PROPERTY)
        .is_some_and(|value| {
            value == proximadb_catalog::table_properties::COLLECTION_PROVENANCE_VALUE
        })
        || (schema.object_id.is_some() && id.parse::<u64>().ok() == schema.object_id);
    if !written_by_collection_writer {
        tracing::warn!(
            table = %table_id,
            "catalog entry describes a collection but was not recorded by the collection writer; ignored"
        );
        return Ok(None);
    }

    let name = schema
        .properties
        .get("collection.name")
        .cloned()
        .unwrap_or_else(|| table_id.to_fqn());
    let dimension = schema
        .properties
        .get("vector.dimension")
        .and_then(|dimension| dimension.parse::<u32>().ok())
        .or_else(|| {
            schema
                .columns
                .iter()
                .find(|column| column.name == "embedding")
                .and_then(|column| column.properties.get("dimension"))
                .and_then(|dimension| dimension.parse::<u32>().ok())
        })
        .unwrap_or_default();

    let storage_engine = schema
        .storage_layouts
        .first()
        .and_then(|layout| layout.properties.get("storage_engine"))
        .map(|engine| storage_engine_from_catalog(engine))
        .unwrap_or(StorageEngine::Sst as i32);

    // Round-trip canonical_embedding_precision from the catalog
    // schema. Mirror of the forward mapping in
    // `catalog_schema_from_collection`. Unset / Fp32 maps back to
    // None so legacy collections keep their existing serialized
    // shape (no behavior change for fp32 callers).
    let canonical_embedding_precision = {
        use crate::proto::proximadb_v1::EmbeddingPrecision;
        match schema.canonical_embedding_precision {
            proximadb_records::EmbeddingScalarType::Fp32 => None,
            proximadb_records::EmbeddingScalarType::Fp16 => Some(EmbeddingPrecision::Fp16 as i32),
            proximadb_records::EmbeddingScalarType::Bf16 => Some(EmbeddingPrecision::Bf16 as i32),
            proximadb_records::EmbeddingScalarType::Int8Scalar => {
                Some(EmbeddingPrecision::Int8 as i32)
            }
            proximadb_records::EmbeddingScalarType::UInt8Scalar => {
                Some(EmbeddingPrecision::Uint8 as i32)
            }
        }
    };

    let mut config = CollectionConfig {
        name,
        dimension,
        storage_engine: Some(storage_engine),
        owner: schema.properties.get("owner").cloned(),
        tags: schema
            .properties
            .get("tags")
            .map(|tags| {
                tags.split(',')
                    .map(str::trim)
                    .filter(|tag| !tag.is_empty())
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        canonical_embedding_precision,
        ..Default::default()
    };

    config.filterable_columns = schema
        .columns
        .iter()
        .filter(|column| column.id >= 100)
        .map(|column| {
            let indexed = schema
                .indexes
                .iter()
                .any(|index| index.columns.iter().any(|name| name == &column.name));
            let supports_range = schema.indexes.iter().any(|index| {
                index.columns.iter().any(|name| name == &column.name)
                    && index.index_type == CatalogIndexType::BTree
            });
            FilterableColumnSpec {
                name: column.name.clone(),
                data_type: filterable_data_type(&column.data_type),
                indexed,
                supports_range,
                estimated_cardinality: None,
            }
        })
        .collect();

    config.distance_metric = schema
        .properties
        .get("vector.distance_metric")
        .and_then(|metric| metric.parse::<i32>().ok());

    config.index_configs = schema
        .indexes
        .iter()
        .filter(|index| index.columns.iter().any(|column| column == "embedding"))
        .map(|index| IndexConfig {
            index_name: index.name.clone(),
            algorithm: indexing_algorithm(index.index_type),
            parameters: index.properties.clone(),
            enabled: Some(true),
            ..Default::default()
        })
        .collect();

    // TD-122: prefer the neutral per-index/quant blob when present so the
    // detailed HNSW/IVF params, is_primary, and quantization survive the
    // round-trip. Legacy collections persisted before this lack the blob and
    // keep the coarse reconstruction above (mixed-read-safe).
    if let Some(json) = schema.properties.get("collection.index_config") {
        let restored = super::catalog_config::index_configs_from_json(json);
        if !restored.is_empty() {
            config.index_configs = restored;
        }
    }
    if let Some(json) = schema.properties.get("collection.quantization") {
        config.quantization = super::catalog_config::quantization_from_json(json);
    }
    // ADR-028: restore the per-collection index routing policy (the lossless
    // config_json below is authoritative when present; this per-field property
    // also feeds pg_catalog introspection).
    if let Some(json) = schema.properties.get("collection.index_policy") {
        config.index_policy = super::catalog_config::index_policy_from_json(json);
    }
    // TD-122: restore the ProximaRecord schema config (enable flag, enforcement,
    // text columns) so the v2 get surface can reconstruct the schema/flags.
    if let Some(json) = schema.properties.get("collection.record_schema") {
        super::catalog_config::apply_record_schema_from_json(&mut config, json);
    }
    // Lossless round-trip: if the asset carries the full serialized config it
    // is authoritative — it captures every field (including ones not mapped to
    // a typed catalog property), so no collection config is ever silently
    // dropped on read. The per-field properties above remain for pg_catalog
    // introspection.
    if let Some(json) = schema.properties.get("collection.config_json")
        && let Ok(full) = serde_json::from_str::<CollectionConfig>(json)
    {
        config = full;
    }
    // TD-COMPACT-15: policy PROPERTIES deliberately do NOT project onto the
    // Collection here — a derived tag would leak into the read-modify-write
    // catalog saves that also load through this mapping (update_stats,
    // update_collection), baking policy into `tags`/`config_json` and
    // surviving property removal. The properties ride alongside the
    // Collection instead (`CatalogCollectionMeta` → `CollectionFlushPlan`
    // → `FlushParameters.collection_properties`).

    let location = schema
        .storage_layouts
        .first()
        .and_then(|layout| layout.location.clone())
        .or_else(|| schema.location.clone())
        .unwrap_or_default();
    let storage_assignment = if location.is_empty() {
        None
    } else {
        let layout = schema.storage_layouts.first();
        let typed_ids = match layout.map(|layout| {
            (
                layout.properties.get(TYPED_ACCOUNT_ID_LAYOUT_PROPERTY),
                layout.properties.get(TYPED_NAMESPACE_ID_LAYOUT_PROPERTY),
                layout.properties.get(TYPED_COLLECTION_ID_LAYOUT_PROPERTY),
            )
        }) {
            None | Some((None, None, None)) => None,
            Some((Some(account_id), Some(namespace_id), Some(collection_id))) => {
                let account_id = account_id
                    .parse()
                    .context("invalid typed account id in catalog storage layout")?;
                let namespace_id = namespace_id
                    .parse()
                    .context("invalid typed namespace id in catalog storage layout")?;
                u16::try_from(namespace_id)
                    .context("typed namespace id exceeds its native u16 range")?;
                let collection_id = collection_id
                    .parse()
                    .context("invalid typed collection id in catalog storage layout")?;
                Some((account_id, namespace_id, collection_id))
            }
            Some(_) => {
                anyhow::bail!(
                    "catalog storage layout has an incomplete typed account/namespace/collection identity"
                )
            }
        };
        let (typed_account_id, typed_namespace_id, typed_collection_id) = typed_ids
            .map_or((None, None, None), |(account, namespace, collection)| {
                (Some(account), Some(namespace), Some(collection))
            });
        Some(StorageAssignment {
            primary_path: location.clone(),
            engine: storage_engine,
            base_location: location,
            typed_account_id,
            typed_namespace_id,
            typed_collection_id,
            ..Default::default()
        })
    };

    // TD-TIER-1 SC1: the observed status is a pure read-side projection of the
    // desired policy (services::collection::storage_class) — computed here so
    // every read surface (REST v2, gRPC, catalog) reports the same truth.
    // Never persisted, never an input.
    let storage_class_status =
        crate::services::collection::storage_class::storage_class_status(&config);

    Ok(Some(Collection {
        id,
        config: Some(config),
        stats: Some(CollectionStats {
            vector_count: schema
                .properties
                .get("stats.row_count")
                .and_then(|value| value.parse().ok())
                .unwrap_or_default(),
            data_size_bytes: schema
                .properties
                .get(DATA_SIZE_BYTES_PROPERTY)
                .and_then(|value| value.parse().ok())
                .unwrap_or_default(),
            index_size_bytes: schema
                .properties
                .get("stats.index_size_bytes")
                .and_then(|value| value.parse().ok())
                .unwrap_or_default(),
        }),
        // TD-COLLTIME-1: proto is milliseconds; the catalog row already holds
        // milliseconds (legacy rows too — the old adapter stored ms correctly).
        created_at: schema.created_at_ms,
        updated_at: schema.updated_at_ms,
        storage_assignment,
        storage_class_status: Some(storage_class_status),
    }))
}

pub(crate) fn catalog_schema_from_collection(
    collection: &Collection,
) -> Result<CatalogTableSchema> {
    let config = collection
        .config
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Collection has no config"))?;
    let identifier = proximadb_catalog::collection_keys::collection_name_identifier(&config.name);
    let mut embedding_column = CatalogColumn::new(
        20,
        "embedding",
        ProximaType::DenseVector {
            element: proximadb_data_model::VectorElement::Float32,
            dim: 0,
        },
    );
    embedding_column
        .properties
        .insert("dimension".to_string(), config.dimension.to_string());

    let mut schema = CatalogTableSchema::new(identifier.name.clone())
        .with_column(CatalogColumn::new(0, "oid", ProximaType::String).nullable(false))
        .with_column(CatalogColumn::new(1, "tenant_id", ProximaType::String))
        .with_column(CatalogColumn::new(
            2,
            "created_at_ns",
            ProximaType::TimestampTz(proximadb_data_model::TimeUnit::Nanosecond),
        ))
        .with_column(CatalogColumn::new(
            3,
            "updated_at_ns",
            ProximaType::TimestampTz(proximadb_data_model::TimeUnit::Nanosecond),
        ))
        .with_column(CatalogColumn::new(8, "props", ProximaType::Json))
        .with_column(embedding_column)
        .with_primary_key(vec!["oid".to_string()])
        // Its rows are in the vector engine: this is what sends a SQL statement
        // to that store and not to the relational one (TD-SQLCOLL-1).
        .with_workload_profile(CatalogWorkloadProfile::Vector)
        .with_storage_specialization(CatalogStorageSpecialization::VectorAnn);

    for (idx, column) in config.filterable_columns.iter().enumerate() {
        if column.name.is_empty() {
            continue;
        }
        schema = schema.with_column(CatalogColumn::new(
            100 + idx as i32,
            column.name.clone(),
            catalog_data_type(column.data_type),
        ));

        if column.indexed {
            let index_type = if column.supports_range {
                CatalogIndexType::BTree
            } else {
                CatalogIndexType::Hash
            };
            schema = schema.with_index(CatalogIndex::new(
                format!("idx_{}_{}", identifier.name, column.name),
                vec![column.name.clone()],
                index_type,
            ));
        }
    }

    // P-Shred follow-up (ADR-055): for document / canonical-record collections, turn on the
    // props-auto-promotion policy AND register each declared filterable column (id >= 100) as a
    // promoted props key. This is what makes hybrid shredding actually FIRE: the flush path
    // (`write_mutations` -> `with_shred_spec`) reads `promoted_keys` to route those hot props into
    // typed user-columns. The msgpack `props` tail stays authoritative (clone-not-remove, #767).
    // `document_default()` also flips `enabled` on for adaptive promotion of additional hot keys
    // once the compaction-time evaluator is wired (a separate follow-up; today only these declared
    // keys shred). Gated on `enable_proxima_record` so non-document collections are unaffected.
    if config.enable_proxima_record == Some(true) {
        let mut policy = PropsAutoPromotionPolicy::document_default();
        for col in schema.columns.iter().filter(|c| c.id >= 100) {
            policy
                .promoted_keys
                .insert(col.name.clone(), col.name.clone());
        }
        schema.props_auto_promotion = policy;
    }

    for index in &config.index_configs {
        let index_type = catalog_index_type(index.algorithm);
        schema = schema.with_index(CatalogIndex::new(
            if index.index_name.is_empty() {
                format!("idx_{}_embedding", identifier.name)
            } else {
                index.index_name.clone()
            },
            vec!["embedding".to_string()],
            index_type,
        ));

        let mut projection = CatalogProjection::rebuildable(
            if index.index_name.is_empty() {
                format!("{}_ann", identifier.name)
            } else {
                index.index_name.clone()
            },
            CatalogProjectionKind::VectorAnn,
            "primary",
        );
        projection.physical_format = CatalogPhysicalFormat::ProximaBlock;
        projection.freshness = ProjectionFreshness::Lazy;
        schema = schema.with_projection(projection);
    }

    let mut layout = CatalogStorageLayout::internal(
        "primary",
        match config.storage_engine.unwrap_or(StorageEngine::Sst as i32) {
            value if value == StorageEngine::Viper as i32 => CatalogStorageLayoutKind::Columnar,
            value if value == StorageEngine::Nova as i32 => CatalogStorageLayoutKind::Columnar,
            value if value == StorageEngine::Helix as i32 => CatalogStorageLayoutKind::LsmRecord,
            _ => CatalogStorageLayoutKind::RowRecord,
        },
    );
    layout.location = collection
        .storage_assignment
        .as_ref()
        .map(|assignment| assignment.base_location.clone())
        .filter(|location| !location.is_empty());
    layout
        .properties
        .insert("collection_id".to_string(), collection.id.clone());
    layout.properties.insert(
        "storage_engine".to_string(),
        config
            .storage_engine
            .and_then(|engine| StorageEngine::try_from(engine).ok())
            .map(|engine| format!("{:?}", engine))
            .unwrap_or_else(|| "Sst".to_string()),
    );
    if let Some(assignment) = collection.storage_assignment.as_ref() {
        match (
            assignment.typed_account_id,
            assignment.typed_namespace_id,
            assignment.typed_collection_id,
        ) {
            (None, None, None) => {}
            (Some(account_id), Some(namespace_id), Some(collection_id)) => {
                u16::try_from(namespace_id)
                    .context("typed namespace id exceeds its native u16 range")?;
                layout.properties.insert(
                    TYPED_ACCOUNT_ID_LAYOUT_PROPERTY.to_string(),
                    account_id.to_string(),
                );
                layout.properties.insert(
                    TYPED_NAMESPACE_ID_LAYOUT_PROPERTY.to_string(),
                    namespace_id.to_string(),
                );
                layout.properties.insert(
                    TYPED_COLLECTION_ID_LAYOUT_PROPERTY.to_string(),
                    collection_id.to_string(),
                );
            }
            _ => {
                anyhow::bail!(
                    "storage assignment has an incomplete typed account/namespace/collection identity"
                )
            }
        }
    }

    schema.storage_layouts = vec![layout];
    schema.location = collection
        .storage_assignment
        .as_ref()
        .map(|assignment| assignment.base_location.clone())
        .filter(|location| !location.is_empty());
    // ADR-106 D1: record every storage root ProximaDB writes for this
    // collection directly on the catalog row so drop policy never infers
    // ownership from path shape.
    if let Some(assignment) = collection.storage_assignment.as_ref()
        && !assignment.base_location.is_empty()
    {
        let typed_identity =
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                Some(assignment),
            );
        for owned in collection_owned_prefixes(
            &assignment.base_location,
            &collection.id,
            typed_identity,
            CatalogAuthorityMode::ProximaAuthoritative,
        ) {
            schema.record_owned_prefix(owned);
        }
    }
    // TD-COLLTIME-1: proto Collection timestamps are epoch MILLISECONDS — the
    // old /1000 was the µs→ms adapter for the pre-fix convention; the catalog's
    // *_ms fields now receive genuine milliseconds like every other writer.
    schema.created_at_ms = collection.created_at;
    schema.updated_at_ms = collection.updated_at;
    schema
        .properties
        .insert("asset.kind".to_string(), "collection".to_string());
    schema.properties.insert(
        proximadb_catalog::table_properties::COLLECTION_PROVENANCE_PROPERTY.to_string(),
        proximadb_catalog::table_properties::COLLECTION_PROVENANCE_VALUE.to_string(),
    );
    schema
        .properties
        .insert("asset.capability.vector".to_string(), "true".to_string());
    schema
        .properties
        .insert("collection.id".to_string(), collection.id.clone());
    schema
        .properties
        .insert("collection.name".to_string(), config.name.clone());
    schema
        .properties
        .insert("vector.dimension".to_string(), config.dimension.to_string());
    if let Some(metric) = config.distance_metric {
        schema
            .properties
            .insert("vector.distance_metric".to_string(), metric.to_string());
    }
    if let Some(owner) = &config.owner {
        schema.properties.insert("owner".to_string(), owner.clone());
    }
    if !config.tags.is_empty() {
        schema
            .properties
            .insert("tags".to_string(), config.tags.join(","));
    }
    if let Some(stats) = &collection.stats {
        schema.properties.insert(
            "stats.row_count".to_string(),
            stats.vector_count.to_string(),
        );
        schema.properties.insert(
            DATA_SIZE_BYTES_PROPERTY.to_string(),
            stats.data_size_bytes.to_string(),
        );
        schema.properties.insert(
            "stats.index_size_bytes".to_string(),
            stats.index_size_bytes.to_string(),
        );
    }

    // Map the proto EmbeddingPrecision discriminant to the catalog's
    // EmbeddingScalarType so the canonical_embedding_precision field
    // (read by CanonicalPrecisionResolver) reflects whatever the
    // create-collection request asked for. Unspecified / Fp32 stays
    // on the legacy default.
    if let Some(precision_value) = config.canonical_embedding_precision {
        use crate::proto::proximadb_v1::EmbeddingPrecision;
        schema.canonical_embedding_precision = match EmbeddingPrecision::try_from(precision_value) {
            Ok(EmbeddingPrecision::Fp16) => proximadb_records::EmbeddingScalarType::Fp16,
            Ok(EmbeddingPrecision::Bf16) => proximadb_records::EmbeddingScalarType::Bf16,
            Ok(EmbeddingPrecision::Int8) => proximadb_records::EmbeddingScalarType::Int8Scalar,
            Ok(EmbeddingPrecision::Uint8) => proximadb_records::EmbeddingScalarType::UInt8Scalar,
            // Unspecified / Fp32 / unknown all map to the legacy default
            _ => proximadb_records::EmbeddingScalarType::Fp32,
        };
    }

    // TD-122: persist the detailed per-index (HNSW m/ef, IVF n_lists/n_probe,
    // is_primary) and quantization (enabled, strategy) config in a neutral,
    // wire-independent form so GetCollection echoes back what CreateCollection
    // set. The CatalogIndex entries above only carry the index identity/type;
    // these JSON blobs carry the tuning knobs the catalog schema can't model.
    if let Some(json) = super::catalog_config::index_configs_to_json(config)? {
        schema
            .properties
            .insert("collection.index_config".to_string(), json);
    }
    if let Some(json) = super::catalog_config::quantization_to_json(config)? {
        schema
            .properties
            .insert("collection.quantization".to_string(), json);
    }
    // ADR-028: persist the per-collection index routing policy neutrally (also
    // captured in collection.config_json below; this typed property feeds
    // pg_catalog introspection).
    if let Some(json) = super::catalog_config::index_policy_to_json(config)? {
        schema
            .properties
            .insert("collection.index_policy".to_string(), json);
    }
    // TD-122: persist the ProximaRecord schema config (enable flag, enforcement,
    // text columns) neutrally so get_collection_v2 echoes the schema/flags set
    // at create time.
    if let Some(json) = super::catalog_config::record_schema_to_json(config)? {
        schema
            .properties
            .insert("collection.record_schema".to_string(), json);
    }
    // Lossless round-trip: store the full serialized config so the catalog
    // asset never drops any collection field (the typed properties above stay
    // for pg_catalog introspection). This makes the catalog a complete,
    // sole-authority store for collection metadata.
    schema.properties.insert(
        "collection.config_json".to_string(),
        serde_json::to_string(config).context("serializing collection config for catalog asset")?,
    );
    schema.refresh_fingerprint();

    Ok(schema)
}

fn catalog_data_type(data_type: i32) -> ProximaType {
    use proximadb_data_model::TimeUnit;
    match FilterableDataType::try_from(data_type).ok() {
        Some(FilterableDataType::FilterableInteger) => ProximaType::Int64,
        Some(FilterableDataType::FilterableFloat) => ProximaType::Float64,
        Some(FilterableDataType::FilterableBoolean) => ProximaType::Boolean,
        Some(FilterableDataType::FilterableDatetime) => {
            ProximaType::Timestamp(TimeUnit::Nanosecond)
        }
        Some(FilterableDataType::FilterableDecimal) => ProximaType::Decimal {
            precision: 38,
            scale: 10,
        },
        Some(FilterableDataType::FilterableTimestampTz) => {
            ProximaType::TimestampTz(TimeUnit::Nanosecond)
        }
        Some(FilterableDataType::FilterableDate) => ProximaType::Date,
        Some(FilterableDataType::FilterableTime) => ProximaType::Time(TimeUnit::Nanosecond),
        Some(FilterableDataType::FilterableUuid) => ProximaType::Uuid,
        Some(FilterableDataType::FilterableBinary) => ProximaType::Binary,
        Some(FilterableDataType::FilterableJson)
        | Some(FilterableDataType::FilterableMapStringAny) => ProximaType::Json,
        _ => ProximaType::String,
    }
}

fn catalog_index_type(algorithm: i32) -> CatalogIndexType {
    match IndexingAlgorithm::try_from(algorithm).ok() {
        Some(IndexingAlgorithm::Hnsw) => CatalogIndexType::Hnsw,
        Some(IndexingAlgorithm::Ivf) => CatalogIndexType::Ivf,
        Some(IndexingAlgorithm::Pq) => CatalogIndexType::Pq,
        _ => CatalogIndexType::Hnsw,
    }
}

/// TD-CATREPLACE-1: the total (catalog→narrow) view of the ONE shared mapping
/// (`proxima_type_to_filterable_type` in the foundation data-model crate): a
/// column with no filterable projection still renders as the v1 string type,
/// exactly as before, while String-like, Json/Jsonb, Binary and array columns
/// now render the same type in both directions (they used to disagree, so a
/// schema round-trip flip-flopped the stored narrow type).
fn filterable_data_type(data_type: &ProximaType) -> i32 {
    proximadb_data_model::proxima_type_to_filterable_type(data_type)
        .unwrap_or(FilterableDataType::FilterableString as i32)
}

fn indexing_algorithm(index_type: CatalogIndexType) -> i32 {
    match index_type {
        CatalogIndexType::Ivf => IndexingAlgorithm::Ivf as i32,
        CatalogIndexType::Pq => IndexingAlgorithm::Pq as i32,
        CatalogIndexType::Hnsw => IndexingAlgorithm::Hnsw as i32,
        _ => IndexingAlgorithm::Hnsw as i32,
    }
}

fn storage_engine_from_catalog(engine: &str) -> i32 {
    match engine.to_ascii_uppercase().as_str() {
        "VIPER" => StorageEngine::Viper as i32,
        "NOVA" => StorageEngine::Nova as i32,
        "HELIX" => StorageEngine::Helix as i32,
        "SWIFT" => StorageEngine::Swift as i32,
        "RAPTOR" => StorageEngine::Raptor as i32,
        "MMAP" => StorageEngine::Mmap as i32,
        "HYBRID" => StorageEngine::Hybrid as i32,
        "TST" => StorageEngine::Tst as i32,
        "CEDAR" => StorageEngine::Cedar as i32,
        "TITAN" => StorageEngine::Titan as i32,
        "CHRONO" => StorageEngine::Chrono as i32,
        _ => StorageEngine::Sst as i32,
    }
}

#[cfg(test)]
mod catreplace_tests {
    use super::*;

    /// TD-CATREPLACE-1: the catalog→narrow view must render the SAME filterable
    /// type the update direction stores, or a schema round-trip flip-flops the
    /// stored narrow type and the next update is rejected as a conflict. On the
    /// old code Jsonb and every array rendered String here while the update
    /// direction stored Json / Array*.
    #[test]
    fn narrow_view_renders_the_shared_filterable_mapping() {
        for (data_type, expected) in [
            (
                ProximaType::Jsonb,
                FilterableDataType::FilterableJson as i32,
            ),
            (
                ProximaType::Array(Box::new(ProximaType::String)),
                FilterableDataType::FilterableArrayString as i32,
            ),
            (
                ProximaType::Binary,
                FilterableDataType::FilterableBinary as i32,
            ),
            (
                ProximaType::String,
                FilterableDataType::FilterableString as i32,
            ),
        ] {
            assert_eq!(
                filterable_data_type(&data_type),
                expected,
                "{data_type:?} must narrow the same way in both directions"
            );
            // The two historical mappings agree wherever the strict one has an
            // arm (the invariant TD-CATREPLACE-1 pins).
            let strict = proximadb_data_model::proxima_type_to_filterable_type(&data_type);
            assert_eq!(strict, Some(expected), "{data_type:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    /// Every table-level property key this mapping reads to reconstruct a
    /// collection (and its owner) is reserved: no client-facing table write can
    /// set it. Keys read from column or layout properties, and test-only keys,
    /// are listed explicitly; any other key read here must be reserved.
    #[test]
    fn every_table_property_the_mapping_reads_is_reserved() {
        const NOT_TABLE_PROPERTIES: &[&str] = &[
            "dimension",            // column property
            "proxima.max_length",   // column property
            "proxima.text_storage", // column property
            "storage_engine",       // storage-layout property
            "status",               // test fixture key
        ];
        let source = include_str!("collection_mapping.rs");
        let mut keys = std::collections::BTreeSet::new();
        let marker = ".get(\"";
        let mut rest = source;
        while let Some(at) = rest.find(marker) {
            rest = &rest[at + marker.len()..];
            if let Some(end) = rest.find("\")") {
                keys.insert(rest[..end].to_string());
            }
        }
        assert!(
            keys.contains("collection.id"),
            "scan found the reads: {keys:?}"
        );
        for key in keys {
            if NOT_TABLE_PROPERTIES.contains(&key.as_str()) {
                continue;
            }
            assert!(
                proximadb_catalog::table_properties::is_reserved_table_property(&key),
                "table property `{key}` is read by the collection mapping but is not reserved"
            );
        }
        assert!(
            proximadb_catalog::table_properties::is_reserved_table_property(
                CANONICAL_SCHEMA_PROPERTY
            )
        );
    }

    use super::*;

    /// TD-GRPCCREATE-1: the reserved band built for a dim-3 collection with a
    /// filterable `rank` (Int64) column.
    fn reserved_band_dim3_with_rank() -> CatalogTableSchema {
        let collection = Collection {
            id: "c".to_string(),
            config: Some(CollectionConfig {
                name: "c".to_string(),
                dimension: 3,
                filterable_columns: vec![FilterableColumnSpec {
                    name: "rank".to_string(),
                    data_type: FilterableDataType::FilterableInteger as i32,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        catalog_schema_from_collection(&collection).expect("reserved band")
    }

    fn canonical(name: &str, data_type: ProximaType) -> proximadb_runtime::CollectionSchemaColumn {
        proximadb_runtime::CollectionSchemaColumn {
            name: name.to_string(),
            data_type,
            nullable: true,
            indexed: false,
            filterable: false,
            text_storage: None,
            max_length: None,
        }
    }

    fn dense(dim: usize) -> ProximaType {
        ProximaType::DenseVector {
            element: proximadb_data_model::VectorElement::Float32,
            dim,
        }
    }

    #[test]
    fn compatible_reserved_names_fold_and_reader_returns_declared_order() {
        let mut schema = reserved_band_dim3_with_rank();
        let before = schema.columns.len();
        let columns = vec![
            canonical("notes", ProximaType::String),
            canonical("embedding", dense(3)),
            canonical("rank", ProximaType::Int32), // narrows to the Int64 filterable column
        ];
        merge_canonical_band(
            &mut schema,
            collection_schema_columns_to_catalog_columns(&columns),
        )
        .expect("compatible columns merge");
        assert_eq!(schema.columns.len(), before + 1, "only `notes` is appended");
        let mut names: Vec<_> = schema.columns.iter().map(|c| c.name.clone()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), schema.columns.len(), "no duplicate names");
        proximadb_catalog::schema::validate_schema(&schema).expect("merged schema is valid");

        let read = catalog_columns_to_collection_schema_columns(&schema.columns);
        assert_eq!(
            read, columns,
            "the reader returns every declared column, in order"
        );

        // Carried across a rebuild of the reserved band (upsert path).
        let carried = declared_canonical_columns(&schema.columns);
        let mut rebuilt = reserved_band_dim3_with_rank();
        merge_canonical_band(&mut rebuilt, carried).expect("re-merge after rebuild");
        assert_eq!(
            catalog_columns_to_collection_schema_columns(&rebuilt.columns),
            columns
        );
    }

    #[test]
    fn a_later_update_clears_earlier_fold_markers() {
        let mut schema = reserved_band_dim3_with_rank();
        merge_canonical_band(
            &mut schema,
            collection_schema_columns_to_catalog_columns(&[canonical("embedding", dense(3))]),
        )
        .expect("fold");
        schema.columns.retain(|c| c.id < CANONICAL_COLUMN_ID_BASE);
        merge_canonical_band(
            &mut schema,
            collection_schema_columns_to_catalog_columns(&[canonical(
                "notes",
                ProximaType::String,
            )]),
        )
        .expect("second update");
        let read: Vec<_> = catalog_columns_to_collection_schema_columns(&schema.columns)
            .into_iter()
            .map(|c| c.name)
            .collect();
        assert_eq!(
            read,
            vec!["notes".to_string()],
            "the old `embedding` declaration is gone"
        );
    }

    #[test]
    fn duplicate_declarations_are_rejected() {
        let mut schema = reserved_band_dim3_with_rank();
        let err = merge_canonical_band(
            &mut schema,
            collection_schema_columns_to_catalog_columns(&[
                canonical("embedding", dense(3)),
                canonical("embedding", dense(3)),
            ]),
        )
        .expect_err("a column declared twice");
        assert!(err.to_string().contains("more than once"), "{err}");
    }

    #[test]
    fn conflicting_embedding_dimension_is_rejected() {
        let mut schema = reserved_band_dim3_with_rank();
        let err = merge_canonical_band(
            &mut schema,
            collection_schema_columns_to_catalog_columns(&[canonical("embedding", dense(768))]),
        )
        .expect_err("a 768-dim embedding conflicts with a dim-3 collection");
        assert!(err.to_string().contains("768"), "{err}");
    }

    #[test]
    fn system_column_names_are_rejected() {
        for name in [
            "oid",
            "tenant_id",
            "props",
            "created_at_ns",
            "updated_at_ns",
        ] {
            let mut schema = reserved_band_dim3_with_rank();
            let err = merge_canonical_band(
                &mut schema,
                collection_schema_columns_to_catalog_columns(&[canonical(
                    name,
                    ProximaType::String,
                )]),
            )
            .expect_err("system column names cannot be redeclared");
            assert!(err.to_string().contains("system column"), "{name}: {err}");
        }
    }

    #[test]
    fn declared_string_folds_into_a_string_filterable_column() {
        // The gRPC create path declares filterable columns as String.
        let mut schema = reserved_band_dim3_with_rank();
        // `rank` is Int64-filterable; add a String filterable column to fold into.
        schema
            .columns
            .push(CatalogColumn::new(101, "tag", ProximaType::String));
        merge_canonical_band(
            &mut schema,
            collection_schema_columns_to_catalog_columns(&[canonical("tag", ProximaType::String)]),
        )
        .expect("String folds into a String filterable column");
    }

    #[test]
    fn types_with_no_filterable_projection_are_rejected() {
        for data_type in [
            ProximaType::SparseVector {
                element: proximadb_data_model::VectorElement::Float32,
            },
            ProximaType::Map {
                key: Box::new(ProximaType::String),
                value: Box::new(ProximaType::String),
            },
            ProximaType::Struct { fields: vec![] },
        ] {
            let mut schema = reserved_band_dim3_with_rank();
            schema
                .columns
                .push(CatalogColumn::new(101, "tag", ProximaType::String));
            let err = merge_canonical_band(
                &mut schema,
                collection_schema_columns_to_catalog_columns(&[canonical(
                    "tag",
                    data_type.clone(),
                )]),
            )
            .expect_err("no filterable projection");
            assert!(
                err.to_string()
                    .contains("cannot be stored in its filterable column"),
                "{data_type:?}: {err}"
            );
        }
    }

    #[test]
    fn conflicting_filterable_type_is_rejected() {
        let mut schema = reserved_band_dim3_with_rank();
        let err = merge_canonical_band(
            &mut schema,
            collection_schema_columns_to_catalog_columns(&[canonical("rank", ProximaType::String)]),
        )
        .expect_err("rank is Int64 in the filterable band");
        assert!(err.to_string().contains("rank"), "{err}");
    }

    fn doc_collection_with_filterable(name: &str, field: &str, document: bool) -> Collection {
        Collection {
            id: name.to_string(),
            config: Some(CollectionConfig {
                name: name.to_string(),
                dimension: 0,
                enable_proxima_record: if document { Some(true) } else { None },
                filterable_columns: vec![FilterableColumnSpec {
                    name: field.to_string(),
                    indexed: true,
                    supports_range: true,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn document_collection_seeds_promoted_keys_from_filterable_columns() {
        // P-Shred follow-up (ADR-055): a document collection's declared filterable column becomes a
        // promoted props key at create time, so the flush shred path (write_mutations →
        // with_shred_spec, #767) routes props.<field> into a typed user-column (id ≥ 100). This is
        // the create-time population that makes shredding FIRE (was empty before).
        let schema =
            catalog_schema_from_collection(&doc_collection_with_filterable("docs", "status", true))
                .expect("schema");
        assert!(
            schema.props_auto_promotion.enabled,
            "props-auto-promotion enabled (document_default) for document collections"
        );
        assert_eq!(
            schema
                .props_auto_promotion
                .promoted_keys
                .get("status")
                .map(String::as_str),
            Some("status"),
            "declared index field seeded as a promoted props key"
        );
        assert!(
            schema
                .columns
                .iter()
                .any(|c| c.name == "status" && c.id >= 100),
            "promoted column present at id ≥ USER_BASE"
        );
    }

    #[test]
    fn non_document_collection_is_unaffected() {
        // Gated on enable_proxima_record: a plain vector collection with filterable columns must NOT
        // get props-auto-promotion (its PAX layout is unchanged — mixed-safe).
        let schema = catalog_schema_from_collection(&doc_collection_with_filterable(
            "vecs", "status", false,
        ))
        .expect("schema");
        assert!(!schema.props_auto_promotion.enabled);
        assert!(schema.props_auto_promotion.promoted_keys.is_empty());
    }

    #[test]
    fn typed_storage_identity_round_trips_through_catalog_layout() {
        let collection = Collection {
            id: "42".to_string(),
            config: Some(CollectionConfig {
                name: "typed_vectors".to_string(),
                dimension: 64,
                storage_engine: Some(StorageEngine::Sst as i32),
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: "file:///typed".to_string(),
                engine: StorageEngine::Sst as i32,
                typed_account_id: Some(7),
                typed_namespace_id: Some(11),
                typed_collection_id: Some(13),
                ..Default::default()
            }),
            ..Default::default()
        };

        let schema = catalog_schema_from_collection(&collection).expect("catalog mapping");
        let restored = collection_from_catalog_schema(
            &TableIdentifier::new(vec!["default".to_string()], "typed_vectors"),
            &schema,
        )
        .expect("catalog read")
        .expect("vector collection");
        let assignment = restored
            .storage_assignment
            .expect("restored storage assignment");

        assert_eq!(assignment.typed_account_id, Some(7));
        assert_eq!(assignment.typed_namespace_id, Some(11));
        assert_eq!(assignment.typed_collection_id, Some(13));
    }

    #[test]
    fn incomplete_typed_storage_identity_fails_closed() {
        let mut collection = Collection {
            id: "42".to_string(),
            config: Some(CollectionConfig {
                name: "typed_vectors".to_string(),
                dimension: 64,
                storage_engine: Some(StorageEngine::Sst as i32),
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: "file:///typed".to_string(),
                engine: StorageEngine::Sst as i32,
                typed_account_id: Some(7),
                typed_namespace_id: Some(11),
                typed_collection_id: Some(13),
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut schema = catalog_schema_from_collection(&collection).expect("catalog mapping");
        schema.storage_layouts[0]
            .properties
            .remove(TYPED_NAMESPACE_ID_LAYOUT_PROPERTY);

        let error = collection_from_catalog_schema(
            &TableIdentifier::new(vec!["default".to_string()], "typed_vectors"),
            &schema,
        )
        .expect_err("partial typed identity must not fall back to an untyped path");
        assert!(
            error
                .to_string()
                .contains("incomplete typed account/namespace/collection identity")
        );

        collection
            .storage_assignment
            .as_mut()
            .expect("storage assignment")
            .typed_namespace_id = None;
        let error = catalog_schema_from_collection(&collection)
            .expect_err("partial typed identity must not be persisted as an untyped path");
        assert!(
            error
                .to_string()
                .contains("incomplete typed account/namespace/collection identity")
        );
    }

    #[test]
    fn catalog_schema_from_collection_stamps_and_refreshes_deterministic_fingerprint() {
        let mk_collection = |dim: u32, extra_col: Option<&str>| {
            let mut filterable_columns = Vec::new();
            if let Some(col_name) = extra_col {
                filterable_columns.push(FilterableColumnSpec {
                    name: col_name.to_string(),
                    data_type: FilterableDataType::FilterableString as i32,
                    indexed: true,
                    supports_range: false,
                    estimated_cardinality: None,
                });
            }
            Collection {
                id: "101".to_string(),
                config: Some(CollectionConfig {
                    name: "fp_docs".to_string(),
                    dimension: dim,
                    storage_engine: Some(StorageEngine::Sst as i32),
                    filterable_columns,
                    ..Default::default()
                }),
                ..Default::default()
            }
        };

        let s1 = catalog_schema_from_collection(&mk_collection(384, None)).expect("s1");
        let s2 = catalog_schema_from_collection(&mk_collection(384, None)).expect("s2");
        let s_dim = catalog_schema_from_collection(&mk_collection(768, None)).expect("s_dim");
        let mut s_col =
            catalog_schema_from_collection(&mk_collection(384, Some("category"))).expect("s_col");

        assert_ne!(s1.fingerprint, 0);
        assert_eq!(s1.fingerprint, s2.fingerprint);
        assert_ne!(s1.fingerprint, s_dim.fingerprint);
        assert_ne!(s1.fingerprint, s_col.fingerprint);

        // Merging canonical columns refreshes the fingerprint deterministically.
        let before_merge = s_col.fingerprint;
        let canonical = collection_schema_columns_to_catalog_columns(&[
            proximadb_runtime::CollectionSchemaColumn {
                name: "score".to_string(),
                data_type: ProximaType::Float64,
                nullable: false,
                indexed: false,
                filterable: true,
                text_storage: None,
                max_length: None,
            },
        ]);
        merge_canonical_band(&mut s_col, canonical).expect("merge canonical band");
        assert_ne!(s_col.fingerprint, 0);
        assert_ne!(s_col.fingerprint, before_merge);
        assert_eq!(s_col.fingerprint, s_col.compute_fingerprint());
    }
}
