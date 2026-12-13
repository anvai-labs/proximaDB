// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Integration test for `IcebergRestService` against the concrete
//! `IcebergObjectStoreBridge`.
//!
//! Lives in `tests/` (not the lib's `#[cfg(test)]` module) because
//! `proximadb-iceberg-engine` is a dev-dependency that itself depends on this
//! crate: inside a unit test, `crate::object_store_bridge::ObjectStoreBridge`
//! is a different compilation unit than the one the engine implements, so the
//! trait bound can only be satisfied from an external test target.

use std::sync::Arc;

use proximadb_catalog::object_store_bridge::{
    BridgeObjectPath, CommitOutcome, ObjectStoreBridge as _,
};
use proximadb_catalog::{
    CatalogColumn, CatalogManager, CatalogTableSchema, TableIdentifier,
    iceberg_rest_service::{
        IcebergCreateTableRequest, IcebergRegisterTableRequest, IcebergRestService,
    },
};
use proximadb_data_model::ProximaType;
use proximadb_iceberg_engine::IcebergObjectStoreBridge;

#[test]
fn rest_discovery_advertises_supported_endpoints_without_commit() {
    let svc = IcebergRestService::new(
        Arc::new(CatalogManager::new()),
        "wh",
        "grpc://localhost:5680",
        "http://localhost:5678/iceberg/v1",
    );
    let wire = serde_json::to_value(svc.get_config()).unwrap();
    assert_eq!(wire["overrides"]["warehouse"], "wh");
    let endpoints = wire["endpoints"]
        .as_array()
        .expect("omitting endpoints activates legacy client assumptions");
    for supported in [
        "GET /v1/{prefix}/namespaces",
        "GET /v1/{prefix}/namespaces/{namespace}/tables/{table}",
        "HEAD /v1/{prefix}/namespaces/{namespace}/tables/{table}",
        "POST /v1/{prefix}/namespaces/{namespace}/tables",
    ] {
        assert!(
            endpoints.iter().any(|entry| entry == supported),
            "{supported}"
        );
    }
    for unsupported in [
        "POST /v1/{prefix}/namespaces/{namespace}/tables/{table}",
        "POST /v1/{prefix}/transactions/commit",
        "POST /v1/{prefix}/namespaces/{namespace}/register",
        "GET /v1/{prefix}/namespaces/{namespace}/views",
    ] {
        assert!(
            endpoints.iter().all(|entry| entry != unsupported),
            "{unsupported}"
        );
    }
}

#[tokio::test]
async fn rest_registration_refuses_before_reserving_the_table_name() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(CatalogManager::new());
    let catalog = manager
        .create_native_catalog("native", dir.path().to_str().unwrap())
        .await
        .unwrap();
    let namespace = vec!["tenant".to_owned(), "ns".to_owned()];
    catalog
        .create_namespace(&namespace, Default::default())
        .await
        .unwrap();
    let svc = IcebergRestService::new(
        manager,
        "wh",
        "grpc://localhost:5680",
        "http://localhost:5678/iceberg/v1",
    );
    let request = IcebergRegisterTableRequest {
        name: "events".into(),
        metadata_location: format!("file://{}/unpublished.metadata.json", dir.path().display()),
    };
    let result = svc
        .register_table("tenant", vec!["ns".into()], request)
        .await;
    let identifier = TableIdentifier::new(namespace, "events");
    let exists = catalog.table_exists(&identifier).await.unwrap();
    let error = result.expect_err("registration acknowledged an unverified metadata URI");
    assert!(error.to_string().starts_with("Bad request:"), "{error}");
    assert!(
        !exists,
        "refused registration still reserved the table name"
    );
}

#[tokio::test]
async fn rest_namespace_listing_returns_only_direct_tenant_children() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(CatalogManager::new());
    let catalog = manager
        .create_native_catalog("native", dir.path().to_str().unwrap())
        .await
        .unwrap();
    for name in [
        "tenant",
        "tenant.finance",
        "tenant.finance.tax",
        "tenant.finance.tax.paid",
        "tenant.other",
        "tenant.orphan.child",
        "sibling.finance",
        "sibling.finance.private",
    ] {
        let levels: Vec<_> = name.split('.').map(str::to_owned).collect();
        catalog
            .create_namespace(&levels, Default::default())
            .await
            .unwrap();
    }
    let svc = IcebergRestService::new(
        manager,
        "wh",
        "grpc://localhost:5680",
        "http://localhost:5678/iceberg/v1",
    );
    assert_eq!(
        svc.list_namespaces("tenant", None)
            .await
            .unwrap()
            .namespaces,
        [["finance"], ["orphan"], ["other"], ["tenant"]]
    );
    assert_eq!(
        svc.list_namespaces("tenant", Some("finance"))
            .await
            .unwrap()
            .namespaces,
        [["finance", "tax"]]
    );
    assert_eq!(
        svc.list_namespaces("tenant", Some("finance\x1ftax"))
            .await
            .unwrap()
            .namespaces,
        [["finance", "tax", "paid"]]
    );
    assert_eq!(
        svc.list_namespaces("tenant", Some("orphan"))
            .await
            .unwrap()
            .namespaces,
        [["orphan", "child"]]
    );
    let orphan = vec!["orphan".to_owned()];
    assert!(
        svc.namespace_exists("tenant", orphan.clone())
            .await
            .unwrap()
    );
    assert!(
        svc.get_namespace("tenant", orphan.clone())
            .await
            .unwrap()
            .properties
            .is_empty()
    );
    assert!(
        svc.list_tables("tenant", orphan.clone())
            .await
            .unwrap()
            .identifiers
            .is_empty()
    );
    assert!(!svc.drop_namespace("tenant", orphan).await.unwrap());
    for error in [
        svc.list_namespaces("tenant", Some("missing"))
            .await
            .unwrap_err(),
        svc.get_namespace("tenant", vec!["missing".into()])
            .await
            .unwrap_err(),
        svc.list_tables("tenant", vec!["missing".into()])
            .await
            .unwrap_err(),
    ] {
        let response = error
            .downcast_ref::<proximadb_catalog::iceberg_rest_service::IcebergErrorResponse>()
            .expect("namespace misses must carry a typed REST error into the HTTP handler");
        assert_eq!(response.error.code, 404);
        assert_eq!(response.error.error_type, "NoSuchNamespaceException");
    }
    let table_error = svc
        .load_table("tenant", vec!["finance".into()], "missing".into())
        .await
        .unwrap_err();
    let table_wire = table_error
        .downcast_ref::<proximadb_catalog::iceberg_rest_service::IcebergErrorResponse>()
        .unwrap();
    assert_eq!(table_wire.error.code, 404);
    assert_eq!(table_wire.error.error_type, "NoSuchTableException");
}

#[tokio::test]
async fn rest_commit_refuses_instead_of_acknowledging_an_inert_update() {
    use proximadb_catalog::{
        CatalogPhysicalFormat, CatalogStorageLayout, ICEBERG_METADATA_VERSION_PROPERTY,
    };
    use proximadb_iceberg_engine::iceberg::{FormatVersion, IcebergField};

    // Seed a durable head. Inline metadata for an unpublished native table
    // derives its snapshot ID from the clock on each load.
    let dir = tempfile::tempdir().unwrap();
    let root = format!("file://{}", dir.path().display());
    let table_root = format!("{root}/warehouse/tenant/ns/events");
    let engine = IcebergObjectStoreBridge::from_url(&root).unwrap();
    engine
        .publish_iceberg_snapshot(
            &BridgeObjectPath::from("warehouse/tenant/ns/events/data"),
            "warehouse/tenant/ns/events/metadata",
            "c3e9232c-5320-475b-83e9-232c5320c75b",
            &table_root,
            &[IcebergField {
                id: 1,
                name: "value".into(),
                type_name: "string".into(),
                required: false,
            }],
            41,
            1_700_000_000_041,
            FormatVersion::V2,
        )
        .await
        .unwrap();
    let manager = Arc::new(CatalogManager::new());
    let catalog = manager
        .create_native_catalog("native", dir.path().to_str().unwrap())
        .await
        .unwrap();
    let namespace = vec!["tenant".to_string(), "ns".to_string()];
    catalog
        .create_namespace(&namespace, Default::default())
        .await
        .unwrap();
    let table = TableIdentifier::new(namespace, "events".to_string());
    let mut layout = CatalogStorageLayout::projection_publication(
        "parquet-snapshot",
        CatalogPhysicalFormat::Parquet,
        format!("{table_root}/data"),
    );
    layout
        .properties
        .insert(ICEBERG_METADATA_VERSION_PROPERTY.into(), "0".into());
    catalog
        .create_table(
            &table,
            CatalogTableSchema::new("events")
                .with_column(CatalogColumn::new(1, "value", ProximaType::String))
                .with_storage_layout(layout),
        )
        .await
        .unwrap();
    let svc = IcebergRestService::new(
        manager,
        "wh",
        "grpc://localhost:5680",
        "http://localhost:5678/iceberg/v1",
    );
    let client_namespace = vec!["ns".to_string()];
    let previous = svc
        .load_table("tenant", client_namespace.clone(), "events".into())
        .await
        .unwrap();
    assert_eq!(previous.metadata.current_snapshot_id, Some(41));

    let error = svc
        .commit_table("tenant", client_namespace.clone(), "events".into())
        .await
        .unwrap_err();
    assert!(error.to_string().starts_with("Bad request:"));
    let after = svc
        .load_table("tenant", client_namespace, "events".into())
        .await
        .unwrap();
    assert_eq!(after.metadata_location, previous.metadata_location);
    assert_eq!(
        after.metadata.current_snapshot_id,
        previous.metadata.current_snapshot_id
    );
    assert!(!after.metadata.properties.contains_key("control"));
    assert!(
        !catalog
            .get_table(&table)
            .await
            .unwrap()
            .properties
            .contains_key("control")
    );
}

#[tokio::test]
async fn rest_staged_create_refuses_without_leaking_a_visible_table() {
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(CatalogManager::new());
    let catalog = manager
        .create_native_catalog("native", dir.path().to_str().unwrap())
        .await
        .unwrap();
    let namespace = vec!["tenant".to_string(), "ns".to_string()];
    catalog
        .create_namespace(&namespace, Default::default())
        .await
        .unwrap();
    let svc = IcebergRestService::new(
        manager,
        "wh",
        "grpc://localhost:5680",
        "http://localhost:5678/iceberg/v1",
    );
    let request: IcebergCreateTableRequest = serde_json::from_value(serde_json::json!({
        "name": "events", "stage-create": true,
        "schema": {"type": "struct", "schema-id": 0,
                   "fields": [{"id": 1, "name": "value", "required": true, "type": "long"}]}
    }))
    .unwrap();
    let client_namespace = vec!["ns".to_string()];
    let result = svc
        .create_table("tenant", client_namespace.clone(), request.clone())
        .await;
    assert!(
        result.is_err(),
        "staged create was not isolated: {result:?}"
    );
    assert!(result.unwrap_err().to_string().starts_with("Bad request:"));
    let table = TableIdentifier::new(namespace, "events".to_string());
    assert!(!catalog.table_exists(&table).await.unwrap());
    for (option, value) in [
        (
            "location",
            serde_json::json!("file:///explicit/warehouse/events"),
        ),
        (
            "partition-spec",
            serde_json::json!({"spec-id": 0, "fields": [
                {"field-id": 1001, "source-id": 1, "name": "bucket", "transform": "bucket[16]"}
            ]}),
        ),
        (
            "write-order",
            serde_json::json!({"order-id": 1, "fields": [
                {"source-id": 1, "transform": "identity", "direction": "asc", "null-order": "nulls-first"}
            ]}),
        ),
    ] {
        let mut body = serde_json::to_value(&request).unwrap();
        body["stage-create"] = false.into();
        body[option] = value;
        let request = serde_json::from_value(body).unwrap();
        let result = svc
            .create_table("tenant", client_namespace.clone(), request)
            .await;
        assert!(
            result.unwrap_err().to_string().starts_with("Bad request:"),
            "{option}"
        );
        assert!(!catalog.table_exists(&table).await.unwrap());
    }
    let mut defaults = serde_json::to_value(&request).unwrap();
    defaults["stage-create"] = false.into();
    defaults["partition-spec"] = serde_json::json!({"spec-id": 0, "fields": []});
    defaults["write-order"] = serde_json::json!({"order-id": 0, "fields": []});
    let defaults = serde_json::from_value(defaults).unwrap();
    let created = svc
        .create_table("tenant", client_namespace.clone(), defaults)
        .await
        .unwrap();
    assert!(created.metadata.partition_specs[0].fields.is_empty());
    let loaded = svc
        .load_table("tenant", client_namespace, "events".into())
        .await
        .unwrap();
    assert!(loaded.metadata.partition_specs[0].fields.is_empty());
    assert!(catalog.table_exists(&table).await.unwrap());
}

#[tokio::test]
async fn ensure_table_metadata_materializes_history_from_manifest_log() {
    // In-memory warehouse with three committed (empty) data-manifest versions: 0,1,2.
    let bridge = IcebergObjectStoreBridge::from_url("memory://").expect("memory bridge");
    let base = "warehouse_tables/events";
    let manifest_prefix = format!("{base}/_manifests");
    let data_prefix = BridgeObjectPath::from(format!("{base}/data"));
    let mut parent = None;
    for _ in 0..3 {
        match bridge
            .publish_snapshot(&data_prefix, &manifest_prefix, parent)
            .await
            .expect("seed manifest")
        {
            CommitOutcome::Committed(v) => parent = Some(v),
            other => panic!("unexpected seed outcome: {other:?}"),
        }
    }

    let svc = IcebergRestService::new(
        Arc::new(CatalogManager::new()),
        "wh",
        "grpc://localhost:5680",
        "http://localhost:5678/iceberg/v1",
    )
    .with_object_store_bridge(Arc::new(bridge));

    let mut schema = CatalogTableSchema::new("events")
        .with_column(CatalogColumn::new(1, "id", ProximaType::String))
        .with_primary_key(vec!["id".to_string()]);
    schema.location = Some(base.to_string());
    let id = TableIdentifier::new(vec!["default".to_string()], "events".to_string());

    let (md, location) = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect("ensure");

    // History reflects the manifest log: 3 parent-chained snapshots.
    assert_eq!(md.snapshots.len(), 3);
    assert_eq!(md.snapshots[0].parent_snapshot_id, None);
    assert_eq!(
        md.snapshots[2].parent_snapshot_id,
        Some(md.snapshots[1].snapshot_id)
    );
    assert_eq!(md.snapshots[2].sequence_number, 3);
    assert_eq!(md.current_snapshot_id, Some(md.snapshots[2].snapshot_id));
    assert_eq!(
        md.refs.get("main").expect("main ref").snapshot_id,
        md.snapshots[2].snapshot_id
    );
    assert!(
        location.ends_with(".metadata.json"),
        "location = {location}"
    );

    // Idempotent: a second materialization sees the persisted metadata is current and
    // returns the same history (no runaway metadata versions on repeated reads).
    let (md2, _) = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect("ensure 2");
    assert_eq!(md2.snapshots.len(), 3);
    assert_eq!(md2.current_snapshot_id, md.current_snapshot_id);

    // Another table recorded at the same location is served its own metadata,
    // never the first table's.
    let mut other_schema = CatalogTableSchema::new("other")
        .with_column(CatalogColumn::new(1, "id", ProximaType::String))
        .with_primary_key(vec!["id".to_string()]);
    other_schema.location = Some(base.to_string());
    let other_id = TableIdentifier::new(vec!["default".to_string()], "other".to_string());
    let (other_md, other_location) = svc
        .ensure_table_metadata(&other_id, &other_schema)
        .await
        .expect("ensure other");
    assert_ne!(other_md.table_uuid, md.table_uuid);
    assert!(
        other_location.contains("/tables/other/"),
        "{other_location}"
    );
    let (again, _) = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect("ensure 3");
    assert_eq!(again.table_uuid, md.table_uuid);
}

/// ADR-097 D3: a table whose published Parquet layout was written by the Iceberg
/// engine (MATERIALIZE) is served from the engine's own `metadata.json`, verbatim,
/// with an absolute `metadata-location` — not from the synthesized `_manifests`
/// tree, whose manifest-list URLs do not resolve.
#[tokio::test]
async fn load_table_serves_engine_published_metadata_verbatim() {
    use proximadb_catalog::{
        CatalogAuthorityMode, CatalogPhysicalFormat, CatalogStorageLayout,
        ICEBERG_METADATA_VERSION_PROPERTY,
    };
    use proximadb_iceberg_engine::iceberg::{FormatVersion, IcebergField};

    let dir = tempfile::tempdir().expect("tempdir");
    let root = format!("file://{}", dir.path().display());
    let table_root = format!("{root}/t/ns/events");
    let engine = IcebergObjectStoreBridge::from_url(&root).expect("bridge");
    let fields = vec![IcebergField {
        id: 1,
        name: "id".into(),
        type_name: "string".into(),
        required: false,
    }];
    for snapshot_id in [41, 42] {
        engine
            .publish_iceberg_snapshot(
                &BridgeObjectPath::from("t/ns/events/data"),
                "t/ns/events/metadata",
                "uuid-events",
                &table_root,
                &fields,
                snapshot_id,
                1_700_000_000_000 + snapshot_id,
                FormatVersion::V2,
            )
            .await
            .expect("publish");
    }

    let svc = IcebergRestService::new(
        Arc::new(CatalogManager::new()),
        "wh",
        "grpc://localhost:5680",
        "http://localhost:5678/iceberg/v1",
    );
    let mut schema = CatalogTableSchema::new("events").with_column(CatalogColumn::new(
        1,
        "id",
        ProximaType::String,
    ));
    schema.storage_layouts = vec![CatalogStorageLayout {
        name: "parquet-snapshot".to_string(),
        authority: CatalogAuthorityMode::ProjectionPublication,
        physical_format: CatalogPhysicalFormat::Parquet,
        location: Some(format!("{table_root}/data")),
        properties: [(
            ICEBERG_METADATA_VERSION_PROPERTY.to_string(),
            "0".to_string(),
        )]
        .into(),
        ..Default::default()
    }];
    let id = TableIdentifier::new(vec!["default".to_string()], "events".to_string());

    let declared_projection = CatalogStorageLayout {
        name: "open_table".to_string(),
        authority: CatalogAuthorityMode::ProjectionPublication,
        physical_format: CatalogPhysicalFormat::Parquet,
        location: Some("proximadb://events/publications/open_table".to_string()),
        ..Default::default()
    };
    let mut unmaterialized = schema.clone();
    unmaterialized.storage_layouts = vec![declared_projection.clone()];
    let (_, empty_location) = svc
        .ensure_table_metadata(&id, &unmaterialized)
        .await
        .expect("a declared projection can exist before MATERIALIZE");
    assert!(empty_location.ends_with("/tables/events/metadata/v1.metadata.json"));
    schema.storage_layouts.push(declared_projection);

    let (md, location) = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect("ensure");
    assert_eq!(
        location,
        engine.metadata_file_uri("t/ns/events/metadata", 1),
        "metadata-location is the engine's latest metadata file"
    );
    assert_eq!(md.location, table_root);
    assert_eq!(md.current_snapshot_id, Some(42));
    assert_eq!(md.snapshots.len(), 1);
    assert_eq!(md.snapshots[0].parent_snapshot_id, Some(41));
    assert!(
        md.snapshots[0].manifest_list.starts_with(&table_root),
        "manifest list is an absolute URI under the table: {}",
        md.snapshots[0].manifest_list
    );
    assert_eq!(
        md.extra.get("last-sequence-number"),
        Some(&serde_json::json!(2)),
        "spec-required fields the REST struct does not model survive"
    );
    assert!(
        md.properties.contains_key("schema.name-mapping.default"),
        "name mapping is served for field-id-less Parquet"
    );

    let mut legacy = schema.clone();
    legacy.storage_layouts[0]
        .properties
        .remove(ICEBERG_METADATA_VERSION_PROPERTY);
    let (legacy_md, legacy_location) = svc
        .ensure_table_metadata(&id, &legacy)
        .await
        .expect("a legacy layout can have a published Iceberg head");
    assert_eq!(legacy_md.current_snapshot_id, Some(42));
    assert_eq!(legacy_location, location);

    // Serialized response round-trips the engine document (no fields dropped).
    let served = serde_json::to_value(&md).unwrap();
    let written: serde_json::Value = serde_json::from_slice(
        &engine
            .read_table_metadata("t/ns/events/metadata", 1)
            .await
            .unwrap(),
    )
    .unwrap();
    for key in written.as_object().unwrap().keys() {
        assert!(served.get(key).is_some(), "served metadata lost `{key}`");
    }

    // A corrupt head must surface an error even when the previous generation
    // is still retained. A synthetic snapshot could hide the published rows.
    let head_path = location
        .strip_prefix("file://")
        .expect("local metadata URI");
    let mut missing_snapshot = written.clone();
    missing_snapshot["snapshots"] = serde_json::json!([]);
    tokio::fs::write(head_path, serde_json::to_vec(&missing_snapshot).unwrap())
        .await
        .expect("remove the current snapshot descriptor");
    let error = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect_err("a decodable head without the current snapshot must refuse the REST read");
    assert!(error.to_string().contains("exactly one descriptor"));

    tokio::fs::write(head_path, b"invalid Iceberg metadata")
        .await
        .expect("corrupt the newest version");
    let error = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect_err("a corrupt publication must refuse the REST read");
    assert!(
        error
            .to_string()
            .contains("decoding published Iceberg metadata")
    );

    // A failed LIST or deleted tip can leave an older valid generation
    // visible. The layout's acknowledgement must prevent a rewind.
    schema.storage_layouts[0].properties.insert(
        ICEBERG_METADATA_VERSION_PROPERTY.to_string(),
        "1".to_string(),
    );
    tokio::fs::remove_file(head_path)
        .await
        .expect("remove published head");
    let error = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect_err("an older archive cannot replace the acknowledged head");
    assert!(
        error
            .to_string()
            .contains("below the acknowledged generation")
    );

    let empty_root = dir.path().join("empty");
    tokio::fs::create_dir(&empty_root)
        .await
        .expect("empty table root");
    schema.storage_layouts[0].location = Some(format!("file://{}/data", empty_root.display()));
    let error = svc
        .ensure_table_metadata(&id, &schema)
        .await
        .expect_err("an unresolvable publication must refuse the REST read");
    assert!(error.to_string().contains("no committed metadata"));

    legacy.storage_layouts[0].location = schema.storage_layouts[0].location.clone();
    let (_, legacy_location) = svc
        .ensure_table_metadata(&id, &legacy)
        .await
        .expect("a legacy Parquet layout can exist without an Iceberg head");
    assert_eq!(legacy_location, empty_location);
}

#[test]
fn damaged_metadata_is_an_internal_error() {
    use proximadb_catalog::iceberg_rest_service::IcebergErrorResponse;

    let body = serde_json::to_value(IcebergErrorResponse::internal("damaged metadata")).unwrap();
    assert_eq!(body["error"]["code"], 500);
    assert_eq!(body["error"]["type"], "InternalServerError");
}
