//! Live object-store contracts run by the Azure emulator CI lanes.
//! Nextest gives each fixture its own process for environment and cache state.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use proximadb::observability::io_trace::instrument_with_stable_tenant;
use proximadb::services::record_spill::SPILL_MAX_RESIDENT_ENV;
use proximadb::services::spill_placement::{
    PLACEMENT_MARKER, SpillPlacementRefused, SpillPlacementSettings, SpillTarget,
    canonical_spill_url, resolve_spill_target_with_settings,
};
use proximadb::services::{DirectWalTableRecordStore, MemoryTableWalAppender, TableRecordStore};
use proximadb::storage::engines::sst::core::set_warm_tier_caches;
use proximadb::storage::engines::sst::segment_format::SegmentInvariantsCache;
use proximadb::storage::engines::sst::survivor_range_cache::SurvivorRangeCache;
use proximadb::storage::engines::sst::warming::emit_warm_manifests;
use proximadb::storage::persistence::filesystem::{
    FilesystemFactory, check_missing_object_contract,
};
use proximadb::storage::tenant::context::TenantContext;
use proximadb::storage::trait_components::path_resolver::DrPathBuilder;
#[cfg(feature = "abac-policy")]
use proximadb_abac::{ReadContext, SystemReadReason};
use proximadb_cache::CacheKind;
use proximadb_catalog::CatalogTableSchema;
use proximadb_records::ProximaRecord;
use proximadb_storage_common::{CanonicalOperation, CanonicalWalEntry};
use proximadb_storage_filesystem_types::FileOptions;

fn emulator_prefix(test_path: &str) -> Result<String> {
    let base = std::env::var("PROXIMADB_OBJECT_STORE_URL")?;
    let run = uuid::Uuid::new_v4().simple();
    Ok(format!("{}/{test_path}/{run}", base.trim_end_matches('/')))
}

#[tokio::test]
#[ignore = "requires a cloud object-store endpoint (PROXIMADB_WARM_TEST_BASE or PROXIMADB_OBJECT_STORE_URL)"]
async fn warm_manifest_round_trips_on_object_store() -> Result<()> {
    let base = match std::env::var("PROXIMADB_WARM_TEST_BASE") {
        Ok(base) => base,
        Err(_) => emulator_prefix("warm-manifest-rt")?,
    };
    let factory = Arc::new(FilesystemFactory::create_default().await?);
    let cache = Arc::new(SurvivorRangeCache::new(1024 * 1024));
    instrument_with_stable_tenant(
        Some("tenant-a".to_owned()),
        Some(7),
        "azure.warm_manifest_contract",
        cache.get_or_fetch(CacheKind::QuantizedCodes, "seg1.pax", 128, 4096, || async {
            Ok(vec![0; 4096])
        }),
    )
    .await?;
    let scopes = cache.warm_set(1);
    let [(scope, _)] = scopes.as_slice() else {
        return Err(anyhow!("expected exactly one warm manifest scope"));
    };
    assert_eq!(scope, "7", "warm manifest must be tenant-scoped");
    set_warm_tier_caches(Arc::new(SegmentInvariantsCache::new(1024 * 1024)), cache);
    assert_eq!(emit_warm_manifests(&factory, &base).await, 1);

    let tenant = DrPathBuilder::build_tenant_system(None, "7")
        .map_err(|error| anyhow!("warm manifest scope: {error}"))?;
    let url = format!(
        "{}/{}warm_cache.json",
        base.trim_end_matches('/'),
        tenant.cache_subprefix()
    );
    let manifest: serde_json::Value = serde_json::from_slice(&factory.read(&url).await?)?;
    assert_eq!(manifest["version"], 1);
    assert!(
        manifest["created_unix"].as_i64().is_some(),
        "manifest age requires an integer timestamp"
    );
    assert_eq!(
        manifest["entries"],
        serde_json::json!([{ "k": 0, "p": "seg1.pax", "o": 128, "l": 4096 }])
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires an object-store emulator (PROXIMADB_OBJECT_STORE_URL)"]
async fn a_missing_object_is_not_found_on_object_store() -> Result<()> {
    let key = format!("{}/never-written.json", emulator_prefix("missing-object")?);
    let factory = FilesystemFactory::create_default().await?;
    let filesystem = factory.get_filesystem(&key)?;
    check_missing_object_contract(filesystem.as_ref(), &key)
        .await
        .map_err(anyhow::Error::msg)
}

#[tokio::test]
#[ignore = "requires an object-store emulator (PROXIMADB_OBJECT_STORE_URL)"]
async fn spill_segments_round_trip_on_object_store() -> Result<()> {
    assert_eq!(
        std::env::var(SPILL_MAX_RESIDENT_ENV).as_deref(),
        Ok("4"),
        "the Azure runner must configure a four-row spill threshold"
    );
    let url = emulator_prefix("spill-round-trip")?;
    let factory = FilesystemFactory::create_default().await?;
    let filesystem = factory.get_filesystem(&url)?;
    let target = || SpillTarget::Object {
        url: url.clone(),
        filesystem: filesystem.clone(),
    };
    let schema = CatalogTableSchema::new("orders").with_object_id(42);
    let tenant = TenantContext::for_tenant_id("tenant-a");
    let snapshot = |store: DirectWalTableRecordStore| {
        let (schema, tenant) = (schema.clone(), tenant.clone());
        async move {
            store
                .layer_a_snapshot(
                    &schema,
                    Some(&tenant),
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "azure spill contract"),
                )
                .await?
                .ok_or_else(|| anyhow!("spill store did not return a snapshot"))
        }
    };
    let first = DirectWalTableRecordStore::open_for_server_at(
        Arc::new(MemoryTableWalAppender::new()),
        target(),
    )
    .await?;
    first
        .replay_wal_entries((0..6_u64).map(|index| {
            CanonicalWalEntry::new(
                index + 1,
                CanonicalOperation::RecordUpsert {
                    collection_id: "42".to_owned(),
                    record: Box::new(ProximaRecord {
                        oid: format!("r{index}"),
                        variation_id: Some("42".to_owned()),
                        ..Default::default()
                    }),
                    projections: Vec::new(),
                },
                Some("tenant-a".to_owned()),
            )
        }))
        .await?;
    let written = snapshot(first).await?.view.segments.clone();
    assert!(!written.is_empty(), "rows past the threshold must spill");
    let prefix = format!("{url}/tenant-a/42/");
    assert!(
        written.iter().all(|path| path.starts_with(&prefix)),
        "segments under {prefix}: {written:?}"
    );
    let later = DirectWalTableRecordStore::open_for_server_at(
        Arc::new(MemoryTableWalAppender::new()),
        target(),
    )
    .await?;
    let reopened = snapshot(later).await?;
    assert_eq!(
        reopened.view.segments, written,
        "discovery lists the derived prefix"
    );
    assert!(reopened.view.resident.is_empty());
    Ok(())
}

#[tokio::test]
#[ignore = "requires an object-store emulator (PROXIMADB_OBJECT_STORE_URL)"]
async fn placement_is_claimed_and_fenced_on_object_store() -> Result<()> {
    let url = canonical_spill_url(&emulator_prefix("spill-placement")?)?;
    let settings = SpillPlacementSettings {
        url: Some(&url),
        spill_on: true,
        adopt: false,
    };
    let factory = FilesystemFactory::create_default().await?;
    let data = tempfile::tempdir()?;
    let dir = data.path().join("pgwire");
    let target = resolve_spill_target_with_settings(&dir, &factory, false, settings).await?;
    assert!(!target.has_state().await?, "the owner marker is not state");
    resolve_spill_target_with_settings(&dir, &factory, true, settings).await?;
    let marker: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(PLACEMENT_MARKER))?)?;
    assert_eq!(marker["epoch"], 2);
    assert_eq!(marker["placement"], url);
    assert!(
        marker["instance"]
            .as_str()
            .is_some_and(|value| !value.is_empty())
    );
    assert!(marker["pending"].is_null());
    let SpillTarget::Object { filesystem, .. } = &target else {
        return Err(anyhow!("expected an object spill target"));
    };
    filesystem
        .write(
            &format!("{url}/t/c/spill-1.parquet"),
            b"x",
            Some(FileOptions {
                create_dirs: true,
                ..Default::default()
            }),
        )
        .await?;
    assert!(target.has_state().await?);

    let other = tempfile::tempdir()?;
    let other_dir = other.path().join("pgwire");
    let error = resolve_spill_target_with_settings(&other_dir, &factory, false, settings)
        .await
        .err()
        .ok_or_else(|| anyhow!("another data directory must be refused"))?;
    assert!(error.is::<SpillPlacementRefused>(), "{error:#}");
    assert!(
        format!("{error:#}").contains("belongs to another data directory"),
        "{error:#}"
    );
    let nested = format!("{url}/t");
    let nested_settings = SpillPlacementSettings {
        url: Some(&nested),
        ..settings
    };
    let error = resolve_spill_target_with_settings(&other_dir, &factory, false, nested_settings)
        .await
        .err()
        .ok_or_else(|| anyhow!("a nested object prefix must be refused"))?;
    assert!(error.is::<SpillPlacementRefused>(), "{error:#}");
    assert!(format!("{error:#}").contains("must not nest"), "{error:#}");
    Ok(())
}

/// The production cold graph store must put a Cool-tier record and read its
/// canonical payload back through the Azure Blob API.
#[cfg(feature = "azure")]
#[tokio::test]
#[ignore = "requires the Azure Blob emulator declared by the cloud QA lane"]
async fn cold_graph_record_store_round_trips_on_real_azure() -> Result<()> {
    use proximadb::graph::ColdGraphRecordStore;
    use proximadb_object_store::{ObjectBackendKind, ProximaObjectStore};
    use proximadb_records::{RecordKey, RecordStore};
    use proximadb_storage_filesystem_types::ObjectAccessTier;

    assert_eq!(
        std::env::var("AZURE_STORAGE_USE_EMULATOR").as_deref(),
        Ok("true"),
        "the cold-graph QA contract requires Azurite"
    );
    let url = "az://proximadb-test";
    let azure = ProximaObjectStore::from_url(url)?;
    assert_eq!(azure.backend(), ObjectBackendKind::Azure);
    let store = ColdGraphRecordStore::from_storage_root(url, ObjectAccessTier::Cool)?;
    let oid = format!("graph/azure_e2e/node/{}", uuid::Uuid::new_v4().simple());
    let key = RecordKey::new(&oid);
    store
        .upsert_record(ProximaRecord {
            oid: oid.clone(),
            tenant_id: "tenantA".to_owned(),
            ..ProximaRecord::default()
        })
        .await?;
    // Verify the production writer persisted bytes to Azure independently
    // of its own get path.
    let object = azure.head(&ColdGraphRecordStore::key_for(&oid)).await?;
    assert!(object.size > 0);
    let record = store
        .get_record(&key)
        .await?
        .ok_or_else(|| anyhow!("Cool-tier graph record did not round-trip through Azurite"))?;
    assert_eq!(record.oid, oid);
    assert_eq!(record.tenant_id, "tenantA");
    assert!(store.delete_record(&key).await?);
    assert!(store.get_record(&key).await?.is_none());
    Ok(())
}
