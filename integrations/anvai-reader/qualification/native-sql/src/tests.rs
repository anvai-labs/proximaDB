use super::local_input::{Pin, field_type};
use arrow_schema::DataType;
use serde_json::json;

#[test]
fn server_decode_batch_rows_are_bounded_and_default_when_unset() {
    assert_eq!(super::parse_batch_rows(None).unwrap().get(), 1024);
    assert_eq!(
        super::parse_batch_rows(Some("131072")).unwrap().get(),
        131072
    );
    for invalid in [
        "",
        "0",
        "1023",
        "131073",
        "128K",
        "-1",
        "18446744073709551616",
    ] {
        assert!(super::parse_batch_rows(Some(invalid)).is_err());
    }
}

#[test]
fn numeric_widths_and_invalid_fields() {
    assert_eq!(
        field_type("decimal(7, 2)").unwrap(),
        DataType::Decimal128(7, 2)
    );
    for ty in [
        "decimal(0,0)",
        "decimal(2,3)",
        "decimal(39,5)",
        "decimal(8,2",
        "int8",
        "float",
    ] {
        assert!(field_type(ty).is_err(), "{ty}");
    }
}

#[test]
fn enrollment_is_for_one_local_snapshot_and_one_field_namespace() {
    let base = json!({
        "root":"/tmp/facts","published_root":"file:///tmp/facts",
        "metadata_uri":"file:///tmp/facts/metadata/m.json","metadata_sha256":"a".repeat(64),
        "table_uuid":"00000000-0000-0000-0000-000000000001",
        "snapshot_id":"55","schema_id":0,"rows":14,"files":1,
        "fields":[{"id":1,"name":"d","type":"date","required":false}]
    });
    let schema = |v| serde_json::from_value::<Pin>(v).unwrap().schema();
    let valid = schema(base.clone()).unwrap();
    assert_eq!(valid.field(0).metadata()["PARQUET:field_id"], "1");
    assert!(valid.field(0).is_nullable());
    for (key, value) in [
        ("metadata_uri", json!("file:///tmp/facts2/metadata/m.json")),
        (
            "metadata_uri",
            json!("file:///tmp/facts/metadata/../m.json"),
        ),
        ("metadata_uri", json!("s3://example/facts/metadata/m.json")),
        ("published_root", json!("file:///tmp/different")),
        ("metadata_sha256", json!("a")),
        ("snapshot_id", json!("")),
        ("fields", json!([])),
        ("fields", json!([base["fields"][0], base["fields"][0]])),
    ] {
        let mut pin = base.clone();
        pin[key] = value;
        assert!(schema(pin).is_err(), "{key}");
    }
}

#[test]
fn garage_enrollment_checks_the_frozen_publication_before_creating_a_meter() {
    use sha2::{Digest, Sha256};
    use std::{
        fs::write,
        sync::{Arc, atomic::AtomicBool},
    };

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path();
    let fixture = path.join("layout.json");
    let client = path.join("client.json");
    let args = path.join("inputs.json");
    let report = path.join("report");
    let publication = json!({
        "table_uuid": "00000000-0000-0000-0000-000000000001",
        "root": "s3://published-inventory/scale-1a",
        "metadata": "s3://published-inventory/scale-1a/metadata/table.metadata.json",
        "storage_endpoint": "http://127.0.0.1:10000", "files": 1,
        "data_validators": {"s3://published-inventory/scale-1a/data/000000.parquet": format!("\"{}\"", "a".repeat(32))},
        "rows": 5, "field": 10, "layouts": [{"pin": 1, "list_sha256": "a".repeat(64)}]
    })
    .to_string();
    let freeze = |input: &str| {
        write(&fixture, input).unwrap();
        let fixture_sha256 = format!("{:x}", Sha256::digest(input.as_bytes()));
        write(
            &args,
            json!({"fixture":fixture,"fixture_sha256":fixture_sha256,"client":client,
        "pin":1,"inventory":true,"ranges":false})
            .to_string(),
        )
        .unwrap();
    };
    let open = || {
        super::garage_input::load(
            &args,
            &report,
            super::Grant {
                live: Arc::new(AtomicBool::new(true)),
                peer: None,
            },
            None,
        )
    };
    let endpoint = |port: &str| {
        write(
            &client,
            json!({"endpoint":port,"key":"","secret":""}).to_string(),
        )
        .unwrap();
    };
    endpoint("http://127.0.0.1:10000");
    let key = "s3://published-inventory/scale-1a/data/000000.parquet";
    let mut many: serde_json::Value = serde_json::from_str(&publication).unwrap();
    let tags = many["data_validators"].as_object_mut().unwrap();
    let tag = tags[key].clone();
    for i in 1..257 {
        tags.insert(key.replace("000000", &format!("{i:06}")), tag.clone());
    }
    many["files"] = json!(257);
    assert!(many.to_string().len() < 64 << 10);
    for malformed in [
        publication.replace("000000.parquet", "000001.parquet"),
        publication.replace("\"files\":1", "\"files\":2"),
        publication.replace("data_validators", "missing"),
        publication.replace(key, &format!(r#"{key}":"duplicate","{key}"#)),
        many.to_string(),
        format!("{}{}", publication, " ".repeat(64 << 10)),
    ] {
        assert_ne!(publication, malformed);
        freeze(&malformed);
        assert!(
            open().is_err(),
            "accepted malformed or unbounded publication"
        );
    }
    freeze(&publication);
    write(&fixture, format!("{publication} ")).unwrap();
    assert!(open().is_err());
    write(&fixture, publication).unwrap();
    endpoint("http://example.invalid:10000");
    assert!(open().is_err());
    endpoint("http://127.0.0.1:10001");
    assert!(open().is_err(), "proof must not follow endpoint changes");
    assert!(!path.join("meters.jsonl").exists());
    endpoint("http://127.0.0.1:10000");
    assert!(open().unwrap().contains_key("sales"));
    assert_eq!(
        std::fs::metadata(path.join("meters.jsonl")).unwrap().len(),
        0
    );
    // Exactly 256 distinct keys and 64 KiB still fit. Only JSON whitespace
    // is used for padding so the decoded evidence stays below its own cap.
    many["data_validators"]
        .as_object_mut()
        .unwrap()
        .remove(&key.replace("000000", "000256"));
    many["files"] = json!(256);
    let mut boundary = many.to_string();
    boundary.push_str(&" ".repeat((64 << 10) - boundary.len()));
    freeze(&boundary);
    let boundary_report = path.join("limit");
    std::fs::create_dir(&boundary_report).unwrap();
    assert!(
        super::garage_input::load(
            &args,
            &boundary_report.join("report"),
            super::Grant {
                live: Arc::new(AtomicBool::new(true)),
                peer: None
            },
            None
        )
        .is_ok()
    );
}

#[test]
fn peer_requires_an_explicit_live_grant_and_cannot_resume_after_global_toggle() {
    use super::Grant;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let live = Arc::new(AtomicBool::new(true));
    let mut grant = Grant {
        live: live.clone(),
        peer: None,
    };
    assert!(!grant.allows("reader_peer"));
    assert!(grant.allows("postgres"));
    let peer = Arc::new(AtomicBool::new(true));
    grant.peer = Some(peer.clone());
    assert!(grant.allows("reader_peer"));
    assert!(!grant.allows("other"));
    live.store(false, Ordering::Release);
    assert!(!grant.allows("reader_peer"));
    assert!(!grant.allows("postgres"));
    peer.store(false, Ordering::Release);
    live.store(true, Ordering::Release);
    assert!(!grant.allows("reader_peer"));
    assert!(grant.allows("postgres"));
}

#[test]
fn already_captured_limits_observe_peer_revocation_independently() {
    use super::{Grant, Lab, OwnedPortIdentity, PublishedHost};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let peer = Arc::new(AtomicBool::new(true));
    let host = Lab {
        flight_queries: Default::default(),
        journal: None,
        inputs: Default::default(),
        grant: Grant {
            live: Arc::new(AtomicBool::new(true)),
            peer: Some(peer.clone()),
        },
        report: Mutex::new(tempfile::tempfile().unwrap()),
        report_failed: AtomicBool::new(false),
    };
    let limits = |name: &str| {
        host.limits(&OwnedPortIdentity {
            tenant_id: Some("default".into()),
            subject: Some(name.into()),
            ..Default::default()
        })
    };
    let primary = limits("postgres");
    let second = limits("reader_peer");
    assert!(!(primary.cancelled)());
    assert!(!(second.cancelled)());
    peer.store(false, Ordering::Release);
    assert!((second.cancelled)());
    assert!(!(primary.cancelled)());
    host.grant.live.store(false, Ordering::Release);
    assert!((primary.cancelled)());
}

#[test]
fn read_settings_are_independent_and_fail_closed() {
    use super::{ReadSettings, ReadWindowGrowth::*};
    let current = ReadSettings::parse(None, None).unwrap();
    assert_eq!(current.rows.get(), 1024);
    assert_eq!(current.growth, None);
    for (name, mode) in [
        ("off", Off),
        ("on", On),
        ("auto", Auto),
        ("budgeted", Budgeted),
        ("bulk", Bulk),
    ] {
        let parsed = ReadSettings::parse(Some("8192"), Some(name)).unwrap();
        assert_eq!(parsed.rows.get(), 8192);
        assert_eq!(parsed.growth, Some(mode));
    }
    for invalid in ["", "true", "On", "unbounded", "budgeted "] {
        assert!(ReadSettings::parse(None, Some(invalid)).is_err());
    }
    assert!(ReadSettings::parse(Some("1"), Some("off")).is_err());
}

#[test]
fn local_flight_requires_a_named_read_and_keeps_the_live_grant() {
    use super::{Grant, Lab, OwnedPortIdentity, PublishedHost};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    let mut host = Lab {
        flight_queries: Default::default(),
        journal: None,
        inputs: Default::default(),
        grant: Grant {
            live: Arc::new(AtomicBool::new(true)),
            peer: None,
        },
        report: Mutex::new(tempfile::tempfile().unwrap()),
        report_failed: AtomicBool::new(false),
    };
    let mut caller = OwnedPortIdentity {
        tenant_id: Some("default".into()),
        ..Default::default()
    };
    assert!(host.flight_read(&caller, "rows").is_none());
    host.flight_queries
        .insert("rows".into(), "SELECT id FROM sample".into());
    let read = host.flight_read(&caller, "rows").unwrap();
    assert_eq!(read.sql, "SELECT id FROM sample");
    assert!(!(read.limits.cancelled)());
    caller.subject = Some("postgres".into());
    assert!(host.flight_read(&caller, "rows").is_none());
    caller.subject = None;
    caller.tenant_id = Some("other".into());
    assert!(host.flight_read(&caller, "rows").is_none());
    caller.tenant_id = Some("default".into());
    host.grant.live.store(false, Ordering::Release);
    assert!((read.limits.cancelled)());
    assert!(host.flight_read(&caller, "rows").is_none());
}
