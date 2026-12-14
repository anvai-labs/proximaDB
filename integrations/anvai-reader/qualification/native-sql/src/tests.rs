use super::local_input::{Pin, field_type};
use arrow_schema::DataType;
use serde_json::json;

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
        "rows": 5, "field": 10, "layouts": [{"pin": 1, "list_sha256": "a".repeat(64)}]
    })
    .to_string();
    let fixture_sha256 = format!("{:x}", Sha256::digest(publication.as_bytes()));
    write(
        &args,
        json!({"fixture":fixture,"fixture_sha256":fixture_sha256,"client":client,
        "pin":1,"inventory":true,"ranges":false})
        .to_string(),
    )
    .unwrap();
    let open = || super::garage_input::load(&args, &report, Arc::new(AtomicBool::new(true)));
    let endpoint = |port: &str| {
        write(
            &client,
            json!({"endpoint":port,"key":"","secret":""}).to_string(),
        )
        .unwrap();
    };
    endpoint("http://127.0.0.1:10000");
    write(&fixture, format!("{publication} ")).unwrap();
    assert!(open().is_err());
    write(&fixture, publication).unwrap();
    endpoint("http://example.invalid:10000");
    assert!(open().is_err());
    assert!(!path.join("meters.jsonl").exists());
    endpoint("http://127.0.0.1:10000");
    assert!(open().unwrap().contains_key("sales"));
    assert_eq!(
        std::fs::metadata(path.join("meters.jsonl")).unwrap().len(),
        0
    );
}
