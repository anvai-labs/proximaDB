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
