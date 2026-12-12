use proximadb_iceberg_engine::StaticWorker;
use sha2::{Digest, Sha256};

const GOLDEN: &[u8] = include_bytes!("fixtures/run-worker-v1.json");

#[test]
fn public_descriptor_is_an_independently_pinned_projection() {
    let digest = Sha256::digest(GOLDEN);
    assert_eq!(
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        "25f24fcce1a5bd02232f8f33ee2597829e68d3f4792a6decb9574c0752cfa6e5"
    );
    let worker = StaticWorker::decode(GOLDEN, digest.into()).unwrap();
    let input = worker.as_run_input();
    assert_eq!(input.alias, "orders");
    assert_eq!(input.snapshot_id, 9_007_199_254_740_993);
    assert_eq!(input.schema_id, 2);
    assert_eq!(input.field_ids, [7]);
    assert!(StaticWorker::decode(GOLDEN, [0; 32]).is_err());
}

#[test]
fn malformed_or_unrecognized_inputs_fail_closed_even_with_matching_digests() {
    let reject =
        |bytes: &[u8]| assert!(StaticWorker::decode(bytes, Sha256::digest(bytes).into()).is_err());
    let mut doc: serde_json::Value = serde_json::from_slice(GOLDEN).unwrap();
    for (key, value) in [
        ("version", serde_json::json!(2)),
        ("kind", serde_json::json!("catalog")),
        ("alias", serde_json::json!(" ")),
        ("snapshot_id", serde_json::json!(9007199254740993_i64)),
        ("snapshot_id", serde_json::json!("01")),
        ("field_ids", serde_json::json!([0])),
        ("schema_id", serde_json::json!(-1)),
        ("metadata_sha256", serde_json::json!("A".repeat(64))),
        ("assignment_sha256", serde_json::json!("12")),
        (
            "table_uuid",
            serde_json::json!("ea230505d8564ebe9f7009f007f68e4c"),
        ),
    ] {
        let saved = doc[key].take();
        doc[key] = value;
        reject(&serde_json::to_vec(&doc).unwrap());
        doc[key] = saved;
    }
    reject(&[br#"{"version":1,"#.as_slice(), &GOLDEN[1..]].concat());
    reject(&[br#"{"credential":"x","#.as_slice(), &GOLDEN[1..]].concat());
    reject(&[GOLDEN, b"{}"].concat());
    reject(&[GOLDEN, &vec![b' '; 65536]].concat());
    doc["field_ids"] = serde_json::json!([]);
    let bytes = serde_json::to_vec(&doc).unwrap();
    assert!(StaticWorker::decode(&bytes, Sha256::digest(&bytes).into()).is_ok());
}
