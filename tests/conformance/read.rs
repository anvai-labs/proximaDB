// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Reads without a vector.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::harness::{Cell, ROWS, TABLE};

super::cells!(by_id, super::ask_by_id);
super::cells!(scan, super::ask_scan);
super::cells!(
    every_kind_of_property,
    super::write_every_kind,
    super::ask_every_kind
);

/// What a read says about a row: id, vector and properties, these by name.
fn row(record: &Value) -> String {
    let vector: Vec<f32> = serde_json::from_value(record["vector"].clone()).unwrap_or_default();
    let props: BTreeMap<_, _> = record["props"].as_object().into_iter().flatten().collect();
    let props = serde_json::to_string(&props).expect("JSON");
    format!("{} {vector:?} {props}", record["id"])
}

/// [`row`] of a row of [`ROWS`].
pub fn written((id, dept, vector): (&str, &str, [f32; 2])) -> String {
    let props = json!({"dept": {"type": "string", "value": dept}});
    row(&json!({"id": id, "vector": vector, "props": props}))
}

pub async fn read(cell: &Cell, id: &str) -> String {
    let path = format!("/{TABLE}/records/{id}?include_vector=true");
    match cell.rest("GET", &path, None).await {
        (200, record) => row(&record),
        (status, _) => status.to_string(),
    }
}

async fn ask_by_id(cell: &mut Cell, stage: &str) {
    let got = read(cell, ROWS[0].0).await;
    cell.expect(format!("{stage}/rest eng1"), got, written(ROWS[0]));
    let got = read(cell, "nobody").await;
    cell.expect(format!("{stage}/rest nobody"), got, "404".to_string());
}

async fn ask_scan(cell: &mut Cell, stage: &str) {
    let path = format!("/{TABLE}/records/scan");
    let body = json!({"limit": 10, "include_vector": true});
    let (status, body) = cell.rest("POST", &path, Some(body)).await;
    let mut records = match body {
        Value::Object(mut body) if status == 200 => body["records"].take(),
        body => panic!("scan: {status} {body}"),
    };
    let mut got = Vec::new();
    let mut added = BTreeSet::new();
    for record in records.as_array_mut().expect("records") {
        // Properties that nobody wrote are a fault of their own.
        let props = record["props"].as_object_mut().expect("properties");
        added.extend(props.keys().filter(|name| *name != "dept").cloned());
        props.retain(|name, _| name == "dept");
        got.push(row(record));
    }
    got.sort();
    cell.expect(format!("{stage}/rest"), got, ROWS.map(written).to_vec());
    let added: Vec<String> = added.into_iter().collect();
    cell.expect(format!("{stage}/rest added"), added, Vec::new());
}

/// Name, value as it is written, and value as a read answers it.
fn every_kind() -> [(&'static str, Value, Value); 5] {
    let typed = |kind: &str, value: Value| json!({"type": kind, "value": value});
    let list = typed("array", json!([typed("int64", json!(1))]));
    [
        ("text", json!("x"), typed("string", json!("x"))),
        ("number", json!(7), typed("int64", json!(7))),
        ("flag", json!(true), typed("boolean", json!(true))),
        ("list", json!([1]), list.clone()),
        (
            "object",
            json!({"k": [1]}),
            typed("struct", json!({"k": list})),
        ),
    ]
}

async fn write_every_kind(cell: &mut Cell) {
    cell.create().await;
    let props: BTreeMap<_, _> = every_kind()
        .map(|(name, written, _)| (name, written))
        .into();
    let record = json!({"id": "a", "vector": [1.0, 0.0], "props": props});
    let path = format!("/{TABLE}/records/batch");
    let (status, body) = cell
        .rest("POST", &path, Some(json!({"records": [record]})))
        .await;
    assert!(status < 300, "write: {status} {body}");
}

/// A property comes back as it was written, whatever its type.
async fn ask_every_kind(cell: &mut Cell, stage: &str) {
    let (status, record) = cell.rest("GET", &format!("/{TABLE}/records/a"), None).await;
    for (name, _, want) in every_kind() {
        let got = match status {
            200 => record["props"][name].to_string(),
            _ => status.to_string(),
        };
        cell.expect(format!("{stage}/{name}"), got, want.to_string());
    }
}
