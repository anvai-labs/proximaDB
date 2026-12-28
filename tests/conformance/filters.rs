// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vector search with a filter: only rows that match may come back.

use super::harness::{Cell, Engine, TABLE, TENANT};
use crate::pg_server::db_err;
use serde_json::{Value, json};
use tokio_postgres::SimpleQueryMessage;

super::cells!(client_filter, super::ask_client_filter);
super::cells!(@run numbers_of_both_kinds, async |cell| super::numbers_of_both_kinds(cell).await);

async fn ask_client_filter(cell: &mut Cell, stage: &str) {
    // The nearest rows do not match, so an ignored filter shows with top_k 1 too.
    let filter = json!([{"field": "dept", "op": "eq", "value": "eng"}]);
    for (top_k, count) in [(10, 2), (1, 1)] {
        let body = json!({"vector": Cell::near_hr1(), "top_k": top_k, "filters": filter});
        let answer = cell
            .rest("POST", &format!("/{TABLE}/search"), Some(body))
            .await;
        let mut got = Cell::ids(answer, "results");
        if let Ok(ids) = &mut got {
            ids.sort();
        }
        // Both rows that match are equally near, so either may be the first.
        let mut want = vec!["eng1".to_string(), "eng2".to_string()];
        if let (1, Ok([one])) = (count, got.as_deref()) {
            want.retain(|id| id == one);
        }
        want.truncate(count);
        cell.expect(format!("{stage}/rest top_k {top_k}"), got, Ok(want));
    }
}

/// Id, `price` (declared `float`) and `quantity` (declared `integer`). JSON has one kind
/// of number, so either column gets whole numbers and fractions. In each half `price` has
/// its largest number whole, and `quantity` starts with 0 and has its largest a fraction.
/// The last is `change` (declared `integer`): whole numbers on both sides of 0.
const HALVES: [[(&str, &str, &str, &str); 4]; 2] = [
    [
        ("a", "1.5", "0", "-3"),
        ("b", "2.5", "5", "0"),
        ("c", "7", "7.5", "-9"),
        ("d", "3", "6", "4"),
    ],
    [
        ("e", "0.5", "0", "5"),
        ("f", "4.5", "1", "-3"),
        ("g", "90", "80.5", "7"),
        ("h", "-3", "2", "-1"),
    ],
];

/// Every surface returns the rows that a comparison with a number holds for, wherever
/// the rows are.
async fn numbers_of_both_kinds(cell: &mut Cell) {
    let column = |name: &str, kind: &str| json!({"name": name, "data_type": kind, "indexed": true});
    let columns = json!([
        column("price", "float"),
        column("quantity", "integer"),
        column("change", "integer"),
    ]);
    let schema = json!({"schema": {"columns": columns}});
    cell.create_table(TABLE, schema).await;

    write_numbers(cell, 0).await;
    ask_numbers(cell, "memory", 1).await;
    cell.flush().await;
    ask_numbers(cell, "file", 1).await;
    write_numbers(cell, 1).await;
    ask_numbers(cell, "memory and file", 2).await;
    cell.flush().await;
    ask_numbers(cell, "two files", 2).await;
    if cell.engine == Engine::Sst {
        let path = format!("/{TABLE}/compact");
        let full = cell.rest("POST", &path, Some(json!({"full": true}))).await;
        assert_eq!(full.0, 200, "compact: {}", full.1);
        ask_numbers(cell, "merged file", 2).await;
    }
}

async fn write_numbers(cell: &Cell, half: usize) {
    let number = |text: &str| serde_json::from_str::<Value>(text).expect("a number");
    let records: Vec<Value> = HALVES[half]
        .iter()
        .map(|(id, price, quantity, change)| {
            let props = json!({
                "price": number(price),
                "quantity": number(quantity),
                "change": number(change),
            });
            json!({"id": id, "vector": Cell::near_hr1(), "props": props})
        })
        .collect();
    let path = format!("/{TABLE}/records/batch");
    let body = Some(json!({"records": records}));
    let (status, body) = cell.rest("POST", &path, body).await;
    assert!(status < 300, "write: {status} {body}");
}

async fn ask_numbers(cell: &mut Cell, stage: &str, halves: usize) {
    let pgwire = cell.sql().await;
    let rows: Vec<_> = HALVES[..halves].iter().flatten().collect();
    for (field, op, sign, bound) in [
        ("price", "gt", ">", 5.0),
        ("price", "eq", "=", 7.0),
        ("price", "lt", "<", 0.0),
        ("quantity", "eq", "=", 0.0),
        ("quantity", "lt", "<", 1.0),
        ("quantity", "gte", ">=", 7.0),
        ("quantity", "eq", "=", 7.5),
        ("change", "lt", "<", 0.0),
        ("change", "eq", "=", -9.0),
    ] {
        let holds = |(_, price, quantity, change): &&&(&str, &str, &str, &str)| {
            let text = match field {
                "price" => price,
                "quantity" => quantity,
                _ => change,
            };
            let value: f64 = text.parse().expect("a number");
            match op {
                "gt" => value > bound,
                "gte" => value >= bound,
                "lt" => value < bound,
                _ => value == bound,
            }
        };
        let want: Vec<String> = rows.iter().filter(holds).map(|r| r.0.into()).collect();
        let asked = format!("{field} {sign} {bound}");
        let filter = json!([{"field": field, "op": op, "value": bound}]);
        let near = json!({"vector": Cell::near_hr1(), "top_k": 10, "filters": filter});
        let scan = json!({"limit": 10, "filter": filter});
        for (surface, path, list, body) in [
            ("search", "search", "results", near),
            ("scan", "records/scan", "records", scan),
        ] {
            let path = format!("/{TABLE}/{path}");
            let mut got = Cell::ids(cell.rest("POST", &path, Some(body)).await, list);
            if let Ok(ids) = &mut got {
                ids.sort();
            }
            cell.expect(format!("{stage}/{surface} {asked}"), got, Ok(want.clone()));
        }
        let sql = format!("SELECT oid FROM {TABLE} WHERE {asked} ORDER BY oid");
        let (status, answer) = cell
            .rest_v2("POST", "/sql", Some(json!({"query": sql})))
            .await;
        let got: Vec<&str> = match answer["rows"].as_array() {
            Some(rows) => rows.iter().filter_map(|r| r["oid"].as_str()).collect(),
            None => panic!("{sql}: {status} {answer}"),
        };
        let want: Vec<&str> = want.iter().map(String::as_str).collect();
        cell.expect(format!("{stage}/sql {asked}"), got, want.clone());
        let answer = pgwire.simple_query(&sql).await;
        let answer = answer.unwrap_or_else(|e| panic!("{sql}: {}", db_err(&e)));
        let got: Vec<&str> = answer
            .iter()
            .filter_map(|message| match message {
                SimpleQueryMessage::Row(row) => row.get(0),
                _ => None,
            })
            .collect();
        cell.expect(format!("{stage}/pgwire {asked}"), got, want);
    }
    // No row lacks a value, whatever its column's copy in a file can hold.
    let sql = format!("SELECT count(*) AS n FROM {TABLE} WHERE price IS NULL OR quantity IS NULL");
    let (_, answer) = cell
        .rest_v2("POST", "/sql", Some(json!({"query": sql})))
        .await;
    let none = answer["rows"][0]
        .as_object()
        .and_then(|row| row.values().next()?.as_i64());
    cell.expect(format!("{stage}/sql IS NULL"), none, Some(0));
}
super::cells!(@run declared_types_are_kept, super::ask_declared_types);

/// A value written to a declared column gets its type or is refused, and a filter
/// over date-times compares instants, whichever offset they are written with.
async fn ask_declared_types(cell: &mut Cell) {
    let columns = json!([
        {"name": "at", "data_type": "timestamp", "indexed": true},
        {"name": "amount", "data_type": "float"},
    ]);
    let schema = json!({"columns": columns, "enforcement": "strict"});
    let more = json!({"schema": schema, "enable_proxima_record": true});
    cell.create_table("typed", more).await;

    // The wrong values. Each is the only field, so nothing else can refuse the row.
    for (column, value) in [("at", "not a date"), ("amount", "abc")] {
        let stored = write_field(cell, &format!("wrong {column}"), column, value).await;
        cell.expect(format!("write/{column}"), stored, false);
    }
    for (id, at) in [
        ("first instant", "2026-12-01T00:00:00+00:00"),
        ("inside", "2026-12-15T00:00:00Z"),
        ("inside by its offset", "2026-11-30T23:30:00-02:00"),
        ("outside by its offset", "2026-12-01T01:00:00+02:00"),
    ] {
        let stored = write_field(cell, id, "at", at).await;
        assert!(stored, "a correct value was refused: {at}");
    }

    let from = json!({"field": "at", "op": "gte", "value": "2026-12-01T00:00:00Z"});
    let to = json!({"field": "at", "op": "lt", "value": "2027-01-01T00:00:00Z"});
    let same = json!({"field": "at", "op": "eq", "value": "2026-12-01T00:00:00Z"});
    // The spelling it was written with finds a row today: `equal` fails by the spelling.
    let as_written = json!({"field": "at", "op": "eq", "value": "2026-12-15T00:00:00Z"});
    let above = json!({"field": "amount", "op": "gt", "value": 5});
    let month = ["first instant", "inside", "inside by its offset"];
    for stage in ["memory", "file"] {
        for (question, filter, want) in [
            ("range", json!([from, to]), &month[..]),
            ("equal", json!([same]), &month[..1]),
            ("as written", json!([as_written]), &month[1..2]),
            // No number was written: only the wrong text can come back.
            ("number", json!([above]), &[]),
        ] {
            let body = json!({"filter": filter});
            let answer = cell.rest("POST", "/typed/records/scan", Some(body)).await;
            let mut got = Cell::ids(answer, "records");
            if let Ok(ids) = &mut got {
                ids.sort();
            }
            let want = want.iter().map(|id| id.to_string()).collect();
            cell.expect(format!("{stage}/{question}"), got, Ok(want));
        }
        if stage == "memory" {
            cell.flush_table(TENANT, "typed").await;
        }
    }
}

/// Write a row with one field; true when it is stored.
async fn write_field(cell: &Cell, id: &str, column: &str, value: &str) -> bool {
    let record = json!({"id": id, "vector": [1.0, 0.0], "props": {column: value}});
    let body = json!({"records": [record], "validate_schema": true});
    let (status, answer) = cell.rest("POST", "/typed/records/batch", Some(body)).await;
    assert!(status < 500, "{status} {answer}");
    status < 300 && answer["inserted_count"] == 1
}
