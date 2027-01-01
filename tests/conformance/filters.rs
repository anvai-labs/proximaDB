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

// A filter names the record's own fields as it names a property: `id` and its other name
// `oid`. By search and by scan, wherever the rows are. SQL over the collection gives the
// same rows; it names the record's id `oid`. Asked again with the in-memory index on.
super::cells!(own_fields_in_a_filter, async |cell, stage| {
    ask_own_fields_in_a_filter(cell, stage, false).await
});
// `tenant_id` is the tenant that owns the collection, over REST as in SQL, whatever the row
// itself carries: the rows this question writes over REST v2 carry none (TD-FILT-ID-3).
super::cells!(tenant_id_in_a_filter, async |cell, stage| {
    ask_tenant_id_in_a_filter(cell, stage).await
});

// Asked again with the in-memory index on, over rows that carry a tenant and rows that carry
// none: SQL writes its row with the tenant, REST v2 writes without.
super::cells!(
    @indexed tenant_id_in_a_filter_with_an_index,
    async |cell| write_rows_with_and_without_a_tenant(cell).await,
    async |cell, stage| ask_tenant_id_with_an_index(cell, stage).await
);

async fn write_rows_with_and_without_a_tenant(cell: &mut Cell) {
    cell.write_the_rows().await;
    let pgwire = cell.sql().await;
    let insert = format!("INSERT INTO {TABLE} (oid, embedding) VALUES ('sql1', '[9,9]')");
    let answer = pgwire.simple_query(&insert).await;
    answer.unwrap_or_else(|e| panic!("{insert}: {}", db_err(&e)));
}

async fn ask_tenant_id_with_an_index(cell: &mut Cell, stage: &str) {
    let all = ["eng1", "eng2", "hr1", "hr2", "sql1"];
    for (asked, op, value, want) in [
        ("tenant_id eq conformance", "eq", TENANT, &all[..]),
        ("tenant_id neq conformance", "neq", TENANT, &[][..]),
        ("tenant_id eq another", "eq", "another", &[][..]),
    ] {
        let filter = json!([{"field": "tenant_id", "op": op, "value": value}]);
        ask_both_surfaces(cell, stage, asked, filter, want, true).await;
    }
}

async fn ask_tenant_id_in_a_filter(cell: &mut Cell, stage: &str) {
    let all = ["eng1", "eng2", "hr1", "hr2"];
    let pgwire = cell.sql().await;
    let asked = "tenant_id eq conformance";
    let filter = json!([{"field": "tenant_id", "op": "eq", "value": TENANT}]);
    ask_both_surfaces(cell, stage, asked, filter, &all[..], false).await;
    ask_in_sql(
        cell,
        &pgwire,
        stage,
        asked,
        "tenant_id = 'conformance'",
        &all[..],
    )
    .await;
    // Another tenant's name holds for no row of this collection.
    for (asked, op, value) in [
        ("tenant_id eq another", "eq", "another"),
        ("tenant_id neq conformance", "neq", TENANT),
    ] {
        let filter = json!([{"field": "tenant_id", "op": op, "value": value}]);
        ask_both_surfaces(cell, stage, asked, filter, &[], false).await;
    }
}
super::cells!(
    @indexed own_fields_in_a_filter_with_an_index,
    async |cell, stage| ask_own_fields_in_a_filter(cell, stage, true).await
);

async fn ask_own_fields_in_a_filter(cell: &mut Cell, stage: &str, index: bool) {
    let all = ["eng1", "eng2", "hr1", "hr2"];
    let others = ["eng2", "hr1", "hr2"];
    let engineering = ["eng1", "eng2"];
    let pgwire = cell.sql().await;
    // (what is asked, the field, the operator, the value, the same condition in SQL, the ids)
    for (asked, field, op, value, condition, want) in [
        (
            "id eq eng1",
            "id",
            "eq",
            json!("eng1"),
            Some("oid = 'eng1'"),
            &all[..1],
        ),
        (
            "oid eq eng1",
            "oid",
            "eq",
            json!("eng1"),
            Some("oid = 'eng1'"),
            &all[..1],
        ),
        (
            "id neq eng1",
            "id",
            "neq",
            json!("eng1"),
            Some("oid <> 'eng1'"),
            &others[..],
        ),
        // The other operators read the record's id the same way.
        (
            "id in [eng1, hr1]",
            "id",
            "in",
            json!(["eng1", "hr1"]),
            Some("oid IN ('eng1', 'hr1')"),
            &["eng1", "hr1"][..],
        ),
        (
            "id lt h",
            "id",
            "lt",
            json!("h"),
            Some("oid < 'h'"),
            &engineering[..],
        ),
        (
            "id starts_with e",
            "id",
            "starts_with",
            json!("e"),
            Some("oid LIKE 'e%'"),
            &engineering[..],
        ),
        // A property, for control. It is not a column of this collection, so SQL is not
        // asked for it.
        (
            "dept eq eng",
            "dept",
            "eq",
            json!("eng"),
            None,
            &engineering[..],
        ),
    ] {
        let filter = json!([{"field": field, "op": op, "value": value}]);
        ask_both_surfaces(cell, stage, asked, filter, want, index).await;
        if let Some(condition) = condition {
            ask_in_sql(cell, &pgwire, stage, asked, condition, want).await;
        }
    }
}

/// SQL over the collection, by REST and by pgwire, gives the same rows for `condition`.
async fn ask_in_sql(
    cell: &mut Cell,
    pgwire: &tokio_postgres::Client,
    stage: &str,
    asked: &str,
    condition: &str,
    want: &[&str],
) {
    let sql = format!("SELECT oid FROM {TABLE} WHERE {condition} ORDER BY oid");
    let (status, answer) = cell
        .rest_v2("POST", "/sql", Some(json!({"query": sql})))
        .await;
    let got: Vec<&str> = match answer["rows"].as_array() {
        Some(rows) => rows.iter().filter_map(|row| row["oid"].as_str()).collect(),
        None => panic!("{sql}: {status} {answer}"),
    };
    let want: Vec<&str> = want.to_vec();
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

/// Search and scan answer the same rows for `filter`. With `index`, `nprobe` makes the
/// search approximate: an exact one never asks the in-memory index.
async fn ask_both_surfaces(
    cell: &mut Cell,
    stage: &str,
    asked: &str,
    filter: Value,
    want: &[&str],
    index: bool,
) {
    let mut search = json!({"vector": Cell::near_hr1(), "top_k": 10, "filters": filter});
    if index {
        search["nprobe"] = json!(4);
    }
    let scan = json!({"limit": 10, "filter": filter});
    for (surface, path, list, body) in [
        ("search", "search", "results", search),
        ("scan", "records/scan", "records", scan),
    ] {
        let mut got = Cell::ids(
            cell.rest("POST", &format!("/{TABLE}/{path}"), Some(body))
                .await,
            list,
        );
        if let Ok(ids) = &mut got {
            ids.sort();
        }
        let want: Vec<String> = want.iter().map(|id| id.to_string()).collect();
        cell.expect(format!("{stage}/{surface} {asked}"), got, Ok(want));
    }
}

// Where a property has the name of a record's own field, the filter reads the property. Each
// name is read on its own: `eng1` has a property `id` of another value and no property `oid`.
// Asked again with the in-memory index on, which put the record's value over the property.
super::cells!(
    property_named_as_a_field,
    async |cell| write_a_property_named_id(cell).await,
    async |cell, stage| ask_property_named_as_a_field(cell, stage, false).await
);
super::cells!(
    @indexed property_named_as_a_field_with_an_index,
    async |cell| write_a_property_named_id(cell).await,
    async |cell, stage| ask_property_named_as_a_field(cell, stage, true).await
);

async fn write_a_property_named_id(cell: &mut Cell) {
    cell.create().await;
    let records = [
        (
            json!("eng1"),
            json!({"id": "other", "tenant_id": "elsewhere", "dept": "eng"}),
        ),
        (json!("eng2"), json!({"dept": "eng"})),
    ]
    .into_iter()
    .map(|(id, props)| json!({"id": id, "vector": Cell::near_hr1(), "props": props}))
    .collect::<Vec<_>>();
    let body = Some(json!({"records": records}));
    let (status, body) = cell
        .rest("POST", &format!("/{TABLE}/records/batch"), body)
        .await;
    assert!(status < 300, "write: {status} {body}");
}

async fn ask_property_named_as_a_field(cell: &mut Cell, stage: &str, index: bool) {
    for (asked, field, op, value, want) in [
        // No property of that name: the record's own field.
        ("id eq eng2", "id", "eq", "eng2", &["eng2"][..]),
        ("oid eq eng2", "oid", "eq", "eng2", &["eng2"][..]),
        // A property of that name: the property.
        ("id eq other", "id", "eq", "other", &["eng1"][..]),
        ("id eq eng1", "id", "eq", "eng1", &[][..]),
        // The other name of the same field has no property here: the record's own field.
        ("oid eq eng1", "oid", "eq", "eng1", &["eng1"][..]),
        // The same for the tenant: the property where a row has one, else the owner of
        // the collection.
        (
            "tenant_id eq elsewhere",
            "tenant_id",
            "eq",
            "elsewhere",
            &["eng1"][..],
        ),
        (
            "tenant_id eq conformance",
            "tenant_id",
            "eq",
            TENANT,
            &["eng2"][..],
        ),
    ] {
        let filter = json!([{"field": field, "op": op, "value": value}]);
        ask_both_surfaces(cell, stage, asked, filter, want, index).await;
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
        let want: Vec<&str> = rows.iter().filter(holds).map(|r| r.0).collect();
        let asked = format!("{field} {sign} {bound}");
        let filter = json!([{"field": field, "op": op, "value": bound}]);
        ask_both_surfaces(cell, stage, &asked, filter, &want, false).await;
        ask_in_sql(cell, &pgwire, stage, &asked, &asked, &want).await;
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
