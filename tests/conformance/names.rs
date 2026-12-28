// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Tables of one name in several namespaces of a tenant.

use tokio_postgres::SimpleQueryMessage;

use super::harness::{Cell, TABLE, TENANT, restarted, through_the_stages};
use crate::pg_server::db_err;

super::cells!(@sst same_name_in_two_namespaces, async |cell| {
    through_the_stages(cell, super::write, super::ask).await;
    if restarted() {
        super::ask_after_a_drop(cell).await;
    }
});

/// The namespace as a statement writes it, and the id of its rows.
const PLACES: [(&str, i32); 3] = [("", 1), ("shop.", 2), ("blog.", 3)];

/// A table with vectors and one without in each place. Those of `shop` are
/// published or flushed here, those of the default namespace at the flush stage.
async fn write(cell: &mut Cell) {
    let mut steps = vec![
        "CREATE NAMESPACE shop".into(),
        "CREATE NAMESPACE blog".into(),
    ];
    for (place, id) in PLACES {
        steps.push(format!(
            "CREATE TABLE {place}{TABLE} (id TEXT PRIMARY KEY, v VECTOR(2))"
        ));
        steps.push(format!(
            "INSERT INTO {place}{TABLE} VALUES ('{id}', '[1,0]')"
        ));
        steps.push(format!(
            "CREATE TABLE {place}orders (id INT PRIMARY KEY, n INT)"
        ));
        steps.push(format!(
            "INSERT INTO {place}orders VALUES ({id}, 0), (9, 0)"
        ));
    }
    steps.push("ALTER TABLE shop.orders MATERIALIZE".into());
    steps.push("UPDATE shop.orders SET n = 1 WHERE id = 9".into());
    steps.push("DELETE FROM orders WHERE id = 9".into());
    for step in steps {
        let done = rows(cell, &step).await;
        assert!(done.is_ok(), "{step}: {done:?}");
    }
    cell.flush_table(TENANT, "shop.docs").await;
}

async fn ask(cell: &mut Cell, stage: &str) {
    for (place, id) in PLACES {
        ask_place(cell, stage, place, id).await;
    }
}

async fn ask_place(cell: &mut Cell, stage: &str, place: &str, id: i32) {
    let near = Cell::near_hr1();
    let orders = match place {
        "" => format!("{id},0"),
        "shop." => format!("{id},0 9,1"),
        _ => format!("{id},0 9,0"),
    };
    let count = orders.split(' ').count().to_string();
    for (surface, statement, want) in [
        (
            "rows",
            format!("SELECT id FROM {place}{TABLE}"),
            id.to_string(),
        ),
        (
            "nearest",
            format!("SELECT id FROM {place}{TABLE} ORDER BY v <-> '{near:?}'::vector LIMIT 5"),
            id.to_string(),
        ),
        (
            "orders",
            format!("SELECT id, n FROM {place}orders ORDER BY id"),
            orders,
        ),
        (
            "count",
            format!("SELECT count(*) FROM {place}orders"),
            count,
        ),
    ] {
        let got = rows(cell, &statement).await;
        cell.expect(format!("{stage}/{place}{surface}"), got, Ok(want));
    }
}

/// The tables of one place are dropped; the others keep their rows, and new ones
/// of the dropped names start empty.
async fn ask_after_a_drop(cell: &mut Cell) {
    for statement in [
        "DROP TABLE shop.docs",
        "DROP TABLE shop.orders",
        "CREATE TABLE shop.docs (id TEXT PRIMARY KEY, v VECTOR(2))",
        "CREATE TABLE shop.orders (id INT PRIMARY KEY, n INT)",
    ] {
        let done = rows(cell, statement).await;
        cell.expect(format!("dropped/{statement}"), done, Ok(String::new()));
    }
    for (place, id) in [PLACES[0], PLACES[2]] {
        ask_place(cell, "dropped", place, id).await;
    }
    for table in ["shop.docs", "shop.orders"] {
        let got = rows(cell, &format!("SELECT id FROM {table}")).await;
        cell.expect(format!("dropped/{table}"), got, Ok(String::new()));
    }
}

/// The rows of a statement, `a,b c,d`, or its error.
async fn rows(cell: &Cell, statement: &str) -> Result<String, String> {
    let answer = cell.sql().await.simple_query(statement).await;
    let rows: Vec<String> = answer
        .map_err(|e| db_err(&e))?
        .iter()
        .filter_map(|message| match message {
            SimpleQueryMessage::Row(row) => Some(row),
            _ => None,
        })
        .map(|row| {
            let values: Vec<&str> = (0..row.len())
                .map(|i| row.get(i).unwrap_or("NULL"))
                .collect();
            values.join(",")
        })
        .collect();
    Ok(rows.join(" "))
}
