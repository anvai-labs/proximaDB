// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! An insert over SQL of a key that the collection holds.

use super::harness::{Cell, ROWS, TABLE};
use super::read::{read, written};

super::cells!(
    a_held_key_is_refused,
    super::write_and_make_a_source,
    super::ask_held_key
);

/// The rows, and a table to copy from that holds the key `eng2`.
async fn write_and_make_a_source(cell: &mut Cell) {
    cell.write_the_rows().await;
    let client = cell.sql().await;
    for sql in [
        "CREATE TABLE fresh (oid TEXT PRIMARY KEY, embedding VECTOR(2))",
        "INSERT INTO fresh (oid, embedding) VALUES ('eng2', '[9,9]')",
    ] {
        let done = client.simple_query(sql).await;
        done.unwrap_or_else(|e| panic!("{sql}: {}", crate::pg_server::db_err(&e)));
    }
}

/// Both forms of an insert answer 23505 (`unique_violation`), and the row stays as it was.
/// Each form has a key of its own: a wrong insert puts its key into the write buffer.
async fn ask_held_key(cell: &mut Cell, stage: &str) {
    let client = cell.sql().await;
    let values = "VALUES ('eng1', '[9,9]')";
    // A copy takes a whole table (TD-INSSEL-1).
    let select = "SELECT * FROM fresh";
    for (form, held, rows) in [("values", ROWS[0], values), ("select", ROWS[1], select)] {
        let insert = format!("INSERT INTO {TABLE} (oid, embedding) {rows}");
        let code = match client.simple_query(&insert).await {
            Ok(_) => "inserted".to_string(),
            Err(e) => e
                .code()
                .map_or_else(|| e.to_string(), |code| code.code().to_string()),
        };
        cell.expect(format!("{stage}/{form}"), code, "23505".to_string());
        let row = read(cell, held.0).await;
        cell.expect(format!("{stage}/{form} row"), row, written(held));
    }
}
