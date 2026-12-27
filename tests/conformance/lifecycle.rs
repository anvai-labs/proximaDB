// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! What a drop leaves behind.

use super::harness::{Cell, TABLE, restarted};
use crate::pg_server;

// "No file" is no segment: see `Cell::files`.
super::cells!(@run drop_leaves_no_file, async |cell| super::ask_drop(cell).await);
super::cells!(@run sql_drop_leaves_no_file, async |cell| super::ask_sql_drop(cell).await);
super::cells!(@run rest_sql_drop_leaves_no_file, async |cell| super::ask_rest_sql_drop(cell).await);
super::cells!(@run a_dropped_name_starts_empty, async |cell| super::ask_name_again(cell).await);
super::cells!(@sst sql_table_drop_leaves_no_file, async |cell| super::ask_sql_table_drop(cell).await);

async fn ask_drop(cell: &mut Cell) {
    cell.write_the_rows().await;
    drop_by_rest(cell).await;
    ask_gone(cell).await;
}

/// Flush the rows, so that there is a file, and drop the collection.
async fn drop_by_rest(cell: &mut Cell) {
    cell.flush().await;
    let (status, body) = cell.rest("DELETE", &format!("/{TABLE}"), None).await;
    assert!(status < 300, "drop: {status} {body}");
}

/// The segments are gone and the name is unknown.
async fn ask_gone(cell: &mut Cell) {
    let left = cell.files().await.len();
    cell.expect("flushed/files left".to_string(), left, 0);
    let answer = cell.rest("GET", &format!("/{TABLE}"), None).await;
    cell.expect("flushed/rest".to_string(), answer.0, 404);
}

/// A collection made right after the drop of one with its name has its own rows
/// only, before and after a flush.
async fn ask_name_again(cell: &mut Cell) {
    cell.write_the_rows().await;
    drop_by_rest(cell).await;
    cell.create().await;
    cell.write(&[("new", "eng", [1.0, 0.0])]).await;
    let scan = format!("/{TABLE}/records/scan");
    let ten = serde_json::json!({"limit": 10});
    let got = Cell::ids(cell.rest("POST", &scan, Some(ten.clone())).await, "records");
    cell.expect("again/rows".to_string(), got, Ok(vec!["new".to_string()]));
    cell.flush().await;
    let got = Cell::ids(cell.rest("POST", &scan, Some(ten.clone())).await, "records");
    cell.expect("flushed/rows".to_string(), got, Ok(vec!["new".to_string()]));
    let left = cell.files().await.len();
    cell.expect("flushed/files".to_string(), left, 1);
}

/// `DROP TABLE` over REST of a collection that REST made.
async fn ask_rest_sql_drop(cell: &mut Cell) {
    cell.write_the_rows().await;
    cell.flush().await;
    let drop = serde_json::json!({"query": "DROP TABLE docs"});
    let (status, body) = cell.rest_v2("POST", "/sql", Some(drop)).await;
    assert!(status < 300, "drop: {status} {body}");
    ask_gone(cell).await;
}

/// `DROP TABLE` of a collection that REST made.
async fn ask_sql_drop(cell: &mut Cell) {
    if restarted() {
        return ask_empty(cell, "restarted").await;
    }
    cell.write_the_rows().await;
    drop_by_sql(cell).await;
}

/// `DROP TABLE` of a table that SQL made.
async fn ask_sql_table_drop(cell: &mut Cell) {
    if restarted() {
        return ask_empty(cell, "restarted").await;
    }
    let sql = cell.sql().await;
    sql.batch_execute(&format!(
        "{CREATE}; INSERT INTO {TABLE} VALUES ('a', '[1,0]'), ('b', '[0,1]')"
    ))
    .await
    .expect("make a table by SQL");
    drop_by_sql(cell).await;
}

const CREATE: &str = "CREATE TABLE docs (id TEXT PRIMARY KEY, v VECTOR(2))";

/// The segments are gone, the name is free, and a new table of that name is empty,
/// also after a restart. The new table is an SST table, whatever the old one was.
async fn drop_by_sql(cell: &mut Cell) {
    cell.flush().await;
    let dropped = sql_rows(cell, "DROP TABLE docs").await;
    cell.expect("flushed/sql".to_string(), dropped, Ok(0));
    ask_gone(cell).await;
    let created = sql_rows(cell, CREATE).await;
    cell.expect("again/create".to_string(), created, Ok(0));
    ask_empty(cell, "again").await;
    cell.restart_next();
}

/// No read finds a row in the new table.
async fn ask_empty(cell: &mut Cell, stage: &str) {
    let rows = sql_rows(cell, "SELECT id FROM docs").await;
    cell.expect(format!("{stage}/rows"), rows, Ok(0));
    let ten = serde_json::json!({"limit": 10});
    let scan = cell
        .rest("POST", &format!("/{TABLE}/records/scan"), Some(ten))
        .await;
    cell.expect(
        format!("{stage}/scan"),
        Cell::ids(scan, "records"),
        Ok(Vec::new()),
    );
    let near = serde_json::json!({"vector": Cell::near_hr1(), "top_k": 10});
    let found = cell
        .rest("POST", &format!("/{TABLE}/search"), Some(near))
        .await;
    cell.expect(
        format!("{stage}/search"),
        Cell::ids(found, "results"),
        Ok(Vec::new()),
    );
}

/// The number of rows that a statement over pgwire returns, or its error.
async fn sql_rows(cell: &Cell, statement: &str) -> Result<usize, String> {
    let answer = cell.sql().await.simple_query(statement).await;
    let rows = answer.map_err(|e| pg_server::db_err(&e))?;
    Ok(rows.iter().filter(is_row).count())
}

fn is_row(message: &&tokio_postgres::SimpleQueryMessage) -> bool {
    matches!(message, tokio_postgres::SimpleQueryMessage::Row(_))
}
