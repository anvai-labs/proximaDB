// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vector search without a filter.

use serde_json::json;

use super::harness::{Cell, TABLE};

super::cells!(nearest, super::ask_nearest);

async fn ask_nearest(cell: &mut Cell, stage: &str) {
    let body = json!({"vector": Cell::near_hr1(), "top_k": 2});
    let answer = cell
        .rest("POST", &format!("/{TABLE}/search"), Some(body))
        .await;
    let want = vec!["hr1".to_string(), "hr2".to_string()];
    cell.expect(
        format!("{stage}/rest"),
        Cell::ids(answer, "results"),
        Ok(want),
    );
}
