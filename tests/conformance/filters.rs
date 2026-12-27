// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vector search with a filter: only rows that match may come back.

use serde_json::json;

use super::harness::{Cell, TABLE};

super::cells!(client_filter, super::ask_client_filter);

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
