// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A segment that cannot be read is an error, never an answer with fewer rows.

use serde_json::{Value, json};

use super::harness::{Cell, TABLE, restarted};

super::cells!(@local half_a_file, async |cell| super::ask_half_a_file(cell).await);

/// Cut the segment in half after the flush, and ask in a new process, which has
/// no copy of it in memory. Each question comes twice: a wrong answer must not be
/// kept by a cache either.
async fn ask_half_a_file(cell: &mut Cell) {
    if !restarted() {
        cell.write_the_rows().await;
        cell.flush().await;
        for file in cell.files().await {
            let path = file.trim_start_matches("file://");
            let bytes = std::fs::read(path).expect("read the segment");
            std::fs::write(path, &bytes[..bytes.len() / 2]).expect("cut the segment");
        }
        cell.restart_next();
        return;
    }
    let near = json!({"vector": Cell::near_hr1(), "top_k": 10});
    for (surface, method, path, body) in [
        ("search", "POST", "search", Some(near)),
        ("scan", "POST", "records/scan", Some(json!({"limit": 10}))),
        ("by id", "GET", "records/hr1", None),
    ] {
        for time in ["first", "again"] {
            let path = format!("/{TABLE}/{path}");
            let answer: (u16, Value) = cell.rest(method, &path, body.clone()).await;
            println!("{surface} {time}: {} {}", answer.0, answer.1);
            // A missing row is a 404, which this is not. That a sound collection
            // answers after a restart is asked by `read` and `search`.
            let got = match answer {
                (500, _) => "an error".to_string(),
                (status, body) => format!("{status}: {body}"),
            };
            cell.expect(
                format!("restarted/{surface} {time}"),
                got,
                "an error".to_string(),
            );
        }
    }
}
