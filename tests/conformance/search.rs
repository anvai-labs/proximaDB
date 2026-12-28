// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vector search without a filter.

use serde_json::json;

use super::harness::{Cell, Engine, TABLE, TENANT};

super::cells!(nearest, super::ask_nearest);
super::cells!(@run every_part_ranks_alike, super::ask_each_metric);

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

type Row<'a> = (&'a str, &'a str, [f32; 2]);

/// The rows of a collection may lie in the write buffer and in several files.
/// They are ranked by one rule, whichever part they come from: the order and the
/// score of the best row do not change when it moves.
async fn ask_each_metric(cell: &mut Cell) {
    // In the file first, then the row that is written later.
    let any_length: [Row; 4] = [
        ("p2", "", [2.0, 0.0]),
        ("p3", "", [3.0, 1.0]),
        ("minus", "", [-1.0, 0.0]),
        ("p9", "", [9.0, 0.5]),
    ];
    let unit: [Row; 4] = [
        ("u90", "", [0.9, 0.435_889_9]),
        ("u80", "", [0.8, 0.6]),
        ("u0", "", [0.0, 1.0]),
        ("u100", "", [1.0, 0.0]),
    ];
    // Rows that no query wants, so that the files are searched as larger ones are.
    let names: Vec<String> = (0..600).map(|i| format!("far{i}")).collect();
    for (metric, rows, table, want) in [
        ("dot_product", any_length, "dot_any", ["p9", "p3"]),
        ("dot_product", unit, "dot_unit", ["u100", "u90"]),
        ("cosine", any_length, "cosine_any", ["p2", "p9"]),
        ("cosine", unit, "cosine_unit", ["u100", "u90"]),
        ("euclidean", any_length, "euclidean_any", ["p2", "minus"]),
        ("euclidean", unit, "euclidean_unit", ["u100", "u90"]),
    ] {
        cell.create_table(table, json!({"distance_metric": metric}))
            .await;
        let length = if table.ends_with("unit") { 1.0 } else { 5.0 };
        let far = |(i, name)| -> Row {
            let angle = 1.8 + (i % 300) as f32 * 0.009;
            (name, "", [length * angle.cos(), length * angle.sin()])
        };
        let mut far = names.iter().map(String::as_str).enumerate().map(far);
        let first: Vec<Row> = rows[..3]
            .iter()
            .copied()
            .chain(far.by_ref().take(300))
            .collect();
        let second: Vec<Row> = rows[3..].iter().copied().chain(far).collect();
        cell.write_to(table, &first).await;
        cell.flush_table(TENANT, table).await;
        cell.write_to(table, &second).await;
        let first = ask_ranked(cell, table, "memory and file", &want, None).await;
        cell.flush_table(TENANT, table).await;
        ask_ranked(cell, table, "two files", &want, first).await;
        if cell.engine == Engine::Sst {
            let path = format!("/{table}/compact");
            let full = cell.rest("POST", &path, Some(json!({"full": true}))).await;
            assert_eq!(full.0, 200, "compact {table}: {}", full.1);
            ask_ranked(cell, table, "merged file", &want, first).await;
        }
    }
}

/// The two nearest rows in order, by default and with a probe count, and the
/// score of the first, compared with `before`.
async fn ask_ranked(
    cell: &mut Cell,
    table: &str,
    stage: &str,
    want: &[&str; 2],
    before: Option<f64>,
) -> Option<f64> {
    let mut score = None;
    for (how, more) in [("rest", json!({})), ("rest nprobe", json!({"nprobe": 4}))] {
        let mut body = json!({"vector": Cell::near_hr1(), "top_k": 2});
        if let Some(nprobe) = more.get("nprobe") {
            body["nprobe"] = nprobe.clone();
        }
        let answer = cell
            .rest("POST", &format!("/{table}/search"), Some(body))
            .await;
        score = answer.1["results"][0]["score"].as_f64();
        cell.expect(
            format!("{table}/{stage}/{how}"),
            Cell::ids(answer, "results"),
            Ok(want.map(String::from).to_vec()),
        );
        // A quantized copy of the vector may move the score a little.
        let same = |b: f64| score.is_some_and(|s| (s - b).abs() < 0.01);
        if before.is_some_and(|before| !same(before)) {
            cell.expect(format!("{table}/{stage}/{how} score"), score, before);
        }
    }
    score
}
