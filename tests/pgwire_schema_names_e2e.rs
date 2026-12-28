// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Schemas and names answer as PostgreSQL's do.

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
use tokio_postgres::{Client, SimpleQueryMessage};

/// The statement's answer as `scripts/pgwire_drivers/schema_corpus.py` records it:
/// `ERROR <SQLSTATE>`, `OK`, or the rows of the last result, sorted.
async fn answer(client: &Client, sql: &str) -> Result<Option<Vec<Vec<Option<String>>>>, String> {
    let messages = client
        .simple_query(sql)
        .await
        .map_err(|error| format!("ERROR {}", error.code().map_or("none", |code| code.code())))?;
    let mut rows = None;
    for message in &messages {
        match message {
            SimpleQueryMessage::RowDescription(_) => rows = Some(Vec::new()),
            SimpleQueryMessage::Row(row) => rows.get_or_insert_with(Vec::new).push(
                (0..row.len())
                    .map(|cell| row.get(cell).map(str::to_string))
                    .collect::<Vec<_>>(),
            ),
            _ => {}
        }
    }
    if let Some(rows) = &mut rows {
        rows.sort();
    }
    Ok(rows)
}

/// Every statement of the list, in order, on one connection per block of it. The list is
/// recorded from PostgreSQL 19; all differences are reported together.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_recorded_answers_about_schemas_hold() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/pgwire_schema_corpus.tsv"
    );
    let corpus = std::fs::read_to_string(path).expect("the fixture");
    let server = TestPgServer::start().await.expect("server start");
    let mut client = server.connect().await.expect("connect");
    let (mut asked, mut wrong) = (0, Vec::new());
    for line in corpus.lines() {
        let Some((sql, recorded)) = line.split_once('\t') else {
            assert!(line.is_empty(), "not recorded: {line}");
            client = server.connect().await.expect("connect");
            continue;
        };
        asked += 1;
        let got = answer(&client, sql).await;
        let same = match (&got, recorded) {
            (Err(error), recorded) => error == recorded,
            // A statement list may end in a statement without rows, whose answer is OK.
            (Ok(rows), "OK") => rows.is_none() || sql.contains(';'),
            (Ok(rows), recorded) => {
                let mut expected: Option<Vec<Vec<Option<String>>>> =
                    serde_json::from_str(recorded).ok();
                if let Some(expected) = &mut expected {
                    expected.sort();
                }
                expected.is_some() && *rows == expected
            }
        };
        if !same {
            wrong.push(format!(
                "{sql}\n    PostgreSQL {recorded}\n    here       {got:?}"
            ));
        }
    }
    assert!(asked > 150, "the fixture holds {asked} statements");
    assert!(
        wrong.is_empty(),
        "{} of {asked} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
