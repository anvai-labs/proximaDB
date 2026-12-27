// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The M1 query, step B: one SQL statement that ranks a collection by similarity,
//! filters it by a JSON property and joins it with an ordinary table.
//!
//! "The open tickets most like this one, from customers who left, with their plan."
//! Two tenants hold tables of the same names, and each may see only its own rows.

use std::sync::Mutex;

use proximadb::observability::io_trace::{IoTraceSnapshot, set_billing_observer};
use serde_json::json;
use tokio_postgres::{Client, SimpleQueryMessage};

use super::harness::{Cell, TABLE, TENANT, through_the_stages};
use crate::pg_server::db_err;

super::cells!(@sst similar_tickets_of_lost_customers, async |cell| {
    super::TRACES.lock().expect("traces").clear();
    set_billing_observer(Some(Box::new(|trace, _, _| {
        super::TRACES.lock().expect("traces").push(trace.clone());
    })));
    through_the_stages(cell, super::write, super::ask).await
});

const OTHER: &str = "conformance2";
static TRACES: Mutex<Vec<IoTraceSnapshot>> = Mutex::new(Vec::new());

/// Id, customer, status, vector. A question is close to `[1, 0]`: the two nearest
/// tickets do not qualify, so a filter or a join after the top 2 leaves none.
const TICKETS: [(&str, &str, &str, [f32; 2]); 6] = [
    ("stayed", "kim", "open", [1.0, 0.0]),
    ("closed", "ann", "closed", [1.0, 0.1]),
    ("near", "ann", "open", [1.0, 0.3]),
    ("next", "bob", "open", [1.0, 0.6]),
    ("far", "ann", "open", [0.0, 3.0]),
    ("nobody", "zoe", "open", [1.0, 0.2]),
];

async fn write(cell: &mut Cell) {
    cell.create().await;
    let (http, base) = cell.server.rest_client().expect("REST client");
    let post = async |tenant: &str, path: &str, body: serde_json::Value| {
        let answer = http
            .post(format!("{base}/api/v2/collections{path}"))
            .header("X-Tenant-ID", tenant)
            .json(&body)
            .send()
            .await
            .expect("send");
        assert!(answer.status().is_success(), "{path}: {answer:?}");
    };
    let create = json!({"name": TABLE, "dimension": 2, "engine": "sst"});
    post(OTHER, "", create).await;
    for (tenant, prefix) in [(TENANT, ""), (OTHER, "other_")] {
        let records: Vec<_> = TICKETS
            .iter()
            .map(|(id, customer, status, vector)| {
                let props = json!({"customer": customer, "ticket": {"status": status}});
                json!({"id": format!("{prefix}{id}"), "vector": vector, "props": props})
            })
            .collect();
        let path = format!("/{TABLE}/records/batch");
        post(tenant, &path, json!({"records": records})).await;
        let client = cell.sql_of(tenant).await;
        let insert = format!(
            "INSERT INTO customers VALUES ('ann', '{prefix}pro', true), \
             ('bob', '{prefix}free', true), ('kim', '{prefix}pro', false)"
        );
        for sql in [
            "CREATE TABLE customers (id TEXT PRIMARY KEY, plan TEXT, lost BOOLEAN)",
            &insert,
        ] {
            let done = client.simple_query(sql).await;
            done.unwrap_or_else(|e| panic!("{sql}: {}", db_err(&e)));
        }
    }
}

async fn ask(cell: &mut Cell, stage: &str) {
    if stage == "flushed" {
        cell.flush_table(OTHER, TABLE).await;
        // `customers` has no vector column: its rows are in the relational record
        // store, which this flush does not reach.
    }
    let from = format!(
        "SELECT t.oid, c.plan FROM {TABLE} t JOIN customers c ON t.props->>'customer' = c.id \
         WHERE c.lost AND t.props->'ticket'->>'status' = 'open'"
    );
    for (tenant, prefix) in [(TENANT, ""), (OTHER, "other_")] {
        let client = cell.sql_of(tenant).await;
        let row = |id: &str, plan: &str| format!("{prefix}{id}|{prefix}{plan}");
        // The control: the same rows without the ranking.
        let join = format!("{from} ORDER BY t.oid");
        let want = vec![row("far", "pro"), row("near", "pro"), row("next", "free")];
        cell.expect(
            format!("{stage}/join {tenant}"),
            answer(&client, &join).await,
            Ok(want),
        );

        // The first and the second time: what a cold and a warm read cost.
        let [x, y] = Cell::near_hr1();
        let m1 = format!("{from} ORDER BY t.embedding <-> '[{x},{y}]' LIMIT 2");
        let want = vec![row("near", "pro"), row("next", "free")];
        for run in ["first", "second"] {
            TRACES.lock().expect("traces").clear();
            let start = std::time::Instant::now();
            let got = answer(&client, &m1).await;
            let took = start.elapsed();
            let returned: usize = got.iter().flatten().map(String::len).sum();
            // The trace is reported when its scope ends, which can be after the answer.
            for _ in 0..40 {
                if !TRACES.lock().expect("traces").is_empty() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            for t in TRACES.lock().expect("traces").iter() {
                println!(
                    "M1 {stage} {tenant} {run}: {} gets, {} range gets, {} bytes read, \
                     {returned} bytes returned, {took:?}",
                    t.get_ops, t.range_gets, t.bytes_read
                );
            }
            cell.expect(format!("{stage}/m1 {tenant} {run}"), got, Ok(want.clone()));
        }
    }
}

/// The rows as `a|b`, or the server's error.
async fn answer(client: &Client, sql: &str) -> Result<Vec<String>, String> {
    let messages = client.simple_query(sql).await.map_err(|e| db_err(&e))?;
    let rows = messages.iter().filter_map(|message| match message {
        SimpleQueryMessage::Row(row) => Some(row),
        _ => None,
    });
    Ok(rows
        .map(|row| {
            let values: Vec<_> = (0..row.len())
                .map(|i| row.get(i).unwrap_or("null"))
                .collect();
            values.join("|")
        })
        .collect())
}
