// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A compaction that a client asks for, at every surface that takes the request:
//! done, or refused as not supported, and then nothing has changed.

use std::sync::Arc;

use arrow_array::types::Float32Type;
use arrow_array::{ArrayRef, FixedSizeListArray, RecordBatch, StringArray};
use proximadb::proto::proximadb_v2::V2QueryRequest;
use proximadb::proto::proximadb_v2::proxima_record_service_client::ProximaRecordServiceClient;
use serde_json::{Value, json};

use super::harness::{Cell, Engine, ROWS, TABLE, as_tenant};
use crate::pg_server::db_err;

super::cells!(@run a_request_is_done_or_refused, async |cell| super::ask(cell).await);

async fn ask(cell: &mut Cell) {
    // Two segments, and a row that no flush has written.
    cell.create().await;
    cell.write(&ROWS[..2]).await;
    cell.flush().await;
    cell.write(&ROWS[2..3]).await;
    cell.flush().await;
    cell.write(&ROWS[3..]).await;
    let files = cell.files().await;

    let done = cell.engine == Engine::Sst;
    let path = format!("/{TABLE}/compact");
    let full = cell.rest("POST", &path, Some(json!({"full": true}))).await;
    if done {
        let merged = (&full.1["segments_before"], &full.1["segments_after"]);
        cell.expect("full/segments".into(), merged, (&json!(2), &json!(1)));
    }
    let mut answers = vec![("rest full", rest(full), "501")];
    let plain = cell.rest("POST", &path, None).await;
    answers.push(("rest", rest(plain), "501"));
    let sql = cell.sql().await;
    for (at, statement) in [
        ("sql", "COMPACT TABLE docs"),
        ("sql full", "COMPACT TABLE docs FULL"),
    ] {
        let answer = sql.simple_query(statement).await;
        let answer = answer.map(|_| ()).map_err(|e| db_err(&e));
        answers.push((at, answer, "[0A000]"));
    }
    // SQL over REST has no `COMPACT TABLE` (TD-COMPACT-18).
    let over_grpc = grpc_sql(cell, "COMPACT TABLE docs").await;
    answers.push(("grpc sql", over_grpc, "Unimplemented"));
    for action in ["compact_collection", "flush_and_compact"] {
        answers.push((action, flight_action(cell, action).await, "Unimplemented"));
    }
    answers.push(("flight put", flight_put(cell).await, "Unimplemented"));

    for (at, answer, code) in answers {
        let refused = answer
            .as_ref()
            .is_err_and(|e| e.starts_with(code) && e.contains("cannot be compacted by a request"));
        let as_wanted = if done { answer.is_ok() } else { refused };
        println!("{at}: {answer:?}");
        cell.expect(at.to_string(), (as_wanted, answer.clone()), (true, answer));
    }

    if !done {
        let now = cell.files().await;
        cell.expect("after/files".to_string(), now, files);
    }
    let ten = json!({"limit": 10});
    let scan = format!("/{TABLE}/records/scan");
    let mut ids = Cell::ids(cell.rest("POST", &scan, Some(ten)).await, "records");
    if let Ok(ids) = &mut ids {
        ids.sort();
    }
    // The put that asks for a compaction writes its row only when it can have one.
    let put = done.then_some("put");
    let want = ROWS.iter().map(|row| row.0).chain(put).map(String::from);
    cell.expect("after/rows".to_string(), ids, Ok(want.collect()));
}

fn rest((status, body): (u16, Value)) -> Result<(), String> {
    match status {
        200..300 => Ok(()),
        _ => Err(format!("{status}: {body}")),
    }
}

fn grpc(status: tonic::Status) -> String {
    format!("{:?}: {}", status.code(), status.message())
}

async fn grpc_sql(cell: &Cell, query: &str) -> Result<(), String> {
    let mut client = ProximaRecordServiceClient::connect(cell.server.grpc_endpoint())
        .await
        .expect("connect to gRPC");
    let request = as_tenant(V2QueryRequest {
        query: query.to_string(),
        ..Default::default()
    });
    let answer = client.execute_query(request).await;
    answer.map(|_| ()).map_err(grpc)
}

async fn flight_action(cell: &Cell, action: &str) -> Result<(), String> {
    let request = as_tenant(arrow_flight::Action {
        r#type: action.to_string(),
        body: json!({"collection_id": TABLE}).to_string().into(),
    });
    let answer = cell.flight().await.do_action(request).await;
    let answer = answer.map_err(grpc)?.into_inner().message().await;
    answer.map(|_| ()).map_err(grpc)
}

/// Insert the row `put` with a request for a compaction after it.
async fn flight_put(cell: &Cell) -> Result<(), String> {
    let vector = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        [Some([Some(1.0), Some(1.0)])],
        2,
    );
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(StringArray::from(vec!["put"])) as ArrayRef),
        ("vector", Arc::new(vector) as ArrayRef),
    ])
    .expect("a batch");
    let mut frames =
        arrow_flight::utils::batches_to_flight_data(&batch.schema(), [&batch]).expect("frames");
    let command = json!({"collection_id": TABLE, "trigger_compaction": true}).to_string();
    frames[0].flight_descriptor = Some(arrow_flight::FlightDescriptor::new_cmd(command));
    let request = as_tenant(futures::stream::iter(frames));
    let answer = cell.flight().await.do_put(request).await;
    let answer = answer.map_err(grpc)?.into_inner().message().await;
    answer.map(|_| ()).map_err(grpc)
}
