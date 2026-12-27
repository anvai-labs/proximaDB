// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Deleted rows: a scan, a search, a read by id, and Arrow Flight's export of
//! segment files (a ticket of the type `arrow_file`).

use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{decode::FlightRecordBatchStream, error::FlightError};
use futures::TryStreamExt;
use serde_json::json;

use super::harness::{Cell, TABLE, TENANT};

super::cells!(
    no_deleted_row,
    super::write_and_delete,
    super::ask_no_deleted_row
);

/// One delete reaches the same file as its row, the other a later file.
async fn write_and_delete(cell: &mut Cell) {
    cell.write_the_rows().await;
    delete(cell, "hr1").await;
    cell.flush().await;
    delete(cell, "hr2").await;
}

async fn delete(cell: &Cell, id: &str) {
    let path = format!("/{TABLE}/records/{id}");
    let (status, body) = cell.rest("DELETE", &path, None).await;
    assert!(status < 300, "delete {id}: {status} {body}");
}

/// No read returns a deleted row. For the export that means: the files hold the
/// live rows and no other, so a client that reads all of them gets the collection.
async fn ask_no_deleted_row(cell: &mut Cell, stage: &str) {
    let live = vec!["eng1".to_string(), "eng2".to_string()];
    let near = json!({"vector": Cell::near_hr1(), "top_k": 10});
    for (path, list, body) in [
        ("records/scan", "records", json!({"limit": 10})),
        ("search", "results", near),
    ] {
        let url = format!("/{TABLE}/{path}");
        let mut ids = Cell::ids(cell.rest("POST", &url, Some(body)).await, list);
        if let Ok(ids) = &mut ids {
            ids.sort();
        }
        cell.expect(format!("{stage}/{path}"), ids, Ok(live.clone()));
    }
    // `eng1` shows that a read by id finds what is there.
    for (id, want) in [("eng1", "200"), ("hr1", "404"), ("hr2", "404")] {
        let url = format!("/{TABLE}/records/{id}");
        let (status, _) = cell.rest("GET", &url, None).await;
        cell.expect(
            format!("{stage}/rest {id}"),
            status.to_string(),
            want.into(),
        );
    }
    if stage == "unflushed" {
        return;
    }
    let channel = tonic::transport::Endpoint::from_shared(cell.server.flight_url())
        .expect("a Flight address")
        .connect()
        .await
        .expect("connect to Flight");
    let mut flight = FlightServiceClient::new(channel);
    let mut served: Result<Vec<String>, String> = Ok(Vec::new());
    for file in cell.files().await {
        let answer = export(&mut flight, &file).await;
        println!("{stage}: {file}: {answer:?}");
        served = served.and_then(|mut all| {
            all.extend(answer?);
            all.sort();
            Ok(all)
        });
    }
    cell.expect(format!("{stage}/flight"), served, Ok(live));
}

async fn export(
    flight: &mut FlightServiceClient<tonic::transport::Channel>,
    file: &str,
) -> Result<Vec<String>, String> {
    let ticket = json!({"type": "arrow_file", "collection_id": TABLE, "file_path": file});
    let ticket = arrow_flight::Ticket {
        ticket: ticket.to_string().into(),
    };
    let answer = flight
        .do_get(as_tenant(ticket))
        .await
        .map_err(|e| format!("{:?}: {}", e.code(), e.message()))?;
    let frames = answer
        .into_inner()
        .map_err(|status| FlightError::Tonic(Box::new(status)));
    let batches: Vec<arrow_array::RecordBatch> =
        FlightRecordBatchStream::new_from_flight_data(frames)
            .try_collect()
            .await
            .map_err(|e| e.to_string())?;
    let mut ids = Vec::new();
    for batch in &batches {
        let column = batch
            .column_by_name("id")
            .ok_or_else(|| format!("no id column in {:?}", batch.schema()))?;
        for row in 0..batch.num_rows() {
            let id = arrow::util::display::array_value_to_string(column, row);
            ids.push(id.map_err(|e| e.to_string())?);
        }
    }
    Ok(ids)
}

fn as_tenant<T>(message: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    let tenant = TENANT.parse().expect("tenant metadata");
    request.metadata_mut().insert("x-tenant-id", tenant);
    request
}
