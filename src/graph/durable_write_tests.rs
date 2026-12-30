// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A graph write that has answered success is in the graph's log on disk. Dropping a
//! service here is a crash: nothing is written on the way out.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use proximadb_graph_model::{PropertyValue, property_value::Value};

use super::{Edge, GraphOperationsService, Node};
use crate::proto::proximadb_v1::CreateGraphRequest;
use crate::services::graph_collection::GraphCollectionService;

const GRAPH: &str = "g";

fn properties(text: &str) -> HashMap<String, PropertyValue> {
    let value = Some(Value::StringValue(text.to_string()));
    HashMap::from([("text".to_string(), PropertyValue { value })])
}

fn node(id: &str, text: &str) -> Node {
    Node {
        id: id.to_string(),
        labels: vec![format!("label-{text}")],
        properties: properties(text),
        embedding: None,
        created_at_ms: 0,
        updated_at_ms: 0,
    }
}

/// Two edges with the same ends need two types.
fn edge(id: &str, text: &str) -> Edge {
    Edge {
        id: id.to_string(),
        from_node_id: "from".to_string(),
        to_node_id: "to".to_string(),
        edge_type: id.to_string(),
        properties: properties(text),
        weight: None,
        created_at_ms: 0,
        updated_at_ms: 0,
    }
}

async fn open(folder: &Path) -> GraphOperationsService {
    let collections = GraphCollectionService::new_with_recovery_at(folder.join("graphs.json"));
    let collections = collections.await.expect("the list of graphs");
    let mut service = GraphOperationsService::new_with_collection_service(Arc::new(collections));
    service.set_base_storage_url(format!("file://{}", folder.display()));
    service.recover_all_graphs().await.expect("recover");
    service
}

/// A graph with the nodes `from` and `to`.
async fn create(folder: &Path) -> GraphOperationsService {
    let service = open(folder).await;
    let request = CreateGraphRequest {
        graph_id: GRAPH.to_string(),
        ..Default::default()
    };
    let created = service.create_graph_collection(request).await;
    created.expect("create the graph");
    for id in ["from", "to"] {
        let created = service.create_node(GRAPH, node(id, "")).await;
        created.expect("create a node");
    }
    service
}

fn text(properties: &HashMap<String, PropertyValue>) -> Option<String> {
    match properties.get("text")?.value.as_ref()? {
        Value::StringValue(text) => Some(text.clone()),
        _ => None,
    }
}

/// A node and an edge of this id, both with the text `1`.
async fn node_and_edge(service: &GraphOperationsService, id: &str) {
    service
        .create_node(GRAPH, node(id, "1"))
        .await
        .expect("create a node");
    service
        .create_edge(GRAPH, edge(id, "1"))
        .await
        .expect("create an edge");
}

/// The text of the node and of the edge with this id.
async fn read(service: &GraphOperationsService, id: &str) -> [Option<String>; 2] {
    let id = id.to_string();
    let node = service.get_node(GRAPH, &id).await.expect("read a node");
    let edge = service.get_edge(GRAPH, &id).await.expect("read an edge");
    [
        node.and_then(|node| text(&node.properties)),
        edge.and_then(|edge| text(&edge.properties)),
    ]
}

fn both(text: &str) -> [Option<String>; 2] {
    [Some(text.to_string()), Some(text.to_string())]
}

#[tokio::test]
async fn what_was_written_is_there_after_a_crash() {
    let folder = tempfile::tempdir().expect("a folder");
    let service = create(folder.path()).await;
    for id in ["kept", "changed", "deleted"] {
        node_and_edge(&service, id).await;
    }
    for (batch, ids) in [("error", ["b1", "b2"]), ("", ["b3", "b4"])] {
        let nodes = ids.map(|id| node(id, "1")).to_vec();
        let created = match batch {
            "" => service.batch_create_nodes(GRAPH, nodes).await,
            _ => {
                service
                    .batch_create_nodes_with_strategy(GRAPH, nodes, batch)
                    .await
            }
        };
        assert_eq!(created.expect("create nodes").len(), 2);
        let edges = ids.map(|id| edge(id, "1")).to_vec();
        let created = service.batch_create_edges(GRAPH, edges).await;
        assert_eq!(created.expect("create edges").created.len(), 2);
    }
    drop(service);

    let service = open(folder.path()).await;
    for id in ["kept", "changed", "deleted", "b1", "b2", "b3", "b4"] {
        assert_eq!(read(&service, id).await, both("1"), "{id}");
    }
    let changed = service.update_node(GRAPH, node("changed", "2")).await;
    changed.expect("update a node");
    let changed = service.update_edge(GRAPH, edge("changed", "2")).await;
    changed.expect("update an edge");
    let deleted = service.delete_node(GRAPH, &"deleted".to_string()).await;
    assert!(deleted.expect("delete a node").is_some());
    let deleted = service.delete_edge(GRAPH, &"deleted".to_string()).await;
    assert!(deleted.expect("delete an edge").is_some());
    drop(service);

    let service = open(folder.path()).await;
    assert_eq!(read(&service, "kept").await, both("1"));
    assert_eq!(read(&service, "changed").await, both("2"));
    assert_eq!(read(&service, "deleted").await, [None, None]);
    // An update adds its labels to the node's (ADR-012), so `changed` keeps label-1.
    let label_1 = ids(&service, "label-1").await;
    for (id, there) in [("kept", true), ("changed", true), ("deleted", false)] {
        assert_eq!(label_1.contains(&id.to_string()), there, "label-1: {id}");
    }
    assert!(
        ids(&service, "label-2")
            .await
            .contains(&"changed".to_string())
    );
}

/// The ids of the nodes under `label`.
async fn ids(service: &GraphOperationsService, label: &str) -> Vec<String> {
    let found = service.query_nodes_by_label(GRAPH, label).await;
    let found = found.expect("query by label");
    found.iter().map(|node| node.id.clone()).collect()
}

/// The folder of the graph's log.
fn log_folder(folder: &Path) -> PathBuf {
    crate::graph::engines::test_folders::under(folder)
        .into_iter()
        .find(|path| path.is_dir() && path.ends_with("wal"))
        .expect("the graph has no log")
}

/// The log cannot be written while its folder has another name.
#[tokio::test]
async fn a_write_that_the_log_did_not_take_is_an_error_and_is_not_read() {
    let folder = tempfile::tempdir().expect("a folder");
    let service = create(folder.path()).await;
    for id in ["a", "b"] {
        node_and_edge(&service, id).await;
    }

    let wal = log_folder(folder.path());
    let away = folder.path().join("away");
    std::fs::rename(&wal, &away).expect("move the log away");
    let (a, b) = ("a".to_string(), "b".to_string());
    let refused = [
        service.create_node(GRAPH, node("c", "1")).await.is_err(),
        service.create_edge(GRAPH, edge("c", "1")).await.is_err(),
        service.update_node(GRAPH, node("a", "2")).await.is_err(),
        service.update_edge(GRAPH, edge("a", "2")).await.is_err(),
        service.delete_node(GRAPH, &b).await.is_err(),
        service.delete_edge(GRAPH, &b).await.is_err(),
        service
            .batch_create_nodes(GRAPH, vec![node("c", "1")])
            .await
            .is_err(),
        service
            .batch_create_edges(GRAPH, vec![edge("c", "1")])
            .await
            .is_err(),
    ];
    assert_eq!(refused, [true; 8]);
    let as_before = async |service: &GraphOperationsService| {
        assert_eq!(read(service, &a).await, both("1"));
        assert_eq!(read(service, &b).await, both("1"));
        assert_eq!(read(service, "c").await, [None, None]);
    };
    as_before(&service).await;

    std::fs::rename(&away, &wal).expect("move the log back");
    let created = service.create_node(GRAPH, node("d", "1")).await;
    created.expect("create a node");
    drop(service);
    let service = open(folder.path()).await;
    as_before(&service).await;
    assert_eq!(read(&service, "d").await[0].as_deref(), Some("1"));
}

/// A node whose delete the log did not take is still there, and still known to its unique
/// constraint: a node with the same value is refused until the delete goes through. So for
/// the hard delete of an entity, which detaches its edges first.
#[tokio::test]
async fn a_node_whose_delete_the_log_did_not_take_stays_in_its_unique_constraint() {
    let folder = tempfile::tempdir().expect("a folder");
    let service = create(folder.path()).await;
    service
        .create_node(GRAPH, node("a", "one"))
        .await
        .expect("create a");
    service
        .add_unique_constraint(GRAPH, "label-one", "text")
        .await
        .expect("the constraint");

    let wal = log_folder(folder.path());
    let away = folder.path().join("away");
    std::fs::rename(&wal, &away).expect("move the log away");
    assert!(service.delete_node(GRAPH, &"a".to_string()).await.is_err());
    std::fs::rename(&away, &wal).expect("move the log back");

    let same = service.create_node(GRAPH, node("b", "one")).await;
    assert!(
        same.is_err(),
        "a node with the value of one that is still there was created"
    );
    service
        .create_node(GRAPH, node("c", "two"))
        .await
        .expect("a node with another value");

    // The hard delete of an entity, which detaches its edges first.
    let wal = log_folder(folder.path());
    std::fs::rename(&wal, &away).expect("move the log away");
    let deleted = service.delete_node_detach(GRAPH, &"a".to_string()).await;
    std::fs::rename(&away, &wal).expect("move the log back");
    assert!(deleted.is_err(), "the log took the delete");
    assert!(
        service
            .get_node(GRAPH, &"a".to_string())
            .await
            .expect("read a")
            .is_some(),
        "the node is gone although its delete was not logged"
    );
    let same = service.create_node(GRAPH, node("e", "one")).await;
    assert!(
        same.is_err(),
        "the hard delete took the value out of the index before its log write"
    );
    service
        .delete_node_detach(GRAPH, &"a".to_string())
        .await
        .expect("the hard delete of a");
    service
        .create_node(GRAPH, node("d", "one"))
        .await
        .expect("the value is free again");
}
