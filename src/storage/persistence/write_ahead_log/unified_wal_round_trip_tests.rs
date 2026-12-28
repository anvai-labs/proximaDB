// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Every operation of the shared log is read back as it was written. One that is not stops
//! every later start.

use std::collections::HashMap;

use proximadb_data_model::test_support::every_kind;
use proximadb_graph_model::{
    Edge, EdgeUpdate, EmbeddingVersion, GraphOperation, Node, NodeUpdate, PropertyArray,
    PropertyObject, PropertyValue, property_value,
};
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};

use super::wal_operations::{
    DocumentOperation, MarkerKind, ObservabilityOperation, TimeSeriesOperation, UnifiedWALEntry,
    UnifiedWALOperation, UnifiedWALReader, UnifiedWALWriter, VectorOperation,
};
use crate::proto::proximadb_v1::{
    DocumentUpdate, LogEntry, MetricSample, SqlArray, SqlObject, SqlValue, sql_value,
};
use crate::storage::document::DocumentRecord;

/// One sample for each kind of an enum. A kind without a line here does not compile.
macro_rules! every {
    ($($kind:pat => $sample:expr),* $(,)?) => {{
        let samples = vec![$({
            let sample = $sample;
            assert!(matches!(&sample, $kind));
            sample
        }),*];
        for sample in &samples {
            match sample {
                $($kind => {}),*
            }
        }
        samples
    }};
}

// The maps below have one key each: two equal values then have one `Debug` text.

fn sql_values() -> Vec<SqlValue> {
    use sql_value::Value as V;
    let sql = |value| SqlValue { value: Some(value) };
    let array = |values: &[V]| {
        let values = values.iter().cloned().map(sql).collect();
        V::ArrayValue(SqlArray { values })
    };
    let object = |value| {
        let fields = HashMap::from([("k".to_string(), sql(value))]);
        V::ObjectValue(SqlObject { fields })
    };
    let mut values = every! {
        V::StringValue(_) => V::StringValue("é".to_string()),
        V::NumberValue(_) => V::NumberValue(0.1),
        V::BoolValue(_) => V::BoolValue(true),
        V::Int64Value(_) => V::Int64Value(i64::MIN),
        V::BytesValue(_) => V::BytesValue(vec![0, 0xc1, 0xff]),
        V::NullValue(_) => V::NullValue(0),
        V::ArrayValue(_) => array(&[]),
        V::ObjectValue(_) => object(V::NullValue(0)),
        V::JsonbValue(_) => V::JsonbValue(vec![0x81, 0xa1, b'a', 0x01]),
    };
    values.extend([
        V::Int64Value(i64::MAX),
        V::NumberValue(f64::NAN),
        V::NumberValue(f64::INFINITY),
        V::NumberValue(f64::NEG_INFINITY),
        V::NumberValue(-0.0),
        V::StringValue(String::new()),
        V::BytesValue(Vec::new()),
    ]);
    let nested = array(&values);
    values.extend([object(nested.clone()), nested]);
    let mut values: Vec<_> = values.into_iter().map(sql).collect();
    values.push(SqlValue { value: None });
    values
}

fn properties() -> Vec<HashMap<String, PropertyValue>> {
    use property_value::Value as V;
    let some = |value| PropertyValue { value: Some(value) };
    let one = |value| HashMap::from([("k".to_string(), value)]);
    let mut values = every! {
        V::StringValue(_) => V::StringValue("é".to_string()),
        V::IntValue(_) => V::IntValue(i64::MIN),
        V::DoubleValue(_) => V::DoubleValue(f64::NAN),
        V::BoolValue(_) => V::BoolValue(true),
        V::BytesValue(_) => V::BytesValue(vec![0, 0xff]),
        V::ArrayValue(_) => V::ArrayValue(PropertyArray {
            values: vec![some(V::IntValue(1)), PropertyValue { value: None }],
        }),
        V::ObjectValue(_) => V::ObjectValue(PropertyObject {
            fields: one(some(V::DoubleValue(0.1))),
        }),
        V::VectorValue(_) => V::VectorValue(vec![1.0, f32::MIN_POSITIVE]),
    };
    values.push(V::DoubleValue(f64::INFINITY));
    let mut values: Vec<_> = values.into_iter().map(some).collect();
    values.push(PropertyValue { value: None });
    values.into_iter().map(one).collect()
}

fn trees() -> impl Iterator<Item = HashMap<String, ProximaTreeNode>> {
    let one = |node| HashMap::from([("k".to_string(), node)]);
    every_kind().into_iter().flat_map(move |value| {
        let value = ProximaTreeNode::Value(value);
        [one(ProximaTreeNode::Object(one(value.clone()))), one(value)]
    })
}

fn records() -> Vec<ProximaRecord> {
    trees()
        .map(|props| ProximaRecord {
            oid: "r".to_string(),
            props,
            embeddings: vec![EmbeddingCell::new_fp32("m", "v", 2, vec![0.1, 0.2])],
            ..Default::default()
        })
        .collect()
}

fn vector_operations() -> Vec<VectorOperation> {
    let collection_id = "c".to_string();
    let record = records().remove(0);
    every! {
        VectorOperation::AddVector { .. } => VectorOperation::AddVector {
            collection_id: collection_id.clone(),
            record: record.clone(),
        },
        VectorOperation::UpdateVector { .. } => VectorOperation::UpdateVector {
            collection_id: collection_id.clone(),
            record,
        },
        VectorOperation::DeleteVector { .. } => VectorOperation::DeleteVector {
            collection_id: collection_id.clone(),
            vector_id: "r".to_string(),
        },
        VectorOperation::BatchVectors { .. } => VectorOperation::BatchVectors {
            collection_id,
            records: records(),
        },
    }
}

fn graph_operations() -> Vec<GraphOperation> {
    let (graph_id, id) = ("g".to_string(), "n".to_string());
    let embedding = EmbeddingVersion {
        model_id: "m".to_string(),
        vector: vec![0.5],
        dimension: 1,
        model_params: HashMap::from([("k".to_string(), "v".to_string())]),
        ..Default::default()
    };
    let nodes = properties().into_iter().map(|properties| Node {
        id: id.clone(),
        labels: vec!["L".to_string()],
        properties,
        embedding: Some(embedding.clone()),
        created_at_ms: 1,
        updated_at_ms: 2,
    });
    let create = |node| GraphOperation::CreateNode {
        graph_id: graph_id.clone(),
        node,
    };
    let of_an_edge = properties().remove(0);
    every! {
        GraphOperation::CreateNode { .. } => create(Node::default()),
        GraphOperation::UpdateNode { .. } => GraphOperation::UpdateNode {
            graph_id: graph_id.clone(),
            node_id: id.clone(),
            update: NodeUpdate {
                labels: Some(Vec::new()),
                properties: Some(of_an_edge.clone()),
                embedding: Some(embedding.clone()),
            },
        },
        GraphOperation::DeleteNode { .. } => GraphOperation::DeleteNode {
            graph_id: graph_id.clone(),
            node_id: id.clone(),
        },
        GraphOperation::CreateEdge { .. } => GraphOperation::CreateEdge {
            graph_id: graph_id.clone(),
            edge: Edge {
                id: "e".to_string(),
                properties: of_an_edge.clone(),
                weight: Some(f64::NEG_INFINITY),
                ..Default::default()
            },
        },
        GraphOperation::UpdateEdge { .. } => GraphOperation::UpdateEdge {
            graph_id: graph_id.clone(),
            edge_id: "e".to_string(),
            update: EdgeUpdate {
                properties: Some(of_an_edge),
                weight: None,
            },
        },
        GraphOperation::DeleteEdge { .. } => GraphOperation::DeleteEdge {
            graph_id: graph_id.clone(),
            edge_id: "e".to_string(),
        },
        GraphOperation::BatchOperation { .. } => GraphOperation::BatchOperation {
            operations: nodes.map(create).collect(),
        },
        GraphOperation::CreateEdgeIndex { .. } => GraphOperation::CreateEdgeIndex {
            graph_id: graph_id.clone(),
            index_config: "{}".to_string(),
        },
        GraphOperation::DropEdgeIndex { .. } => GraphOperation::DropEdgeIndex {
            graph_id: graph_id.clone(),
            index_name: "i".to_string(),
        },
    }
}

fn document_operations() -> Vec<DocumentOperation> {
    let (collection_id, document_id) = ("c".to_string(), "d".to_string());
    let documents: Vec<_> = trees()
        .map(|props| DocumentRecord {
            id: document_id.clone(),
            props,
            version: 1,
            collection_id: collection_id.clone(),
            updated_at_ns: 1,
            schema_id: Some("s".to_string()),
            document_type: None,
        })
        .collect();
    let mut updates: Vec<_> = sql_values()
        .into_iter()
        .map(|value| DocumentUpdate {
            operation: 1,
            path: "a.b".to_string(),
            value: Some(value),
        })
        .collect();
    updates.push(DocumentUpdate::default());
    every! {
        DocumentOperation::InsertDocument { .. } => DocumentOperation::InsertDocument {
            collection_id: collection_id.clone(),
            document: documents[0].clone(),
        },
        DocumentOperation::UpsertCanonicalDocumentRecord { .. } => {
            DocumentOperation::UpsertCanonicalDocumentRecord {
                collection_id: collection_id.clone(),
                record: records().remove(0),
            }
        },
        DocumentOperation::UpdateDocument { .. } => DocumentOperation::UpdateDocument {
            collection_id: collection_id.clone(),
            document_id: document_id.clone(),
            updates,
            new_version: 2,
        },
        DocumentOperation::DeleteDocument { .. } => DocumentOperation::DeleteDocument {
            collection_id: collection_id.clone(),
            document_id: document_id.clone(),
        },
        DocumentOperation::DeleteCanonicalDocumentRecord { .. } => {
            DocumentOperation::DeleteCanonicalDocumentRecord {
                collection_id: collection_id.clone(),
                document_id,
                record_oid: "r".to_string(),
            }
        },
        DocumentOperation::BatchDocuments { .. } => DocumentOperation::BatchDocuments {
            collection_id: collection_id.clone(),
            documents,
        },
        DocumentOperation::CreateCollection { .. } => DocumentOperation::CreateCollection {
            collection_id: collection_id.clone(),
            config_json: "{}".to_string(),
        },
        DocumentOperation::DeleteCollection { .. } => {
            DocumentOperation::DeleteCollection { collection_id }
        },
    }
}

fn observability_operations() -> Vec<ObservabilityOperation> {
    let namespace = "n".to_string();
    let logs: Vec<_> = sql_values()
        .into_iter()
        .map(|value| LogEntry {
            timestamp_ns: 1,
            severity: 2,
            message: "m".to_string(),
            fields: HashMap::from([("k".to_string(), value)]),
            source: None,
            service: Some("s".to_string()),
        })
        .collect();
    let metric = |value| MetricSample {
        name: "m".to_string(),
        timestamp_ns: 1,
        value,
        labels: HashMap::from([("k".to_string(), "v".to_string())]),
    };
    every! {
        ObservabilityOperation::WriteLog { .. } => ObservabilityOperation::WriteLog {
            namespace: namespace.clone(),
            log: logs[0].clone(),
        },
        ObservabilityOperation::WriteLogs { .. } => ObservabilityOperation::WriteLogs {
            namespace: namespace.clone(),
            logs,
        },
        ObservabilityOperation::WriteMetric { .. } => ObservabilityOperation::WriteMetric {
            namespace: namespace.clone(),
            metric: metric(f64::NAN),
        },
        ObservabilityOperation::WriteMetrics { .. } => ObservabilityOperation::WriteMetrics {
            namespace: namespace.clone(),
            metrics: vec![metric(0.1), metric(f64::INFINITY)],
        },
        ObservabilityOperation::WriteSpan { .. } => ObservabilityOperation::WriteSpan {
            namespace: namespace.clone(),
            span_json: "{}".to_string(),
        },
        ObservabilityOperation::CreateNamespace { .. } => ObservabilityOperation::CreateNamespace {
            namespace: namespace.clone(),
            config_json: "{}".to_string(),
        },
        ObservabilityOperation::DeleteNamespace { .. } => {
            ObservabilityOperation::DeleteNamespace { namespace }
        },
    }
}

fn time_series_operations() -> Vec<TimeSeriesOperation> {
    let collection_id = "c".to_string();
    every! {
        TimeSeriesOperation::InsertRecord { .. } => TimeSeriesOperation::InsertRecord {
            collection_id: collection_id.clone(),
            timestamp_ms: i64::MIN,
            record: records().remove(0),
        },
        TimeSeriesOperation::InsertOHLC { .. } => TimeSeriesOperation::InsertOHLC {
            collection_id: collection_id.clone(),
            symbol: "s".to_string(),
            timestamp_ms: 1,
            open: 0.1,
            high: f64::INFINITY,
            low: f64::NEG_INFINITY,
            close: f64::NAN,
            volume: i64::MAX,
        },
        TimeSeriesOperation::CreatePartition { .. } => TimeSeriesOperation::CreatePartition {
            collection_id: collection_id.clone(),
            partition_key_ms: 1,
        },
        TimeSeriesOperation::DropPartition { .. } => TimeSeriesOperation::DropPartition {
            collection_id,
            partition_key_ms: 1,
        },
    }
}

fn operations() -> Vec<UnifiedWALOperation> {
    use UnifiedWALOperation as Op;
    let of_the_modalities: Vec<Op> = vector_operations()
        .into_iter()
        .map(Op::VectorOp)
        .chain(graph_operations().into_iter().map(Op::GraphOp))
        .chain(document_operations().into_iter().map(Op::DocumentOp))
        .chain(
            observability_operations()
                .into_iter()
                .map(Op::ObservabilityOp),
        )
        .chain(time_series_operations().into_iter().map(Op::TimeSeriesOp))
        .collect();
    let mut operations = every! {
        Op::VectorOp(_) => Op::VectorOp(vector_operations().remove(0)),
        Op::GraphOp(_) => Op::GraphOp(graph_operations().remove(0)),
        Op::DocumentOp(_) => Op::DocumentOp(document_operations().remove(0)),
        Op::ObservabilityOp(_) => Op::ObservabilityOp(observability_operations().remove(0)),
        Op::HybridOp { .. } => Op::HybridOp {
            vector_ops: vector_operations(),
            graph_ops: graph_operations(),
            transaction_id: "t".to_string(),
        },
        Op::BatchOp { .. } => Op::BatchOp {
            operations: of_the_modalities.clone(),
            batch_id: Some("b".to_string()),
        },
        Op::TimeSeriesOp(_) => Op::TimeSeriesOp(time_series_operations().remove(0)),
        Op::Checkpoint { .. } => Op::Checkpoint {
            sequence_number: u64::MAX,
            timestamp_ms: 1,
            collections: vec!["c".to_string()],
            graphs: Vec::new(),
            document_collections: Vec::new(),
            observability_namespaces: Vec::new(),
        },
        Op::GraphMarker(MarkerKind::CanonicalEmission(_)) => {
            Op::GraphMarker(MarkerKind::CanonicalEmission(7))
        },
    };
    operations.extend(of_the_modalities);
    operations
}

#[tokio::test]
async fn every_operation_is_read_back() -> anyhow::Result<()> {
    let operations = operations();
    let mut lost = Vec::new();
    for operation in &operations {
        let written = format!("{operation:?}");
        let frame = bincode::serialize(&UnifiedWALEntry::new(1, operation.clone()))?;
        let problem = match bincode::deserialize::<UnifiedWALEntry>(&frame) {
            Err(error) => error.to_string(),
            Ok(read) if !read.verify_checksum() => "the checksum differs".to_string(),
            // The types have no equality of their own, and a map prints its entries in
            // another order in every value, so they are compared as JSON, which sorts the
            // keys of a map. JSON does not tell apart a missing value and a null value, NaN
            // and infinity, or the two zeros: bincode writes none of them in two ways.
            Ok(read)
                if serde_json::to_value(&read.operation).ok()
                    != serde_json::to_value(operation).ok() =>
            {
                format!("read as {:?}", read.operation)
            }
            Ok(_) => continue,
        };
        let start: String = written.chars().take(80).collect();
        lost.push(format!("{start}…: {problem}"));
    }
    assert!(lost.is_empty(), "{}", lost.join("\n"));

    let folder = tempfile::tempdir()?;
    let path = folder.path().to_string_lossy().into_owned();
    let mut writer = UnifiedWALWriter::new(path.clone()).await?;
    for operation in &operations {
        writer.append(operation.clone()).await?;
    }
    writer.flush().await?;
    let read = UnifiedWALReader::new(path).await?.read_all().await?;
    assert_eq!(read.len(), operations.len());
    Ok(())
}
