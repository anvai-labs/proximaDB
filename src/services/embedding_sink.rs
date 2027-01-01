/*
 * Copyright 2025 ProximaDB
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

//! The embedding drainer's way into a collection: each embedded batch is an upsert of the
//! record API. The rows go into the unified log as every other record write does, so a read
//! by id, a scan and an `UPDATE` meet them there, and a row whose id is held is replaced
//! (TD-EMBEDREAD-1). No path writes a segment past the log.

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
use proximadb_runtime::RecordOpsPort;

use crate::services::embedding_drainer::{
    DrainerInsertSink, EmbeddedRecord, FinalRefusal, RetryableRefusal,
};

/// The sink the drainer writes to in the server.
pub struct RecordUpsertSink {
    record_ops: Arc<dyn RecordOpsPort>,
}

impl RecordUpsertSink {
    pub fn new(record_ops: Arc<dyn RecordOpsPort>) -> Self {
        Self { record_ops }
    }
}

/// Lift one [`EmbeddedRecord`] into a [`ProximaRecord`]. The text and the metadata are stored
/// as props, as the synchronous insert surfaces store them.
fn project_embedded_record(r: EmbeddedRecord, tenant_id: &str, now_ns: i64) -> ProximaRecord {
    let mut props = std::collections::HashMap::new();
    props.insert(
        "text".to_string(),
        ProximaTreeNode::Value(ProximaValue::String(r.text)),
    );
    for (k, v) in r.metadata {
        props.insert(k, ProximaTreeNode::Value(ProximaValue::String(v)));
    }
    // #950: the tenant must be queryable, not just carried on the isolation
    // field — metadata filters and record GET read `props`. The envelope
    // metadata normally carries the producer's stamp already; this makes the
    // sink self-sufficient (server value wins over any conflicting metadata).
    if !tenant_id.is_empty() {
        props.insert(
            "tenant_id".to_string(),
            ProximaTreeNode::Value(ProximaValue::String(tenant_id.to_string())),
        );
    }
    let (values, precision) = match r.target_precision {
        None | Some(proximadb_records::EmbeddingScalarType::Fp32) => (
            proximadb_records::EmbeddingValues::Fp32(r.vector),
            proximadb_records::EmbeddingScalarType::Fp32,
        ),
        Some(target) => (
            proximadb_records::EmbeddingValues::from_fp32_lossy(&r.vector, target),
            target,
        ),
    };
    ProximaRecord {
        oid: r.oid.clone(),
        local_id: Some(r.oid),
        tenant_id: tenant_id.to_string(),
        created_at_ns: now_ns,
        updated_at_ns: now_ns,
        origin: Some("v3_async_drainer".to_string()),
        props,
        embeddings: vec![EmbeddingCell {
            model_id: "native".to_string(),
            modality: "dense_vector".to_string(),
            dim: r.vector_dim,
            values,
            precision,
            ..Default::default()
        }],
        ..ProximaRecord::default()
    }
}

#[async_trait]
impl DrainerInsertSink for RecordUpsertSink {
    async fn insert(
        &self,
        target_collection: &str,
        tenant_id: &str,
        records: Vec<EmbeddedRecord>,
    ) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let now_ns = chrono::Utc::now()
            .timestamp_millis()
            .saturating_mul(1_000_000);
        let records: Vec<ProximaRecord> = records
            .into_iter()
            .map(|r| project_embedded_record(r, tenant_id, now_ns))
            .collect();
        // One batch may carry an id twice; a record write takes one copy of it.
        let records = proximadb_records::newest_copies(records);
        let result = self
            .record_ops
            .upsert_record_batch(target_collection, records, Some(tenant_id))
            .await?;
        // The drainer acknowledges its queue only on Ok.
        if result.success {
            return Ok(());
        }
        let message = format!(
            "embedded write into '{target_collection}' failed: {}",
            result.errors.join("; ")
        );
        Err(write_failure(result.error_code.as_deref(), message))
    }
}

/// A write refused for the state the server is in now is marked to be tried again, and one
/// that can never pass as final.
fn write_failure(code: Option<&str>, message: String) -> anyhow::Error {
    match code {
        Some("WAL_BACKPRESSURE" | "WAL_LANE_REJECTED" | "LEASE_NOT_HELD" | "WAL_WRITE_ERROR") => {
            RetryableRefusal(message).into()
        }
        Some("NOT_FOUND") => FinalRefusal(message).into(),
        _ => anyhow::anyhow!(message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_refusal_for_now_is_marked_to_be_tried_again() {
        for (code, again) in [
            (Some("WAL_BACKPRESSURE"), true),
            (Some("WAL_LANE_REJECTED"), true),
            (Some("LEASE_NOT_HELD"), true),
            (Some("WAL_WRITE_ERROR"), true),
            (Some("NOT_FOUND"), false),
            (Some("RECORD_INSERT_FAILED"), false),
            (None, false),
        ] {
            let error = write_failure(code, "refused".to_string());
            assert_eq!(error.is::<RetryableRefusal>(), again, "{code:?}");
            assert_eq!(
                error.is::<FinalRefusal>(),
                code == Some("NOT_FOUND"),
                "{code:?}"
            );
        }
    }

    fn make_embedded(
        target_precision: Option<proximadb_records::EmbeddingScalarType>,
    ) -> EmbeddedRecord {
        EmbeddedRecord {
            oid: "rec-1".to_string(),
            text: "hello world".to_string(),
            vector: vec![1.0, 2.0, 3.0, 4.0],
            vector_dim: 4,
            metadata: std::collections::HashMap::new(),
            target_precision,
        }
    }

    #[test]
    fn project_embedded_record_defaults_to_fp32_when_target_is_none() {
        let r = project_embedded_record(make_embedded(None), "tenant-a", 1_000);
        assert_eq!(r.embeddings.len(), 1);
        assert_eq!(
            r.embeddings[0].values,
            proximadb_records::EmbeddingValues::Fp32(vec![1.0, 2.0, 3.0, 4.0])
        );
        assert_eq!(
            r.embeddings[0].precision,
            proximadb_records::EmbeddingScalarType::Fp32
        );
    }

    #[test]
    fn project_embedded_record_stays_fp32_when_target_is_explicit_fp32() {
        let r = project_embedded_record(
            make_embedded(Some(proximadb_records::EmbeddingScalarType::Fp32)),
            "tenant-a",
            1_000,
        );
        assert_eq!(
            r.embeddings[0].values,
            proximadb_records::EmbeddingValues::Fp32(vec![1.0, 2.0, 3.0, 4.0])
        );
        assert_eq!(
            r.embeddings[0].precision,
            proximadb_records::EmbeddingScalarType::Fp32
        );
    }

    #[test]
    fn project_embedded_record_coerces_to_fp16_when_target_is_fp16() {
        let r = project_embedded_record(
            make_embedded(Some(proximadb_records::EmbeddingScalarType::Fp16)),
            "tenant-a",
            1_000,
        );
        assert_eq!(
            r.embeddings[0].precision,
            proximadb_records::EmbeddingScalarType::Fp16
        );
        match &r.embeddings[0].values {
            proximadb_records::EmbeddingValues::Fp16(vs) => {
                let expected: Vec<half::f16> = [1.0_f32, 2.0, 3.0, 4.0]
                    .iter()
                    .map(|&x| half::f16::from_f32(x))
                    .collect();
                assert_eq!(vs, &expected);
            }
            other => panic!("expected Fp16, got {:?}", other.scalar_type()),
        }
    }

    /// #950: the queued /documents path must persist a queryable tenant stamp.
    /// The isolation field AND the `tenant_id` prop (what metadata filters and
    /// record GET read) both carry the request tenant, and the server value
    /// overrides a conflicting client-supplied `tenant_id` metadata entry.
    #[test]
    fn project_embedded_record_stamps_tenant_field_and_prop() {
        let mut embedded = make_embedded(None);
        embedded
            .metadata
            .insert("tenant_id".to_string(), "spoofed".to_string());
        embedded
            .metadata
            .insert("source".to_string(), "uat".to_string());
        let r = project_embedded_record(embedded, "demo1", 1_000);
        assert_eq!(r.tenant_id, "demo1");
        assert_eq!(
            r.props.get("tenant_id"),
            Some(&ProximaTreeNode::Value(ProximaValue::String(
                "demo1".to_string()
            ))),
            "server tenant must win over client-supplied metadata"
        );
        assert_eq!(
            r.props.get("source"),
            Some(&ProximaTreeNode::Value(ProximaValue::String(
                "uat".to_string()
            ))),
            "user metadata must survive the envelope"
        );
    }

    #[test]
    fn project_embedded_record_coerces_to_bf16_when_target_is_bf16() {
        let r = project_embedded_record(
            make_embedded(Some(proximadb_records::EmbeddingScalarType::Bf16)),
            "tenant-a",
            1_000,
        );
        assert_eq!(
            r.embeddings[0].precision,
            proximadb_records::EmbeddingScalarType::Bf16
        );
        assert!(matches!(
            r.embeddings[0].values,
            proximadb_records::EmbeddingValues::Bf16(_)
        ));
    }
}
