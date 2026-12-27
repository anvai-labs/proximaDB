// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use proximadb_block_format::{ShredColumn, VectorQuant};
use proximadb_storage_common::pax_block::PaxCompactionInputFacts;

use super::segment_format::{PaxCompactionInputTiers, merge_input_schema_fingerprints};

/// Facts retained across a pass. The first shred map and the first defined
/// rerank quant preserve the input ordering. Fingerprints retain conflicts.
pub(super) struct CompactionInputMetadata {
    saw_pax_vectors: bool,
    saw_other_vectors: bool,
    saw_lossy: bool,
    rerank_quant: Option<VectorQuant>,
    schema_fingerprint: Option<u64>,
    pub(super) shred_columns: Vec<ShredColumn>,
}

impl Default for CompactionInputMetadata {
    fn default() -> Self {
        Self {
            saw_pax_vectors: false,
            saw_other_vectors: false,
            saw_lossy: false,
            rerank_quant: None,
            schema_fingerprint: Some(0),
            shred_columns: Vec::new(),
        }
    }
}

impl CompactionInputMetadata {
    pub(super) fn observe(&mut self, path: &Path, facts: Option<PaxCompactionInputFacts>) {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some("pax") => {}
            extension => {
                self.saw_other_vectors = true;
                self.saw_lossy |= !matches!(extension, None | Some("sst"));
                return;
            }
        }
        let facts = facts.unwrap_or(PaxCompactionInputFacts {
            has_vector_rows: true,
            ..Default::default()
        });
        if self.shred_columns.is_empty() {
            self.shred_columns = facts.shred_columns;
        }
        self.schema_fingerprint = self
            .schema_fingerprint
            .and_then(|agreed| merge_input_schema_fingerprints([agreed, facts.schema_fingerprint]));
        if facts.has_vector_rows {
            self.saw_pax_vectors = true;
            self.saw_lossy |= !facts.exact;
            self.rerank_quant = self.rerank_quant.or(facts.rerank_quant);
        }
    }

    pub(super) fn tiers(&self, carries_vectors: bool) -> PaxCompactionInputTiers {
        PaxCompactionInputTiers {
            f32_tier: carries_vectors && self.saw_pax_vectors && !self.saw_lossy,
            rerank_quant: self
                .rerank_quant
                .filter(|_| carries_vectors)
                .unwrap_or(VectorQuant::Sq8),
            carries_vectors: carries_vectors && (self.saw_pax_vectors || self.saw_other_vectors),
        }
    }

    pub(super) async fn schema_fingerprint(&self, collection_id: &str, catalog_first: bool) -> u64 {
        if !catalog_first && let Some(agreed) = self.schema_fingerprint {
            return agreed;
        }
        let catalog =
            crate::storage::persistence::write_ahead_log::resolve_collection_meta_by_id_from_catalog(
                collection_id,
            )
            .await
            .map_or(0, |meta| meta.schema_fingerprint);
        if catalog != 0 {
            return catalog;
        }
        self.schema_fingerprint.unwrap_or(0)
    }
}
