//! The wire profile only includes reviewed structural fields. Never derive
//! it from Debug, Display, SQL text, object identities or expression strings.

use super::{Plan, Tile, classify};
use datafusion::error::{DataFusionError, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

const VERSION: u32 = 1;
// Inspection is optional. Reject an oversized response before opening a
// reader, without imposing this presentation limit on normal SELECTs.
const MAX_NODES: usize = 4096;

/// One occurrence in physical child order. IDs are scoped to this shape.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct NativePlanOccurrence {
    /// Zero-based preorder index.
    pub id: usize,
    /// Enclosing operator, absent only at the root.
    pub parent: Option<usize>,
    /// Planned family. Join key density can change the runtime index.
    pub operator: &'static str,
    /// Planned partitions, independent of observed task overlap.
    pub partitions: usize,
    /// Number of fields requested from the reader, on scans only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fields: Option<usize>,
    /// A possible reader hint. Actual exclusion needs separate evidence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint_offered: Option<bool>,
}

/// Redacted, versioned structural description for an authorized caller.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct PlanProfile {
    /// Schema version for both node serialization and the shape digest.
    pub version: u32,
    /// Digest of the visible shape only. Never a cache or authorization key.
    pub shape_sha256: String,
    /// Ordered operator occurrences, including repeated scan uses.
    pub nodes: Vec<NativePlanOccurrence>,
}

impl Tile<'_> {
    fn family(&self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Scalar(_) => "scalar_subquery",
            Self::Window(..) => "window",
            Self::Join(j) if j.keys.is_none() => "cross_join",
            Self::Join(_) => "equality_join",
            Self::Order(_, _, Some(_)) => "top_k",
            Self::Order(..) => "sort",
            Self::Limit(..) => "limit",
            Self::Union(_) => "union_all",
            Self::Serial(_) => "serial",
            Self::Aggregate(a) if a.group_expr().num_group_exprs() == 0 => "aggregate",
            Self::Aggregate(_) => "group",
            Self::Read(_) => "scan",
            Self::Filter(_) => "filter",
            Self::Project(_) => "project",
        }
    }
}

pub(in crate::datafusion::native_tiles) fn profile(root: &Plan) -> Result<PlanProfile> {
    let mut nodes = Vec::new();
    let mut pending = vec![(None, root)];
    while let Some((parent, plan)) = pending.pop() {
        let id = nodes.len();
        let tile = classify(plan)?;
        let (fields, hint_offered) = match &tile {
            Tile::Read(scan) => (
                Some(scan.request.projection.len()),
                Some(scan.request.pruning.is_some()),
            ),
            _ => (None, None),
        };
        nodes.push(NativePlanOccurrence {
            id,
            parent,
            operator: tile.family(),
            partitions: plan.properties().partitioning.partition_count(),
            fields,
            hint_offered,
        });
        let children = plan.children();
        if children.len() > MAX_NODES - nodes.len() - pending.len() {
            return Err(DataFusionError::ResourcesExhausted(
                "native plan exceeds inspection node limit".into(),
            ));
        }
        pending.extend(children.into_iter().rev().map(|child| (Some(id), child)));
    }
    // A fixed-order struct and a list, no map iteration or process-local IDs.
    let bytes = serde_json::to_vec(&(VERSION, &nodes))
        .map_err(|_| DataFusionError::Internal("native profile encoding".into()))?;
    Ok(PlanProfile {
        version: VERSION,
        shape_sha256: hex::encode(Sha256::digest(bytes)),
        nodes,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{EmptyExec, UnionExec};
    use super::*;
    use std::sync::Arc;

    #[test]
    fn inspection_counts_the_root_and_every_occurrence_against_the_limit() {
        let leaf: Plan = Arc::new(EmptyExec::new(Arc::new(arrow_schema::Schema::empty())));
        let at_limit = UnionExec::try_new(vec![leaf.clone(); MAX_NODES - 1]).unwrap();
        assert_eq!(profile(&at_limit).unwrap().nodes.len(), MAX_NODES);
        let too_many = UnionExec::try_new(vec![leaf; MAX_NODES]).unwrap();
        assert!(matches!(
            profile(&too_many),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
    }
}
