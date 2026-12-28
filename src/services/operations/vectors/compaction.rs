//! A compaction that a client asks for, over REST, Arrow Flight or SQL.

use anyhow::Result;

use super::VectorOperationsService;
use crate::proto::proximadb_v1::{Collection, StorageEngine};
use crate::storage::traits::CompactionResult;

/// The engine of the collection takes no compaction request. Nothing was done.
#[derive(Debug, thiserror::Error)]
#[error(
    "a collection with the {engine} engine cannot be compacted by a request; only the sst engine can"
)]
pub struct CompactionUnsupported {
    engine: String,
}

/// The refusal in `error`'s chain, if that is what it is.
pub fn compaction_unsupported(error: &anyhow::Error) -> Option<&CompactionUnsupported> {
    error.chain().find_map(|cause| cause.downcast_ref())
}

/// Refuse a collection whose engine takes no compaction request (TD-COMPACT-18).
/// A caller that writes or flushes first asks this before it does.
pub fn ensure_takes_compaction(
    collection: &Collection,
) -> std::result::Result<(), CompactionUnsupported> {
    match super::resolver::assigned_engine(collection) {
        StorageEngine::Sst | StorageEngine::Unspecified => Ok(()),
        other => Err(CompactionUnsupported {
            engine: other.as_str_name().to_ascii_lowercase(),
        }),
    }
}

impl VectorOperationsService {
    /// Compact `collection`, which the caller resolved within its tenant. `full`
    /// collapses across levels, to `target_segments` when that is given.
    pub async fn compact_on_request(
        &self,
        collection: &Collection,
        full: bool,
        target_segments: Option<usize>,
    ) -> Result<CompactionResult> {
        ensure_takes_compaction(collection)?;
        self.unified_engine()
            .compact_collection_full(&collection.id, Some(collection), full, target_segments)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every engine but SST is refused, whichever engines come later.
    #[test]
    fn only_an_sst_collection_takes_a_compaction_request() {
        let mut taken = Vec::new();
        for engine in (0..64).filter_map(|n| StorageEngine::try_from(n).ok()) {
            let mut collection = Collection::default();
            let assignment = collection.storage_assignment.get_or_insert_default();
            assignment.engine = engine as i32;
            match ensure_takes_compaction(&collection) {
                Ok(()) => taken.push(engine),
                Err(refused) => {
                    let name = engine.as_str_name().to_ascii_lowercase();
                    assert!(refused.to_string().contains(&name), "{refused}");
                }
            }
        }
        assert_eq!(taken, [StorageEngine::Unspecified, StorageEngine::Sst]);
        assert!(ensure_takes_compaction(&Collection::default()).is_ok());
    }
}
