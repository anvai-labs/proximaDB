//! At-rest byte accounting: where the storage layer reports that a collection's
//! durable bytes changed, and the ledger that keeps the figure.
//!
//! The per-tenant storage figure (`aggregate_tenant_storage`) is the sum of each
//! collection's `stats.data_size_bytes`. That counter moves only when
//! something tells the catalog, so every path that publishes or retires a
//! collection's segments reports its net change here:
//!
//! * the WAL flush funnel (`flush_materializer`) adds the bytes it published;
//! * SST compaction (`Compaction::retire_task_inputs`) applies output − inputs;
//! * recovery materialization and bulk ingest, which bypass the funnel, add the
//!   bytes they published.
//!
//! [`AtRestLedger`] is the authority for the figure. For each collection it
//! holds the bytes this process last established (the target) and the deltas
//! reported since (the pending). The catalog row is the ledger's durable
//! projection: a metering tick folds the pending delta into the target and
//! writes a row when it differs from the target or its last durable commit
//! remains unconfirmed. On a remote catalog a published snapshot is the
//! durability point. Recovery ignores unpublished name-only metering WAL
//! entries because they could address a replacement collection after failover.
//! An interrupted projection can undercount until storage reconciliation.
//! Property edits use `Catalog::set_table_properties_for_collections`. Whatever
//! happens to the row, the reported figure comes from the target. So a write
//! that fails costs nothing but a retry by the next tick, a retry cannot count
//! a delta twice (the write is of an absolute value), and a whole-row writer
//! that restores a stale value moves the row and not the figure; the next
//! tick puts the row back.
//!
//! Deltas are coalesced between ticks because each row write is a catalog
//! commit. The trade: an unclean stop loses at most one tick (300 s) of
//! deltas, permanently. Nothing re-measures those segments, so the figure
//! stays low by that amount until they are rewritten or the collection is
//! dropped. A graceful stop projects what is pending.
//!
//! The sink is registered once at server boot (`ProximaDB::new`). With no sink,
//! as in the embedded binding (which keeps its own `update_stats` call),
//! reporting is a no-op.

use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use parking_lot::RwLock;
use std::sync::Arc;

/// Receives net changes to a collection's durable bytes.
pub trait CollectionBytesSink: Send + Sync {
    /// `delta` is positive when bytes were published and negative when they
    /// were retired.
    fn add_bytes(&self, collection_object_id: u64, delta: i64);
}

static COLLECTION_BYTES_SINK: RwLock<Option<Arc<dyn CollectionBytesSink>>> = RwLock::new(None);

/// Register the process-wide sink. The server calls it once at boot; a later
/// registration replaces the earlier one.
pub fn set_global_collection_bytes_sink(sink: Arc<dyn CollectionBytesSink>) {
    *COLLECTION_BYTES_SINK.write() = Some(sink);
}

/// Drop the registered sink.
#[cfg(test)]
pub fn clear_global_collection_bytes_sink_for_tests() {
    *COLLECTION_BYTES_SINK.write() = None;
}

/// Report a net change to a collection's durable bytes. A no-op with no sink
/// registered, and for a zero delta.
pub fn record_collection_bytes(collection_object_id: u64, delta: i64) {
    if delta == 0 {
        return;
    }
    let sink = COLLECTION_BYTES_SINK.read().clone();
    if let Some(sink) = sink {
        sink.add_bytes(collection_object_id, delta);
    }
}

/// What the ledger holds for one collection.
#[derive(Debug, Clone, Copy, Default)]
struct Tracked {
    /// Deltas reported since the last pass.
    pending: i64,
    /// The bytes this process last established for the collection. `None`
    /// until the row's stored value has been read once.
    target: Option<i64>,
    /// The current projection has been queued and its durable commit is unconfirmed.
    projection_pending: bool,
}

/// Per-collection bytes at rest: the authority the catalog row is projected
/// from.
#[derive(Default)]
pub struct AtRestLedger {
    collections: DashMap<u64, Tracked>,
    /// Held for a whole pass, so two metering loops never fold the same
    /// collection's delta at the same time.
    pass: tokio::sync::Mutex<()>,
}

impl AtRestLedger {
    /// Begin a pass. The guard is held until the pass ends.
    pub async fn begin_pass(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.pass.lock().await
    }

    /// Collections the ledger knows something about: a target, or a pending
    /// delta, or both. Sorted.
    pub fn tracked(&self) -> Vec<u64> {
        let mut tracked: Vec<u64> = self
            .collections
            .iter()
            .filter(|entry| entry.value().target.is_some() || entry.value().pending != 0)
            .map(|entry| *entry.key())
            .collect();
        tracked.sort_unstable();
        tracked
    }

    /// Collections with a pending delta or an unconfirmed projection.
    pub fn pending_len(&self) -> usize {
        self.collections
            .iter()
            .filter(|entry| entry.value().pending != 0 || entry.value().projection_pending)
            .count()
    }

    /// Add `delta` to the collection's pending total.
    pub fn record(&self, collection_object_id: u64, delta: i64) {
        if delta == 0 {
            return;
        }
        self.collections
            .entry(collection_object_id)
            .and_modify(|tracked| tracked.pending = tracked.pending.saturating_add(delta))
            .or_insert(Tracked {
                pending: delta,
                ..Tracked::default()
            });
    }

    /// Take the collection's pending delta, leaving the target as it is. A
    /// delta reported from here on starts a new pending total.
    pub fn take_pending(&self, collection_object_id: u64) -> i64 {
        match self.collections.entry(collection_object_id) {
            Entry::Occupied(mut entry) => std::mem::take(&mut entry.get_mut().pending),
            Entry::Vacant(entry) => {
                entry.insert(Tracked::default());
                0
            }
        }
    }

    /// Put a pending delta back (a first-sight read or write that failed).
    pub fn restore_pending(&self, collection_object_id: u64, delta: i64) {
        self.record(collection_object_id, delta);
    }

    /// The bytes this process last established for the collection.
    pub fn target(&self, collection_object_id: u64) -> Option<i64> {
        self.collections
            .get(&collection_object_id)
            .and_then(|tracked| tracked.target)
    }

    /// Record what this process established for the collection.
    pub fn establish(&self, collection_object_id: u64, target: i64) {
        self.collections
            .entry(collection_object_id)
            .or_default()
            .target = Some(target);
    }

    pub(crate) fn projection_pending(&self, collection_object_id: u64) -> bool {
        self.collections
            .get(&collection_object_id)
            .is_some_and(|tracked| tracked.projection_pending)
    }

    pub(crate) fn set_projection_pending(&self, collection_object_id: u64, pending: bool) {
        if let Some(mut tracked) = self.collections.get_mut(&collection_object_id) {
            tracked.projection_pending = pending;
        }
    }

    /// The catalog holds no row for the collection: forget its target and its
    /// pending delta.
    pub fn forget(&self, collection_object_id: u64) {
        self.collections.remove(&collection_object_id);
    }
}

impl CollectionBytesSink for AtRestLedger {
    fn add_bytes(&self, collection_object_id: u64, delta: i64) {
        self.record(collection_object_id, delta);
    }
}

/// Test support for the process-global sink.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// Installs a fresh ledger as the process-global sink for one test and
    /// restores an empty registry on exit. The registry is process-global and
    /// the plain `cargo test --lib` runner shares one process, so every test
    /// that reports through it is `#[serial(at_rest_sink)]`.
    pub(crate) struct AtRestSinkGuard(pub(crate) Arc<AtRestLedger>);

    impl AtRestSinkGuard {
        pub(crate) fn install() -> Self {
            let ledger = Arc::new(AtRestLedger::default());
            set_global_collection_bytes_sink(ledger.clone());
            Self(ledger)
        }

        /// The pending deltas recorded so far for `collections`, by collection
        /// id. Deltas for any other collection (another test's flush in a
        /// shared `cargo test --lib` process) are left where they are.
        pub(crate) fn take_deltas(&self, collections: &[u64]) -> Vec<(u64, i64)> {
            let mut deltas: Vec<(u64, i64)> = collections
                .iter()
                .map(|collection_object_id| {
                    (
                        *collection_object_id,
                        self.0.take_pending(*collection_object_id),
                    )
                })
                .filter(|(_, delta)| *delta != 0)
                .collect();
            deltas.sort_unstable_by_key(|(collection_object_id, _)| *collection_object_id);
            deltas
        }
    }

    impl Drop for AtRestSinkGuard {
        fn drop(&mut self) {
            clear_global_collection_bytes_sink_for_tests();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deltas_for_one_collection_accumulate_and_others_stay_apart() {
        let ledger = AtRestLedger::default();
        ledger.record(7, 100);
        ledger.record(7, -30);
        ledger.record(9, 55);
        assert_eq!(ledger.pending_len(), 2);
        assert_eq!(ledger.tracked(), vec![7, 9]);
        assert_eq!(ledger.take_pending(7), 70);
        assert_eq!(ledger.take_pending(9), 55);
        assert_eq!(ledger.pending_len(), 0, "a take hands each delta out once");
        assert_eq!(ledger.take_pending(7), 0);
    }

    #[test]
    fn cancelling_deltas_are_not_handed_out() {
        let ledger = AtRestLedger::default();
        ledger.record(7, 100);
        ledger.record(7, -100);
        assert_eq!(ledger.pending_len(), 0);
        assert_eq!(ledger.take_pending(7), 0);
    }

    #[test]
    fn a_taken_delta_does_not_swallow_one_reported_after_it() {
        let ledger = AtRestLedger::default();
        ledger.record(7, 100);
        assert_eq!(ledger.take_pending(7), 100);
        ledger.record(7, 25);
        assert_eq!(ledger.take_pending(7), 25);
    }

    #[test]
    fn target_survives_the_take_and_leaves_with_forget() {
        let ledger = AtRestLedger::default();
        ledger.record(7, 100);
        ledger.establish(7, 100);
        assert_eq!(ledger.take_pending(7), 100);
        assert_eq!(ledger.target(7), Some(100));
        assert_eq!(
            ledger.tracked(),
            vec![7],
            "a target alone keeps the collection tracked"
        );
        ledger.establish(7, 160);
        assert_eq!(ledger.target(7), Some(160));
        ledger.forget(7);
        assert_eq!(ledger.target(7), None);
        assert!(ledger.tracked().is_empty());
        assert_eq!(ledger.take_pending(7), 0);
    }
}
