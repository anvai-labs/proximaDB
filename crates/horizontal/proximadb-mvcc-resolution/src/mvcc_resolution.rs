//! Which copies of a record a merge keeps: the newest copy of each id. If that copy is dead, it is
//! kept as a marker until a merge reads every segment (TD-MVCCRES-3).
//!
//! "Newest" is [`proximadb_records::VersionKey`], the order every read uses. A merge that
//! chose by any other rule would change what a query returns (TD-MVCCRES-1).

use proximadb_records::{ProximaRecord, is_record_dead};

/// What a merge does with an id whose newest copy is dead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadWinners {
    /// Keep it as a marker, without vector and properties: a segment outside the merge may hold an older live copy, which
    /// would answer again.
    Keep,
    /// Remove it: the merge reads every segment, so it hides nothing.
    Drop,
}

impl DeadWinners {
    /// Whether the merge writes `winner`, the newest copy of its id. A dead one becomes a
    /// marker, like the one that a delete writes: no read returns its content, and it would stay on
    /// storage until a merge of every segment.
    pub fn settle(self, winner: &mut ProximaRecord, now_ns: i64) -> bool {
        if !is_record_dead(winner.valid_to_ns, now_ns) {
            return true;
        }
        winner.embeddings.clear();
        winner.props.clear();
        // A row without an id hides no other row.
        self == Self::Keep && !is_append_only_oid(&winner.oid)
    }
}

/// Resolves the copies of records that a merge collected.
pub struct MvccResolver {
    /// Current timestamp in nanoseconds for expiry checks.
    current_timestamp_ns: i64,
}

impl MvccResolver {
    /// Create a new resolver using the system clock.
    pub fn new() -> Self {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as i64;
        Self {
            current_timestamp_ns: ns,
        }
    }

    /// Create with a specific nanosecond timestamp (for deterministic tests).
    pub fn with_timestamp_ns(ns: i64) -> Self {
        Self {
            current_timestamp_ns: ns,
        }
    }

    /// Backward-compat constructor — accepts seconds, converts to nanoseconds.
    pub fn with_timestamp(seconds: u32) -> Self {
        Self::with_timestamp_ns(seconds as i64 * 1_000_000_000)
    }

    /// Keep the newest copy of each id, and every live append-only record. `dead` says what
    /// happens to a newest copy that is dead. The output is sorted by id.
    ///
    /// The batch is sorted and compacted in place: a large merge must not cost a map entry
    /// and a `Vec` per id, and no embedding or property tree is cloned.
    pub fn resolve_sorted_batch(
        &self,
        mut records: Vec<ProximaRecord>,
        dead: DeadWinners,
    ) -> Vec<ProximaRecord> {
        records.sort_unstable_by(|left, right| {
            left.oid
                .cmp(&right.oid)
                .then_with(|| left.version_key().cmp(&right.version_key()))
        });

        // The newest copy of an id is the last of its run.
        let mut keep = vec![false; records.len()];
        for index in 0..records.len() {
            let record = &records[index];
            let superseded = records
                .get(index + 1)
                .is_some_and(|next| next.oid == record.oid);
            keep[index] = is_append_only_oid(&record.oid) || !superseded;
        }
        let mut keep = keep.into_iter();
        records.retain_mut(|record| {
            keep.next().unwrap_or(false) && dead.settle(record, self.current_timestamp_ns)
        });
        records
    }

    /// Return `true` if `r1` replaces `r2`, a copy of the same record. A dead copy that is
    /// newer replaces a live one.
    pub fn compare_records(&self, r1: &ProximaRecord, r2: &ProximaRecord) -> bool {
        r1.version_key().supersedes(&r2.version_key())
    }
}

pub use proximadb_records::is_append_only_oid;

impl Default for MvccResolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_records::EmbeddingCell;

    fn create_record(
        id: Option<&str>,
        version: u64,
        created_at_s: i64,
        valid_to_s: Option<i64>,
    ) -> ProximaRecord {
        let written_ns = created_at_s * 1_000_000_000;
        ProximaRecord {
            oid: id.unwrap_or_default().to_string(),
            record_version: version,
            created_at_ns: written_ns,
            updated_at_ns: written_ns,
            valid_to_ns: valid_to_s.map(|s| s * 1_000_000_000),
            embeddings: vec![EmbeddingCell::new_fp32(
                "default",
                "dense_vector",
                1,
                vec![1.0],
            )],
            ..Default::default()
        }
    }

    fn kept(records: Vec<ProximaRecord>) -> Vec<(String, u64, i64)> {
        let resolver = MvccResolver::with_timestamp(1000);
        // The order of the input must not matter.
        let mut reversed = records.clone();
        reversed.reverse();
        let summary = |records| -> Vec<(String, u64, i64)> {
            resolver
                .resolve_sorted_batch(records, DeadWinners::Drop)
                .into_iter()
                .map(|r| (r.oid, r.record_version, r.updated_at_ns / 1_000_000_000))
                .collect()
        };
        let forward = summary(records);
        assert_eq!(forward, summary(reversed));
        forward
    }

    /// Flushed rows carry no version number by default, so all copies read back as 0.
    #[test]
    fn the_last_written_copy_wins_whatever_the_versions() {
        let mut updated = create_record(Some("updated"), 0, 100, None);
        updated.updated_at_ns = 300 * 1_000_000_000;
        assert_eq!(
            kept(vec![
                create_record(Some("unversioned"), 0, 100, None),
                create_record(Some("unversioned"), 0, 200, None),
                create_record(Some("gap"), 1, 100, None),
                create_record(Some("gap"), 3, 300, None),
                create_record(Some("late-start"), 5, 100, None),
                create_record(Some("lower"), 2, 100, None),
                create_record(Some("lower"), 0, 200, None),
                // An update keeps the creation time.
                create_record(Some("updated"), 0, 100, None),
                updated,
            ]),
            [
                ("gap".to_string(), 3, 300),
                ("late-start".to_string(), 5, 100),
                ("lower".to_string(), 0, 200),
                ("unversioned".to_string(), 0, 200),
                ("updated".to_string(), 0, 300),
            ]
        );
    }

    #[test]
    fn a_dead_copy_hides_the_older_ones_only() {
        assert_eq!(
            kept(vec![
                create_record(Some("expired"), 1, 100, None),
                create_record(Some("expired"), 2, 200, Some(500)),
                create_record(Some("deleted"), 2, 200, None),
                // A tombstone of the same instant wins over a higher version.
                create_record(Some("deleted"), 0, 200, Some(0)),
                create_record(Some("back"), 1, 100, Some(0)),
                create_record(Some("back"), 1, 300, None),
            ]),
            [("back".to_string(), 1, 300)]
        );
    }

    #[test]
    fn append_only_records_are_all_kept_unless_expired() {
        let kept = kept(vec![
            create_record(None, 0, 100, None),
            create_record(Some(""), 0, 200, None),
            create_record(None, 0, 300, Some(500)),
            create_record(Some("null"), 0, 300, None),
            create_record(Some("null"), 0, 400, None),
            create_record(Some("  "), 0, 400, None),
        ]);
        assert_eq!(kept.len(), 5);
    }

    #[test]
    fn compare_records_uses_the_same_order() {
        let resolver = MvccResolver::with_timestamp(1000);
        let old = create_record(Some("id"), 2, 100, None);
        let new = create_record(Some("id"), 1, 200, Some(500));
        assert!(resolver.compare_records(&new, &old));
        assert!(!resolver.compare_records(&old, &new));
        assert!(!resolver.compare_records(&old, &old));
    }

    /// Moving through low-memory MVCC must preserve the embedding allocation.
    /// A pointer change here exposes a hidden full-vector clone even when the
    /// logical record is unchanged.
    #[test]
    fn sorted_batch_moves_embedding_without_cloning() {
        let resolver = MvccResolver::with_timestamp(1000);
        let record = create_record(Some("owned"), 1, 100, None);
        let original_ptr = record.embeddings[0]
            .values
            .as_fp32_slice()
            .map(<[f32]>::as_ptr);

        let resolved = resolver.resolve_sorted_batch(vec![record], DeadWinners::Drop);
        let resolved_ptr = resolved[0].embeddings[0]
            .values
            .as_fp32_slice()
            .map(<[f32]>::as_ptr);

        assert_eq!(resolved_ptr, original_ptr);
    }

    /// A marker hides older copies elsewhere; its vector would be clustered and counted as a row.
    #[test]
    fn a_kept_dead_winner_has_no_content() {
        let resolver = MvccResolver::with_timestamp(1000);
        let mut records = vec![
            create_record(Some("live"), 1, 100, None),
            create_record(Some("expired"), 1, 100, None),
            create_record(Some("expired"), 1, 200, Some(500)),
            create_record(Some("deleted"), 1, 200, Some(0)),
            create_record(None, 1, 200, Some(500)),
        ];
        for record in &mut records {
            let text = proximadb_records::ProximaTreeNode::Object(Default::default());
            record.props.insert("text".into(), text);
        }
        let kept = resolver.resolve_sorted_batch(records.clone(), DeadWinners::Keep);
        let kept: Vec<_> = kept
            .iter()
            .map(|r| (r.oid.as_str(), r.embeddings.len(), r.props.len()))
            .collect();
        assert_eq!(kept, [("deleted", 0, 0), ("expired", 0, 0), ("live", 1, 1)]);
        let left = resolver.resolve_sorted_batch(records, DeadWinners::Drop);
        assert_eq!(left.len(), 1);
    }

    #[test]
    fn sorted_batch_output_is_deterministic_by_oid() {
        let resolver = MvccResolver::with_timestamp(1000);
        let records = vec![
            create_record(Some("z"), 1, 100, None),
            create_record(Some("a"), 1, 100, None),
            create_record(Some("m"), 1, 100, None),
        ];

        let resolved = resolver.resolve_sorted_batch(records, DeadWinners::Drop);
        let ids: Vec<&str> = resolved.iter().map(|record| record.oid.as_str()).collect();
        assert_eq!(ids, vec!["a", "m", "z"]);
    }
}
