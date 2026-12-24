//! Which copies of a record a merge keeps: the newest copy of each id, unless it is dead.
//!
//! "Newest" is [`proximadb_records::VersionKey`], the order every read uses. A merge that
//! chose by any other rule would change what a query returns (TD-MVCCRES-1).

use proximadb_records::ProximaRecord;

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

    /// Keep the newest copy of each id if it is not dead, and every live append-only
    /// record. The output is sorted by id.
    ///
    /// The batch is sorted and compacted in place: one million-row segment must not cost a
    /// map entry and a `Vec` per id, and no embedding or property tree is cloned.
    pub fn resolve_sorted_batch(&self, mut records: Vec<ProximaRecord>) -> Vec<ProximaRecord> {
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
            keep[index] =
                (is_append_only_oid(&record.oid) || !superseded) && !self.is_expired(record);
        }
        let mut keep = keep.into_iter();
        records.retain(|_| keep.next().unwrap_or(false));
        records
    }

    /// Return `true` if the record is a tombstone or its TTL has elapsed.
    pub fn is_expired(&self, record: &ProximaRecord) -> bool {
        record
            .valid_to_ns
            .is_some_and(|vt| vt < self.current_timestamp_ns)
    }

    /// Return `true` if `r1` replaces `r2`, a copy of the same record. A dead copy that is
    /// newer replaces a live one; the caller drops it afterwards.
    pub fn compare_records(&self, r1: &ProximaRecord, r2: &ProximaRecord) -> bool {
        r1.version_key().supersedes(&r2.version_key())
    }
}

#[inline]
pub fn is_append_only_oid(oid: &str) -> bool {
    oid.is_empty() || oid == "null" || oid == "none" || oid.trim().is_empty()
}

impl Default for MvccResolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_records::{EmbeddingCell, LabelSet, ProximaTree};

    fn create_record(
        id: Option<&str>,
        version: u64,
        created_at_s: i64,
        valid_to_s: Option<i64>,
    ) -> ProximaRecord {
        ProximaRecord {
            oid: id.unwrap_or("").to_string(),
            local_id: None,
            tid: None,
            variation_id: None,
            record_version: version,
            spec_version: 1,
            tenant_id: String::new(),
            permitted_principals: Vec::new(),
            rls_policy_id: None,
            created_at_ns: created_at_s * 1_000_000_000,
            updated_at_ns: created_at_s * 1_000_000_000,
            valid_from_ns: None,
            valid_to_ns: valid_to_s.map(|s| s * 1_000_000_000),
            origin: None,
            actor: None,
            method: None,
            memory_type: None,
            props: ProximaTree::new(),
            refs: Vec::new(),
            edge: None,
            embeddings: vec![EmbeddingCell::new_fp32(
                "default",
                "dense_vector",
                3,
                vec![1.0, 2.0, 3.0],
            )],
            sequence: None,
            labels: LabelSet::new(),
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
                .resolve_sorted_batch(records)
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

        let resolved = resolver.resolve_sorted_batch(vec![record]);
        let resolved_ptr = resolved[0].embeddings[0]
            .values
            .as_fp32_slice()
            .map(<[f32]>::as_ptr);

        assert_eq!(resolved_ptr, original_ptr);
    }

    #[test]
    fn sorted_batch_output_is_deterministic_by_oid() {
        let resolver = MvccResolver::with_timestamp(1000);
        let records = vec![
            create_record(Some("z"), 1, 100, None),
            create_record(Some("a"), 1, 100, None),
            create_record(Some("m"), 1, 100, None),
        ];

        let resolved = resolver.resolve_sorted_batch(records);
        let ids: Vec<&str> = resolved.iter().map(|record| record.oid.as_str()).collect();
        assert_eq!(ids, vec!["a", "m", "z"]);
    }
}
