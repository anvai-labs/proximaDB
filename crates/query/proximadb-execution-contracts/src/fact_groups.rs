//! Exact nullable Int64 fact states for a single file, version FJS1.
use std::collections::BTreeMap;

use arrow_array::{Int64Array, RecordBatch};

use crate::ExecutionError;

const HEADER: &[u8; 4] = b"FJS1";
const GROUP_BYTES: usize = 40;

#[derive(Default)]
struct Group {
    count: i64,
    valid: i64,
    sum: i128,
}

/// Mergeable, exact state for a two-column inner equijoin. One builder per
/// file. Failed attempts cannot be sealed. Discard on upstream stream error.
pub struct FactGroups {
    limit: usize,
    state: Option<BTreeMap<i64, Group>>,
}

fn failure(message: &str) -> ExecutionError {
    ExecutionError::Execution(message.to_owned())
}

impl FactGroups {
    pub fn new(limit: usize) -> Result<Self, ExecutionError> {
        Self::with_payload_budget(limit, usize::MAX)
    }

    /// Check the host's FJS1 reservation before accepting a batch. The host
    /// separately admits Arrow, the group map and queued transport buffers.
    pub fn with_payload_budget(limit: usize, bytes: usize) -> Result<Self, ExecutionError> {
        if limit == 0 || limit > (isize::MAX as usize - HEADER.len()) / GROUP_BYTES {
            return Err(failure("invalid fact group limit"));
        }
        if HEADER.len() + limit * GROUP_BYTES > bytes {
            return Err(failure("insufficient fact payload budget"));
        }
        Ok(Self {
            limit,
            state: Some(BTreeMap::new()),
        })
    }

    /// Consume post-delete rows in (key, measure) order. SQL equality drops
    /// null keys. Null measures still contribute to the joined row count.
    pub fn push(&mut self, batch: &RecordBatch) -> Result<(), ExecutionError> {
        let mut groups = self
            .state
            .take()
            .ok_or_else(|| failure("failed fact state"))?;
        let [key, value] = batch.columns() else {
            return Err(ExecutionError::Schema("expected key and measure".into()));
        };
        let (Some(keys), Some(values)) = (
            key.as_any().downcast_ref::<Int64Array>(),
            value.as_any().downcast_ref::<Int64Array>(),
        ) else {
            return Err(ExecutionError::Schema("expected two Int64 columns".into()));
        };
        for (key, value) in keys.iter().zip(values.iter()) {
            let Some(key) = key else { continue };
            if groups.len() >= self.limit && !groups.contains_key(&key) {
                return Err(failure("fact group limit exceeded"));
            }
            let g = groups.entry(key).or_default();
            g.count = g
                .count
                .checked_add(1)
                .ok_or_else(|| failure("fact count overflow"))?;
            if let Some(v) = value {
                // At most i64::MAX signed 64-bit addends fit in signed 128 bits.
                g.valid += 1;
                g.sum += i128::from(v);
            }
        }
        self.state = Some(groups);
        Ok(())
    }

    /// Call only at terminal success. Sorted fixed-width records make state
    /// independent of input batch boundaries. Reserve the wire payload once.
    pub fn finish(self) -> Result<Vec<u8>, ExecutionError> {
        let groups = self.state.ok_or_else(|| failure("failed fact state"))?;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(HEADER.len() + GROUP_BYTES * groups.len())
            .map_err(|_| failure("fact payload allocation"))?;
        payload.extend(HEADER);
        for (key, group) in groups {
            payload.extend(key.to_be_bytes());
            payload.extend(group.count.to_be_bytes());
            payload.extend(group.valid.to_be_bytes());
            payload.extend(group.sum.to_be_bytes());
        }
        Ok(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::FactGroups;
    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use std::sync::Arc;

    #[test]
    fn wire_budget_covers_the_full_group_limit_before_consumption() {
        assert!(FactGroups::with_payload_budget(2, 83).is_err());
        assert!(FactGroups::with_payload_budget(usize::MAX, usize::MAX).is_err());
        assert!(FactGroups::with_payload_budget(0, 4).is_err());
        let mut state = FactGroups::with_payload_budget(2, 84).unwrap();
        state
            .push(&batch(vec![Some(-1), Some(3)], vec![None, Some(1)]))
            .unwrap();
        assert_eq!(state.finish().unwrap().len(), 84);
    }

    fn batch(keys: Vec<Option<i64>>, values: Vec<Option<i64>>) -> RecordBatch {
        RecordBatch::try_from_iter([
            ("key", Arc::new(Int64Array::from(keys)) as ArrayRef),
            ("value", Arc::new(Int64Array::from(values)) as ArrayRef),
        ])
        .unwrap()
    }

    #[test]
    fn sorted_groups_span_batches_preserve_nulls_and_wide_sums() {
        let mut groups = FactGroups::new(2).unwrap();
        groups
            .push(&batch(
                vec![Some(4), None, Some(-1)],
                vec![Some(i64::MAX), Some(5), None],
            ))
            .unwrap();
        groups
            .push(&batch(vec![Some(4), Some(4)], vec![None, Some(2)]))
            .unwrap();
        let mut expected = b"FJS1".to_vec();
        for (key, n, valid, sum) in [
            (-1i64, 1i64, 0i64, 0i128),
            (4, 3, 2, i128::from(i64::MAX) + 2),
        ] {
            for x in [key, n, valid] {
                expected.extend(x.to_be_bytes());
            }
            expected.extend(sum.to_be_bytes());
        }
        assert_eq!(groups.finish().unwrap(), expected);
    }

    #[test]
    fn limit_or_bad_type_poison_the_entire_attempt() {
        let mut groups = FactGroups::new(1).unwrap();
        assert!(
            groups
                .push(&batch(vec![Some(1), Some(2)], vec![None, None]))
                .is_err()
        );
        assert!(groups.finish().is_err());
        let bad = RecordBatch::try_from_iter([
            ("key", Arc::new(StringArray::from(vec!["1"])) as ArrayRef),
            ("value", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
        ])
        .unwrap();
        let mut groups = FactGroups::new(2).unwrap();
        assert!(groups.push(&bad).is_err());
        assert!(groups.finish().is_err());
        assert_eq!(FactGroups::new(1).unwrap().finish().unwrap(), b"FJS1");
    }
}
