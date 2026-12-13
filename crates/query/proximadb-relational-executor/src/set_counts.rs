//! Membership index for INTERSECT and EXCEPT. Use the actual grouping keys
//! so prefix sorts, unsorted partitions and reader metadata cannot hide rows.
use super::{CancellationExec, ExecError, GroupKey, YieldOnce};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

pub(super) enum RightCounts {
    Ordered {
        runs: Vec<(GroupKey, u64)>,
        cursor: usize,
        rewind_work: usize,
    },
    Hashed(HashMap<GroupKey, u64>),
    // A cancelled conversion has moved the runs. Further pulls must fail
    // until close or reopen, never query a partial table or a stale cursor.
    Interrupted,
}

impl Default for RightCounts {
    fn default() -> Self {
        Self::Ordered {
            runs: Vec::new(),
            cursor: 0,
            rewind_work: 0,
        }
    }
}

// Conversion can be triggered by a single row, long after build began.
// Yield on the same stride as the child wrappers, including on probe.
async fn hash_runs(
    runs: Vec<(GroupKey, u64)>,
    cancel: Option<&AtomicBool>,
) -> Result<HashMap<GroupKey, u64>, ExecError> {
    // The bucket allocation can be larger than the entire run array.
    if cancel.is_some_and(|flag| flag.load(Relaxed)) {
        return Err(ExecError::Cancelled);
    }
    let mut counts = HashMap::with_capacity(runs.len());
    for (i, (key, n)) in runs.into_iter().enumerate() {
        if let Some(flag) = cancel
            && i != 0
            && i & CancellationExec::CHECK_MASK as usize == 0
        {
            YieldOnce(false).await;
            if flag.load(Relaxed) {
                return Err(ExecError::Cancelled);
            }
        }
        counts.insert(key, n);
    }
    Ok(counts)
}

impl RightCounts {
    async fn ensure_hash(&mut self, cancel: Option<&AtomicBool>) -> Result<(), ExecError> {
        if let Self::Ordered { runs, .. } = self {
            let runs = std::mem::take(runs);
            *self = Self::Interrupted;
            *self = Self::Hashed(hash_runs(runs, cancel).await?);
        }
        Ok(())
    }

    pub(super) async fn insert(
        &mut self,
        key: GroupKey,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), ExecError> {
        if let Self::Ordered { runs, .. } = self {
            match runs.last_mut() {
                Some((last, n)) if key == *last => {
                    *n += 1;
                    return Ok(());
                }
                Some((last, _)) if key < *last => self.ensure_hash(cancel).await?,
                _ => {
                    runs.push((key, 1));
                    return Ok(());
                }
            }
        }
        let Self::Hashed(counts) = self else {
            return Err(ExecError::Cancelled);
        };
        *counts.entry(key).or_default() += 1;
        Ok(())
    }

    pub(super) async fn find(
        &mut self,
        key: &GroupKey,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<&mut u64>, ExecError> {
        let mut earlier = None;
        if let Self::Ordered {
            runs,
            cursor,
            rewind_work,
        } = self
            && *cursor > 0
            && key <= &runs[*cursor - 1].0
        {
            // Search the already passed prefix without rewinding the cursor.
            // Pay for hashing once estimated comparison work reaches one
            // pass over all runs. Migrate remaining multiplicities, even zero.
            *rewind_work += cursor.ilog2() as usize + 1;
            if *rewind_work >= runs.len() {
                self.ensure_hash(cancel).await?;
            } else {
                match runs[..*cursor].binary_search_by(|(k, _)| k.cmp(key)) {
                    Ok(i) => earlier = Some(i),
                    Err(_) => return Ok(None),
                }
            }
        }
        Ok(match self {
            Self::Interrupted => return Err(ExecError::Cancelled),
            Self::Hashed(counts) => counts.get_mut(key),
            Self::Ordered { runs, cursor, .. } => {
                if let Some(i) = earlier {
                    return Ok(Some(&mut runs[i].1));
                }
                let start = *cursor;
                while *cursor < runs.len() && &runs[*cursor].0 < key {
                    *cursor += 1;
                    // Bound synchronous work when one left row jumps a long way.
                    if *cursor - start > CancellationExec::CHECK_MASK as usize {
                        *cursor += runs[*cursor..].partition_point(|(k, _)| k < key);
                        break;
                    }
                }
                runs.get_mut(*cursor)
                    .filter(|(k, _)| k == key)
                    .map(|(_, n)| n)
            }
        })
    }
}
