// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The time of a write, given by the server when the write enters the log (TD-MVCCRES-4).
//!
//! Reads and compaction order the copies of a row by `updated_at_ns`, so it must not come from a
//! client. Each record gets a later time than every record stamped before it in this process, so
//! two copies written by it never tie, not even within one batch or one tick of the clock.

use std::sync::atomic::{AtomicI64, Ordering};

use proximadb_records::ProximaRecord;

static LAST_NS: AtomicI64 = AtomicI64::new(0);

/// The first of `count` consecutive nanoseconds that no earlier call has given out: the current
/// time, or the one after `last` if the clock has not passed it.
fn reserve(last: &AtomicI64, now_ns: i64, count: i64) -> i64 {
    let first = |last: i64| now_ns.max(last.saturating_add(1));
    let end = |last: i64| first(last).saturating_add(count - 1);
    first(last.update(Ordering::Relaxed, Ordering::Relaxed, end))
}

/// Set `updated_at_ns` of `records`, in their order, to the time of this write.
pub(super) fn stamp(records: &mut [ProximaRecord]) {
    if records.is_empty() {
        return;
    }
    let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
    let first = reserve(&LAST_NS, now_ns, records.len() as i64);
    for (record, time) in records.iter_mut().zip(first..) {
        record.updated_at_ns = time;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_follow_the_clock_and_never_repeat() {
        let last = AtomicI64::new(0);
        assert_eq!(reserve(&last, 100, 3), 100); // 100, 101, 102
        assert_eq!(reserve(&last, 100, 1), 103, "the clock stood still");
        assert_eq!(reserve(&last, 50, 1), 104, "the clock went back");
        assert_eq!(reserve(&last, 200, 1), 200);
    }

    #[test]
    fn a_client_time_is_replaced() {
        let before = chrono::Utc::now().timestamp_nanos_opt().expect("now");
        let mut records = vec![ProximaRecord::default(); 3];
        records[0].updated_at_ns = 0;
        records[1].updated_at_ns = i64::MAX;
        stamp(&mut records);
        let times: Vec<i64> = records.iter().map(|r| r.updated_at_ns).collect();
        assert!(times[0] >= before, "{times:?}");
        assert_eq!(times[1..], [times[0] + 1, times[0] + 2]);
    }
}
