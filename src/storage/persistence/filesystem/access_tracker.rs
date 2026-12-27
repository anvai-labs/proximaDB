//! Which files were read or written often of late: the caching filesystem keeps
//! a local copy of those.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use dashmap::DashMap;

/// Backwards-compat alias for [`FsAccessPatternTracker`].
pub type AccessPatternTracker = FsAccessPatternTracker;

/// A file is hot after this many accesses within [`HOT_WINDOW`].
const HOT_ACCESSES: usize = 5;
const HOT_WINDOW: Duration = Duration::from_secs(300);

/// The last accesses of each file.
///
/// It is on the path of every read and write, from many tasks at once. A guard
/// of the map is therefore never held across an `.await`, nor while another
/// part of the map is asked for: either one can block every worker of the
/// runtime.
#[derive(Default)]
pub struct FsAccessPatternTracker {
    /// At most [`HOT_ACCESSES`] times per file, the oldest first.
    accesses: DashMap<String, VecDeque<Instant>>,
}

impl FsAccessPatternTracker {
    /// Create new access pattern tracker
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a file access
    pub fn record(&self, path: &str) {
        let mut times = self.accesses.entry(path.to_string()).or_default();
        if times.len() == HOT_ACCESSES {
            times.pop_front();
        }
        times.push_back(Instant::now());
    }

    /// Check if a file is hot (frequently accessed)
    pub fn is_hot(&self, path: &str) -> bool {
        self.accesses.get(path).is_some_and(|times| {
            times.len() == HOT_ACCESSES
                && times
                    .front()
                    .is_some_and(|oldest| oldest.elapsed() <= HOT_WINDOW)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_hot_from_its_fifth_recent_access() {
        let tracker = FsAccessPatternTracker::new();
        for _ in 0..4 {
            tracker.record("hot_file.parquet");
        }
        assert!(!tracker.is_hot("hot_file.parquet"));
        tracker.record("hot_file.parquet");
        assert!(tracker.is_hot("hot_file.parquet"));
        assert!(!tracker.is_hot("cold_file.parquet"));

        // The first of the five leaves the window: four recent ones are left.
        let old = Instant::now().checked_sub(HOT_WINDOW + Duration::from_secs(1));
        if let (Some(old), Some(mut times)) = (old, tracker.accesses.get_mut("hot_file.parquet")) {
            times[0] = old;
        }
        assert_eq!(tracker.is_hot("hot_file.parquet"), old.is_none());
    }
}
