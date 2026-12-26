//! Which storage segments the in-memory index was filled from (TD-SEARCH-5).
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Per collection, the names of the segments whose rows are all in the index.
#[derive(Default)]
pub(crate) struct IndexedSegments(Mutex<Fills>);

#[derive(Default)]
struct Fills {
    last: u64,
    by_collection: HashMap<String, Fill>,
}

/// One life of a collection's index: from its first row to the next clear.
struct Fill {
    id: u64,
    segments: HashSet<String>,
}

/// A segment's file name is unique; its URL is written in more than one form.
fn name(segment: &str) -> &str {
    segment.rsplit('/').next().unwrap_or(segment)
}

impl IndexedSegments {
    fn fills(&self) -> MutexGuard<'_, Fills> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Call before the first row of a segment goes in; hand the result to
    /// [`Self::add`] after the last one.
    pub(crate) fn begin(&self, collection: &str) -> u64 {
        let mut fills = self.fills();
        if let Some(fill) = fills.by_collection.get(collection) {
            return fill.id;
        }
        fills.last += 1;
        let id = fills.last;
        let segments = HashSet::new();
        fills
            .by_collection
            .insert(collection.to_string(), Fill { id, segments });
        id
    }

    /// Nothing is recorded when the index was cleared since `begun`: some of the
    /// rows may be gone.
    pub(crate) fn add(&self, collection: &str, begun: u64, segments: &[String]) {
        if let Some(fill) = self.fills().by_collection.get_mut(collection)
            && fill.id == begun
        {
            fill.segments
                .extend(segments.iter().map(|segment| name(segment).to_string()));
        }
    }

    /// Call after rows were removed: a fill that began before that does not count. Call it before
    /// as well if a search could read what is left in the meantime.
    pub(crate) fn forget(&self, collection: &str) {
        self.fills().by_collection.remove(collection);
    }

    /// See `IndexMetrics::segment_coverage`.
    pub(crate) fn covers(&self, collection: &str, segments: &[&str]) -> Option<u64> {
        let fills = self.fills();
        let Some(fill) = fills.by_collection.get(collection) else {
            return segments.is_empty().then_some(0);
        };
        segments
            .iter()
            .all(|segment| fill.segments.contains(name(segment)))
            .then_some(fill.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_segment_is_covered_from_its_last_row_until_a_clear() {
        let index = IndexedSegments::default();
        let (a, b) = (["file:///d/a.pax".to_string()], ["b.pax".to_string()]);
        assert_eq!(index.covers("c", &["a.pax"]), None);
        assert!(index.covers("c", &[]).is_some(), "nothing to cover");

        let begun = index.begin("c");
        assert_eq!(index.covers("c", &["a.pax"]), None, "rows are going in");
        index.add("c", begun, &a);
        index.add("c", index.begin("c"), &b);
        let covered = index.covers("c", &["/d/a.pax", "b.pax"]);
        assert!(covered.is_some());
        assert_eq!(index.covers("c", &["a.pax", "new.pax"]), None);
        assert_eq!(index.covers("other", &["a.pax"]), None);

        // Cleared while a segment goes in: its first rows are gone.
        let begun = index.begin("c");
        index.forget("c");
        index.add("c", begun, &a);
        assert_eq!(index.covers("c", &["a.pax"]), None);
        index.begin("c");
        index.add("c", begun, &a);
        assert_eq!(index.covers("c", &["a.pax"]), None, "an older fill");

        // Filled again: covered, and known to have been cleared in between.
        index.add("c", index.begin("c"), &[a, b].concat());
        let again = index.covers("c", &["a.pax", "b.pax"]);
        assert!(again.is_some() && again != covered);
    }
}
