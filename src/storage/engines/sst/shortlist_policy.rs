//! The shortlist is explicit data (ADR-104 D4).
//!
//! A segment's RaBitQ scan keeps a *survivor pool* of rows for the SQ8 rerank. Its size
//! used to be a process-wide setting: the formula in [`super::segment_format::
//! pax_rabitq_pool_for_top_k`] and the environment overrides that function reads. It is a
//! value now, resolved once per query, with the precedence ADR-104 D4 fixes:
//!
//! * a multiplier on the request — `k × multiplier` survivors from each segment;
//! * else a multiplier on the collection's `IndexPolicy`;
//! * else the legacy formula, whose environment overrides still apply. That includes the
//!   pinned pool the evaluation harness sweeps with: a pin only ever sets what neither a
//!   request nor a collection named.
//!
//! A pool is never below `k` and never above the rows it is drawn from — a segment's rows,
//! or the rows a filter admits. A large multiplier therefore re-ranks the whole segment;
//! it never sizes an allocation from a client's number (TD-SECSCAN-1 §5).

use std::fmt;
use std::num::NonZeroU32;

/// Where a query's survivor pool came from, for the access trace and EXPLAIN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortlistSource {
    /// A multiplier on the request.
    Request,
    /// A multiplier on the collection's `IndexPolicy`.
    Collection,
    /// An environment override: the pinned pool, or one of the formula's terms.
    Environment,
    /// The formula, `max(k · 100, 1% of the rows, 1000)`.
    Formula,
}

impl fmt::Display for ShortlistSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ShortlistSource::Request => "request",
            ShortlistSource::Collection => "collection",
            ShortlistSource::Environment => "environment",
            ShortlistSource::Formula => "formula",
        })
    }
}

/// How many survivors each segment keeps for the rerank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortlistPolicy {
    multiplier: Option<NonZeroU32>,
    /// Valid only when `multiplier` is set.
    named_at: ShortlistSource,
}

impl ShortlistPolicy {
    /// The legacy formula with its environment overrides: what every query got before a
    /// multiplier could be named.
    pub const LEGACY: Self = ShortlistPolicy {
        multiplier: None,
        named_at: ShortlistSource::Formula,
    };

    /// Resolve a query's policy. `request` and `collection` are the multipliers as they
    /// were given, `0` meaning "not set", as on the wire.
    pub fn resolve(request: Option<u32>, collection: Option<u32>) -> Self {
        if let Some(multiplier) = request.and_then(NonZeroU32::new) {
            return ShortlistPolicy {
                multiplier: Some(multiplier),
                named_at: ShortlistSource::Request,
            };
        }
        if let Some(multiplier) = collection.and_then(NonZeroU32::new) {
            return ShortlistPolicy {
                multiplier: Some(multiplier),
                named_at: ShortlistSource::Collection,
            };
        }
        Self::LEGACY
    }

    /// The multiplier, when a request or a collection named one.
    pub fn multiplier(&self) -> Option<NonZeroU32> {
        self.multiplier
    }

    /// Survivors to keep for a top-`k` query from a range of `rows` — a segment's rows,
    /// or the rows a filter admits.
    pub fn pool_for(&self, k: usize, rows: usize) -> usize {
        match self.multiplier {
            Some(multiplier) => k
                .saturating_mul(multiplier.get() as usize)
                .max(k)
                .min(rows.max(1)),
            None => super::segment_format::pax_rabitq_pool_for_top_k(k, rows),
        }
    }

    /// Where the pool of a top-`k` query comes from.
    pub fn source_for(&self, k: usize) -> ShortlistSource {
        match self.multiplier {
            Some(_) => self.named_at,
            None if super::segment_format::pax_rabitq_pool_overridden_by_environment(k) => {
                ShortlistSource::Environment
            }
            None => ShortlistSource::Formula,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ShortlistPolicy;
    use super::ShortlistSource;
    use crate::storage::engines::sst::segment_format::pax_rabitq_pool_for_top_k;

    fn policy(request: Option<u32>, collection: Option<u32>) -> ShortlistPolicy {
        ShortlistPolicy::resolve(request, collection)
    }

    #[test]
    fn a_multiplier_on_the_request_wins_over_one_on_the_collection() {
        let both = policy(Some(20), Some(5));
        assert_eq!(both.multiplier().map(std::num::NonZeroU32::get), Some(20));
        assert_eq!(both.source_for(10), ShortlistSource::Request);
        assert_eq!(both.pool_for(10, 20_000), 200);
    }

    #[test]
    fn a_collection_multiplier_applies_when_the_request_names_none() {
        let collection = policy(None, Some(5));
        assert_eq!(collection.source_for(10), ShortlistSource::Collection);
        assert_eq!(collection.pool_for(10, 20_000), 50);
        // An explicit `0` on the wire means "not set" on both levels.
        assert_eq!(
            policy(Some(0), Some(7)).source_for(10),
            ShortlistSource::Collection
        );
        assert_eq!(policy(Some(0), Some(0)), ShortlistPolicy::LEGACY);
        assert_eq!(policy(None, None), ShortlistPolicy::LEGACY);
    }

    #[test]
    fn a_named_pool_is_never_below_k_nor_above_the_rows() {
        let small = policy(Some(1), None);
        assert_eq!(small.pool_for(10, 20_000), 10, "k x 1 keeps exactly k");
        // More asked for than the range holds: the whole range, which is what the
        // filtered arms pass (the rows a filter admits).
        let large = policy(Some(1_000_000), None);
        assert_eq!(large.pool_for(10, 137), 137);
        // An empty range floors at one, the floor the legacy formula applies too: there
        // is nothing to draw from either way, and a zero-sized pool is not a shape the
        // cascade's rankers are given.
        assert_eq!(large.pool_for(10, 0), 1);
        assert_eq!(pax_rabitq_pool_for_top_k(10, 0), 1);
        // The product saturates instead of overflowing.
        assert_eq!(large.pool_for(usize::MAX, 512), 512);
    }

    #[test]
    fn without_a_multiplier_the_pool_is_the_legacy_formula_exactly() {
        let legacy = ShortlistPolicy::LEGACY;
        for k in [1usize, 10, 97, 1_000] {
            for rows in [0usize, 1, 999, 1_000, 20_000, 1_000_000] {
                assert_eq!(
                    legacy.pool_for(k, rows),
                    pax_rabitq_pool_for_top_k(k, rows),
                    "k = {k}, rows = {rows}"
                );
            }
        }
        assert!(
            matches!(
                legacy.source_for(10),
                ShortlistSource::Environment | ShortlistSource::Formula
            ),
            "the legacy arm is the formula or an environment override of it, never a named multiplier"
        );
    }
}
