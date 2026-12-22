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
//! The same value carries the width of the coarse probe: the cells each segment's probe
//! reads, named on the request (`SearchMode::Approximate { nprobe }`) or on the
//! collection (`IndexPolicy.nprobe`), else the engine's cost-derived rule.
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

/// What one level — the request or the collection — names for a shortlist. A field left
/// unset means that level leaves the choice to the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShortlistOverride {
    /// `top_k × multiplier` survivors from each segment.
    pub multiplier: Option<NonZeroU32>,
    /// Coarse cells each segment's probe reads.
    pub coarse_nprobe: Option<NonZeroU32>,
}

impl ShortlistOverride {
    /// From wire values, where `0` means "not set".
    pub fn new(multiplier: u32, coarse_nprobe: u32) -> Self {
        ShortlistOverride {
            multiplier: NonZeroU32::new(multiplier),
            coarse_nprobe: NonZeroU32::new(coarse_nprobe),
        }
    }
}

/// How the shortlist is chosen: how many survivors each segment keeps for the rerank,
/// and how many coarse cells a probe reads to find them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortlistPolicy {
    multiplier: Option<NonZeroU32>,
    /// Valid only when `multiplier` is set.
    named_at: ShortlistSource,
    coarse_nprobe: Option<NonZeroU32>,
}

impl ShortlistPolicy {
    /// The legacy formula with its environment overrides, and a cost-derived probe: what
    /// every query got before either could be named.
    pub const LEGACY: Self = ShortlistPolicy {
        multiplier: None,
        named_at: ShortlistSource::Formula,
        coarse_nprobe: None,
    };

    /// Resolve a query's policy. Each field is taken from the request when the request
    /// names it, else from the collection, else left to the engine's own rule.
    pub fn resolve(request: ShortlistOverride, collection: ShortlistOverride) -> Self {
        let (multiplier, named_at) = match (request.multiplier, collection.multiplier) {
            (Some(multiplier), _) => (Some(multiplier), ShortlistSource::Request),
            (None, Some(multiplier)) => (Some(multiplier), ShortlistSource::Collection),
            (None, None) => (None, ShortlistSource::Formula),
        };
        ShortlistPolicy {
            multiplier,
            named_at,
            coarse_nprobe: request.coarse_nprobe.or(collection.coarse_nprobe),
        }
    }

    /// The multiplier, when a request or a collection named one.
    pub fn multiplier(&self) -> Option<NonZeroU32> {
        self.multiplier
    }

    /// The coarse cells each segment's probe reads, when a request or a collection named
    /// a count. `None` leaves it to the engine's cost-derived rule.
    pub fn coarse_nprobe(&self) -> Option<NonZeroU32> {
        self.coarse_nprobe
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
    use super::ShortlistOverride;
    use super::ShortlistPolicy;
    use super::ShortlistSource;
    use crate::storage::engines::sst::segment_format::pax_rabitq_pool_for_top_k;

    /// A policy from the two multipliers as they were given on the wire.
    fn policy(request: Option<u32>, collection: Option<u32>) -> ShortlistPolicy {
        let of = |multiplier: Option<u32>| {
            multiplier.map_or(ShortlistOverride::default(), |m| {
                ShortlistOverride::new(m, 0)
            })
        };
        ShortlistPolicy::resolve(of(request), of(collection))
    }

    fn count(named: Option<std::num::NonZeroU32>) -> Option<u32> {
        named.map(std::num::NonZeroU32::get)
    }

    #[test]
    fn a_wire_zero_names_nothing() {
        assert_eq!(ShortlistOverride::new(0, 0), ShortlistOverride::default());
        let named = ShortlistOverride::new(20, 16);
        assert_eq!(count(named.multiplier), Some(20));
        assert_eq!(count(named.coarse_nprobe), Some(16));
    }

    #[test]
    fn the_coarse_probe_count_comes_from_the_request_else_the_collection() {
        let request =
            ShortlistPolicy::resolve(ShortlistOverride::new(0, 16), ShortlistOverride::new(0, 8));
        assert_eq!(count(request.coarse_nprobe()), Some(16));
        let collection =
            ShortlistPolicy::resolve(ShortlistOverride::default(), ShortlistOverride::new(0, 8));
        assert_eq!(count(collection.coarse_nprobe()), Some(8));
        assert_eq!(ShortlistPolicy::LEGACY.coarse_nprobe(), None);
        // The two fields resolve independently of each other.
        let mixed =
            ShortlistPolicy::resolve(ShortlistOverride::new(0, 16), ShortlistOverride::new(20, 0));
        assert_eq!(mixed.source_for(10), ShortlistSource::Collection);
        assert_eq!(count(mixed.coarse_nprobe()), Some(16));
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
    fn a_named_multiplier_outranks_the_pinned_pool_and_the_pin_the_formula() {
        // ADR-104 D4: the pin an evaluation harness sweeps with only sets what neither a
        // request nor a collection named. SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_RABITQ_POOL", "400") };
        let pinned = ShortlistPolicy::LEGACY;
        assert_eq!(
            pinned.pool_for(10, 400),
            400,
            "the control: the pin is in force"
        );
        assert_eq!(pinned.source_for(10), ShortlistSource::Environment);
        assert_eq!(
            policy(Some(20), None).pool_for(10, 400),
            200,
            "a multiplier of 20 is 200 survivors under a pin of 400"
        );
        assert_eq!(policy(None, Some(20)).pool_for(10, 400), 200);
        // SAFETY: as above.
        unsafe { std::env::remove_var("PROXIMADB_PAX_RABITQ_POOL") };
        assert_eq!(pinned.pool_for(10, 400), 1_000.min(400));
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
