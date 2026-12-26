//! TD-RDSTRAT-8 PR-A route proof: the PRODUCTION compaction trigger emits the
//! persisted-IVF-probe (v3) layout under `PROXIMADB_PAX_WRITE_A0_TRAIN=1` — and only then.
//!
//! The SIFT recall harness drives flush only, and v3 is written exclusively by
//! `write_pax_segment_compacted`, so without this gate the v3 emission path
//! would be reachable in production yet never exercised by any test that goes
//! through the real trigger. This test mirrors the TD-WLP-7 execution gate
//! (`sst_compaction_execution_test.rs`): flush an armed AppendBulk collection
//! past its L0 threshold so compaction runs INLINE on the flush path (no
//! manual compaction call), then proves the compacted product on disk carries
//! `layout_version=3` + a parsable Region A0, and that the production search
//! path still returns exact top-k over it (v3 reads as a single-level full
//! scan until the PR-B probe reader lands).
//!
//! Env-scoped (nextest process-per-test isolation): the flag-off control runs
//! as its own test/process and must produce NO v3 segment.

use anyhow::Result;
use proximadb::storage::engines::sst::SstEngine;
use proximadb_proto::v1::Collection;
use proximadb_storage_common::coarse_directory::CoarseDirectory;
use proximadb_storage_common::segment_layout::{
    SEG_LAYOUT_VERSION, SegmentHeaderPrefix, is_coalesced_segment,
};
use std::path::{Path, PathBuf};

#[path = "common/sst_compaction_fixture.rs"]
mod fixture;

use fixture::{
    BATCH, collection, compaction_ran, flush_batch, pax_segments, quiesce, search_ids, vector_for,
};

/// Layout versions of every coalesced `.pax` segment under `dir`.
fn coalesced_versions(dir: &Path) -> Vec<(PathBuf, u8)> {
    pax_segments(dir)
        .into_iter()
        .filter_map(|p| {
            let bytes = std::fs::read(&p).ok()?;
            if !is_coalesced_segment(&bytes) {
                return None;
            }
            let h = SegmentHeaderPrefix::parse(&bytes).ok()?;
            Some((p, h.layout_version))
        })
        .collect()
}

/// Shared flow: flush twice (crossing L0 >= 2 arms + runs compaction inline),
/// return the collection dir + engine + collection for assertions.
async fn flush_to_compaction(id: &str) -> Result<(tempfile::TempDir, SstEngine, Collection)> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
    unsafe {
        std::env::remove_var("PROXIMADB_L0_COMPACTION_ENABLED");
        std::env::remove_var("PROXIMADB_STORAGE_PROFILE");
        // Flush writes `.pax` + RaBitQ so compaction re-emits the coalesced
        // layout (the substrate v3 extends).
        std::env::set_var("PROXIMADB_PAX_VECTOR_SEGMENTS", "1");
        std::env::set_var("PROXIMADB_PAX_VECTOR_QUANT", "rabitq");
        // Small cell count for the 128-row fixture (the shared IOP-derived
        // override; the natural N·dim/IOP count is ~2 here — legal but coarse).
        std::env::set_var("PROXIMADB_IVF_K", "4");
    }
    let engine = SstEngine::new().await?;
    let dir = tempfile::tempdir()?;
    let coll = collection(id, dir.path().to_str().expect("utf8 tempdir"));

    let first = flush_batch(&engine, &coll, 0..BATCH).await?;
    assert!(
        first.success && !compaction_ran(&first),
        "no compaction at L0=1"
    );
    let second = flush_batch(&engine, &coll, BATCH..2 * BATCH).await?;
    assert!(second.success, "second flush must succeed");
    assert!(
        compaction_ran(&second),
        "the armed compaction must execute inline (compaction_error: {:?})",
        second.compaction_error
    );
    // TD-COMPACT-6 D1: compaction now runs on the background worker pool
    // (enqueued by the flush, not awaited inline). The compacted product (the
    // v3/v1 .pax segment the assertions below read) isn't written until the
    // worker drains the task — await quiescence before returning so the callers
    // observe the post-compaction layout.
    quiesce(&engine).await;
    Ok((dir, engine, coll))
}

/// `PROXIMADB_PAX_WRITE_A0_TRAIN=1`: the production compaction product is a v3 segment with
/// a parsable Region A0, and production search over it stays exact.
#[tokio::test]
async fn test_ivf2_compaction_route_emits_v3_and_searches() -> Result<()> {
    unsafe {
        std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
    }
    let (dir, engine, coll) = flush_to_compaction("ivf2_route_on").await?;

    let versions = coalesced_versions(dir.path());
    assert!(
        !versions.is_empty(),
        "compaction must leave coalesced .pax segments under {:?}",
        dir.path()
    );
    let v3: Vec<_> = versions
        .iter()
        .filter(|(_, v)| *v == SEG_LAYOUT_VERSION)
        .collect();
    assert!(
        !v3.is_empty(),
        "PROXIMADB_PAX_WRITE_A0_TRAIN=1: the compacted product must carry layout_version=3 \
         (found versions: {versions:?})"
    );
    // The v3 segment's Region A0 parses and covers the merged corpus.
    let (v3_path, _) = v3[0];
    let bytes = std::fs::read(v3_path)?;
    let h = SegmentHeaderPrefix::parse(&bytes)?;
    let a0 = CoarseDirectory::parse(&bytes[h.a0_off as usize..(h.a0_off + h.a0_len) as usize])?;
    assert_eq!(
        a0.model.rows_covered(),
        (2 * BATCH) as u64,
        "A0 cells must cover every merged row"
    );

    // Production search over the v3 product: the query vector's own id is the
    // top hit (exact self-match; v3 reads as a single-level scan until PR-B).
    let ids = search_ids(&engine, &coll, vector_for(17)).await;
    assert_eq!(
        ids.first().map(String::as_str),
        Some("v00017"),
        "top-1 self-match over the compacted v3 segment (got {ids:?})"
    );
    Ok(())
}

/// Flag-off control (own process under nextest): the same production trigger
/// leaves every segment at layout v1 — v3 is strictly opt-in.
#[tokio::test]
async fn test_ivf2_off_compaction_route_stays_v1() -> Result<()> {
    // #1234: PROXIMADB_PAX_WRITE_A0_TRAIN is now default-ON (enable_write_train
    // in CoarseProbeConfig). Explicitly set "0" to test the OFF -> v1 path.
    unsafe {
        std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "0");
    }
    let (dir, engine, coll) = flush_to_compaction("ivf2_route_off").await?;

    let versions = coalesced_versions(dir.path());
    assert!(!versions.is_empty(), "compaction must leave coalesced .pax");
    // TD-PAXRG-1 collapse: ONE layout version for all coalesced segments; the
    // A0-presence signal is the header's `a0_len` extent (pre-collapse this
    // asserted the version byte != TWO_LEVEL). Without A0 training: version 1,
    // a0_len == 0.
    assert!(
        versions.iter().all(|(_, v)| *v == SEG_LAYOUT_VERSION),
        "every coalesced segment carries the single collapsed layout version"
    );
    for (p, _) in &versions {
        let bytes = std::fs::read(p)?;
        let h = SegmentHeaderPrefix::parse(&bytes)?;
        assert_eq!(
            h.a0_len, 0,
            "A0-off compaction must not emit a coarse directory: {p:?}"
        );
    }
    let ids = search_ids(&engine, &coll, vector_for(17)).await;
    assert_eq!(ids.first().map(String::as_str), Some("v00017"));
    Ok(())
}
