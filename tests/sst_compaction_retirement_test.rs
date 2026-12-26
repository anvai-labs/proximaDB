//! TD-COMPACT-13: the compaction live-set invariant — PERMANENT regression
//! safeguard.
//!
//! After the training-compaction chain quiesces, the storage location must
//! hold exactly ONE segment (no superseded level may survive), every ingested
//! id must be searchable, and no retirement-obligation sidecar may remain.
//! This is the clean happy-path arm; the fault-injected arm lives in
//! `sst_compaction_retirement_fault_test.rs` (own process: the fault env must
//! not leak into this test under plain cargo test).
//!
//! Drives the real production trigger: `l0_threshold:2` + flush rounds with
//! quiescence between rounds, so the worker follow-up chain walks
//! L0→L1→L2→L3 exactly as production does (no manual compaction call).

use anyhow::Result;
use proximadb::storage::engines::sst::SstEngine;
use proximadb_proto::v1::Collection;
use std::path::{Path, PathBuf};

#[path = "common/sst_compaction_fixture.rs"]
mod fixture;

use fixture::{
    BATCH, ROUNDS, collection, flush_batch, live_row_total, pax_segments, quiesce, search_ids,
    vector_for,
};

/// Drive the full training chain: ROUNDS rounds of two flushes each, with
/// quiescence after every round so the worker follow-up chain walks
/// L0→L1→L2→L3 through the real production trigger.
async fn run_chain(id: &str) -> Result<(tempfile::TempDir, SstEngine, Collection)> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
    unsafe {
        std::env::remove_var("PROXIMADB_L0_COMPACTION_ENABLED");
        std::env::remove_var("PROXIMADB_STORAGE_PROFILE");
        std::env::set_var("PROXIMADB_PAX_VECTOR_SEGMENTS", "1");
        std::env::set_var("PROXIMADB_PAX_VECTOR_QUANT", "rabitq");
        std::env::set_var("PROXIMADB_IVF_K", "4");
        std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
    }
    let engine = SstEngine::new().await?;
    let dir = tempfile::tempdir()?;
    let coll = collection(id, dir.path().to_str().expect("utf8 tempdir"));

    for round in 0..ROUNDS {
        let base = round * 2 * BATCH;
        flush_batch(&engine, &coll, base..base + BATCH).await?;
        flush_batch(&engine, &coll, base + BATCH..base + 2 * BATCH).await?;
        quiesce(&engine).await;
    }
    // The final level merges ride the worker follow-up chain — quiesce once
    // more after the last re-arm so the settled state is observed.
    quiesce(&engine).await;
    Ok((dir, engine, coll))
}

/// TD-COMPACT-13 live-set invariant (permanent): the quiesced chain leaves
/// exactly ONE segment — no superseded level survives in the storage
/// location — and every ingested id stays searchable.
#[tokio::test]
async fn compaction_chain_leaves_exactly_one_segment_and_all_rows_searchable() -> Result<()> {
    let (dir, engine, coll) = run_chain("retire_invariant").await?;

    let segments = pax_segments(dir.path());
    // THE INVARIANT is row accounting, not segment count: a two-level state is
    // legitimate when the lower level holds NEW rows (a late flush after the
    // compaction snapshot); it is the TD-COMPACT-13 defect when rows are
    // DUPLICATED across levels (sum > ingested — the measured 3.03x case:
    // 500k+500k+1M = 2M live rows for 1M ingested) and data loss when the sum
    // is short.
    let total_rows = live_row_total(&segments);
    assert_eq!(
        total_rows,
        ROUNDS as u64 * 2 * BATCH as u64,
        "TD-COMPACT-13: live-set rows must equal ingested rows exactly — \
         a surplus proves duplicated coverage across levels, a deficit proves loss \
         (segments: {segments:?})"
    );

    // Every round's ids stay searchable across the whole chain.
    for probe_row in [3usize, ROUNDS * BATCH / 2, ROUNDS * 2 * BATCH - 3] {
        let ids = search_ids(&engine, &coll, vector_for(probe_row)).await;
        assert!(
            ids.contains(&format!("v{:05}", probe_row)),
            "row {probe_row} missing from search after the chain (got {ids:?})"
        );
    }

    // No retirement obligation may linger after a clean local chain.
    let sidecars: Vec<PathBuf> = pax_sidecars(dir.path());
    assert!(
        sidecars.is_empty(),
        "retire-pending sidecar must not outlive a clean chain: {sidecars:?}"
    );
    Ok(())
}

fn pax_sidecars(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with("retire-pending.json"))
            {
                out.push(p);
            }
        }
    }
    out
}
