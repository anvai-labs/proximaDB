//! TD-COMPACT-13 fails-first reproduction: a TRANSIENT delete failure must
//! not leave superseded compaction inputs serving forever.
//!
//! `PROXIMADB_TEST_FS_DELETE_FAIL_FIRST=1` makes the first delete of each
//! unique path fail once with a transient network error — exactly the class
//! of failure the S3/MinIO campaign hit through a high-RTT proxy. On the
//! current code the executor treats that as terminal (no retry), the worker
//! kills the follow-up chain, and the inputs serve forever: the assertions
//! below FAIL (red). After the fix (in-executor retry + recorded obligation +
//! reconciler) the same flow converges to the clean live set (green).
//!
//! Own test binary: the fault env must not leak into
//! `sst_compaction_retirement_test.rs` under plain cargo test.

use anyhow::Result;
use proximadb::storage::engines::sst::SstEngine;

#[path = "common/sst_compaction_fixture.rs"]
mod fixture;

use fixture::{
    BATCH, ROUNDS, collection, flush_batch, live_row_total, pax_segments, quiesce, search_ids,
    vector_for,
};

/// RED on current code: the first-delete fault is terminal (executor Err, no
/// retry, chain killed), so superseded inputs survive the quiesced chain and
/// the exactly-one-segment assertion fails. GREEN after the TD-COMPACT-13 fix
/// (in-executor retry absorbs the one-shot fault).
#[tokio::test]
async fn transient_delete_failure_still_leaves_exactly_one_segment() -> Result<()> {
    // Arm BEFORE any filesystem is created (the factory consults the env at
    // filesystem construction and the wrapper at first delete).
    unsafe {
        std::env::set_var("PROXIMADB_TEST_FS_DELETE_FAIL_FIRST", "1");
    }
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
    let coll = collection("retire_fault", dir.path().to_str().expect("utf8 tempdir"));

    for round in 0..ROUNDS {
        let base = round * 2 * BATCH;
        flush_batch(&engine, &coll, base..base + BATCH).await?;
        flush_batch(&engine, &coll, base + BATCH..base + 2 * BATCH).await?;
        quiesce(&engine).await;
    }
    quiesce(&engine).await;

    // THE INVARIANT is ROW ACCOUNTING (the T1a lesson: a two-level state with
    // new rows is legitimate; DUPLICATION is the defect): the faulted deletes
    // must be retried/reconciled so the live set converges to exactly the
    // ingested rows — a surplus proves duplicated coverage (the measured
    // 3.03x/2.1x defect), a deficit proves loss. The fix's guarantee is
    // eventual (recorded obligation + debounced reconciler), so poll bounded.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    let total_live_rows = loop {
        let segments = pax_segments(dir.path());
        let total = live_row_total(&segments);
        if total == (ROUNDS * 2 * BATCH) as u64 || std::time::Instant::now() > deadline {
            break total;
        }
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    };
    assert_eq!(
        total_live_rows,
        (ROUNDS * 2 * BATCH) as u64,
        "TD-COMPACT-13 RED: transient delete failures must be retried/reconciled \
         so live rows == ingested rows within 90s (live total {total_live_rows} vs \
         ingested {}) — a surplus is the duplicated-coverage defect",
        ROUNDS * 2 * BATCH
    );

    // Correctness is never in question (MVCC dedup) — assert it anyway so the
    // test fails loudly on data loss rather than only on geometry.
    for probe_row in [3usize, ROUNDS * BATCH / 2, ROUNDS * 2 * BATCH - 3] {
        let ids = search_ids(&engine, &coll, vector_for(probe_row)).await;
        assert!(
            ids.contains(&format!("v{:05}", probe_row)),
            "row {probe_row} missing from search under delete faults (got {ids:?})"
        );
    }
    Ok(())
}
