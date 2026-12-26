//! TD-COMPACT-13 T1c: a partial merge must FAIL CLOSED — an unreadable input
//! aborts the compaction BEFORE publication, leaving every input intact (a
//! publish-then-retire-all after a partial read would delete the only copy of
//! the unread rows). Own binary: the read-fault env arms cleanly at process
//! start (no gate sharing with the delete-fault arm).

use anyhow::Result;
use proximadb::storage::engines::sst::SstEngine;

#[path = "common/sst_compaction_fixture.rs"]
mod fixture;

use fixture::{
    BATCH, collection, flush_batch, live_row_total, pax_segments, quiesce, search_ids, vector_for,
};

/// Fail-closed: a MISSING input file (external deletion/corruption) must
/// abort the compaction BEFORE publication — the surviving input remains the
/// complete live set and stays searchable (publish-then-retire-all after a
/// partial read would delete the only copy of the unread rows).
#[tokio::test]
async fn missing_input_fails_compaction_without_publishing_or_retiring() -> Result<()> {
    unsafe {
        std::env::remove_var("PROXIMADB_L0_COMPACTION_ENABLED");
        std::env::remove_var("PROXIMADB_STORAGE_PROFILE");
        std::env::set_var("PROXIMADB_PAX_VECTOR_SEGMENTS", "1");
        std::env::set_var("PROXIMADB_PAX_VECTOR_QUANT", "rabitq");
        std::env::set_var("PROXIMADB_IVF_K", "4");
        std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
    }
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
    let engine = SstEngine::new().await?;
    let dir = tempfile::tempdir()?;
    let coll = collection(
        "retire_readfault",
        dir.path().to_str().expect("utf8 tempdir"),
    );

    // Flush batch 1 -> one L0. Make it UNREADABLE (permission bits deny the
    // owner too on macOS/Linux) so flush batch 2's inline compaction hits a
    // read failure on that input — the fail-closed path.
    flush_batch(&engine, &coll, 0..BATCH).await?;
    let segments = pax_segments(dir.path());
    assert_eq!(segments.len(), 1, "one L0 after the first flush");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&segments[0], std::fs::Permissions::from_mode(0o000))?;
    }

    // Flush batch 2 arms the inline compaction; its read of the unreadable
    // input must FAIL CLOSED — no partial merge published, no input retired.
    flush_batch(&engine, &coll, BATCH..2 * BATCH).await?;
    quiesce(&engine).await;

    let after = pax_segments(dir.path());
    assert_eq!(
        after.len(),
        2,
        "fail-closed: both inputs intact — no partial merge published: {after:?}"
    );

    // Restore permissions; both rounds stay searchable and the row accounting
    // holds (nothing lost to a partial merge).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&segments[0], std::fs::Permissions::from_mode(0o644))?;
    }
    assert_eq!(
        live_row_total(&after),
        (2 * BATCH) as u64,
        "both inputs hold their rows (nothing lost to a partial merge)"
    );
    for probe_row in [7usize, BATCH + 7] {
        let ids = search_ids(&engine, &coll, vector_for(probe_row)).await;
        assert!(
            ids.contains(&format!("v{:05}", probe_row)),
            "row {probe_row} searchable (got {ids:?})"
        );
    }

    Ok(())
}
