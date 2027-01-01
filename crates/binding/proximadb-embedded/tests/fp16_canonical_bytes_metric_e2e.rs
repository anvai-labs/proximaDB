//! End-to-end test for `proximadb_embedding_ingested_bytes_total`.
//!
//! Boots `EmbeddedProximaDB` (the in-process equivalent of the running
//! server — same `SharedServices` + storage stack as
//! `proximadb-server`), inserts records carrying typed
//! `EmbeddingValues::Fp16` cells through `insert_proxima_records`,
//! forces a WAL flush, then scrapes the
//! `proximadb_embedding_ingested_bytes_total` gauge directly from
//! the precision-metrics registry (same source the
//! `/metrics/prometheus` HTTP endpoint reads).
//!
//! What this proves:
//! - The WAL bincode serialization strategy walks every embedding
//!   cell's `.precision` field and increments the per-precision
//!   counter at flush boundary.
//! - Records with `EmbeddingValues::Fp16` payloads are accounted as
//!   `precision="fp16"` with the bytes-per-element budget from
//!   `EmbeddingValues::byte_size` (2 bytes/elem for fp16 vs 4 for fp32).
//! - A parallel fp32-cell insert into a separate collection accounts
//!   as `precision="fp32"`, so the two precisions are independently
//!   tracked.
//!
//! What this doesn't prove:
//! - The full ingest path through the embedding drainer (the embedded
//!   API skips the drainer; the runtime catalog-resolver wire-up in
//!   #74 only matters for the queue-driven ingest path). The drainer
//!   integration is covered by `services::embedding_drainer::tests::drainer_stamps_target_precision_from_resolver`.
//! - The byte-halving ratio assertion (covered by
//!   `storage::engines::core::formats::arrow_block::writer::tests::fp16_file_is_approximately_half_the_fp32_size`).
//!
//! Together with those two, this test closes the loop: the production
//! metric pipeline actually records fp16 byte accounting end-to-end.

#[path = "../../../../tests/common/metrics_scrape.rs"]
mod metrics_scrape;

use metrics_scrape::{INGESTED_BYTES, samples};
use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};
use proximadb_records::{EmbeddingCell, EmbeddingScalarType, EmbeddingValues, ProximaRecord};

fn make_fp16_record(oid: &str, dim: usize) -> ProximaRecord {
    let f16s: Vec<half::f16> = (0..dim)
        .map(|i| half::f16::from_f32((i as f32) * 0.125))
        .collect();
    ProximaRecord {
        oid: oid.to_string(),
        local_id: Some(oid.to_string()),
        embeddings: vec![EmbeddingCell {
            model_id: "test".to_string(),
            modality: "dense_vector".to_string(),
            dim: dim as u32,
            values: EmbeddingValues::Fp16(f16s),
            precision: EmbeddingScalarType::Fp16,
            ..Default::default()
        }],
        ..ProximaRecord::default()
    }
}

fn make_fp32_record(oid: &str, dim: usize) -> ProximaRecord {
    let vs: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.125).collect();
    ProximaRecord {
        oid: oid.to_string(),
        local_id: Some(oid.to_string()),
        embeddings: vec![EmbeddingCell::new_fp32(
            "test",
            "dense_vector",
            dim as u32,
            vs,
        )],
        ..ProximaRecord::default()
    }
}

/// End-to-end proof: a fp16 ProximaRecord, written through the embedded
/// DB's WAL flush, increments
/// `proximadb_embedding_ingested_bytes_total{precision="fp16"}` by
/// exactly its on-disk byte cost (2 B/elem × dim × record count).
///
/// The log keeps the batch in the v2 record form, and counts each cell's bytes under its
/// precision at the accepted-batch boundary (`cell.values_byte_size()`, keyed by
/// `precision_label`).
#[test]
fn fp16_records_increment_canonical_bytes_metric_at_flush() {
    // Init the precision metrics registry — production does this at
    // server boot. The metric is process-global so tests sharing this
    // crate may see counts from other tests; that's OK since we
    // assert presence + non-zero on a per-collection label, not equality.
    proximadb::observability::precision_metrics::init_precision_metrics();

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let data_path = temp_dir.path().join("fp16_metric_test");
    std::fs::create_dir_all(&data_path).expect("create data dir");

    let mut config = EmbeddedConfig::for_low_memory(data_path.to_string_lossy().to_string());
    config.enable_wal = true;
    let db = EmbeddedProximaDB::new(config).expect("create db");

    let dim: usize = 64;
    let fp16_collection = format!(
        "fp16_metric_coll_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let fp32_collection = format!(
        "fp32_metric_coll_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
            .wrapping_add(1)
    );

    db.create_collection(&fp16_collection, dim as u32, Some("sst"))
        .expect("create fp16 collection");
    db.create_collection(&fp32_collection, dim as u32, Some("sst"))
        .expect("create fp32 collection");

    // Insert fp16-typed records into the fp16 collection.
    let fp16_records: Vec<ProximaRecord> = (0..50)
        .map(|i| make_fp16_record(&format!("rec_fp16_{:03}", i), dim))
        .collect();
    db.insert_proxima_records(&fp16_collection, fp16_records)
        .expect("insert fp16");

    // Insert fp32-typed records into the fp32 collection (control group).
    let fp32_records: Vec<ProximaRecord> = (0..50)
        .map(|i| make_fp32_record(&format!("rec_fp32_{:03}", i), dim))
        .collect();
    db.insert_proxima_records(&fp32_collection, fp32_records)
        .expect("insert fp32");

    // Force a flush so the WAL bincode serialization strategy walks
    // every record and increments the per-precision canonical_bytes
    // counter. Without this, records may still be in the in-memory
    // memtable and the metric won't have been written yet.
    db.flush().expect("flush");

    // Scrape the precision-metrics registry directly — same content
    // the /metrics/prometheus endpoint appends.
    let scrape = proximadb::observability::precision_metrics::scrape_text();

    // Expected canonical bytes per record:
    //   fp16: 64 elems × 2 B/elem = 128 B
    //   fp32: 64 elems × 4 B/elem = 256 B
    // Expected total over 50 records:
    //   fp16: 50 × 128 = 6400 B
    //   fp32: 50 × 256 = 12_800 B
    // Use exact-equality assertions — the metric is a counter that
    // sums byte_size() per cell, deterministically.
    let expected_fp16: i64 = 50 * 64 * 2;
    let expected_fp32: i64 = 50 * 64 * 4;

    // Found by the name the caller used, in the library's default tenant. The
    // embedded library has no request handler: the WAL counts its writes as it
    // does a server's (TD-LANECOV-1).
    for (collection, precision, expected) in [
        (&fp16_collection, "fp16", expected_fp16),
        (&fp32_collection, "fp32", expected_fp32),
    ] {
        assert_eq!(
            samples(
                &scrape,
                INGESTED_BYTES,
                &[
                    ("tenant_id", "default"),
                    ("collection", collection),
                    ("precision", precision),
                ],
            ),
            [expected],
            "{collection} ingested {expected} {precision} bytes. Full scrape:\n{scrape}"
        );
    }
}

const DIM: usize = 4;
const ROWS: [&str; 2] = ["rec_fp16", "rec_fp32"];

/// One fp16 row and one fp32 row: one batch of both precisions.
fn mixed_batch() -> Vec<ProximaRecord> {
    vec![
        make_fp16_record(ROWS[0], DIM),
        make_fp32_record(ROWS[1], DIM),
    ]
}

fn open_at(path: &std::path::Path) -> EmbeddedProximaDB {
    let mut config = EmbeddedConfig::for_low_memory(path.to_string_lossy().to_string());
    config.enable_wal = true;
    EmbeddedProximaDB::new(config).expect("open db")
}

/// Both rows with the values they were written with. The precision a row reads as is the
/// log's until a flush, and a segment does not keep it.
fn assert_values(db: &EmbeddedProximaDB, collection: &str, when: &str) {
    for written in mixed_batch() {
        let read = db
            .get_vector(collection, &written.oid)
            .expect("read")
            .unwrap_or_else(|| panic!("{when}: no row {}", written.oid));
        assert_eq!(
            read.embeddings[0].values.to_fp32_owned(),
            written.embeddings[0].values.to_fp32_owned(),
            "{when}: {}",
            written.oid
        );
    }
}

/// The rows are written by a process that ends without closing the database, so they are
/// in the log only.
#[test]
fn unflushed_rows_of_two_precisions_are_there_after_a_kill() {
    const DIR: &str = "PROXIMADB_TEST_FP16_KILL_DIR";
    const NAME: &str = "unflushed_rows_of_two_precisions_are_there_after_a_kill";
    if let Ok(dir) = std::env::var(DIR) {
        let db = open_at(std::path::Path::new(&dir));
        db.create_collection("mixed", DIM as u32, Some("sst"))
            .expect("create");
        db.insert_proxima_records("mixed", mixed_batch())
            .expect("insert");
        std::process::exit(7);
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let writer = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", NAME, "--nocapture"])
        .env(DIR, dir.path())
        .output()
        .expect("start the writer");
    assert_eq!(
        writer.status.code(),
        Some(7),
        "{}",
        String::from_utf8_lossy(&writer.stderr)
    );

    assert_values(&open_at(dir.path()), "mixed", "after the kill");
}

#[test]
fn a_delta_keeps_rows_of_two_precisions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = open_at(&dir.path().join("db"));
    db.create_collection("mixed", DIM as u32, Some("sst"))
        .expect("create");
    db.insert_proxima_records("mixed", vec![make_fp32_record("before", DIM)])
        .expect("insert");
    db.checkpoint("base").expect("checkpoint");
    db.insert_proxima_records("mixed", mixed_batch())
        .expect("insert");
    let delta = dir.path().join("rows.delta");
    let delta = delta.to_str().expect("utf-8 path");
    let info = db.save_delta(delta).expect("save the delta");
    assert!(info.entry_count > 0, "the delta holds nothing");
    for id in ROWS {
        db.delete_vector("mixed", id).expect("delete");
    }

    db.load_delta(delta).expect("load the delta");

    assert_values(&db, "mixed", "after the delta");
    // Loaded into the log and not yet flushed: each row has its precision again.
    for written in mixed_batch() {
        let read = db.get_vector("mixed", &written.oid).expect("read");
        assert_eq!(
            read.map(|row| row.embeddings[0].precision),
            Some(written.embeddings[0].precision),
            "{}",
            written.oid
        );
    }
}
