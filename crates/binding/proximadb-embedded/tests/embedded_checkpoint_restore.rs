//! Going back to a checkpoint is not supported, and says so. It used to answer "done" and leave
//! every later row in place, after it had marked log entries as rolled back.

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};
use tempfile::TempDir;

const ROWS: [&str; 2] = ["before", "after"];

fn open(path: &str) -> EmbeddedProximaDB {
    EmbeddedProximaDB::new(EmbeddedConfig::for_low_memory(path)).expect("open")
}

fn assert_both_rows(db: &EmbeddedProximaDB) {
    for id in ROWS {
        assert!(
            db.vector_exists("vectors", id).expect("look up a row"),
            "the row '{id}' is gone"
        );
    }
}

#[test]
fn a_restore_is_refused_and_changes_nothing() {
    let dir = TempDir::new().expect("create temp dir");
    let path = dir.path().to_string_lossy().to_string();
    {
        let db = open(&path);
        db.create_collection("vectors", 2, None).expect("create");
        db.insert("vectors", vec![ROWS[0].into()], vec![vec![1.0, 0.0]], None)
            .expect("insert before");
        db.checkpoint("point").expect("checkpoint");
        db.insert("vectors", vec![ROWS[1].into()], vec![vec![0.0, 1.0]], None)
            .expect("insert after");

        let error = db.restore_checkpoint("point").expect_err("must be refused");
        assert!(error.to_string().contains("cannot be restored"), "{error}");
        let error = db.restore_checkpoint("other").expect_err("no such one");
        assert!(error.to_string().contains("not found"), "{error}");
        assert_both_rows(&db);
        db.close();
    }
    assert_both_rows(&open(&path));
}
