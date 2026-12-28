// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vectors that `insert` acknowledged and nobody flushed are there when the directory is
//! opened again, also a second time: after `close()`, after a drop, and after the process died.

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};

const ROLE: &str = "UNFLUSHED_ROWS_WRITER";
const NAME: &str = "unflushed_vectors_survive";

fn open(dir: &str) -> EmbeddedProximaDB {
    let mut config = EmbeddedConfig::for_low_memory(dir.to_string());
    config.enable_wal = true;
    config.wal_sync_mode = "immediate".to_string();
    EmbeddedProximaDB::new(config).expect("the directory opens")
}

fn found(db: &EmbeddedProximaDB) -> (usize, usize) {
    let hits = db.search("docs", vec![0.1, 0.2, 0.3, 0.4], 10, None);
    let rows = db.scan_records("docs", None, 10);
    (hits.expect("a search").len(), rows.expect("a scan").0.len())
}

#[test]
fn unflushed_vectors_survive() {
    if let Ok(role) = std::env::var(ROLE) {
        let (end, dir) = role.split_once(':').expect("end:dir");
        let db = open(dir);
        db.create_collection("docs", 4, Some("sst"))
            .expect("create");
        let ids = vec!["v0".to_string(), "v1".to_string()];
        let vectors = vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.4, 0.3, 0.2, 0.1]];
        db.insert("docs", ids, vectors, None).expect("insert");
        assert_eq!(found(&db), (2, 2), "before the end");
        println!("WRITTEN");
        if end == "killed" {
            std::process::abort();
        }
        if end == "closed" {
            db.close();
        }
        drop(db);
        std::process::exit(0);
    }
    let mut after = Vec::new();
    for end in ["closed", "dropped", "killed"] {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("data");
        std::fs::create_dir_all(&path).expect("a directory");
        let path = path.to_str().expect("utf-8");
        let writer = std::process::Command::new(std::env::current_exe().expect("this test"))
            .args([NAME, "--exact", "--nocapture"])
            .env(ROLE, format!("{end}:{path}"))
            .output()
            .expect("the writer runs");
        let said = String::from_utf8_lossy(&writer.stdout);
        assert!(
            said.contains("WRITTEN"),
            "{end}: {said}\n{}",
            String::from_utf8_lossy(&writer.stderr)
        );
        let first = found(&open(path));
        after.push((end, first, found(&open(path))));
    }
    let kept = ["closed", "dropped", "killed"].map(|end| (end, (2, 2), (2, 2)));
    assert_eq!(
        after, kept,
        "(end, first start, second start), each (search, scan)"
    );
}
