// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vectors that `insert` acknowledged and nobody flushed are there when the directory is
//! opened again, also a second time: after `close()`, after a drop, and after the process died.

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};

const ROLE: &str = "UNFLUSHED_ROWS_ROLE";
const ENGINES: [&str; 3] = ["sst", "helix", "nova"];

fn open(dir: &str) -> EmbeddedProximaDB {
    let mut config = EmbeddedConfig::for_low_memory(dir.to_string());
    config.enable_wal = true;
    config.wal_sync_mode = "immediate".to_string();
    EmbeddedProximaDB::new(config).expect("the directory opens")
}

/// Collections listed, vectors found by a search, vectors found by a scan.
fn seen(db: &EmbeddedProximaDB) -> String {
    let listed = db.list_collections().map(|all| all.len());
    let hits = db.search("docs", vec![0.1, 0.2, 0.3, 0.4], 10, None);
    let rows = db.scan_records("docs", None, 10);
    format!(
        "{:?} {:?} {:?}",
        listed.map_err(|error| error.to_string()),
        hits.map(|hits| hits.len())
            .map_err(|error| error.to_string()),
        rows.map(|rows| rows.0.len())
            .map_err(|error| error.to_string()),
    )
}

/// What a process of its own does: write and end in the way that `role` names, or look.
fn act(role: &str) {
    let mut words = role.splitn(3, ':');
    let mut word = || words.next().expect("end:engine:dir");
    let (end, engine, dir) = (word(), word(), word());
    let db = open(dir);
    if end != "look" {
        db.create_collection("docs", 4, Some(engine))
            .expect("create");
        let ids = vec!["v0".to_string(), "v1".to_string()];
        let vectors = vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.4, 0.3, 0.2, 0.1]];
        db.insert("docs", ids, vectors, None).expect("insert");
    }
    println!("SEEN {}", seen(&db));
    match end {
        "killed" => std::process::abort(),
        "dropped" => {}
        "flushed" => {
            db.flush().expect("flush");
            db.close();
        }
        _ => db.close(),
    }
    drop(db);
    std::process::exit(0);
}

fn run(test: &str, role: String) -> String {
    let child = std::process::Command::new(std::env::current_exe().expect("this test"))
        .args([test, "--exact", "--nocapture"])
        .env(ROLE, &role)
        .output()
        .expect("the child runs");
    let said = String::from_utf8_lossy(&child.stdout);
    let seen = said.lines().find_map(|line| line.split_once("SEEN "));
    seen.map_or_else(
        || format!("{role}: {}", String::from_utf8_lossy(&child.stderr)),
        |(_, seen)| seen.to_string(),
    )
}

/// Every engine, each way to end, and what three starts after it see.
fn check(test: &str, ends: &[&str]) {
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = "Ok(1) Ok(2) Ok(2)";
    let mut wrong = Vec::new();
    for engine in ENGINES {
        for end in ends {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("data");
            std::fs::create_dir_all(&path).expect("a directory");
            let path = path.to_str().expect("utf-8");
            for start in 0..=3 {
                let what = if start == 0 { end } else { "look" };
                let seen = run(test, format!("{what}:{engine}:{path}"));
                if seen != kept {
                    wrong.push(format!("{engine}, {end}, start {start}: {seen}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "want {kept}\n{}", wrong.join("\n"));
}

#[test]
fn unflushed_vectors_survive() {
    check(
        "unflushed_vectors_survive",
        &["closed", "dropped", "killed"],
    );
}

#[test]
fn a_flushed_collection_survives_every_start() {
    check("a_flushed_collection_survives_every_start", &["flushed"]);
}
