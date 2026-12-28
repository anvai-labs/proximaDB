// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vectors that `insert` acknowledged and nobody flushed are there when the directory is
//! opened again, also a second time: after `close()`, after a drop, and after the process died.
//! `close()` of the Rust library does not flush; the Python wheel's `close()` flushes first.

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

/// The rows with their first component by a scan, the ids by a search, and whether the
/// deleted `v1` can be read.
fn rows(db: &EmbeddedProximaDB) -> String {
    let scanned = db.scan_records("docs", None, 10).expect("scan").0;
    let mut scanned: Vec<_> = scanned
        .iter()
        .map(|row| {
            let first = row.embeddings.first().map(|e| e.as_fp32_slice()[0]);
            format!("{}={:.1}", row.oid, first.unwrap_or_default())
        })
        .collect();
    scanned.sort();
    let hits = db.search("docs", vec![0.1, 0.2, 0.3, 0.4], 10, None);
    let mut found: Vec<_> = hits
        .expect("search")
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    found.sort();
    let deleted = db.get_vector("docs", "v1").expect("get").is_some();
    format!("{scanned:?} {found:?} {deleted}")
}

fn insert(db: &EmbeddedProximaDB, id: &str, first: f32) {
    let vector = vec![first, 0.2, 0.3, 0.4];
    db.insert("docs", vec![id.to_string()], vec![vector], None)
        .expect("insert");
}

/// Rows, then an update, a delete and one more row. `flushed`: the first rows are in a
/// segment and only the changes are in the log.
fn change(db: &EmbeddedProximaDB, engine: &str, flushed: bool) {
    db.create_collection("docs", 4, Some(engine))
        .expect("create");
    for (id, first) in [("v0", 0.1), ("v1", 0.3), ("v2", 0.5)] {
        insert(db, id, first);
    }
    if flushed {
        db.flush().expect("flush");
    }
    let new = vec![vec![0.9, 0.2, 0.3, 0.4]];
    db.upsert("docs", vec!["v0".to_string()], new, None)
        .expect("upsert");
    db.delete_vectors("docs", vec!["v1".to_string()])
        .expect("delete");
    insert(db, "v3", 0.7);
}

/// What a process of its own does: write and end in the way that `role` names, or look.
fn act(role: &str) {
    let mut words = role.splitn(3, ':');
    let mut word = || words.next().expect("end:engine:dir");
    let (end, engine, dir) = (word(), word(), word());
    let mut db = open(dir);
    match end {
        "changed" | "changed_after_flush" => {
            change(&db, engine, end == "changed_after_flush");
            println!("SEEN {}", rows(&db));
            std::process::abort();
        }
        "rows" => {
            println!("SEEN {}", rows(&db));
            std::process::exit(0);
        }
        "more" => {
            // The first thing that this process does with the directory is a write.
            insert(&db, "v2", 0.5);
            db.flush().expect("flush");
            println!("SEEN {}", seen(&db));
            db.close();
            std::process::exit(0);
        }
        _ => {}
    }
    if end != "look" {
        db.create_collection("docs", 4, Some(engine))
            .expect("create");
        let ids = vec!["v0".to_string(), "v1".to_string()];
        let vectors = vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.4, 0.3, 0.2, 0.1]];
        db.insert("docs", ids, vectors, None).expect("insert");
    }
    if end == "reopened" {
        drop(db);
        db = open(dir);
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
    run_with(test, role, "")
}

/// `stop`: where a replay of this process ends as if the process had died there.
fn run_with(test: &str, role: String, stop: &str) -> String {
    let child = std::process::Command::new(std::env::current_exe().expect("this test"))
        .args([test, "--exact", "--nocapture"])
        .env(ROLE, &role)
        .env("PROXIMADB_TEST_RECOVERY_CRASH_POINT", stop)
        .output()
        .expect("the child runs");
    let said = String::from_utf8_lossy(&child.stdout);
    let seen = said.lines().find_map(|line| line.split_once("SEEN "));
    seen.map_or_else(
        || format!("{role}: {}", String::from_utf8_lossy(&child.stderr)),
        |(_, seen)| seen.to_string(),
    )
}

/// A data directory of its own; it lives as long as the first value.
fn data_dir() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("data");
    std::fs::create_dir_all(&path).expect("a directory");
    let path = path.to_str().expect("utf-8").to_string();
    (dir, path)
}

/// The batch files of the vector log below `dir`.
fn log_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).expect("a directory") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            files.extend(log_files(&path));
        } else if path
            .extension()
            .is_some_and(|e| ["bcwal", "pbwal", "avwal"].iter().any(|kind| e == *kind))
        {
            files.push(path);
        }
    }
    files.sort();
    files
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
            let (_dir, path) = data_dir();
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
        &["closed", "dropped", "killed", "reopened"],
    );
}

#[test]
fn a_flushed_collection_survives_every_start() {
    check("a_flushed_collection_survives_every_start", &["flushed"]);
}

/// The log also holds updates and deletes, and a replay may be cut off: every later start
/// has each row once, with its last value, and no deleted row.
#[test]
fn updates_and_deletes_survive_a_replay_that_was_cut_off() {
    let test = "updates_and_deletes_survive_a_replay_that_was_cut_off";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = r#"["v0=0.9", "v2=0.5", "v3=0.7"] ["v0", "v2", "v3"] false"#;
    let mut wrong = Vec::new();
    for engine in ENGINES {
        for end in ["changed", "changed_after_flush"] {
            for stop in ["after_materialize", "after_mark_flushed"] {
                let (_dir, path) = data_dir();
                for start in 0..=3 {
                    let what = if start == 0 { end } else { "rows" };
                    let stop = if start == 1 { stop } else { "" };
                    let seen = run_with(test, format!("{what}:{engine}:{path}"), stop);
                    if seen != kept {
                        wrong.push(format!("{engine}, {end}, start {start} {stop}: {seen}"));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "want {kept}\n{}", wrong.join("\n"));
}

/// Without a replay: does the next writer's flush remove the log file that nobody read?
#[test]
fn a_later_insert_and_flush_keep_the_older_vectors() {
    let test = "a_later_insert_and_flush_keep_the_older_vectors";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = "Ok(1) Ok(3) Ok(3)";
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        run(test, format!("closed:{engine}:{path}"));
        let unread = log_files(path.as_ref());
        assert!(!unread.is_empty(), "{engine}: the log holds the first rows");
        for what in ["more", "look"] {
            let seen = run(test, format!("{what}:{engine}:{path}"));
            if seen != kept {
                let left = unread.iter().filter(|file| file.exists()).count();
                wrong.push(format!(
                    "{engine}, {what}: {seen}; {left} of {} unread log files still there",
                    unread.len()
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "want {kept}\n{}", wrong.join("\n"));
}
