// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Vectors that `insert` acknowledged and nobody flushed are there when the directory is
//! opened again, also a second time: after `close()`, after a drop, and after the process died.
//! `close()` of the Rust library does not flush; the Python wheel's `close()` flushes first.

use proximadb_embedded::{AccessMode, EmbeddedConfig, EmbeddedProximaDB};

const ROLE: &str = "UNFLUSHED_ROWS_ROLE";
const ENGINES: [&str; 3] = ["sst", "helix", "nova"];

fn open(dir: &str) -> EmbeddedProximaDB {
    open_as(dir, AccessMode::Exclusive).expect("the directory opens")
}

fn open_as(
    dir: &str,
    mode: AccessMode,
) -> Result<EmbeddedProximaDB, Box<dyn std::error::Error + Send + Sync>> {
    let mut config = EmbeddedConfig::for_low_memory(dir.to_string());
    config.enable_wal = true;
    config.wal_sync_mode = "immediate".to_string();
    EmbeddedProximaDB::new(config.with_access_mode(mode))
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
    match end {
        "reader" | "member" => {
            let reads = end == "reader";
            let mode = if reads {
                AccessMode::SharedRead
            } else {
                AccessMode::LeaderFollower
            };
            let db = open_as(dir, mode).expect("the directory opens");
            if engine != "look" {
                db.create_collection("docs", 4, Some(engine))
                    .expect("create");
                insert(&db, "v0", 0.1);
                insert(&db, "v1", 0.3);
            }
            println!(
                "SEEN writes={} {} {:?}",
                db.can_write(),
                seen(&db),
                db.unapplied_collections()
            );
            // The parent ends a leader; anybody else ends here.
            if engine != "look" {
                std::thread::sleep(std::time::Duration::from_secs(120));
            }
            std::process::exit(0);
        }
        "empty" => {
            let db = open(dir);
            db.create_collection("docs", 4, Some(engine))
                .expect("create");
            println!("SEEN {}", seen(&db));
            db.close();
            std::process::exit(0);
        }
        "count" => {
            let db = open(dir);
            let listed = db.list_collections().expect("list");
            let counts: Vec<_> = listed.iter().map(|one| one.vector_count).collect();
            println!("SEEN {counts:?}");
            db.close();
            std::process::exit(0);
        }
        "try" => {
            let opened = open_as(dir, AccessMode::Exclusive).map(|_| ());
            println!("SEEN {:?}", opened.map_err(|error| error.to_string()));
            std::process::exit(0);
        }
        _ => {}
    }
    match end {
        "side_by_side" => {
            // Both number their first collection alike.
            let names = ["v", "w"];
            let dbs = names.map(|name| open(&format!("{dir}/{name}")));
            for db in &dbs {
                db.create_collection("docs", 4, Some(engine))
                    .expect("create");
            }
            for (number, first) in [(0, 0.1), (2, 0.5)] {
                for (db, name) in dbs.iter().zip(names) {
                    insert(db, &format!("{name}{number}"), first);
                }
            }
            println!("SEEN {} {}", rows(&dbs[0]), rows(&dbs[1]));
            std::process::abort();
        }
        "side_by_side_closed" => {
            // Both number their first collection alike.
            let names = ["v", "w"];
            let dbs = names.map(|name| open(&format!("{dir}/{name}")));
            for db in &dbs {
                db.create_collection("docs", 4, Some(engine))
                    .expect("create");
            }
            for (number, first) in [(0, 0.1), (2, 0.5)] {
                for (db, name) in dbs.iter().zip(names) {
                    insert(db, &format!("{name}{number}"), first);
                }
            }
            println!("SEEN {} {}", rows(&dbs[0]), rows(&dbs[1]));
            for db in dbs {
                db.close();
            }
            std::process::exit(0);
        }
        "flush_beside" => {
            // Both number their first collection alike. Each writes, the first flushes while
            // the second is open, and each writes again.
            let dbs = ["v", "w"].map(|name| open(&format!("{dir}/{name}")));
            for db in &dbs {
                db.create_collection("docs", 4, Some(engine))
                    .expect("create");
            }
            insert(&dbs[0], "v0", 0.1);
            insert(&dbs[1], "w0", 0.1);
            dbs[0].flush().expect("the first database flushes");
            insert(&dbs[0], "v2", 0.5);
            insert(&dbs[1], "w2", 0.5);
            // The manifest is written behind the writes, every 100 ms: let it reach the disk.
            std::thread::sleep(std::time::Duration::from_millis(800));
            println!("SEEN {} {}", rows(&dbs[0]), rows(&dbs[1]));
            std::process::abort();
        }
        "then_another" => {
            // The first stays open while the second is opened, written to and closed; then
            // the first writes again.
            let first = open(&format!("{dir}/v"));
            first
                .create_collection("docs", 4, Some(engine))
                .expect("create");
            insert(&first, "v0", 0.1);
            {
                let second = open(&format!("{dir}/w"));
                second
                    .create_collection("docs", 4, Some(engine))
                    .expect("create");
                insert(&second, "w0", 0.1);
                second.close();
            }
            insert(&first, "v2", 0.5);
            println!("SEEN {}", rows(&first));
            first.close();
            std::process::exit(0);
        }
        "drop_beside" => {
            // Both number their first collection alike; one drops its own.
            let names = ["v", "w"];
            let dbs = names.map(|name| open(&format!("{dir}/{name}")));
            for (db, name) in dbs.iter().zip(names) {
                db.create_collection("docs", 4, Some(engine))
                    .expect("create");
                insert(db, &format!("{name}0"), 0.1);
            }
            dbs[0].delete_collection("docs").expect("drop");
            insert(&dbs[1], "w2", 0.5);
            println!("SEEN {}", rows(&dbs[1]));
            std::process::abort();
        }
        "opened_again" => {
            let db = open(dir);
            db.create_collection("docs", 4, Some(engine))
                .expect("create");
            insert(&db, "v0", 0.1);
            drop(db);
            let db = open(dir);
            insert(&db, "v2", 0.5);
            println!("SEEN {}", rows(&db));
            std::process::abort();
        }
        _ => {}
    }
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
        // `--include-ignored`: a child of a test marked as not run does the work too.
        .args([test, "--exact", "--nocapture", "--include-ignored"])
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

/// The engines of `engines`, each way to end, and what three starts after it see.
fn check(test: &str, engines: &[&str], ends: &[&str]) {
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = "Ok(1) Ok(2) Ok(2)";
    let mut wrong = Vec::new();
    for engine in engines {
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

/// One test for each engine: the CI profile kills a test after six minutes, and each of these
/// starts sixteen processes.
const ENDS_UNFLUSHED: [&str; 4] = ["closed", "dropped", "killed", "reopened"];

#[test]
fn unflushed_vectors_survive_sst() {
    check("unflushed_vectors_survive_sst", &["sst"], &ENDS_UNFLUSHED);
}

#[test]
fn unflushed_vectors_survive_helix() {
    check(
        "unflushed_vectors_survive_helix",
        &["helix"],
        &ENDS_UNFLUSHED,
    );
}

#[test]
fn unflushed_vectors_survive_nova() {
    check("unflushed_vectors_survive_nova", &["nova"], &ENDS_UNFLUSHED);
}

#[test]
fn a_flushed_collection_survives_every_start() {
    check(
        "a_flushed_collection_survives_every_start",
        &ENGINES,
        &["flushed"],
    );
}

/// The log also holds updates and deletes, and a replay may be cut off: every later start
/// has each row once, with its last value, and no deleted row.
fn cut_off_replays(test: &str, engine: &str) {
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = r#"["v0=0.9", "v2=0.5", "v3=0.7"] ["v0", "v2", "v3"] false"#;
    let mut wrong = Vec::new();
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
    assert!(wrong.is_empty(), "want {kept}\n{}", wrong.join("\n"));
}

#[test]
fn updates_and_deletes_survive_a_replay_that_was_cut_off_sst() {
    cut_off_replays(
        "updates_and_deletes_survive_a_replay_that_was_cut_off_sst",
        "sst",
    );
}

#[test]
fn updates_and_deletes_survive_a_replay_that_was_cut_off_helix() {
    cut_off_replays(
        "updates_and_deletes_survive_a_replay_that_was_cut_off_helix",
        "helix",
    );
}

#[test]
fn updates_and_deletes_survive_a_replay_that_was_cut_off_nova() {
    cut_off_replays(
        "updates_and_deletes_survive_a_replay_that_was_cut_off_nova",
        "nova",
    );
}

/// Each of `v` and `w` holds exactly `own` when it is opened again, twice, by a process of its own.
fn check_two(test: &str, engine: &str, path: &str, own: [&str; 2], wrong: &mut Vec<String>) {
    for (name, own) in ["v", "w"].into_iter().zip(own) {
        for start in 1..=2 {
            let seen = run(test, format!("rows:{engine}:{path}/{name}"));
            if seen != own {
                wrong.push(format!("{engine}, {name}, start {start}: {seen}"));
            }
        }
    }
}

/// Two databases that one process has open keep their own rows, while it runs and after it
/// died.
#[test]
fn two_databases_of_one_process_keep_their_own_vectors() {
    let test = "two_databases_of_one_process_keep_their_own_vectors";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = [
        r#"["v0=0.1", "v2=0.5"] ["v0", "v2"] false"#,
        r#"["w0=0.1", "w2=0.5"] ["w0", "w2"] false"#,
    ];
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        let seen = run(test, format!("side_by_side:{engine}:{path}"));
        if seen != kept.join(" ") {
            wrong.push(format!("{engine}, open: {seen}"));
        }
        check_two(test, engine, &path, kept, &mut wrong);
    }
    assert!(wrong.is_empty(), "want {kept:?}\n{}", wrong.join("\n"));
}

/// The same after both were closed as one closes a database.
#[test]
fn two_databases_of_one_process_keep_their_own_vectors_after_a_clean_stop() {
    let test = "two_databases_of_one_process_keep_their_own_vectors_after_a_clean_stop";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = [
        r#"["v0=0.1", "v2=0.5"] ["v0", "v2"] false"#,
        r#"["w0=0.1", "w2=0.5"] ["w0", "w2"] false"#,
    ];
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        let seen = run(test, format!("side_by_side_closed:{engine}:{path}"));
        if seen != kept.join(" ") {
            wrong.push(format!("{engine}, open: {seen}"));
        }
        check_two(test, engine, &path, kept, &mut wrong);
    }
    assert!(wrong.is_empty(), "want {kept:?}\n{}", wrong.join("\n"));
}

/// A database that stays open while another is opened, written to and closed writes its next
/// row into its own folder, and the other's row is in the other's folder only.
#[test]
fn a_database_keeps_its_rows_while_another_opens_and_closes() {
    let test = "a_database_keeps_its_rows_while_another_opens_and_closes";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let (first, second) = (
        r#"["v0=0.1", "v2=0.5"] ["v0", "v2"] false"#,
        r#"["w0=0.1"] ["w0"] false"#,
    );
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        let seen = run(test, format!("then_another:{engine}:{path}"));
        if seen != first {
            wrong.push(format!("{engine}, while the first is open: {seen}"));
        }
        check_two(test, engine, &path, [first, second], &mut wrong);
    }
    assert!(
        wrong.is_empty(),
        "want {first} and {second}\n{}",
        wrong.join("\n")
    );
}

/// How many manifest entries under `folder` (its own sub-folders included) name the storage
/// folder `url` of a batch. A line of a manifest is one entry in JSON.
fn manifest_entries_for(folder: &std::path::Path, url: &str) -> usize {
    let mut found = 0;
    let mut pending = vec![folder.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if let Ok(text) = std::fs::read_to_string(&path) {
                found += text
                    .lines()
                    .filter(|line| line.contains(&format!("\"storage_url\":\"{url}")))
                    .count();
            }
        }
    }
    found
}

/// Two databases of one process, one of them flushing: the manifest of each speaks of the
/// batches of its own folder only. When each is opened alone it has its own rows. An open of
/// the other database leaves the log file that the first still holds alone; the open of the
/// first applies it: the replay writes segments and removes what it applied.
#[test]
fn each_database_s_manifest_speaks_of_its_own_batches() {
    let test = "each_database_s_manifest_speaks_of_its_own_batches";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = [
        r#"["v0=0.1", "v2=0.5"] ["v0", "v2"] false"#,
        r#"["w0=0.1", "w2=0.5"] ["w0", "w2"] false"#,
    ];
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        let seen = run(test, format!("flush_beside:{engine}:{path}"));
        if seen != kept.join(" ") {
            wrong.push(format!("{engine}, open: {seen}"));
        }
        for (name, other) in [("v", "w"), ("w", "v")] {
            let own_path = format!("{path}/{name}");
            let folder = std::path::Path::new(&own_path);
            let own = manifest_entries_for(folder, &format!("file://{own_path}"));
            let foreign = manifest_entries_for(folder, &format!("file://{path}/{other}"));
            if own == 0 || foreign != 0 {
                wrong.push(format!(
                    "{engine}, {name}: its manifest names {own} of its own batches and \
                     {foreign} of another database's"
                ));
            }
        }
        // The log file of the batch that the first database wrote after its flush.
        let held = log_files(std::path::Path::new(&format!("{path}/v")));
        if held.is_empty() {
            wrong.push(format!(
                "{engine}, v: no log file was written after its flush"
            ));
        }
        for start in 1..=2 {
            let seen = run(test, format!("rows:{engine}:{path}/w"));
            if seen != kept[1] {
                wrong.push(format!("{engine}, w, start {start}: {seen}"));
            }
            // An open of the other database leaves the log files of v to v.
            if start == 1 {
                let gone = held.iter().filter(|file| !file.exists()).count();
                if gone != 0 {
                    wrong.push(format!(
                        "{engine}, start {start}: {gone} of the log files of v are gone after w was opened"
                    ));
                }
            }
            let seen = run(test, format!("rows:{engine}:{path}/v"));
            if seen != kept[0] {
                wrong.push(format!("{engine}, v, start {start}: {seen}"));
            }
        }
    }
    assert!(wrong.is_empty(), "want {kept:?}\n{}", wrong.join("\n"));
}

/// A drop in one database takes nothing from the collection of the same id in another that
/// the process has open: neither its rows nor its log.
#[test]
fn a_drop_in_one_database_leaves_the_other_s_rows_and_log() {
    let test = "a_drop_in_one_database_leaves_the_other_s_rows_and_log";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = r#"["w0=0.1", "w2=0.5"] ["w0", "w2"] false"#;
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        let seen = run(test, format!("drop_beside:{engine}:{path}"));
        if seen != kept {
            wrong.push(format!("{engine}, open: {seen}"));
        }
        let root = std::path::Path::new(&path);
        let (dropped, other) = (log_files(&root.join("v")), log_files(&root.join("w")));
        if !dropped.is_empty() || other.is_empty() {
            wrong.push(format!("{engine}, log files: {dropped:?} and {other:?}"));
        }
        let seen = run(test, format!("rows:{engine}:{path}/w"));
        if seen != kept {
            wrong.push(format!("{engine}, the other opened again: {seen}"));
        }
    }
    assert!(wrong.is_empty(), "want {kept}\n{}", wrong.join("\n"));
}

/// A process that opens a directory a second time and then dies loses the vectors of
/// neither time.
#[test]
fn a_directory_opened_again_in_one_process_keeps_both_writes() {
    let test = "a_directory_opened_again_in_one_process_keeps_both_writes";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let kept = r#"["v0=0.1", "v2=0.5"] ["v0", "v2"] false"#;
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        for (start, what) in ["opened_again", "rows", "rows"].into_iter().enumerate() {
            let seen = run(test, format!("{what}:{engine}:{path}"));
            if seen != kept {
                wrong.push(format!("{engine}, start {start}: {seen}"));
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

/// Run `body` for each engine, with a data directory of its own. In a child process, do what
/// the role names instead.
fn on_each_engine(body: impl Fn(&str, &str)) {
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        body(engine, &path);
    }
}

/// A read-only open changes nothing and names the collections whose vectors it does not show.
#[test]
fn a_reader_names_the_collections_it_does_not_show_in_full() {
    let test = "a_reader_names_the_collections_it_does_not_show_in_full";
    on_each_engine(|engine, path| {
        run(test, format!("killed:{engine}:{path}"));
        let log = log_files(std::path::Path::new(path));
        let read = || run(test, format!("reader:look:{path}"));
        assert_eq!(
            read(),
            r#"writes=false Ok(1) Ok(0) Ok(0) ["docs"]"#,
            "{engine}"
        );
        assert_eq!(
            log_files(std::path::Path::new(path)),
            log,
            "{engine}: the log is as it was"
        );
        assert_eq!(
            run(test, format!("look:{engine}:{path}")),
            "Ok(1) Ok(2) Ok(2)",
            "{engine}"
        );
        assert_eq!(read(), "writes=false Ok(1) Ok(2) Ok(2) []", "{engine}");
    });
}

/// A collection that was never written has no log folder: a read-only open opens and names
/// nothing.
#[test]
fn a_reader_opens_a_collection_that_was_never_written() {
    let test = "a_reader_opens_a_collection_that_was_never_written";
    on_each_engine(|engine, path| {
        run(test, format!("empty:{engine}:{path}"));
        assert!(
            log_files(std::path::Path::new(path)).is_empty(),
            "{engine}: the collection has no log"
        );
        assert_eq!(
            run(test, format!("reader:look:{path}")),
            "writes=false Ok(1) Ok(0) Ok(0) []",
            "{engine}"
        );
    });
}

/// The open that replays a log counts the rows it applied, as a flush does, once.
#[test]
fn a_replay_counts_the_rows_it_applied() {
    let test = "a_replay_counts_the_rows_it_applied";
    on_each_engine(|engine, path| {
        run(test, format!("killed:{engine}:{path}"));
        for start in 1..=2 {
            let count = run(test, format!("count:{engine}:{path}"));
            assert_eq!(count, "[2]", "{engine}, start {start}");
        }
    });
}

/// A child process that is killed when it is dropped.
struct Killed(std::process::Child);

impl Drop for Killed {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A follower does not apply the leader's log. It becomes the leader when it is opened again
/// after the leader died, and that open applies the log.
#[test]
fn a_follower_that_becomes_the_leader_applies_the_log() {
    use std::io::BufRead;

    let test = "a_follower_that_becomes_the_leader_applies_the_log";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    for engine in ENGINES {
        let (_dir, path) = data_dir();
        // Killed when it goes out of scope, also when an assertion before the end fails.
        let mut leader = Killed(
            std::process::Command::new(std::env::current_exe().expect("this test"))
                .args([test, "--exact", "--nocapture"])
                .env(ROLE, format!("member:{engine}:{path}"))
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("the leader runs"),
        );
        let said = std::io::BufReader::new(leader.0.stdout.take().expect("its output"));
        let line = said
            .lines()
            .map_while(Result::ok)
            .find(|line| line.contains("SEEN "));
        let member = || run(test, format!("member:look:{path}"));
        let follower = member();
        let log = log_files(path.as_ref());
        drop(leader);
        assert!(
            line.as_deref()
                .is_some_and(|line| line.ends_with("writes=true Ok(1) Ok(2) Ok(2) []")),
            "{engine}: {line:?}"
        );
        assert_eq!(
            follower, r#"writes=false Ok(1) Ok(0) Ok(0) ["docs"]"#,
            "{engine}"
        );
        assert!(!log.is_empty(), "{engine}: the follower left the log");
        assert_eq!(member(), "writes=true Ok(1) Ok(2) Ok(2) []", "{engine}");
    }
}

/// A log file that cannot be read stops the open with its name, and stays as it is.
#[test]
fn an_unreadable_log_file_stops_the_open() {
    let test = "an_unreadable_log_file_stops_the_open";
    if let Ok(role) = std::env::var(ROLE) {
        return act(&role);
    }
    let (_dir, path) = data_dir();
    run(test, format!("killed:sst:{path}"));
    let file = log_files(path.as_ref()).pop().expect("a log file");
    let whole = std::fs::read(&file).expect("read");
    let half = &whole[..whole.len() / 2];
    std::fs::write(&file, half).expect("damage");
    let refused = run(test, format!("try:sst:{path}"));
    let name = file
        .file_name()
        .and_then(|name| name.to_str())
        .expect("a name");
    for part in [
        "Err(",
        name,
        "'docs'",
        "docs/04-operations/unreadable-wal.md",
    ] {
        assert!(refused.contains(part), "no {part}: {refused}");
    }
    assert_eq!(std::fs::read(&file).expect("read"), half);
    std::fs::write(&file, &whole).expect("put back");
    assert_eq!(run(test, format!("look:sst:{path}")), "Ok(1) Ok(2) Ok(2)");
}
