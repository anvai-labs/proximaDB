//! An empty embedded database must stay small. Opening one used to take 1.7 GB, because a queue of
//! ten million slots that nothing filled was allocated with it, and every test passed.
//!
//! One test, in a file of its own: the resident size belongs to the whole process.
#![cfg(target_os = "linux")]

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};
use tempfile::TempDir;

/// An open takes about 100 MB. The limit leaves room for other machines and unoptimised builds.
const LIMIT_MB: u64 = 400;

fn resident_mb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let line = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .expect("VmRSS line");
    let kb: u64 = line
        .split_whitespace()
        .nth(1)
        .expect("VmRSS value")
        .parse()
        .expect("VmRSS number");
    kb / 1024
}

#[test]
fn an_empty_database_opens_in_little_memory() {
    let dir = TempDir::new().expect("create temp dir");
    let before = resident_mb();
    let db = EmbeddedProximaDB::new(EmbeddedConfig::for_low_memory(dir.path().to_string_lossy()))
        .expect("open an empty database");
    let after = resident_mb();
    let grown = after.saturating_sub(before);
    println!("resident: {before} MB before the open, {after} MB after it");
    assert!(
        grown < LIMIT_MB,
        "opening an empty database took {grown} MB, the limit is {LIMIT_MB} MB"
    );
    drop(db);
}
