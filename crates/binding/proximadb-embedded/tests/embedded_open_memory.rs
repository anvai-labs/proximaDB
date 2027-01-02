//! An empty embedded database must stay small. Opening one used to take 1.7 GB, because a queue of
//! ten million slots that nothing filled was allocated with it, and every test passed.
//!
//! One test for each configuration, in a file of its own: the resident size belongs to the whole
//! process, so a test that shares one with others measures theirs too. The lane that runs these
//! gives each test a process of its own. Linux only, because the size is read from
//! `/proc/self/status`.
#![cfg(target_os = "linux")]

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB, StorageLocationConfig};
use tempfile::TempDir;

/// An open takes about 100 MB with either configuration. The limit leaves room for other machines
/// and unoptimised builds.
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

/// The same configuration, with its folders inside `dir`.
fn in_folder(dir: &TempDir, config: EmbeddedConfig) -> EmbeddedConfig {
    let path = dir.path().to_string_lossy();
    EmbeddedConfig {
        storage_locations: vec![StorageLocationConfig::new(path.to_string())],
        metadata_path: format!("{path}/metadata"),
        ..config
    }
}

/// Opens an empty database and fails if that grew the process by more than `LIMIT_MB`.
fn opens_in_little_memory(config: EmbeddedConfig, which: &str) {
    let before = resident_mb();
    let db = EmbeddedProximaDB::new(config).expect("open an empty database");
    let after = resident_mb();
    let grown = after.saturating_sub(before);
    println!("{which}: resident {before} MB before the open, {after} MB after it");
    assert!(
        grown < LIMIT_MB,
        "opening an empty database with the {which} configuration took {grown} MB, the limit is {LIMIT_MB} MB"
    );
    drop(db);
}

/// The configuration a program gets when it names none: a 512 MB cache and every service on.
#[test]
fn an_empty_database_opens_in_little_memory_with_the_default_configuration() {
    let dir = TempDir::new().expect("create temp dir");
    opens_in_little_memory(in_folder(&dir, EmbeddedConfig::default()), "default");
}

/// The configuration for small machines: a 128 MB cache.
#[test]
fn an_empty_database_opens_in_little_memory_with_the_low_memory_configuration() {
    let dir = TempDir::new().expect("create temp dir");
    opens_in_little_memory(
        EmbeddedConfig::for_low_memory(dir.path().to_string_lossy()),
        "low memory",
    );
}
