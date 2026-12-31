// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A table with a vector column made by an embedded library that names no tenant is
//! the default tenant's, and its directory opens again.

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};

fn open(dir: &str) -> EmbeddedProximaDB {
    let mut config = EmbeddedConfig::for_low_memory(dir.to_string());
    config.enable_wal = true;
    config.wal_sync_mode = "immediate".to_string();
    EmbeddedProximaDB::new(config).expect("the directory opens")
}

#[test]
fn a_vector_table_made_without_a_tenant_is_there_after_a_restart() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().to_str().expect("path");
    let db = open(path);
    db.execute_sql(
        "CREATE TABLE items (id INT PRIMARY KEY, v VECTOR(3))",
        None,
        None,
    )
    .expect("create");
    drop(db);

    let db = open(path);
    db.execute_sql("SELECT id FROM items", None, None)
        .expect("select");
    let listed = db.list_collections().expect("list");
    assert_eq!(listed.len(), 1, "{listed:?}");
}
