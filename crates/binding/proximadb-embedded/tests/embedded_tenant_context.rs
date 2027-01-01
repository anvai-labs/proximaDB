//! Embedded co-design (Pillar D, write-side): the governance boundary contract is
//! threaded through the embedded insert path. Configuring a tenant
//! (`EmbeddedConfig::with_tenant`) routes inserts through the same tenant-scoped
//! path the networked server uses, stamping `tenant_id` on records (co-design
//! tenet 3 — the boundary is the contract). The default (no tenant) keeps legacy
//! single-tenant behavior byte-identical: records carry an empty `tenant_id` and
//! the collection-keyed on-disk layout is unchanged (non-breaking — embedded
//! vector storage is not tenant-keyed).

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB};
use tempfile::TempDir;

fn insert_one(db: &EmbeddedProximaDB, coll: &str) {
    db.create_collection(coll, 4, Some("tst"))
        .expect("create collection");
    let n = db
        .insert(
            coll,
            vec!["r1".to_string()],
            vec![vec![0.1, 0.2, 0.3, 0.4]],
            None,
        )
        .expect("insert");
    assert_eq!(n, 1, "insert should accept the record");
}

#[test]
fn configured_tenant_is_stamped_on_records() {
    let tmp = TempDir::new().expect("tempdir");
    let config =
        EmbeddedConfig::for_low_memory(tmp.path().to_string_lossy().as_ref()).with_tenant("acme");
    let db = EmbeddedProximaDB::new(config).expect("embedded db");

    insert_one(&db, "scoped");
    let rec = db
        .get_vector("scoped", "r1")
        .expect("get_vector")
        .expect("record exists");
    assert_eq!(
        rec.tenant_id, "acme",
        "configured tenant must be stamped on the stored record"
    );
}

#[test]
fn default_is_single_tenant_unchanged() {
    let tmp = TempDir::new().expect("tempdir");
    let config = EmbeddedConfig::for_low_memory(tmp.path().to_string_lossy().as_ref());
    let db = EmbeddedProximaDB::new(config).expect("embedded db");

    insert_one(&db, "legacy");
    let rec = db
        .get_vector("legacy", "r1")
        .expect("get_vector")
        .expect("record exists");
    assert!(
        rec.tenant_id.is_empty(),
        "default (no configured tenant) must keep an empty tenant_id (legacy behavior)"
    );
}

// Risk-coverage scenarios (docs/10-quality/RISK_CONTRACT.toml :: tenant-isolation):
//   scenario: tenant-stamped        — configured tenant is stamped on stored records
//   scenario: default-single-tenant — default (no tenant) keeps empty tenant_id (non-breaking)

/// The library over `tmp`, every write on disk when it is answered, naming no tenant.
fn open_durable(tmp: &TempDir) -> EmbeddedProximaDB {
    let path = tmp.path().to_string_lossy();
    let mut config = EmbeddedConfig::for_low_memory(path.as_ref());
    config.enable_wal = true;
    config.wal_sync_mode = "immediate".to_string();
    EmbeddedProximaDB::new(config).expect("the directory opens")
}

/// A table with a vector column made by a library that names no tenant is the default
/// tenant's, and its directory opens again.
#[test]
fn a_vector_table_made_without_a_tenant_is_there_after_a_restart() {
    let tmp = TempDir::new().expect("tempdir");
    let db = open_durable(&tmp);
    let create = "CREATE TABLE items (id INT PRIMARY KEY, v VECTOR(3))";
    db.execute_sql(create, None, None).expect("create");
    drop(db);

    let db = open_durable(&tmp);
    db.execute_sql("SELECT id FROM items", None, None)
        .expect("select");
    let listed = db.list_collections().expect("list");
    assert_eq!(listed.len(), 1, "{listed:?}");
}

/// Run `sql`: `None` when it succeeds, else what it said.
fn refusal(db: &EmbeddedProximaDB, sql: &str) -> Option<String> {
    let ran = db.execute_sql(sql, None, None);
    ran.err().map(|error| error.to_string())
}

#[test]
fn a_reference_stays_with_its_table_among_namesakes_after_a_restart() {
    let tmp = TempDir::new().expect("tempdir");
    let db = open_durable(&tmp);
    // Vector tables: `execute_sql` writes no rows to a table without a vector column.
    for sql in [
        r#"CREATE TABLE "Parent" (id INT PRIMARY KEY, v VECTOR(2))"#,
        r#"INSERT INTO "Parent" (id, v) VALUES (1, '[1,0]')"#,
        "CREATE TABLE c (id INT PRIMARY KEY, p INT, v VECTOR(2), FOREIGN KEY (p) REFERENCES parent(id))",
        r#"CREATE TABLE "parent" (id INT PRIMARY KEY, v VECTOR(2))"#,
        // The namesake shares the referenced row 1 and has a row 2 of its own.
        r#"INSERT INTO "parent" (id, v) VALUES (1, '[0,1]')"#,
        r#"INSERT INTO "parent" (id, v) VALUES (2, '[0,1]')"#,
        "INSERT INTO c (id, p, v) VALUES (1, 1, '[1,0]')",
    ] {
        assert_eq!(refusal(&db, sql), None, "{sql}");
    }
    let check = |db: &EmbeddedProximaDB| {
        for sql in [
            "INSERT INTO c (id, p, v) VALUES (2, 2, '[1,0]')",
            "UPDATE c SET p = 2 WHERE id = 1",
            r#"DELETE FROM "Parent" WHERE id = 1"#,
        ] {
            let said = refusal(db, sql);
            assert!(
                said.as_deref()
                    .is_some_and(|said| said.contains("FOREIGN KEY")),
                "{sql}: want a FOREIGN KEY refusal, got {said:?}"
            );
        }
    };
    check(&db);
    drop(db);

    let db = open_durable(&tmp);
    check(&db);
    let namesake = r#"DELETE FROM "parent" WHERE id = 1"#;
    assert_eq!(refusal(&db, namesake), None, "{namesake}");
}
