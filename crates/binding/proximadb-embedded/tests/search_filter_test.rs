//! A filter holds in every search mode, also when it matches no row.

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB, StorageLocationConfig};
use std::collections::HashMap;
use tempfile::TempDir;

const DIM: usize = 8;
// Above the 1,000 rows from which the optimizer may plan an index lookup. The
// setting `enable_axis_indexes` is off here, so none runs.
const ROWS: usize = 1_500;

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

fn vector(row: usize) -> Vec<f32> {
    (0..DIM)
        .map(|axis| ((row * 31 + axis * 17) % 101) as f32 / 101.0 + 0.01)
        .collect()
}

fn open(root: &str, engine: &str, tenant: Option<&str>) -> anyhow::Result<EmbeddedProximaDB> {
    EmbeddedProximaDB::new(EmbeddedConfig {
        storage_locations: vec![StorageLocationConfig::new(root)],
        metadata_path: format!("{root}/metadata"),
        cache_size_mb: 64,
        default_engine: engine.to_string(),
        enable_rl_planner: false,
        tenant_id: tenant.map(str::to_string),
        ..Default::default()
    })
    .map_err(|error| anyhow::anyhow!("{error}"))
}

fn filter_holds(engine: &str, index: &str) -> TestResult {
    let dir = TempDir::new()?;
    let db = open(&dir.path().to_string_lossy(), engine, None)?;
    db.create_collection_with_index("filtered_search", DIM as u32, Some(engine), index)?;
    let color = |row: usize| if row % 2 == 0 { "blue" } else { "red" };
    db.insert(
        "filtered_search",
        (0..ROWS).map(|row| format!("r{row}")).collect(),
        (0..ROWS).map(vector).collect(),
        Some(
            (0..ROWS)
                .map(|row| {
                    HashMap::from([
                        ("color".to_string(), color(row).into()),
                        ("parity".to_string(), (row % 2).into()),
                        ("odd".to_string(), (row % 2 == 1).into()),
                        ("half".to_string(), (0.5 + (row % 2) as f64).into()),
                        (
                            "label".to_string(),
                            if row % 2 == 0 { "it's" } else { "a > b" }.into(),
                        ),
                    ])
                })
                .collect(),
        ),
    )?;

    let mut wrong = Vec::new();
    let mut probe = 0;
    for flushed in [false, true] {
        if flushed {
            db.flush()?;
        }
        for mode in [
            None,
            Some("approximate"),
            Some("approximate:4"),
            Some("adaptive"),
        ] {
            for (filter, value, expected) in [
                ("color = 'red'", "red", 5),
                ("color = 'green'", "green", 0),
                ("parity = 1", "red", 5),
                ("parity = 1.0", "red", 5),
                ("parity = '1'", "red", 0),
                ("odd = true", "red", 5),
                ("half = 1.5", "red", 5),
                ("label = 'it''s'", "blue", 5),
                ("label = 'a > b' AND color == red", "red", 5),
                ("color = 'red' AND color = 'blue'", "none", 0),
                ("color = 'red' AND color = 'red'", "red", 5),
            ] {
                probe += 1; // a new vector each time: no cached answer
                let hits = db.search_with_mode(
                    "filtered_search",
                    vector(ROWS + probe),
                    5,
                    Some(filter),
                    mode,
                )?;
                let other = hits
                    .iter()
                    .filter(|hit| {
                        let row = hit.id.trim_start_matches('r').parse::<usize>();
                        !row.is_ok_and(|row| color(row) == value)
                    })
                    .count();
                if other > 0 || hits.len() != expected {
                    wrong.push(format!(
                        "flushed={flushed} mode={mode:?} {filter}: {} rows, {other} of another color",
                        hits.len()
                    ));
                }
            }
        }
    }
    // A filter the library cannot read is refused, not left out.
    for mode in [None, Some("approximate"), Some("adaptive")] {
        let filter = Some("color = 'red' AND color = 'blue'");
        if let Ok(hits) = db.search_with_mode("no_such_collection", vector(1), 5, filter, mode) {
            wrong.push(format!(
                "mode={mode:?}: {} rows of a missing collection",
                hits.len()
            ));
        }
        for filter in [
            "parity > 0",
            "color = 'red' AND parity > 0",
            "color = 'red' OR color = 'blue'",
            "$['color'] = 'red'",
        ] {
            probe += 1;
            let answer = db.search_with_mode(
                "filtered_search",
                vector(ROWS + probe),
                5,
                Some(filter),
                mode,
            );
            if let Ok(hits) = answer {
                wrong.push(format!(
                    "mode={mode:?} {filter}: {} rows, not an error",
                    hits.len()
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{engine}, index {index}:\n{}",
        wrong.join("\n")
    );
    Ok(())
}

#[test]
fn a_filter_holds_on_sst_with_an_index_declared() -> TestResult {
    filter_holds("sst", "hnsw")
}

#[test]
fn a_filter_holds_on_sst_without_an_index() -> TestResult {
    filter_holds("sst", "none")
}

#[test]
fn a_filter_holds_on_helix() -> TestResult {
    filter_holds("helix", "none")
}

#[test]
fn a_filter_holds_on_nova() -> TestResult {
    filter_holds("nova", "none")
}

/// Two tenants own a collection of the same name, and each has a second one.
/// Every mode answers from the tenant's named collection, with `top_k` rows.
#[test]
fn every_mode_reads_the_tenants_own_collection() -> TestResult {
    let dir = TempDir::new()?;
    let root = dir.path().to_string_lossy().to_string();
    let mut wrong = Vec::new();
    for tenant in ["acme", "globex"] {
        let mut db = open(&root, "sst", Some(tenant))?;
        for name in ["shared_name", "second_name"] {
            db.create_collection_with_index(name, DIM as u32, Some("sst"), "hnsw")?;
            let ids = (0..ROWS)
                .map(|row| format!("{tenant}-{name}-{row}"))
                .collect();
            db.insert(name, ids, (0..ROWS).map(vector).collect(), None)?;
        }
        for flushed in [false, true] {
            if flushed {
                db.flush()?;
            }
            for mode in [None, Some("approximate"), Some("adaptive")] {
                for top_k in [1, 7] {
                    let query = vector(ROWS + wrong.len() + top_k);
                    let hits = db.search_with_mode("shared_name", query, top_k, None, mode)?;
                    let own = format!("{tenant}-shared_name-");
                    let other = hits.iter().filter(|hit| !hit.id.starts_with(&own)).count();
                    if other > 0 || hits.len() != top_k {
                        wrong.push(format!(
                            "{tenant} flushed={flushed} mode={mode:?} top_k={top_k}: {} rows, {other} of another collection",
                            hits.len()
                        ));
                    }
                }
            }
        }
        db.flush_and_close()?;
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[test]
fn a_document_filter_holds_or_is_refused() -> TestResult {
    let dir = TempDir::new()?;
    let db = open(&dir.path().to_string_lossy(), "sst", None)?;
    db.create_document_collection("notes", None)?;
    for (id, kind, size) in [
        ("a", "note", 1),
        ("b", "draft and note", 7),
        ("c", "it's", 9),
    ] {
        db.insert_document(
            "notes",
            Some(id),
            serde_json::json!({"kind": kind, "size": size}),
        )?;
    }
    let mut wrong = Vec::new();
    for (filter, expected) in [
        ("$.kind = 'note'", vec!["a"]),
        ("kind = 'note'", vec!["a"]),
        ("$.size > 5", vec!["b", "c"]),
        ("$.size >= 7 AND $.size < 9", vec!["b"]),
        ("$.kind = 'draft and note'", vec!["b"]),
        ("$.kind = 'it''s'", vec!["c"]),
        ("$.kind = 'other'", vec![]),
        ("$.kind = 'a <> b'", vec![]),
        ("kind == 'note'", vec!["a"]),
    ] {
        let mut found: Vec<String> = db
            .query_documents("notes", Some(filter), 10)?
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        found.sort();
        if found != expected {
            wrong.push(format!("{filter}: {found:?}, expected {expected:?}"));
        }
    }
    for filter in [
        "$.kind IS NULL",
        "$.size > 5 AND $.kind LIKE",
        "$.size > 5 OR $.size < 2",
        "NOT $.kind = 'note'",
        "($.size > 5)",
    ] {
        if let Ok(found) = db.query_documents("notes", Some(filter), 10) {
            wrong.push(format!("{filter}: {} documents, not an error", found.len()));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    Ok(())
}
