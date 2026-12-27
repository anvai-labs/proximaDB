// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The faults the matrix knows. The change that fixes one deletes its row, or
//! the cell from its row.

pub enum Kind {
    /// A fault that is to be fixed.
    Red,
    /// What the engine refuses with an error. Its debt entry says whether that stays.
    Unsupported,
}

/// Each cell shows the same thing at each place, and must show it at all of them.
pub struct Known {
    /// `<module>::<question>::<engine>_<store>`.
    pub cells: &'static [&'static str],
    /// `<stage>/<surface>`.
    pub at: &'static [&'static str],
    pub kind: Kind,
    /// The debt entry, or the open pull request that brings it (`#1234`).
    pub td: &'static str,
    /// Text that the observation contains.
    pub seen: &'static str,
}

pub const KNOWN: &[Known] = &[
    Known {
        cells: &[
            "lifecycle::rest_sql_drop_leaves_no_file::sst_local",
            "lifecycle::rest_sql_drop_leaves_no_file::nova_local",
            "lifecycle::rest_sql_drop_leaves_no_file::helix_local",
            "lifecycle::rest_sql_drop_leaves_no_file::sst_s3",
            "lifecycle::rest_sql_drop_leaves_no_file::nova_s3",
            "lifecycle::rest_sql_drop_leaves_no_file::helix_s3",
            "lifecycle::sql_drop_leaves_no_file::sst_local",
            "lifecycle::sql_drop_leaves_no_file::nova_local",
            "lifecycle::sql_drop_leaves_no_file::helix_local",
            "lifecycle::sql_drop_leaves_no_file::sst_s3",
            "lifecycle::sql_drop_leaves_no_file::nova_s3",
            "lifecycle::sql_drop_leaves_no_file::helix_s3",
            "lifecycle::sql_table_drop_leaves_no_file::sst_local",
            "lifecycle::sql_table_drop_leaves_no_file::sst_s3",
        ],
        at: &["flushed/files left"],
        kind: Kind::Red,
        td: "TD-OBJSTORE-10",
        seen: "got 1, want 0",
    },
    Known {
        cells: &["export::no_deleted_row::nova_local"],
        at: &["flushed/flight", "restarted/flight"],
        kind: Kind::Red,
        td: "TD-NOVA-2",
        seen: r#"got Ok(["eng1", "eng2", "hr1", "hr2", "hr2"])"#,
    },
    // By reading: the export knows neither the files of these engines nor an
    // object store. Its answer is the same for every reason, so these cells show
    // only that nothing is served; the NOVA cell above shows that a ticket works.
    Known {
        cells: &[
            "export::no_deleted_row::sst_local",
            "export::no_deleted_row::helix_local",
            "export::no_deleted_row::sst_s3",
            "export::no_deleted_row::nova_s3",
            "export::no_deleted_row::helix_s3",
        ],
        at: &["flushed/flight", "restarted/flight"],
        kind: Kind::Unsupported,
        td: "TD-NOVA-2",
        seen: r#"got Err("NotFound: Export file is unavailable")"#,
    },
    // SQL refuses to rank a join by similarity; the join alone is answered.
    Known {
        cells: &[
            "m1::similar_tickets_of_lost_customers::sst_local",
            "m1::similar_tickets_of_lost_customers::sst_s3",
        ],
        at: &[
            "unflushed/m1 conformance first",
            "unflushed/m1 conformance second",
            "unflushed/m1 conformance2 first",
            "unflushed/m1 conformance2 second",
            "flushed/m1 conformance first",
            "flushed/m1 conformance second",
            "flushed/m1 conformance2 first",
            "flushed/m1 conformance2 second",
            "restarted/m1 conformance first",
            "restarted/m1 conformance second",
            "restarted/m1 conformance2 first",
            "restarted/m1 conformance2 second",
        ],
        kind: Kind::Unsupported,
        td: "TD-XMODAL-4",
        seen: "[0A000] pgvector operator JOINs must use vector_search",
    },
    Known {
        cells: &["read::every_kind_of_property::nova_s3"],
        at: &[
            "flushed/text",
            "flushed/number",
            "flushed/flag",
            "flushed/list",
            "flushed/object",
            "restarted/text",
            "restarted/number",
            "restarted/flag",
            "restarted/list",
            "restarted/object",
        ],
        kind: Kind::Red,
        td: "TD-OBJSTORE-8",
        seen: r#"got "404""#,
    },
    Known {
        cells: &["read::by_id::nova_s3"],
        at: &["flushed/rest eng1", "restarted/rest eng1"],
        kind: Kind::Red,
        td: "TD-OBJSTORE-8",
        seen: r#"got "404""#,
    },
    // The rows are flushed before its first stage; only a delete is not. While this row
    // stands, a 404 for a deleted row proves nothing here.
    Known {
        cells: &["export::no_deleted_row::nova_s3"],
        at: &[
            "unflushed/rest eng1",
            "flushed/rest eng1",
            "restarted/rest eng1",
        ],
        kind: Kind::Red,
        td: "TD-OBJSTORE-8",
        seen: r#"got "404""#,
    },
    Known {
        cells: &["damage::half_a_file::sst_local"],
        at: &["restarted/search first", "restarted/search again"],
        kind: Kind::Red,
        td: "TD-SST-6",
        seen: r#"200: {\"results\":[]"#,
    },
];

/// `scripts/check_td_cited_tests.py` checks the debt entries.
#[test]
fn every_row_names_cells_and_places() {
    let list = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .arg("--list")
        .output()
        .expect("list the tests");
    let list = String::from_utf8(list.stdout).expect("names");
    for row in KNOWN {
        assert!(!row.cells.is_empty() && !row.at.is_empty(), "{}", row.td);
        for cell in row.cells {
            let test = format!("conformance::{cell}: test");
            assert!(list.lines().any(|line| line == test), "no cell {cell}");
        }
    }
}
