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
        cells: &["export::no_deleted_row::nova_local"],
        at: &["flushed/flight", "restarted/flight"],
        kind: Kind::Unsupported,
        td: "TD-NOVA-2",
        seen: r#"got Err("FailedPrecondition: A Parquet segment of a NOVA collection cannot be exported"#,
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
        cells: &[
            "filters::declared_types_are_kept::sst_local",
            "filters::declared_types_are_kept::nova_local",
            "filters::declared_types_are_kept::helix_local",
            "filters::declared_types_are_kept::sst_s3",
            "filters::declared_types_are_kept::nova_s3",
            "filters::declared_types_are_kept::helix_s3",
        ],
        at: &["write/at", "write/amount"],
        kind: Kind::Red,
        td: "TD-SCHEMA-TYPES-1",
        seen: r#"got true, want false"#,
    },
    Known {
        cells: &[
            "filters::declared_types_are_kept::sst_local",
            "filters::declared_types_are_kept::nova_local",
            "filters::declared_types_are_kept::helix_local",
            "filters::declared_types_are_kept::sst_s3",
            "filters::declared_types_are_kept::nova_s3",
            "filters::declared_types_are_kept::helix_s3",
        ],
        at: &["memory/range", "file/range"],
        kind: Kind::Red,
        td: "TD-SCHEMA-TYPES-1",
        seen: r#"got Ok(["inside", "outside by its offset"])"#,
    },
    Known {
        cells: &[
            "filters::declared_types_are_kept::sst_local",
            "filters::declared_types_are_kept::nova_local",
            "filters::declared_types_are_kept::helix_local",
            "filters::declared_types_are_kept::sst_s3",
            "filters::declared_types_are_kept::nova_s3",
            "filters::declared_types_are_kept::helix_s3",
        ],
        at: &["memory/equal", "file/equal"],
        kind: Kind::Red,
        td: "TD-SCHEMA-TYPES-1",
        seen: r#"got Ok([])"#,
    },
    Known {
        cells: &[
            "filters::declared_types_are_kept::sst_local",
            "filters::declared_types_are_kept::nova_local",
            "filters::declared_types_are_kept::helix_local",
            "filters::declared_types_are_kept::sst_s3",
            "filters::declared_types_are_kept::nova_s3",
            "filters::declared_types_are_kept::helix_s3",
        ],
        at: &["memory/number", "file/number"],
        kind: Kind::Red,
        td: "TD-SCHEMA-TYPES-1",
        seen: r#"got Ok(["wrong amount"])"#,
    },
    // TD-FILT-ID-3: a row's own `tenant_id` does not answer the tenant's name, so a filter
    // on it finds no row by search or by scan, wherever the rows are. SQL reads the owner
    // of the collection for this column and answers.
    Known {
        cells: &[
            "filters::tenant_id_in_a_filter::sst_local",
            "filters::tenant_id_in_a_filter::nova_local",
            "filters::tenant_id_in_a_filter::helix_local",
            "filters::tenant_id_in_a_filter::sst_s3",
            "filters::tenant_id_in_a_filter::nova_s3",
            "filters::tenant_id_in_a_filter::helix_s3",
        ],
        at: &[
            "unflushed/search tenant_id eq conformance",
            "unflushed/scan tenant_id eq conformance",
            "flushed/search tenant_id eq conformance",
            "flushed/scan tenant_id eq conformance",
            "restarted/search tenant_id eq conformance",
            "restarted/scan tenant_id eq conformance",
        ],
        kind: Kind::Red,
        td: "TD-FILT-ID-3",
        seen: r#"got Ok([]), want Ok(["eng1", "eng2", "hr1", "hr2"])"#,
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
