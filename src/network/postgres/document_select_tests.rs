// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The clauses of `tests/fixtures/pgwire_document_where.tsv` and of
//! `pgwire_document_where_errors.tsv`, as PostgreSQL 19 answered them, replayed without a
//! server: each statement is read, and its WHERE, ORDER BY, LIMIT and OFFSET are applied to
//! the four documents by the executor's expressions, on every document as the store returns
//! it. `tests/document_json_pgwire_e2e.rs` replays the same files over pgwire on a running
//! server.

use super::*;
use crate::proto::proximadb_v1::{SqlObject, SqlValue, sql_value::Value as SqlVal};

const FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/pgwire_document_where.tsv"
));
const FIXTURE_ERRORS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/pgwire_document_where_errors.tsv"
));
const ALL: [&str; 4] = ["a", "b", "c", "d"];

/// The lines of a fixture after its header: the fields of each, `\n` as a line break.
fn lines_of(fixture: &str) -> Vec<Vec<String>> {
    fixture
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("--"))
        .map(|line| {
            line.split('\t')
                .map(|field| field.replace("\\n", "\n"))
                .collect()
        })
        .collect()
}

fn statement(clause: &str) -> String {
    if clause.is_empty() {
        "SELECT * FROM notes".to_string()
    } else {
        format!("SELECT * FROM notes WHERE {clause}")
    }
}

/// A document as the wire shows it and as the store keeps it.
fn document(
    id: &str,
    fields: &[(&str, SqlVal)],
) -> (RelationalRow, crate::storage::document::DocumentRecord) {
    let object = SqlObject {
        fields: fields
            .iter()
            .map(|(key, value)| {
                (
                    key.to_string(),
                    SqlValue {
                        value: Some(value.clone()),
                    },
                )
            })
            .collect(),
    };
    // Through the tree and back, as a stored document reaches the wire.
    let record =
        crate::storage::document::DocumentRecord::new(id.to_string(), object, "notes".to_string());
    let shown = crate::storage::document::proxima_tree_to_sql_object(&record.props);
    (row_of(id, &shown, 1), record)
}

/// The four documents of the fixture, as the store keeps them.
fn documents() -> Vec<(RelationalRow, &'static str)> {
    let number = |n: i64| SqlVal::Int64Value(n);
    let text = |t: &str| SqlVal::StringValue(t.to_string());
    [
        vec![("n", number(1)), ("t", text("x")), ("s", text("p AND q"))],
        vec![("n", number(2)), ("t", text("x")), ("s", text("p"))],
        vec![("n", number(3)), ("t", text("y")), ("s", text("q"))],
        vec![("n", number(4)), ("t", text("y")), ("s", text("p AND q"))],
    ]
    .into_iter()
    .zip(ALL)
    .map(|(fields, id)| (document(id, &fields).0, id))
    .collect()
}

/// The ids a statement answers on the four documents: read, kept, in order, in its window.
fn answers(
    sql: &str,
    rows: &[(RelationalRow, &'static str)],
) -> Result<Vec<&'static str>, Refused> {
    let select = lower(sql)?;
    let mut kept: Vec<&(RelationalRow, &'static str)> = Vec::new();
    for entry in rows {
        if select.keeps(&entry.0)? {
            kept.push(entry);
        }
    }
    let kept_rows: Vec<RelationalRow> = kept.iter().map(|entry| entry.0.clone()).collect();
    let places = select.order(&kept_rows)?;
    let ordered: Vec<&(RelationalRow, &'static str)> =
        places.iter().map(|place| kept[*place]).collect();
    let window = select.window(ordered.len());
    Ok(ordered[window].iter().map(|entry| entry.1).collect())
}

#[test]
fn the_clauses_postgresql_answered_keep_the_same_documents() {
    let rows = documents();
    let clauses = lines_of(FIXTURE);
    assert_eq!(clauses.len(), 22, "the versioned list");
    let mut differing = Vec::new();
    for line in &clauses {
        let [name, clause, _, postgresql] = line.as_slice() else {
            panic!("four fields: {line:?}");
        };
        let sql = statement(clause);
        let got = match answers(&sql, &rows) {
            Ok(ids) => ids,
            Err(error) => {
                differing.push(format!("{name}: {error:?}"));
                continue;
            }
        };
        let postgresql: Vec<&str> = postgresql.split(' ').collect();
        // PostgreSQL promises no order without ORDER BY: LIMIT with OFFSET keeps which rows it picks.
        let ordered = ["order by", "limit and offset"].contains(&name.as_str());
        let same = if ordered {
            got == postgresql
        } else {
            let (mut a, mut b) = (got.clone(), postgresql.clone());
            a.sort();
            b.sort();
            a == b
        };
        if !same {
            differing.push(format!(
                "{name}: {clause:?} answered {got:?}, PostgreSQL {postgresql:?}"
            ));
        }
    }
    assert!(
        differing.is_empty(),
        "{} of {} clauses differ from PostgreSQL:\n{}",
        differing.len(),
        clauses.len(),
        differing.join("\n")
    );
}

/// The record of why nothing of a WHERE is pushed to the document store (TD-PGDOC-1): the
/// store's reading of a comparison of a path is its filter reader's, and it is not the
/// executor's on every document. A pushdown may come back when the store reads less than the
/// whole collection, with a predicate the executor's implies on every row.
#[test]
fn the_store_and_the_executor_do_not_judge_a_comparison_of_a_path_alike() {
    use crate::query::federated::parse_document_filter;
    use crate::storage::document::query::filter::FilterEvaluator;

    let judged = |fields: &[(&str, SqlVal)], clause: &str| {
        let (row, record) = document("one", fields);
        let filter = parse_document_filter(clause)
            .expect("the store's reader takes the clause")
            .expect("the clause sets a condition");
        let by_the_store = FilterEvaluator::new().evaluate(&filter, &record);
        let by_the_where = lower(&statement(clause)).expect("read").keeps(&row);
        (by_the_store, by_the_where)
    };
    // A document without the field: the store keeps it under `<>`; the WHERE is NULL on it.
    let (by_the_store, by_the_where) =
        judged(&[("t", SqlVal::StringValue("x".into()))], "$.n <> 1");
    assert!(by_the_store, "the store keeps the document");
    assert_eq!(by_the_where, Ok(false));
    // A field of another type than the literal: the store finds no match; the executor refuses
    // the operator, PostgreSQL's `42883`.
    let (by_the_store, by_the_where) = judged(&[("n", SqlVal::StringValue("5".into()))], "$.n = 1");
    assert!(!by_the_store, "the store leaves the document out");
    assert_eq!(by_the_where.unwrap_err().code, "42883");
}

#[test]
fn no_statement_caps_its_rows_and_limit_zero_answers_none() {
    let rows = documents();
    assert_eq!(answers("SELECT * FROM notes", &rows).unwrap(), ALL);
    assert_eq!(
        answers("SELECT * FROM notes WHERE $.n > 0", &rows).unwrap(),
        ALL
    );
    assert!(
        answers("SELECT * FROM notes LIMIT 0", &rows)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        answers("SELECT * FROM notes LIMIT ALL OFFSET 2", &rows).unwrap(),
        ["c", "d"]
    );
    // More than any cap there was: a thousand rows are a thousand rows.
    let select = lower("SELECT * FROM notes WHERE $.n > 0 LIMIT 100000").unwrap();
    assert_eq!(select.window(100_000).len(), 100_000);
}

#[test]
fn order_by_follows_postgresql_for_nulls_and_position() {
    let rows = documents();
    assert_eq!(
        answers("SELECT * FROM notes ORDER BY $.n DESC", &rows).unwrap(),
        ["d", "c", "b", "a"]
    );
    assert_eq!(
        answers("SELECT * FROM notes ORDER BY 1 DESC", &rows).unwrap(),
        ["d", "c", "b", "a"]
    );
    // A path no document has is NULL for every one: last when ascending, first when descending.
    assert_eq!(
        answers("SELECT * FROM notes ORDER BY $.nosuch, id", &rows).unwrap(),
        ALL
    );
    assert_eq!(
        answers("SELECT * FROM notes ORDER BY $.nosuch DESC, id", &rows).unwrap(),
        ALL
    );
    assert_eq!(
        answers(
            "SELECT * FROM notes ORDER BY $.nosuch DESC NULLS LAST, id DESC",
            &rows
        )
        .unwrap(),
        ["d", "c", "b", "a"]
    );
    assert_eq!(
        answers("SELECT * FROM notes ORDER BY $.t, $.n DESC", &rows).unwrap(),
        ["b", "a", "d", "c"]
    );
}

#[test]
fn a_statement_this_reader_does_not_evaluate_is_refused() {
    for (sql, said) in [
        ("SELECT DISTINCT $.t FROM notes", "DISTINCT"),
        ("SELECT $.t FROM notes GROUP BY $.t", "GROUP BY"),
        ("SELECT COUNT(*) FROM notes HAVING COUNT(*) > 1", "HAVING"),
        ("SELECT * FROM notes JOIN other ON true", "a join"),
        ("SELECT * FROM notes, other", "more than one table"),
        (
            "SELECT * FROM notes UNION SELECT * FROM notes",
            "a set operation",
        ),
        ("SELECT 1", "no table"),
    ] {
        let error = lower(sql).err().unwrap_or_else(|| panic!("{sql} was read"));
        assert_eq!(error.code, "0A000", "{sql}: {error:?}");
        assert!(error.message.contains(said), "{sql}: {error:?}");
    }
}

/// The faults of a statement, with the SQLSTATE PostgreSQL 19 answers each by
/// (`pgwire_document_where_errors.tsv`).
#[test]
fn the_fault_of_a_statement_is_answered_by_postgresql_s_code() {
    let rows = documents();
    let faults = lines_of(FIXTURE_ERRORS);
    assert_eq!(faults.len(), 8, "the versioned list");
    for line in &faults {
        let [name, clause, .., sqlstate] = line.as_slice() else {
            panic!("four fields: {line:?}");
        };
        let error = answers(&statement(clause), &rows)
            .err()
            .unwrap_or_else(|| panic!("{name} was answered"));
        assert_eq!(error.code, sqlstate, "{name}: {error:?}");
    }
}

#[test]
fn a_where_that_is_not_a_condition_is_refused_as_postgresql_refuses_it() {
    // The type is known without a document: refused before any row is read.
    for (clause, said) in [
        (
            "1",
            "argument of WHERE must be type boolean, not type bigint",
        ),
        (
            "document->>'t'",
            "argument of WHERE must be type boolean, not type text",
        ),
    ] {
        let error = lower(&statement(clause))
            .err()
            .unwrap_or_else(|| panic!("{clause} was read"));
        assert_eq!(
            (error.code, error.message.as_str()),
            ("42804", said),
            "{clause}"
        );
    }
    // The value of a path, and what an arrow extracts, is of its own kind on each document:
    // judged on every row.
    let rows = [
        (document("p", &[("b", SqlVal::BoolValue(true))]).0, "p"),
        (document("q", &[("b", SqlVal::BoolValue(false))]).0, "q"),
        (document("r", &[("b", SqlVal::Int64Value(1))]).0, "r"),
    ];
    assert_eq!(answers(&statement("$.b"), &rows[..2]).unwrap(), ["p"]);
    let error = answers(&statement("$.b"), &rows).unwrap_err();
    assert_eq!(
        (error.code, error.message.as_str()),
        (
            "42804",
            "argument of WHERE must be type boolean, not type bigint"
        )
    );
    // What an arrow extracts is JSON, never a condition.
    let error = answers(&statement("document->'b'"), &rows[..1]).unwrap_err();
    assert_eq!(error.code, "42804", "{error:?}");
}

#[test]
fn a_column_the_table_does_not_have_is_refused_by_its_name() {
    let read = |sql: &str| lower(sql).err().unwrap_or_else(|| panic!("{sql} was read"));
    let error = read("SELECT * FROM notes WHERE nosuch = 1");
    assert_eq!(
        (error.code, error.message.as_str()),
        ("42703", "column \"nosuch\" does not exist")
    );
    assert_eq!(read("SELECT * FROM notes ORDER BY nosuch").code, "42703");
    // A place beyond the three columns answered.
    let error = read("SELECT * FROM notes ORDER BY 4");
    assert_eq!(
        (error.code, error.message.as_str()),
        ("42P10", "ORDER BY position 4 is not in select list")
    );
    // `WITH FILL` is not PostgreSQL's: a syntax error, as in PostgreSQL.
    assert_eq!(
        read("SELECT * FROM notes ORDER BY $.n WITH FILL").code,
        "42601"
    );
    // A path the parser refuses is a syntax error, never wrong rows.
    assert_eq!(read("SELECT * FROM notes WHERE $._id = 1").code, "42601");
    assert_eq!(read("SELECT * FROM notes WHERE").code, "42601");
}

#[test]
fn a_where_that_cannot_be_evaluated_on_a_row_is_an_error() {
    let rows = documents();
    // A number against a text: the operator is refused on the row, PostgreSQL's `42883`.
    let error = answers("SELECT * FROM notes WHERE $.n = 'x'", &rows).unwrap_err();
    assert_eq!(error.code, "42883");
    assert!(
        error
            .message
            .contains("operator does not exist: bigint = text"),
        "{error:?}"
    );
    let error = answers("SELECT * FROM notes WHERE $.n + 'x' = 1", &rows).unwrap_err();
    assert_eq!(error.code, "42883");
}

#[test]
fn a_parameter_is_bound_before_the_reader_reads_and_describe_takes_the_statement() {
    // The wire binds a parameter into the statement's text first. One that reached this reader
    // unbound would be read as NULL, and answer no row behind a success: it is refused.
    for clause in ["id = $1", "$1 = 1 AND $.n = $2"] {
        let error = lower(&statement(clause))
            .err()
            .unwrap_or_else(|| panic!("{clause} was read"));
        assert_eq!(error.code, "0A000", "{clause}");
        assert!(
            error.message.contains("an unbound parameter"),
            "{clause}: {error:?}"
        );
    }
    // Describe reads the statement before its parameters are bound: the reader takes it, and
    // its three columns do not depend on them. What the reader refuses, it refuses there too.
    for taken in [
        "SELECT * FROM notes WHERE id = $1",
        "SELECT * FROM notes WHERE $.n > $1 ORDER BY id LIMIT $2 OFFSET $3",
        "SELECT * FROM notes WHERE $1",
    ] {
        assert!(describe(taken).is_some(), "{taken}");
    }
    assert!(describe("SELECT DISTINCT $.t FROM notes").is_none());
    assert!(describe("SELECT * FROM notes WHERE").is_none());
}

/// The names and cells a statement answers on the four documents, `NULL` written out.
fn shown(sql: &str) -> Result<(Vec<String>, Vec<String>), Refused> {
    let select = lower(sql)?;
    let rows: Vec<RelationalRow> = documents().into_iter().map(|(row, _)| row).collect();
    let mut kept = Vec::new();
    for row in &rows {
        if select.keeps(row)? {
            kept.push(row.clone());
        }
    }
    let places = select.order(&kept)?;
    let answered = places[select.window(places.len())]
        .iter()
        .map(|place| {
            let cells = select.cells(&kept[*place])?;
            Ok(cells
                .into_iter()
                .map(|cell| cell.unwrap_or_else(|| "NULL".to_string()))
                .collect::<Vec<_>>()
                .join("|"))
        })
        .collect::<Result<Vec<_>, Refused>>()?;
    let names = select
        .fields()
        .into_iter()
        .map(|field| field.name)
        .collect();
    Ok((names, answered))
}

#[test]
fn the_list_after_select_is_answered_column_by_column() {
    let answered = |sql: &str| shown(sql).unwrap_or_else(|error| panic!("{sql}: {error:?}"));
    let (names, rows) = answered("SELECT id FROM notes ORDER BY id LIMIT 2");
    assert_eq!(
        (names, rows),
        (vec!["id".into()], vec!["a".into(), "b".into()])
    );
    let (names, rows) = answered(
        "SELECT ID AS Key, document->>'t' AS kind, $.n, $.missing AS none \
         FROM notes ORDER BY kind DESC, key LIMIT 1",
    );
    assert_eq!(names, ["key", "kind", "?column?", "none"]);
    assert_eq!(rows, ["c|y|3|NULL"]);
    // A text reached by a path is written as JSON, the type of its column.
    let (_, rows) = answered("SELECT $.t FROM notes WHERE id = 'a'");
    assert_eq!(rows, ["\"x\""]);
    // A list's place is read by an arrow as by a path.
    let listed = vec![(
        document(
            "l",
            &[(
                "l",
                SqlVal::JsonbValue(
                    ProximaValue::to_jsonb_vec(&serde_json::json!(["p", "q"])).expect("JSONB"),
                ),
            )],
        )
        .0,
        "l",
    )];
    for clause in [
        "document->'l'->>1 = 'q'",
        "document->'l'->>0 = 'p'",
        "$.l[1] = 'q'",
    ] {
        assert_eq!(
            answers(&statement(clause), &listed).expect(clause),
            ["l"],
            "{clause}"
        );
    }
    let (_, rows) = answered("SELECT id AS k FROM notes ORDER BY (k) DESC LIMIT 1");
    assert_eq!(rows, ["d"]);
    let (names, rows) = answered("SELECT notes.*, id FROM notes ORDER BY 4 DESC LIMIT 1");
    assert_eq!(names, ["id", "document", "version", "id"]);
    assert!(rows[0].starts_with("d|"), "{rows:?}");
}

#[test]
fn what_the_reader_does_not_answer_is_refused_under_postgresql_s_code() {
    for (sql, code) in [
        ("SELECT nosuch FROM notes", "42703"),
        ("SELECT count(*) FROM notes", "0A000"),
        ("SELECT max($.n) FROM notes", "0A000"),
        ("SELECT 1/0 FROM notes", "0A000"),
        ("SELECT upper(id) FROM notes", "0A000"),
        ("SELECT * FROM notes TABLESAMPLE BERNOULLI (0)", "0A000"),
        ("SELECT * FROM notes FOR UPDATE", "0A000"),
        ("WITH x AS (SELECT 1) SELECT * FROM notes", "0A000"),
        ("SELECT * FROM notes ORDER BY -1", "42P10"),
        ("SELECT id FROM notes ORDER BY 2", "42P10"),
        ("SELECT * FROM notes ORDER BY 'x'", "42601"),
        ("SELECT * FROM notes ORDER BY 1.5", "42601"),
        ("SELECT id AS k, $.n AS k FROM notes ORDER BY k", "42702"),
        ("SELECT * FROM notes LIMIT -1", "2201W"),
        ("SELECT * FROM notes OFFSET -1", "2201X"),
        ("SELECT * FROM notes LIMIT 1+1", "0A000"),
    ] {
        let error = shown(sql).err().unwrap_or_else(|| panic!("{sql} was read"));
        assert_eq!(error.code, code, "{sql}: {}", error.message);
    }
    // A NULL is a condition that keeps no row, as everywhere in SQL.
    assert_eq!(
        shown("SELECT id FROM notes WHERE NULL").unwrap().1,
        Vec::<String>::new()
    );
}

#[test]
fn a_path_and_the_arrows_read_a_document_one_way() {
    // `$.a.b` and `document->'a'->'b'` name one value; `->>` gives its text.
    let object = SqlObject {
        fields: [
            (
                "a",
                SqlValue {
                    value: Some(SqlVal::ObjectValue(SqlObject {
                        fields: [(
                            "b",
                            SqlValue {
                                value: Some(SqlVal::Int64Value(7)),
                            },
                        )]
                        .into_iter()
                        .map(|(k, v)| (k.to_string(), v))
                        .collect(),
                    })),
                },
            ),
            (
                "t",
                SqlValue {
                    value: Some(SqlVal::StringValue("x".into())),
                },
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect(),
    };
    let row = row_of("a", &object, 1);
    let keeps = |clause: &str| {
        let select = lower(&statement(clause)).expect("read");
        select.keeps(&row).expect("evaluated")
    };
    assert!(keeps("$.a.b = 7"));
    assert!(keeps("document->'a'->'b' = 7"));
    assert!(keeps("document->>'t' = 'x' AND $.t = 'x'"));
    // `->` answers JSON, `->>` text.
    assert!(keeps("document->>'a' = '{\"b\":7}'"));
    // An object against a number is PostgreSQL's error too (`jsonb = integer`), never a kept row.
    assert!(
        lower(&statement("document->'a' = 7"))
            .unwrap()
            .keeps(&row)
            .is_err()
    );
    // A path is a value of its own kind inside a function and under a cast.
    assert!(keeps("upper($.t) = 'X'"));
    assert!(keeps("length($.t) + $.a.b = 8"));
    assert!(keeps("$.a.b::text = '7'"));
    // A path nothing answers is NULL.
    assert!(keeps("$.a.c IS NULL AND document->'zz' IS NULL"));
}

#[test]
fn a_qualified_column_resolves_by_the_table_or_its_alias() {
    let rows = documents();
    assert_eq!(
        answers("SELECT * FROM notes AS n WHERE n.id = 'b'", &rows).unwrap(),
        ["b"]
    );
    assert_eq!(
        answers("SELECT * FROM notes WHERE notes.id = 'c'", &rows).unwrap(),
        ["c"]
    );
    let error = lower("SELECT * FROM notes WHERE other.id = 'c'")
        .err()
        .expect("a table the statement does not name");
    // PostgreSQL 19: missing FROM-clause entry for table "other".
    assert_eq!(error.code, "42P01", "{error:?}");
}
