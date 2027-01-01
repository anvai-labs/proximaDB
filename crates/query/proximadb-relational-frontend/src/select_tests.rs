//! What a SELECT means where its text leaves the lowering a choice. The answers of the
//! same shapes beside PostgreSQL's are in `tests/select_lowering_answers_e2e.rs`.

use super::*;

/// `a(id, k, n)`, `b(id, k, name)`, `p(p1, p2)`, `q(q1, q2)` and `r(r1, r2)`.
fn catalog() -> InMemoryCatalog {
    let mut catalog = InMemoryCatalog::new();
    for (table, columns) in [
        ("a", &["id", "k", "n"][..]),
        ("b", &["id", "k", "name"]),
        ("p", &["p1", "p2"]),
        ("q", &["q1", "q2"]),
        ("r", &["r1", "r2"]),
    ] {
        let column = |name: &&str| ColumnInfo::new(*name, ProximaType::Int64, true);
        catalog.register(
            table,
            RelationalSchema::new(columns.iter().map(column).collect()),
        );
    }
    catalog
}

fn lowered(sql: &str) -> Result<LogicalNode, FrontendError> {
    lower_sql(sql, &catalog())
}

/// The SQLSTATE of a statement that no engine may answer.
fn refusal(sql: &str) -> Option<&'static str> {
    match lowered(sql) {
        Err(FrontendError::Refused { sqlstate, .. }) => Some(sqlstate),
        _ => None,
    }
}

#[test]
fn fetch_first_is_limit() {
    for (fetch, limit) in [
        ("FETCH FIRST 2 ROWS ONLY", "LIMIT 2"),
        ("FETCH NEXT ROW ONLY", "LIMIT 1"),
        ("OFFSET 3 ROWS FETCH NEXT 2 ROWS ONLY", "LIMIT 2 OFFSET 3"),
    ] {
        for statement in [
            "SELECT id FROM a ORDER BY id {}",
            "SELECT k, count(*) FROM a GROUP BY k ORDER BY k {}",
            "SELECT id FROM a WHERE id IN (SELECT id FROM b ORDER BY id {})",
        ] {
            let of = |limit| lowered(&statement.replace("{}", limit));
            assert!(of(limit).is_ok(), "{statement} {limit}");
            assert_eq!(of(fetch), of(limit), "{statement} {fetch}");
        }
    }
}

#[test]
fn a_limited_correlated_subquery_is_no_join() {
    let sql = "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.k = a.k {})";
    assert!(lowered(&sql.replace("{}", "")).is_ok());
    assert!(lowered(&sql.replace("{}", "FETCH FIRST 1 ROW ONLY")).is_err());
}

#[test]
fn a_fetch_that_is_no_limit_is_refused_everywhere() {
    for (sql, sqlstate) in [
        ("SELECT id FROM a FETCH FIRST 1 ROW WITH TIES", "0A000"),
        ("SELECT id FROM a FETCH FIRST 1 PERCENT ROWS ONLY", "0A000"),
        (
            "SELECT id FROM a WHERE id IN (SELECT id FROM b FETCH FIRST 1 ROW WITH TIES)",
            "0A000",
        ),
        ("SELECT id FROM a LIMIT 1 FETCH FIRST 1 ROW ONLY", "42601"),
    ] {
        assert_eq!(refusal(sql), Some(sqlstate), "{sql}");
    }
}

/// The names and, through a projection, the input ordinals of the statement's output.
fn outputs(sql: &str) -> Vec<(String, usize)> {
    match lowered(sql) {
        Ok(LogicalNode::Project { outputs, .. }) => outputs
            .into_iter()
            .map(|output| match output.expr {
                Expr::Column(column) => (output.name, column.ordinal),
                other => panic!("{sql}: {other:?}"),
            })
            .collect(),
        other => panic!("{sql}: {other:?}"),
    }
}

fn named(expected: &[(&str, usize)]) -> Vec<(String, usize)> {
    let owned = |(name, ordinal): &(&str, usize)| (name.to_string(), *ordinal);
    expected.iter().map(owned).collect()
}

#[test]
fn a_table_alias_names_the_columns_by_position() {
    for from in [
        "a AS x(n, id, k)",
        "(SELECT id, k, n FROM a) AS x(n, id, k)",
    ] {
        for (list, expected) in [
            ("id", &[("id", 1)][..]),
            ("x.n, x.k", &[("n", 0), ("k", 2)]),
            ("*", &[("n", 0), ("id", 1), ("k", 2)]),
        ] {
            let sql = format!("SELECT {list} FROM {from}");
            assert_eq!(outputs(&sql), named(expected), "{sql}");
        }
    }
    // The columns without a given name keep theirs.
    assert_eq!(
        outputs("SELECT * FROM a AS x(u)"),
        named(&[("u", 0), ("k", 1), ("n", 2)])
    );
    assert!(matches!(
        lowered("SELECT id FROM a AS x(u)"),
        Err(FrontendError::ColumnNotFound(_))
    ));
}

#[test]
fn more_names_than_columns_are_refused_everywhere() {
    for sql in [
        "SELECT id FROM a AS x(s, t, u, v)",
        "SELECT s FROM (SELECT id FROM a) AS x(s, t)",
        "SELECT id FROM b WHERE id IN (SELECT s FROM a AS x(s, t, u, v))",
    ] {
        assert_eq!(refusal(sql), Some("42P10"), "{sql}");
    }
}

#[test]
fn a_star_lists_the_tables_as_written() {
    // The chain is p, q, r: the written neighbours p and r share no key.
    const FROM: &str = "FROM p, r, q WHERE p.p1 = q.q1 AND q.q2 = r.r2";
    let written = [
        ("p1", 0),
        ("p2", 1),
        ("r1", 4),
        ("r2", 5),
        ("q1", 2),
        ("q2", 3),
    ];
    assert_eq!(outputs(&format!("SELECT * {FROM}")), named(&written));
}
