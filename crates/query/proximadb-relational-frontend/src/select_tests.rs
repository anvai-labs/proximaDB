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

#[test]
fn an_inner_entry_hides_the_outer_one_of_its_name() {
    for sql in [
        "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS a WHERE a.n = 5)",
        "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS a WHERE a.k = 1 AND a.n = 5)",
        "SELECT id, (SELECT max(a.id) FROM b AS a WHERE a.n = a.id) FROM a",
        "SELECT id FROM a WHERE n IN (SELECT a.n FROM b AS a)",
    ] {
        assert_eq!(refusal(sql), Some("42703"), "{sql}");
    }
    // The inner `id` has no group here; the outer one is not what the statement says.
    let beside = "SELECT a.id, (SELECT max(b.name) + id FROM b WHERE b.k = a.k) FROM a";
    assert!(lowered(beside).is_err(), "{beside}");
    // A name that this frontend does not find is no refusal where a query further out,
    // or an engine behind this one, may have it.
    for sql in [
        "SELECT k FROM a GROUP BY k HAVING EXISTS (SELECT 1 FROM b WHERE b.k = a.k)",
        "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE EXISTS \
         (SELECT 1 FROM r WHERE r.r1 = a.id AND r.r2 = b.k))",
        "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE payload.name = 'x')",
    ] {
        assert!(
            !matches!(lowered(sql), Err(FrontendError::Refused { .. })),
            "{sql}: {:?}",
            lowered(sql)
        );
    }
}

/// The correlation of the statement's one subquery, over the row `a ++ inner`.
fn correlation(sql: &str) -> Expr {
    fn find(plan: LogicalNode) -> Option<Expr> {
        match plan {
            LogicalNode::Project { input, .. } => find(*input),
            LogicalNode::Join { on, .. } => on,
            _ => None,
        }
    }
    find(lowered(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"))).expect("a correlation")
}

#[test]
fn a_name_that_both_queries_have_is_the_inner_one() {
    for (qualified, bare) in [
        ("b.k = a.n", "k = n"),
        ("b.id = a.n", "id = n"),
        ("b.id < a.n", "id < n"),
    ] {
        let sql = "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE {})";
        let of = |condition| correlation(&sql.replace("{}", condition));
        assert_eq!(of(bare), of(qualified), "{bare}");
    }
    let scalar = "SELECT a.id, (SELECT max(b.id) FROM b WHERE {}) FROM a";
    let of = |condition| lowered(&scalar.replace("{}", condition));
    assert!(of("b.k = a.n").is_ok());
    assert_eq!(of("k = n"), of("b.k = a.n"));
}

#[test]
fn the_select_list_of_an_exists_is_read() {
    let of = |list| {
        lowered(&format!(
            "SELECT id FROM a WHERE EXISTS (SELECT {list} FROM b WHERE b.k = a.k)"
        ))
    };
    for list in [
        "1",
        "*",
        "b.name, a.n",
        "b",
        "n",
        "(SELECT max(p1) FROM p)",
        "abs(b.id)",
    ] {
        assert!(of(list).is_ok(), "{list}: {:?}", of(list));
    }
    for list in [
        "nosuch",
        "b.n",
        "abs(nosuch)",
        "CASE WHEN nosuch = 1 THEN 1 END",
        // One value for each row, which this lowering has no expression for.
        "(SELECT 1)",
        "max(b.id) OVER ()",
        // One row for every outer row, matched or not.
        "count(*)",
        "coalesce(max(b.id), 0)",
        // Aggregates of an engine behind this one, which this one does not know.
        "array_agg(b.id)",
        "bool_or(b.id > 1)",
        "string_agg(b.name, ',')",
        "abs(bit_or(b.id))",
    ] {
        assert!(of(list).is_err(), "{list}");
    }
}

#[test]
fn a_name_that_two_inner_entries_have_is_refused_everywhere() {
    const INNER: &str = "FROM a x JOIN b y ON x.k = y.k WHERE";
    for sql in [
        format!("SELECT a.id, (SELECT max(x.n) {INNER} id = x.id) FROM a"),
        format!("SELECT a.id FROM a WHERE EXISTS (SELECT 1 {INNER} id = x.id)"),
        format!("SELECT a.id FROM a WHERE a.n IN (SELECT x.n {INNER} id = x.id)"),
        // Behind another reference that only the outer query has.
        format!("SELECT a.id FROM a WHERE EXISTS (SELECT 1 {INNER} x.n = a.n AND id = x.id)"),
        format!("SELECT a.id FROM a WHERE EXISTS (SELECT id {INNER} x.n = a.n)"),
    ] {
        assert_eq!(refusal(&sql), Some("42702"), "{sql}");
    }
    // `n` is in one of the two, and in the outer query as well.
    let sql = format!("SELECT a.id, (SELECT max(x.id) {INNER} n = 1 AND x.id = a.id) FROM a");
    assert!(lowered(&sql).is_ok(), "{:?}", lowered(&sql));
}

/// The predicate over the grouped row, wherever the plan has it, and the joins' conditions.
fn over_the_groups(sql: &str) -> (Option<Expr>, Vec<Expr>) {
    let (mut having, mut joined) = (None, Vec::new());
    let mut plan = lowered(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    loop {
        plan = match plan {
            LogicalNode::Project { input, .. } => *input,
            LogicalNode::Filter { input, predicate } => {
                having = Some(predicate);
                *input
            }
            LogicalNode::Join { left, on, .. } => {
                joined.extend(on);
                *left
            }
            LogicalNode::Aggregate { having: own, .. } => return (own.or(having), joined),
            other => panic!("{sql}: {other:?}"),
        };
    }
}

/// The ordinals of the columns that an expression reads.
fn ordinals(expr: &Expr) -> Vec<usize> {
    match expr {
        Expr::Column(column) => vec![column.ordinal],
        Expr::BinaryOp { left, right, .. } => [ordinals(left), ordinals(right)].concat(),
        _ => Vec::new(),
    }
}

#[test]
fn a_grouped_query_reads_its_group_keys() {
    // The FROM row is (id, k, n), the grouped one (k, count).
    for (list, expected) in [("k", 0), ("k + 1", 0), ("count(*)", 1), ("count(*) + 1", 2)] {
        let sql = format!("SELECT count(*), {list} AS x FROM a GROUP BY k");
        let Ok(LogicalNode::Project { outputs, .. }) = lowered(&sql) else {
            panic!("{sql}: {:?}", lowered(&sql));
        };
        let read = ordinals(&outputs[1].expr);
        // Each written aggregate has a slot of its own.
        let expected = if list == "count(*)" { 2 } else { expected };
        assert_eq!(read, [expected], "{sql}");
    }
    for (having, expected) in [
        ("k > 1", vec![0]),
        ("a.k > 1", vec![0]),
        ("k + 1 > 2", vec![0]),
        ("count(*) > k", vec![2, 0]),
        // No column of the FROM clause has this name.
        ("c > 1", vec![1]),
        ("c > 1 AND count(*) > 1", vec![1, 2]),
    ] {
        let sql = format!("SELECT k, count(*) AS c FROM a GROUP BY k HAVING {having}");
        let (predicate, _) = over_the_groups(&sql);
        assert_eq!(predicate.as_ref().map(ordinals), Some(expected), "{sql}");
    }
}

#[test]
fn a_column_that_is_no_group_key_is_refused() {
    for sql in [
        "SELECT n, count(*) FROM a GROUP BY k",
        "SELECT sum(n) + id FROM a GROUP BY k",
        "SELECT * FROM a GROUP BY k",
        "SELECT count(*), n FROM a",
        // The output of this name is not what HAVING means.
        "SELECT k, count(*) AS n FROM a GROUP BY k HAVING n > 1",
        "SELECT k, count(*) AS n FROM a GROUP BY k HAVING n > 1 AND count(*) > 0",
        "SELECT n FROM a GROUP BY n HAVING count(*) > (SELECT max(b.id) FROM b WHERE b.k = a.k)",
        "SELECT n FROM a GROUP BY n HAVING n > (SELECT max(b.id) + a.k FROM b WHERE b.k = a.n)",
    ] {
        assert_eq!(refusal(sql), Some("42803"), "{sql}");
    }
}

#[test]
fn a_subquery_in_having_joins_the_groups() {
    // (k, count, count) of the groups, then (k, max) of the subquery.
    let sql = "SELECT k, count(*) FROM a GROUP BY k \
               HAVING count(*) > (SELECT max(b.id) + a.k FROM b WHERE b.k = a.k)";
    let (predicate, joined) = over_the_groups(sql);
    assert_eq!(joined.iter().map(ordinals).collect::<Vec<_>>(), [[0, 3]]);
    assert_eq!(predicate.as_ref().map(ordinals), Some(vec![2, 4, 0]));
}

#[test]
fn a_number_in_group_by_is_a_position_of_the_select_list() {
    for (number, name) in [
        (
            "SELECT k, count(*) FROM a GROUP BY 1",
            "SELECT k, count(*) FROM a GROUP BY k",
        ),
        (
            "SELECT count(*), k + n AS x FROM a GROUP BY 2",
            "SELECT count(*), k + n AS x FROM a GROUP BY k + n",
        ),
    ] {
        assert!(lowered(name).is_ok(), "{name}: {:?}", lowered(name));
        assert_eq!(lowered(number), lowered(name), "{number}");
    }
    for position in ["0", "3"] {
        let sql = format!("SELECT k, count(*) FROM a GROUP BY {position}");
        assert_eq!(refusal(&sql), Some("42P10"), "{sql}");
    }
    assert_eq!(refusal("SELECT *, k FROM a GROUP BY 1"), None);
}

#[test]
fn a_clause_that_is_not_read_is_never_dropped() {
    for (sql, code) in [
        ("SELECT id FROM a TABLESAMPLE SYSTEM (0)", Some("0A000")),
        (
            "SELECT id FROM (SELECT id FROM a) x TABLESAMPLE SYSTEM (0)",
            Some("0A000"),
        ),
        ("SELECT id FROM a FOR UPDATE", Some("0A000")),
        ("SELECT id INTO c FROM a", Some("0A000")),
        ("SELECT TOP 1 id FROM a", Some("42601")),
        (
            "SELECT k FROM a GROUP BY k QUALIFY count(*) > 1",
            Some("42601"),
        ),
        (
            "SELECT k, count(*) FROM a GROUP BY k WITH ROLLUP",
            Some("42601"),
        ),
        // The refusal is the whole statement's.
        (
            "SELECT id FROM b WHERE id IN (SELECT TOP 1 id FROM a)",
            Some("42601"),
        ),
        (
            "SELECT id FROM b UNION ALL SELECT id FROM a TABLESAMPLE SYSTEM (0)",
            Some("0A000"),
        ),
        (
            "SELECT id FROM b WHERE EXISTS (SELECT 1 FROM a TABLESAMPLE SYSTEM (0) WHERE a.k = b.k)",
            Some("0A000"),
        ),
        // Another engine has an answer.
        ("SELECT * EXCEPT (n) FROM a", None),
        ("SELECT id FROM a WINDOW w AS (ORDER BY id)", None),
    ] {
        assert_eq!(refusal(sql), code, "{sql}: {:?}", lowered(sql));
        assert!(lowered(sql).is_err(), "{sql}");
    }
    assert!(lowered("SELECT ALL id FROM a ORDER BY id LIMIT 1").is_ok());
}

#[test]
fn only_a_known_scalar_call_is_judged_beside_a_grouping() {
    for sql in [
        // A window function makes no group.
        "SELECT n, sum(n) OVER (ORDER BY id) FROM a",
        "SELECT k, sum(sum(n)) OVER (ORDER BY k) FROM a GROUP BY k",
        // Aggregates of another engine.
        "SELECT k, bit_or(n) FROM a GROUP BY k",
        "SELECT k, count(*) FROM a GROUP BY k HAVING bit_or(n) > 20",
        "SELECT k, string_agg(name, ',') FROM b GROUP BY k",
    ] {
        let declined = lowered(sql);
        assert!(
            matches!(&declined, Err(e) if !matches!(e, FrontendError::Refused { .. })),
            "{sql}: {declined:?}"
        );
    }
    assert!(lowered("SELECT k, abs(k) FROM a GROUP BY k").is_ok());
    assert_eq!(refusal("SELECT k, abs(n) FROM a GROUP BY k"), Some("42803"));
}

#[test]
fn a_column_beside_what_only_looks_like_an_aggregate_is_legal() {
    for sql in [
        "SELECT n, sum(n) OVER w FROM a WINDOW w AS (ORDER BY id)",
        "SELECT n, count(*) FILTER (WHERE n > 10) OVER (ORDER BY id) FROM a",
        "SELECT n, sum(n) OVER (PARTITION BY k) + 1 FROM a",
        "SELECT n, -sum(n) OVER () FROM a",
        "SELECT n, rank() OVER (ORDER BY n) FROM a",
        "SELECT k, rank() OVER (ORDER BY sum(n)) FROM a GROUP BY k",
        "SELECT n, (SELECT max(id) FROM b) FROM a",
        "SELECT n, (SELECT max(b.id) FROM b WHERE b.k = a.k) FROM a",
        "SELECT n FROM a WHERE n > (SELECT avg(n) FROM a)",
        "SELECT n FROM a WHERE EXISTS (SELECT count(*) FROM b WHERE b.k = a.k)",
        "SELECT 1, count(*) FROM a",
        "SELECT 'x' AS label, sum(n) + 1 FROM a",
        "SELECT k, 2, count(*) FROM a GROUP BY k HAVING 1 = 1",
        "SELECT x.n, c FROM a x JOIN (SELECT k, count(*) AS c FROM a GROUP BY k) y ON x.k = y.k",
        "SELECT DISTINCT n FROM a ORDER BY n",
        "SELECT k, CASE WHEN sum(n) > 1 THEN 1 END FROM a GROUP BY k",
        "SELECT k, coalesce(sum(n), 0) FROM a GROUP BY k",
    ] {
        assert_eq!(refusal(sql), None, "{sql}: {:?}", lowered(sql));
    }
    for sql in [
        "SELECT 1, count(*) FROM a",
        "SELECT n, (SELECT max(id) FROM b) FROM a",
        "SELECT k, 2, count(*) FROM a GROUP BY k HAVING 1 = 1",
    ] {
        assert!(lowered(sql).is_ok(), "{sql}: {:?}", lowered(sql));
    }
}

#[test]
fn a_clause_that_nothing_reads_is_refused_wherever_it_is() {
    for (clause, state) in [
        ("SELECT id FROM a TABLESAMPLE SYSTEM (0)", "0A000"),
        ("SELECT id FROM a FOR UPDATE", "0A000"),
        ("SELECT id FROM a QUALIFY id = 1", "42601"),
        ("SELECT TOP 1 id FROM a", "42601"),
        ("SELECT a.id FROM a JOIN b", "42601"),
        ("SELECT a.id FROM a LEFT JOIN b", "42601"),
        ("SELECT id FROM a UNION BY NAME SELECT id FROM b", "42601"),
    ] {
        for sql in [
            clause.to_string(),
            format!("WITH c AS ({clause}) SELECT id FROM c"),
            format!("SELECT id, sum(id) OVER (ORDER BY id) FROM ({clause}) AS x"),
            format!("SELECT id FROM b UNION ALL ({clause})"),
            format!("SELECT id FROM b WHERE id IN ({clause})"),
            format!("SELECT id FROM b WHERE id + 1 = (SELECT max(id) FROM ({clause}) AS x)"),
        ] {
            assert_eq!(refusal(&sql), Some(state), "{sql}: {:?}", lowered(&sql));
        }
    }
    let side = "SELECT id FROM a TABLESAMPLE SYSTEM (0) UNION SELECT id FROM b";
    assert_eq!(refusal(side), Some("0A000"));
    for sql in [
        "WITH c AS (SELECT id FROM a) SELECT id FROM c",
        "SELECT a.id FROM a CROSS JOIN b",
        "SELECT a.id FROM a, b",
        "SELECT id FROM a JOIN b USING (id)",
        "SELECT id FROM a NATURAL JOIN b",
        "SELECT a.id FROM a JOIN b JOIN b AS c ON b.id = c.id ON a.id = b.id",
        "SELECT n, sum(n) OVER w FROM a WINDOW w AS (ORDER BY id)",
    ] {
        assert_eq!(refusal(sql), None, "{sql}");
    }
}

#[test]
fn a_quoted_qualifier_keeps_its_case() {
    let inner = |from: &str, on: &str| {
        lowered(&format!(
            "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM b AS {from} WHERE {on})"
        ))
    };
    let correlated = format!("{:?}", inner("x", "x.k = a.k"));
    assert!(correlated.contains("Semi"), "{correlated}");
    // `"A"` is the inner entry, and `a` the outer one.
    assert_eq!(format!("{:?}", inner("\"A\"", "\"A\".k = a.k")), correlated);
    assert_eq!(format!("{:?}", inner("\"A\"", "\"A\".k = A.k")), correlated);
    for sql in [
        "SELECT \"x\".id FROM a AS X",
        "SELECT X.id FROM a AS x",
        "SELECT X.id FROM a AS \"x\"",
        "SELECT \"X\".id FROM a AS \"X\"",
    ] {
        assert!(lowered(sql).is_ok(), "{sql}: {:?}", lowered(sql));
    }
    for sql in ["SELECT X.id FROM a AS \"X\"", "SELECT \"X\".id FROM a AS x"] {
        assert!(
            matches!(lowered(sql), Err(FrontendError::MissingFromEntry(_))),
            "{sql}: {:?}",
            lowered(sql)
        );
    }
}

#[test]
fn a_grouping_reads_a_position_in_parentheses_and_no_name_of_its_own() {
    let plan = |sql| format!("{:?}", lowered(sql));
    assert_eq!(
        plan("SELECT k, count(*) FROM a GROUP BY (1)"),
        plan("SELECT k, count(*) FROM a GROUP BY 1")
    );
    for sql in [
        "SELECT k, count(*) FROM a GROUP BY k HAVING count > 1",
        "SELECT k, max(n) FROM a GROUP BY k HAVING max > 1",
    ] {
        assert!(
            matches!(lowered(sql), Err(FrontendError::ColumnNotFound(_))),
            "{sql}: {:?}",
            lowered(sql)
        );
    }
    assert!(lowered("SELECT k, count(*) AS c FROM a GROUP BY k HAVING c > 1").is_ok());
}

#[test]
fn a_count_of_an_optional_row_is_refused() {
    for (from, state) in [
        ("a JOIN b ON a.id = b.id", None),
        ("a CROSS JOIN b", None),
        ("b LEFT JOIN a ON a.id = b.id", None),
        ("a LEFT JOIN b ON a.id = b.id", Some("0A000")),
        ("b RIGHT JOIN a ON a.id = b.id", Some("0A000")),
        ("a FULL JOIN b ON a.id = b.id", Some("0A000")),
        ("a LEFT JOIN b ON a.id = b.id JOIN p ON true", Some("0A000")),
    ] {
        let sql = format!("SELECT count(b.*) FROM {from}");
        assert_eq!(refusal(&sql), state, "{sql}: {:?}", lowered(&sql));
        assert!(
            state.is_some() || lowered(&sql).is_ok(),
            "{sql}: {:?}",
            lowered(&sql)
        );
    }
    assert!(matches!(
        lowered("SELECT count(nosuch.*) FROM a"),
        Err(FrontendError::MissingFromEntry(_))
    ));
}

/// A caller that has lost the quotes of a name hands over the name itself.
#[test]
fn a_name_without_its_quotes_is_named_in_any_case() {
    let schema = RelationalSchema::new(vec![ColumnInfo::new("age", ProximaType::Int64, true)]);
    for (entry, written, named) in [
        ("Users", "\"Users\"", true),
        ("Users", "Users", true),
        ("Users", "users", true),
        ("Users", "\"users\"", true),
        ("users", "USERS", true),
        ("users", "\"Users\"", true),
        ("Users", "other", false),
    ] {
        let written = Parser::new(&GenericDialect {})
            .try_with_sql(&format!("{written}.age"))
            .and_then(|mut parser| parser.parse_expr())
            .expect("an expression");
        for (caller, lowered) in [
            ("upsert", lower_on_conflict_expr(&written, entry, &schema)),
            ("document", lower_table_expression(&written, entry, &schema)),
        ] {
            assert_eq!(
                lowered.is_ok(),
                named,
                "{caller}: {written} of {entry}: {lowered:?}"
            );
        }
    }
}

#[test]
fn the_list_of_an_exists_is_left_out_when_it_has_one_value_for_each_row() {
    for (item, joins) in [
        ("coalesce(b.id, 0)", true),
        ("nullif(b.id, 1)", true),
        ("greatest(b.id, 1)", true),
        ("abs(b.id) + 1", true),
        ("b.id = a.id", true),
        ("(SELECT 1)", false),
        ("b", true),
        ("b.*", true),
        ("a.*", true),
        ("nosuch.*", false),
        ("array_agg(b.id)", false),
        ("coalesce(array_agg(b.id), NULL)", false),
        ("CASE WHEN bool_or(b.id > 1) THEN 1 END", false),
        ("max(b.id)", false),
        ("max(b.id) OVER ()", false),
        ("nosuch", false),
    ] {
        let sql = format!("SELECT id FROM a WHERE EXISTS (SELECT {item} FROM b WHERE b.k = a.k)");
        assert_eq!(lowered(&sql).is_ok(), joins, "{sql}: {:?}", lowered(&sql));
    }
}

#[test]
fn a_count_of_different_rows_is_refused() {
    for sql in [
        "SELECT count(DISTINCT x.*) FROM (SELECT k FROM b) AS x",
        "SELECT k FROM a GROUP BY k HAVING COUNT(DISTINCT a.*) > 1",
        "SELECT id FROM a WHERE n = (SELECT count(DISTINCT b.*) FROM b)",
    ] {
        assert_eq!(refusal(sql), Some("0A000"), "{sql}: {:?}", lowered(sql));
    }
    assert!(lowered("SELECT count(DISTINCT k) FROM b").is_ok());
}

/// What goes to an engine's own planner: a text that the lowering declines or never sees.
#[test]
fn a_text_for_an_engines_own_planner_is_checked_too() {
    let state = |sql: &str| match refuse_for_engine_planner(sql, false) {
        Err(FrontendError::Refused { sqlstate, .. }) => Some(sqlstate),
        _ => None,
    };
    let with = "WITH c AS (SELECT 1) ";
    for (sql, refused) in [
        ("SELECT count(b.*) FROM a LEFT JOIN b ON a.id = b.id", true),
        ("SELECT count(a.*) FROM a LEFT JOIN b ON a.id = b.id", true),
        (
            "SELECT count(b.*) FROM a LEFT JOIN (b JOIN p ON true) ON true",
            true,
        ),
        (
            "SELECT count(b.*) FROM p JOIN (a FULL JOIN b ON true) ON true",
            true,
        ),
        (
            "SELECT a.k FROM a LEFT JOIN b ON a.id = b.id GROUP BY a.k ORDER BY count(b.*)",
            true,
        ),
        (
            "SELECT 1 UNION ALL SELECT count(b.*) FROM a RIGHT JOIN b ON a.id = b.id",
            true,
        ),
        (
            "SELECT id FROM (SELECT count(b.*) AS id FROM a LEFT JOIN b ON a.id = b.id) AS t",
            true,
        ),
        ("SELECT count(b.*) FROM a JOIN b ON a.id = b.id", false),
        (
            "SELECT count(b.id), count(*) FROM a LEFT JOIN b ON a.id = b.id",
            false,
        ),
        (
            "SELECT count(t.*) FROM (SELECT b.id FROM a LEFT JOIN b ON a.id = b.id) AS t",
            false,
        ),
        (
            "SELECT (SELECT count(p.*) FROM p) FROM a LEFT JOIN b ON a.id = b.id",
            false,
        ),
        (
            "SELECT \"count\"(b.*) FROM a LEFT JOIN b ON a.id = b.id",
            true,
        ),
        (
            "SELECT pg_catalog.count(b.*) FROM a LEFT JOIN b ON a.id = b.id",
            true,
        ),
        ("SELECT count(DISTINCT b.*) FROM b", true),
        ("SELECT id FROM a TABLESAMPLE SYSTEM (0)", true),
        ("SELECT id FROM a FOR UPDATE", true),
    ] {
        for sql in [sql.to_string(), format!("{with}{sql}")] {
            assert_eq!(state(&sql), refused.then_some("0A000"), "{sql}");
        }
    }
}

/// Two entries whose names differ in case: the exact spelling wins, and no reference reads
/// the other entry. An upsert has such a pair when its target is named "Excluded".
#[test]
fn names_that_differ_in_case_stay_apart() {
    let plan = |name: &str| {
        lowered(&format!(
            "SELECT {name}.id FROM a AS \"Solo\" JOIN b AS solo ON \"Solo\".k = solo.k"
        ))
    };
    let (first, second) = (plan("\"Solo\""), plan("\"solo\""));
    assert!(first.is_ok() && second.is_ok(), "{first:?} {second:?}");
    assert_ne!(first, second);
    assert_eq!(plan("SOLO"), second);
    assert!(matches!(
        plan("\"SOLO\""),
        Err(FrontendError::MissingFromEntry(_))
    ));

    let schema = RelationalSchema::new(vec![ColumnInfo::new("age", ProximaType::Int64, true)]);
    for (written, ordinal) in [
        ("\"Excluded\".age", 0),
        ("excluded.age", 1),
        ("EXCLUDED.age", 1),
    ] {
        let expr = Parser::new(&GenericDialect {})
            .try_with_sql(written)
            .and_then(|mut parser| parser.parse_expr())
            .expect("an expression");
        let lowered = lower_on_conflict_expr(&expr, "Excluded", &schema);
        assert!(
            matches!(&lowered, Ok(Expr::Column(column)) if column.ordinal == ordinal),
            "{written}: {lowered:?}"
        );
    }
}

/// `count(s.t.*)` reads the entry as a column's qualifier does, with its schema.
#[test]
fn a_counted_entry_is_found_by_its_schema() {
    let mut catalog = InMemoryCatalog::new();
    for table in ["x.t", "y.t"] {
        let id = ColumnInfo::new("id", ProximaType::Int64, true);
        catalog.register(table, RelationalSchema::new(vec![id]));
    }
    for (counted, join, state) in [
        ("x.t", "LEFT JOIN", None),
        ("y.t", "LEFT JOIN", Some("0A000")),
        ("y.t", "JOIN", None),
        ("t", "JOIN", Some("42P09")),
    ] {
        let sql = format!("SELECT count({counted}.*) FROM x.t {join} y.t ON x.t.id = y.t.id");
        let lowered = lower_sql(&sql, &catalog);
        let refused = match &lowered {
            Ok(_) => None,
            Err(FrontendError::Refused { sqlstate, .. }) => Some(*sqlstate),
            Err(other) => panic!("{sql}: {other:?}"),
        };
        assert_eq!(refused, state, "{sql}: {lowered:?}");
    }
}

/// What `select` lists: each output's name and the expression behind it.
fn listed(sql: &str) -> Vec<(String, Expr)> {
    match lowered(sql) {
        Ok(LogicalNode::Project { outputs, .. }) => {
            outputs.into_iter().map(|o| (o.name, o.expr)).collect()
        }
        other => panic!("{sql}: {other:?}"),
    }
}

#[test]
fn a_star_lists_a_merged_column_once_and_first() {
    for (sql, names) in [
        ("SELECT * FROM a JOIN b USING (id)", "id k n k name"),
        ("SELECT * FROM b RIGHT JOIN a USING (k)", "k id name id n"),
        ("SELECT * FROM a JOIN b USING (k, id)", "k id n name"),
        ("SELECT * FROM a NATURAL JOIN b", "id k n name"),
        ("SELECT * FROM p NATURAL JOIN q", "p1 p2 q1 q2"),
        (
            "SELECT * FROM a JOIN b USING (id) JOIN b AS c USING (id)",
            "id k n k name k name",
        ),
    ] {
        let listed: Vec<_> = listed(sql).into_iter().map(|(name, _)| name).collect();
        assert_eq!(listed.join(" "), names, "{sql}");
    }
}

#[test]
fn a_merged_column_has_the_value_of_the_side_with_a_row() {
    let merged = |join: &str| {
        let sql = format!("SELECT id FROM a {join} b USING (id)");
        match lowered(&sql) {
            Ok(LogicalNode::Project { input, .. }) => match *input {
                LogicalNode::Project { outputs, .. } => outputs[0].expr.clone(),
                other => panic!("{sql}: {other:?}"),
            },
            other => panic!("{sql}: {other:?}"),
        }
    };
    let ordinal = |expr: Expr| match expr {
        Expr::Column(column) => column.ordinal,
        other => panic!("{other:?}"),
    };
    assert_eq!(ordinal(merged("JOIN")), 0);
    assert_eq!(ordinal(merged("LEFT JOIN")), 0);
    assert_eq!(ordinal(merged("RIGHT JOIN")), 3);
    let Expr::Coalesce(sides) = merged("FULL JOIN") else {
        panic!("a full join takes either side");
    };
    assert_eq!(sides.into_iter().map(ordinal).collect::<Vec<_>>(), [0, 3]);
}

#[test]
fn the_sides_of_a_merged_column_answer_to_their_table() {
    let sql = "SELECT id, a.id, b.id, b.k FROM a FULL JOIN b USING (id)";
    let ordinals: Vec<_> = listed(sql)
        .into_iter()
        .map(|(_, expr)| match expr {
            Expr::Column(column) => column.ordinal,
            other => panic!("{other:?}"),
        })
        .collect();
    // id, a.k, a.n, b.k, b.name, then the sides a.id and b.id.
    assert_eq!(ordinals, [0, 5, 6, 3]);
    assert_eq!(
        refusal("SELECT n FROM a JOIN b USING (id, id)"),
        Some("42701")
    );
    // The side that gives the value is the merged column; the other side is not.
    for (sql, same) in [
        ("SELECT id FROM a JOIN b USING (id) GROUP BY a.id", true),
        (
            "SELECT a.id FROM a LEFT JOIN b USING (id) GROUP BY id",
            true,
        ),
        (
            "SELECT id FROM a RIGHT JOIN b USING (id) GROUP BY b.id",
            true,
        ),
        (
            "SELECT id FROM a JOIN b USING (id) JOIN (SELECT n FROM a) x USING (n) GROUP BY a.id",
            true,
        ),
        (
            "SELECT id FROM a JOIN b USING (id) JOIN b AS c USING (id) GROUP BY a.id",
            true,
        ),
        (
            "SELECT id FROM a RIGHT JOIN b USING (id) GROUP BY a.id",
            false,
        ),
        (
            "SELECT id FROM a FULL JOIN b USING (id) GROUP BY a.id",
            false,
        ),
        ("SELECT id FROM a JOIN b USING (id) GROUP BY b.id", false),
    ] {
        let expected = if same { None } else { Some("42803") };
        assert_eq!(refusal(sql), expected, "{sql}");
    }
    assert!(matches!(
        lowered("SELECT k FROM a JOIN b USING (id)"),
        Err(FrontendError::AmbiguousColumn(_))
    ));
    for (sql, state) in [
        ("SELECT 1 FROM a JOIN b USING (n)", "42703"),
        ("SELECT 1 FROM b JOIN a USING (n)", "42703"),
        (
            "SELECT 1 FROM a JOIN b ON true JOIN b AS c USING (id)",
            "42702",
        ),
        (
            "SELECT 1 FROM (SELECT id, K FROM a) x NATURAL JOIN b",
            "0A000",
        ),
        (
            "SELECT 1 FROM a NATURAL JOIN (SELECT id AS ID FROM b) y",
            "0A000",
        ),
        (
            "SELECT 1 FROM (SELECT k AS \"K\" FROM a) x NATURAL JOIN (SELECT k AS K FROM b) y",
            "0A000",
        ),
    ] {
        assert_eq!(refusal(sql), Some(state), "{sql}");
    }
}

/// Published tables' statements that this lowering declines go to the engine's planner.
#[test]
fn a_merged_column_never_goes_to_the_engines_planner() {
    for (sql, refused) in [
        ("SELECT id, n FROM a JOIN b USING (id)", true),
        ("SELECT id, n FROM a LEFT JOIN b USING (id)", true),
        ("SELECT p1 FROM p NATURAL LEFT JOIN q", true),
        ("SELECT * FROM a RIGHT JOIN b ON a.id = b.id", false),
        (
            "SELECT a.id FROM a JOIN (b RIGHT JOIN c USING (id)) ON a.id = b.id",
            true,
        ),
        (
            "SELECT n FROM a WHERE EXISTS (SELECT 1 FROM b JOIN c USING (id) WHERE id = 3)",
            true,
        ),
        (
            "SELECT x.id FROM (SELECT id FROM a JOIN b USING (id)) x",
            true,
        ),
        (
            "WITH x AS (SELECT id FROM a NATURAL JOIN b) SELECT id FROM x",
            true,
        ),
        (
            "SELECT n FROM a, LATERAL (SELECT name FROM b JOIN c USING (id) WHERE id = 3) x",
            true,
        ),
        (
            "SELECT n FROM a, LATERAL (SELECT 1 FROM (SELECT b.id FROM b) WHERE a.id = 4) x",
            true,
        ),
        ("SELECT x FROM (SELECT id AS x FROM a)", false),
        (
            "SELECT n FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b) y WHERE y.id = 4)",
            false,
        ),
        (
            "SELECT n FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b) WHERE a.id = 4)",
            true,
        ),
    ] {
        for read_whole in [false, true] {
            let answer = refuse_for_engine_planner(sql, read_whole);
            assert_eq!(answer.is_err(), refused, "{sql}: {answer:?}");
        }
    }
}

/// The catalog's spelling of a name is its own, so two tables that share one with a capital
/// letter share the column, in a chain of joins too.
#[test]
fn tables_join_naturally_over_a_name_with_a_capital_letter() {
    let mut catalog = InMemoryCatalog::new();
    for (table, own) in [("u", "a"), ("v", "b"), ("w", "c")] {
        let column = |name: &str| ColumnInfo::new(name, ProximaType::Int64, true);
        let columns = vec![column("userId"), column(own)];
        catalog.register(table, RelationalSchema::new(columns));
    }
    let plan = lower_sql("SELECT * FROM u NATURAL JOIN v NATURAL JOIN w", &catalog)
        .expect("the three tables share userId");
    let schema = plan.output_schema();
    let names: Vec<_> = schema.columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["userId", "a", "b", "c"]);
}
