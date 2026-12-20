//! SQL shape accepted by the legacy single-table record reader.

use std::{borrow::Cow, ops::ControlFlow};

use anyhow::Result;
use sqlparser::ast::{
    BinaryOperator, Distinct, Expr, GroupByExpr, Ident, LimitClause, ObjectName, OrderByKind,
    OrderBySort, Query, Select, SelectFlavor, SelectItem, SelectItemQualifiedWildcardKind, SetExpr,
    Statement, TableFactor, UnaryOperator, Value, WildcardAdditionalOptions, visit_expressions,
    visit_relations,
};
use sqlparser::dialect::{GenericDialect, PostgreSqlDialect};

use crate::query::sql_frontend::admission::parse_admitted;
use crate::query::sql_frontend::parser::ExactPredicateCast;

#[derive(Debug, thiserror::Error)]
#[error("legacy single-table SELECT cannot serve {0}")]
pub(super) struct LegacySelectUnsupported(pub(super) &'static str);

pub(super) struct LegacySelect {
    pub(super) columns: Vec<String>,
    pub(super) order_by: Vec<LegacyOrder>,
    pub(super) quoted_predicate_columns: Vec<String>,
    pub(super) requires_where_ast: bool,
    aliases: Vec<Option<String>>,
    quoted_columns: Vec<bool>,
    limit: Option<Expr>,
}

pub(super) struct LegacyOrder {
    pub(super) column: String,
    pub(super) qualified: bool,
    pub(super) quoted: bool,
    pub(super) descending: bool,
    pub(super) nulls_first: bool,
}

fn identifier(ident: &Ident) -> Cow<'_, str> {
    if ident.quote_style.is_some() {
        Cow::Borrowed(&ident.value)
    } else {
        Cow::Owned(ident.value.to_ascii_lowercase())
    }
}

// sqlparser 0.63 can read PostgreSQL's `FROM ONLY t` as a table named
// ONLY with an implicit alias. The legacy reader has no inheritance mode.
fn is_unquoted_only(name: &ObjectName) -> bool {
    name.0
        .first()
        .and_then(|part| part.as_ident())
        .is_some_and(|ident| {
            ident.quote_style.is_none() && ident.value.eq_ignore_ascii_case("only")
        })
}

fn column_ref<'a>(
    expr: &'a Expr,
    valid_qualifier: &impl Fn(&[Ident]) -> bool,
) -> Option<(&'a Ident, bool)> {
    match expr {
        Expr::Identifier(column) => Some((column, false)),
        Expr::CompoundIdentifier(parts) => {
            let (column, prefix) = parts.split_last()?;
            valid_qualifier(prefix).then_some((column, true))
        }
        _ => None,
    }
}

fn parse_order_by(
    query: &Query,
    valid_qualifier: &impl Fn(&[Ident]) -> bool,
) -> Result<Vec<LegacyOrder>, LegacySelectUnsupported> {
    let Some(order) = &query.order_by else {
        return Ok(Vec::new());
    };
    let OrderByKind::Expressions(keys) = &order.kind else {
        return Err(LegacySelectUnsupported("ORDER BY ALL"));
    };
    if order.interpolate.is_some() {
        return Err(LegacySelectUnsupported("ORDER BY interpolation"));
    }
    keys.iter()
        .map(|key| {
            let (column, qualified) = column_ref(&key.expr, valid_qualifier)
                .ok_or(LegacySelectUnsupported("this ORDER BY expression"))?;
            if key.with_fill.is_some() || matches!(key.options.sort, Some(OrderBySort::Using(_))) {
                return Err(LegacySelectUnsupported("this ORDER BY option"));
            }
            let descending = matches!(key.options.sort, Some(OrderBySort::Desc));
            Ok(LegacyOrder {
                column: identifier(column).into_owned(),
                qualified,
                quoted: column.quote_style.is_some(),
                descending,
                nulls_first: key.options.nulls_first.unwrap_or(descending),
            })
        })
        .collect()
}

impl LegacySelect {
    /// Refuse the inheritance modifier before either reader can mistake it
    /// for a relation. Strings, comments and quoted identifiers are distinct
    /// tokens and never trigger the guard.
    pub(super) fn has_only_source(sql: &str, screened_upper: &str) -> bool {
        if !screened_upper.contains("ONLY") {
            return false;
        }
        let is_misrouted = |dialect: &dyn sqlparser::dialect::Dialect| {
            parse_admitted(sql, dialect).is_ok_and(|statements| {
                visit_relations(&statements, |name| {
                    if is_unquoted_only(name) {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                })
                .is_break()
            })
        };
        is_misrouted(&GenericDialect) || is_misrouted(&PostgreSqlDialect {})
    }

    /// Find the named source without searching displayed SQL for FROM.
    pub(super) fn source_table(sql: &str) -> Option<Result<Option<String>, &'static str>> {
        let statements = parse_admitted(sql, &PostgreSqlDialect {}).ok()?;
        let [Statement::Query(query)] = statements.as_slice() else {
            return None;
        };
        let SetExpr::Select(select) = query.body.as_ref() else {
            return Some(Err("a derived or compound SELECT"));
        };
        let source = match select.from.as_slice() {
            [] => return Some(Ok(None)),
            [source] => source,
            _ => return Some(Err("a comma-separated table list")),
        };
        if !source.joins.is_empty() {
            return Some(Err("a JOIN"));
        }
        let TableFactor::Table {
            name, args: None, ..
        } = &source.relation
        else {
            return Some(Err("a derived relation or table function"));
        };
        if is_unquoted_only(name) {
            return Some(Err("FROM ONLY"));
        }
        Some(
            name.0
                .iter()
                .map(|part| part.as_ident().map(|ident| ident.value.as_str()))
                .collect::<Option<Vec<_>>>()
                .map(|parts| Some(parts.join(".")))
                .ok_or("a computed table name"),
        )
    }

    pub(super) fn parse(sql: &str) -> Result<Self> {
        let statements = parse_admitted(sql, &PostgreSqlDialect {})?;
        let [Statement::Query(query)] = statements.as_slice() else {
            return Err(LegacySelectUnsupported("this statement").into());
        };
        let SetExpr::Select(select) = query.body.as_ref() else {
            return Err(LegacySelectUnsupported("set operations or derived SELECTs").into());
        };
        let [table] = select.from.as_slice() else {
            return Err(LegacySelectUnsupported("this FROM clause").into());
        };
        let TableFactor::Table {
            name,
            alias,
            args: None,
            with_hints,
            version: None,
            with_ordinality: false,
            partitions,
            json_path: None,
            sample: None,
            index_hints,
        } = &table.relation
        else {
            return Err(LegacySelectUnsupported("a non-table relation").into());
        };
        if is_unquoted_only(name) {
            return Err(LegacySelectUnsupported("FROM ONLY").into());
        }
        if !with_hints.is_empty() || !partitions.is_empty() || !index_hints.is_empty() {
            return Err(LegacySelectUnsupported("table modifiers").into());
        }
        if !table.joins.is_empty()
            || alias
                .as_ref()
                .is_some_and(|alias| !alias.columns.is_empty())
        {
            return Err(LegacySelectUnsupported("joins or column renaming in FROM").into());
        }
        if name.0.iter().any(|part| {
            part.as_ident()
                .is_none_or(|ident| ident.value.contains('.'))
        }) {
            return Err(LegacySelectUnsupported("this relation name").into());
        }
        // List every AST field so a parser upgrade cannot silently admit a
        // clause the record reader does not execute.
        let Query {
            with: None,
            body: _,
            order_by: _,
            limit_clause,
            fetch: None,
            locks,
            for_clause: None,
            settings: None,
            format_clause: None,
            pipe_operators,
        } = query.as_ref()
        else {
            return Err(LegacySelectUnsupported("this query modifier").into());
        };
        let Select {
            select_token: _,
            optimizer_hints,
            distinct: None | Some(Distinct::All),
            select_modifiers: None,
            top: None,
            top_before_distinct: _,
            projection: _,
            exclude: None,
            into: None,
            from: _,
            lateral_views,
            prewhere: None,
            selection: _,
            connect_by,
            group_by: GroupByExpr::Expressions(groups, group_modifiers),
            cluster_by,
            distribute_by,
            sort_by,
            having: None,
            named_window,
            qualify: None,
            window_before_qualify: _,
            value_table_mode: None,
            flavor: SelectFlavor::Standard,
        } = select.as_ref()
        else {
            return Err(LegacySelectUnsupported("this SELECT modifier").into());
        };
        if !locks.is_empty()
            || !pipe_operators.is_empty()
            || !optimizer_hints.is_empty()
            || !lateral_views.is_empty()
            || !connect_by.is_empty()
            || !groups.is_empty()
            || !group_modifiers.is_empty()
            || !cluster_by.is_empty()
            || !distribute_by.is_empty()
            || !sort_by.is_empty()
            || !named_window.is_empty()
        {
            return Err(LegacySelectUnsupported("this SELECT clause").into());
        }
        let limit = match limit_clause {
            None => None,
            Some(LimitClause::LimitOffset {
                limit,
                offset: None,
                limit_by,
            }) if limit_by.is_empty() => limit.clone(),
            _ => return Err(LegacySelectUnsupported("OFFSET or nonstandard LIMIT").into()),
        };

        let table_name = name
            .0
            .iter()
            .filter_map(|part| part.as_ident())
            .collect::<Vec<_>>();
        let qualifier = alias
            .as_ref()
            .map_or_else(|| table_name, |alias| vec![&alias.name]);
        let valid_qualifier = |parts: &[Ident]| {
            let Some(start) = qualifier.len().checked_sub(parts.len()) else {
                return false;
            };
            parts
                .iter()
                .zip(&qualifier[start..])
                .all(|(part, name)| identifier(part) == identifier(name))
        };

        let mut quoted_predicate_columns = Vec::new();
        let mut requires_where_ast = false;
        if let Some(predicate) = &select.selection
            && let ControlFlow::Break(reason) = visit_expressions(predicate, |expr| match expr {
                Expr::AnyOp { .. } | Expr::AllOp { .. } => {
                    ControlFlow::Break("ANY or ALL predicates")
                }
                Expr::Like {
                    any, escape_char, ..
                } if *any || escape_char.is_some() => ControlFlow::Break("this LIKE modifier"),
                Expr::Cast { .. } if ExactPredicateCast::from_expr(expr).is_none() => {
                    ControlFlow::Break("this CAST in WHERE")
                }
                Expr::Cast { .. } | Expr::TypedString(_) => {
                    requires_where_ast = true;
                    ControlFlow::Continue(())
                }
                // Arithmetic — bitwise included — is the AST reader's to
                // evaluate or refuse: the text reader took `0 - -5` for a
                // string and answered `id = 1 << 2` with no row.
                Expr::BinaryOp {
                    op:
                        BinaryOperator::Plus
                        | BinaryOperator::Minus
                        | BinaryOperator::Multiply
                        | BinaryOperator::Divide
                        | BinaryOperator::Modulo
                        | BinaryOperator::PGExp
                        | BinaryOperator::StringConcat
                        | BinaryOperator::BitwiseAnd
                        | BinaryOperator::BitwiseOr
                        | BinaryOperator::BitwiseXor
                        | BinaryOperator::PGBitwiseXor
                        | BinaryOperator::PGBitwiseShiftLeft
                        | BinaryOperator::PGBitwiseShiftRight,
                    ..
                } => {
                    requires_where_ast = true;
                    ControlFlow::Continue(())
                }
                // A negation of anything but a number literal is the AST
                // reader's too: `- '1'` is `- unknown` (42725) and `- -2` is 2
                // — the text reader answered both with rows. A plain `-5`
                // stays text.
                Expr::UnaryOp {
                    op: UnaryOperator::Minus,
                    expr,
                } if !matches!(
                    expr.as_ref(),
                    Expr::Value(value) if matches!(value.value, Value::Number(_, _))
                ) =>
                {
                    requires_where_ast = true;
                    ControlFlow::Continue(())
                }
                Expr::Subquery(_) | Expr::InSubquery { .. } | Expr::Exists { .. } => {
                    ControlFlow::Break("subqueries in WHERE")
                }
                Expr::CompoundIdentifier(_) | Expr::Identifier(_) => {
                    let Some((column, _)) = column_ref(expr, &valid_qualifier) else {
                        return ControlFlow::Break("this WHERE column name");
                    };
                    if column.value.contains('.') {
                        return ControlFlow::Break("this WHERE column name");
                    }
                    if column.quote_style.is_some() {
                        quoted_predicate_columns.push(column.value.clone());
                    }
                    ControlFlow::Continue(())
                }
                _ => ControlFlow::Continue(()),
            })
        {
            return Err(LegacySelectUnsupported(reason).into());
        }

        let order_by = parse_order_by(query, &valid_qualifier)?;
        let mut columns = Vec::new();
        let mut aliases = Vec::new();
        let mut quoted_columns = Vec::new();
        if select.projection.is_empty() {
            return Err(LegacySelectUnsupported("an empty projection").into());
        }
        for item in &select.projection {
            let (expr, alias) = match item {
                SelectItem::UnnamedExpr(expr) => (expr, None),
                SelectItem::ExprWithAlias { expr, alias } => {
                    (expr, Some(identifier(alias).into_owned()))
                }
                SelectItem::Wildcard(options)
                    if select.projection.len() == 1
                        && options == &WildcardAdditionalOptions::default() =>
                {
                    continue;
                }
                SelectItem::QualifiedWildcard(
                    SelectItemQualifiedWildcardKind::ObjectName(name),
                    options,
                ) if select.projection.len() == 1
                    && options == &WildcardAdditionalOptions::default()
                    && name
                        .0
                        .iter()
                        .map(|part| part.as_ident().cloned())
                        .collect::<Option<Vec<_>>>()
                        .is_some_and(|parts| valid_qualifier(&parts)) =>
                {
                    continue;
                }
                _ => return Err(LegacySelectUnsupported("this projection").into()),
            };
            let (column, _) = column_ref(expr, &valid_qualifier)
                .ok_or(LegacySelectUnsupported("this projection expression"))?;
            if column.value.contains('.') {
                return Err(LegacySelectUnsupported("a column name containing a period").into());
            }
            columns.push(identifier(column).into_owned());
            quoted_columns.push(column.quote_style.is_some());
            aliases.push(alias);
        }
        Ok(Self {
            quoted_predicate_columns,
            requires_where_ast,
            columns,
            order_by,
            aliases,
            quoted_columns,
            limit,
        })
    }

    pub(super) fn resolves_exact_quotes<'a>(&self, sources: impl Iterator<Item = &'a str>) -> bool {
        self.columns
            .iter()
            .zip(&self.quoted_columns)
            .zip(sources)
            .all(|((name, quoted), source)| !quoted || name == source)
    }

    /// An identical unquoted projection has already resolved the name
    /// against the entire table. A folded match among the projected columns
    /// alone could conceal an exact match that was left out of the projection.
    pub(super) fn unquoted_projection_index(&self, name: &str) -> Option<usize> {
        self.columns
            .iter()
            .zip(&self.quoted_columns)
            .position(|(column, quoted)| !quoted && column == name)
    }

    pub(super) fn column_label<'a>(&'a self, index: usize, source: &'a str) -> &'a str {
        self.aliases
            .get(index)
            .and_then(Option::as_deref)
            .unwrap_or(source)
    }

    /// Resolve LIMIT at execution, after Bind has substituted parameters.
    /// PostgreSQL coerces the LIMIT expression to bigint: a fractional
    /// literal is a numeric, rounded half away from zero (`LIMIT 2.5` lets 3
    /// rows through, `LIMIT 0.5` one); a quoted string is cast as text, not
    /// as a number. (A double precision parameter is rounded at Bind, half to
    /// even, and arrives here as an integer.)
    pub(super) fn limit(&self) -> Result<Option<usize>, LegacySelectUnsupported> {
        let Some(expression) = &self.limit else {
            return Ok(None);
        };
        let expression = match expression {
            Expr::UnaryOp {
                op: UnaryOperator::Plus,
                expr,
            } => expr.as_ref(),
            expression => expression,
        };
        let Expr::Value(value) = expression else {
            return Err(LegacySelectUnsupported("this LIMIT expression"));
        };
        let (rows, number_literal) = match &value.value {
            Value::Number(number, _) => (number.to_string(), true),
            Value::Null => return Ok(None),
            Value::SingleQuotedString(number) => (number.trim().to_owned(), false),
            _ => return Err(LegacySelectUnsupported("this LIMIT expression")),
        };
        let whole = match rows.parse::<i64>() {
            Ok(rows) => Some(rows),
            Err(_) if number_literal => rows
                .parse::<f64>()
                .ok()
                .filter(|rows| rows.is_finite() && rows.abs() < i64::MAX as f64)
                .map(|rows| rows.round() as i64),
            Err(_) => None,
        };
        whole
            .and_then(|rows| usize::try_from(rows).ok())
            .map(Some)
            .ok_or(LegacySelectUnsupported("this LIMIT value"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Arithmetic — and the bitwise operators, which the text reader answered
    /// with zero rows — in a WHERE is the AST reader's to evaluate or refuse:
    /// the text reader compared `0 - -5` as a string and matched no row.
    #[test]
    fn arithmetic_in_where_requires_the_ast_reader() -> Result<()> {
        for sql in [
            "SELECT id FROM t WHERE fl > 0 - -5",
            "SELECT id FROM t WHERE fl > 1.5 * 2",
            "SELECT id FROM t WHERE fl > 4 / 2 AND id = 1",
            "SELECT id FROM t WHERE name = 'a' || 'b'",
            "SELECT id FROM t WHERE id = 1 << 2",
            "SELECT id FROM t WHERE id = 5 & 1",
            "SELECT id FROM t WHERE id = 5 | 2",
            "SELECT id FROM t WHERE id = 6 # 3",
            "SELECT id FROM t WHERE id = 1 >> 2",
            // A negation of anything but a number literal: `- '1'` is
            // `- unknown` (42725) and `- -2` is 2 on the AST reader.
            "SELECT id FROM t WHERE id = - '1'",
            "SELECT id FROM t WHERE id = - - '2'",
            "SELECT id FROM t WHERE id = - -2",
            "SELECT id FROM t WHERE id = - (2)",
        ] {
            assert!(LegacySelect::parse(sql)?.requires_where_ast, "{sql}");
        }
        // A float cast — how Bind writes a float-typed parameter — is admitted
        // and is the AST reader's.
        for sql in [
            "SELECT id FROM t WHERE fl > CAST('2.5' AS DOUBLE PRECISION)",
            "SELECT id FROM t WHERE fl > 2.5::float8",
            "SELECT id FROM t WHERE fl > CAST('2.5' AS REAL)",
        ] {
            let legacy = LegacySelect::parse(sql)?;
            assert!(legacy.requires_where_ast, "{sql}");
        }
        for sql in [
            "SELECT id FROM t WHERE fl > -5",
            "SELECT id FROM t WHERE fl > - 2.5",
            "SELECT id FROM t WHERE id = 1 OR fl < 2",
        ] {
            assert!(!LegacySelect::parse(sql)?.requires_where_ast, "{sql}");
        }
        Ok(())
    }

    #[test]
    fn legacy_projection_keeps_catalog_columns_and_output_names() -> Result<()> {
        let wildcard = LegacySelect::parse("SELECT * FROM customers")?;
        assert!(wildcard.columns.is_empty());
        let all = LegacySelect::parse("SELECT ALL c_id FROM customers")?;
        assert_eq!(all.columns, ["c_id"]);

        let select =
            LegacySelect::parse(r#"SELECT c_id, c.c_name AS "Customer Name" FROM customers c"#)?;
        assert_eq!(select.columns, ["c_id", "c_name"]);
        assert_eq!(select.column_label(0, "c_id"), "c_id");
        assert_eq!(select.column_label(1, "c_name"), "Customer Name");
        Ok(())
    }

    /// PostgreSQL coerces the LIMIT expression to bigint: a fractional
    /// literal is a numeric and is rounded half away from zero (PostgreSQL
    /// 19.0 over five rows: `LIMIT 1.5` lets 2 through, `LIMIT 2.5` 3,
    /// `LIMIT 0.5` 1), where this reader refused every fraction.
    #[test]
    fn legacy_limit_rounds_a_numeric_literal_as_postgresql_does() -> Result<()> {
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT 1.5")?.limit()?,
            Some(2)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT 2.5")?.limit()?,
            Some(3)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT 0.5")?.limit()?,
            Some(1)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT +3.75")?.limit()?,
            Some(4)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT 1e2")?.limit()?,
            Some(100)
        );
        // A quoted string is not a float literal to PostgreSQL's bigint cast.
        assert!(
            LegacySelect::parse("SELECT * FROM t LIMIT '1.5'")?
                .limit()
                .is_err()
        );
        assert!(
            LegacySelect::parse("SELECT * FROM t LIMIT -0.5")?
                .limit()
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn legacy_limit_reads_sql_values_and_ignores_comments() -> Result<()> {
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT 25;")?.limit()?,
            Some(25)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT '2'")?.limit()?,
            Some(2)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT +1")?.limit()?,
            Some(1)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT +'1'")?.limit()?,
            Some(1)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT +NULL")?.limit()?,
            None
        );
        assert!(
            LegacySelect::parse("SELECT * FROM t LIMIT -1")?
                .limit()
                .is_err()
        );
        assert!(
            LegacySelect::parse("SELECT * FROM t LIMIT +id")?
                .limit()
                .is_err()
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t ORDER BY id -- LIMIT 1")?.limit()?,
            None
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT 0")?.limit()?,
            Some(0)
        );
        assert_eq!(
            LegacySelect::parse("SELECT * FROM t LIMIT NULL")?.limit()?,
            None
        );
        Ok(())
    }

    #[test]
    fn legacy_order_keys_preserve_qualification_case_and_null_order() -> Result<()> {
        let select = LegacySelect::parse(
            r#"SELECT id AS "Score", t.score FROM t
               ORDER /* keys */ BY "Score" DESC, t.score ASC NULLS FIRST"#,
        )?;
        let [alias, source] = select.order_by.as_slice() else {
            panic!("expected two sort keys");
        };
        assert_eq!(alias.column, "Score");
        assert!(!alias.qualified);
        assert!(alias.quoted && alias.descending && alias.nulls_first);
        assert_eq!(source.column, "score");
        assert!(source.qualified && source.nulls_first);
        assert!(!source.quoted && !source.descending);
        assert!(LegacySelect::parse("SELECT id FROM t ORDER BY").is_err());
        assert!(LegacySelect::parse("SELECT id FROM t ORDER BY wrong.id").is_err());
        Ok(())
    }

    #[test]
    fn postgres_only_never_routes_to_the_quoted_only_table() {
        let only = "SELECT id FROM ONLY t";
        assert!(matches!(LegacySelect::source_table(only), Some(Err(_))));
        assert!(LegacySelect::parse(only).is_err());
        let quoted = r#"SELECT id FROM "ONLY" AS t"#;
        assert_eq!(
            LegacySelect::source_table(quoted),
            Some(Ok(Some("ONLY".to_string())))
        );
        assert!(LegacySelect::parse(quoted).is_ok());
        assert!(LegacySelect::has_only_source(
            "SELECT count(*) FROM /* hint */ ONLY t",
            "SELECT COUNT(*) FROM           ONLY T"
        ));
        assert!(!LegacySelect::has_only_source(quoted, quoted));
        for query in [
            "SELECT count(*) FROM a, ONLY b",
            "SELECT count(*) FROM (ONLY b JOIN a ON a.id = b.id)",
            "SELECT count(*) FROM a, ONLY (b)",
            "EXPLAIN ANALYZE SELECT count(*) FROM ONLY t",
        ] {
            assert!(LegacySelect::has_only_source(
                query,
                &query.to_ascii_uppercase()
            ));
        }
        for query in [
            "SELECT id FROM t FETCH FIRST 1 ROW ONLY",
            "SELECT id AS only FROM t",
            "SELECT t.only FROM t",
        ] {
            assert!(!LegacySelect::has_only_source(
                query,
                &query.to_ascii_uppercase()
            ));
        }
    }

    #[test]
    fn legacy_reader_declines_parsed_clauses_it_does_not_execute() {
        for sql in [
            "SELECT id FROM t FOR XML RAW",
            "SELECT id FROM t WINDOW w AS (PARTITION BY id)",
            "SELECT id FROM t WHERE id LIKE 'item!_%' ESCAPE '!'",
        ] {
            assert!(
                LegacySelect::parse(sql).is_err_and(|error| error.is::<LegacySelectUnsupported>()),
                "{sql}"
            );
        }
    }
}
