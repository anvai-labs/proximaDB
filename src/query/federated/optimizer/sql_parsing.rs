use anyhow::Result;
use proximadb_runtime::InvalidQueryInput;
use sqlparser::ast::{
    AccessExpr, BinaryOperator, Distinct, Expr, Fetch, GroupByExpr, Ident, JoinConstraint,
    JoinOperator, LimitClause, Query, Select, SelectItem as SqlSelectItem, SetExpr, Spanned,
    Statement, Subscript, TableFactor, UnaryOperator, Value as SqlLiteral,
};
use sqlparser::dialect::PostgreSqlDialect;
use sqlparser::tokenizer::Location;

use super::{
    AggregateExpr, AggregateFunction, OrderByClause, Predicate, PredicateOp, PredicateValue,
    SelectItem,
};
use crate::query::sql_frontend::admission::parse_admitted;

pub(crate) fn find_top_level_keyword(sql: &str, keyword: &str) -> Option<usize> {
    find_top_level_keyword_from(sql, keyword, 0)
}

pub(crate) fn find_top_level_keyword_from(
    sql: &str,
    keyword: &str,
    start_at: usize,
) -> Option<usize> {
    let bytes = sql.as_bytes();
    let keyword_bytes = keyword.as_bytes();
    let keyword_len = keyword_bytes.len();
    let mut depth = 0usize;
    let mut in_quote = None;

    let mut in_doubled_pair = false;
    for (index, ch) in sql.char_indices() {
        if let Some(quote) = in_quote {
            if in_doubled_pair {
                // second char of a doubled close-quote — literal content
                in_doubled_pair = false;
                continue;
            }
            // POSTGRES dialect (standard_conforming_strings=on): the ONLY
            // in-literal escape is a DOUBLED close-quote (both chars stay
            // in the literal); backslash is a LITERAL character — treating
            // it as an escape desyncs the scanner on values ending in one
            // ('C:\dir\' is a complete literal).
            if ch == quote {
                if sql[(index + ch.len_utf8())..].starts_with(quote) {
                    in_doubled_pair = true;
                    continue;
                }
                in_quote = None;
            }
            continue;
        }

        match ch {
            '\'' | '"' => {
                in_quote = Some(ch);
                continue;
            }
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }

        if index < start_at || depth != 0 {
            continue;
        }

        if bytes
            .get(index..index.saturating_add(keyword_len))
            .is_some_and(|candidate| candidate.eq_ignore_ascii_case(keyword_bytes))
        {
            // Identifier boundary via the ONE shared byte class
            // ('$' and non-ASCII continue an identifier — b$from / éfrom
            // must not match FROM).
            // `;` ends a clause also where it touches a word.
            if keyword == ";" {
                return Some(index);
            }
            let before_ok = index == 0 || !crate::core::utils::is_identifier_byte(bytes[index - 1]);
            let after_index = index + keyword_len;
            let after_ok = after_index == bytes.len()
                || !crate::core::utils::is_identifier_byte(bytes[after_index]);
            if before_ok && after_ok {
                return Some(index);
            }
        }
    }

    None
}

pub(crate) fn find_clause_end(sql: &str, start_at: usize, keywords: &[&str]) -> usize {
    keywords
        .iter()
        .filter_map(|keyword| find_top_level_keyword_from(sql, keyword, start_at))
        .min()
        .unwrap_or(sql.len())
}

pub(crate) fn split_top_level_list(input: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    let mut in_quote = None;

    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(quote) = in_quote {
            current.push(ch);
            // POSTGRES dialect: a DOUBLED close-quote stays in-quote;
            // backslash is a literal (see the scanners above).
            if ch == quote {
                if chars.peek() == Some(&quote) {
                    chars.next();
                    current.push(quote);
                    continue;
                }
                in_quote = None;
            }
            continue;
        }

        match ch {
            '\'' | '"' => {
                in_quote = Some(ch);
                current.push(ch);
            }
            '(' | '[' => {
                depth += 1;
                current.push(ch);
            }
            ')' | ']' => {
                depth = depth.saturating_sub(1);
                current.push(ch);
            }
            ',' if depth == 0 => {
                if !current.trim().is_empty() {
                    items.push(current.trim().to_string());
                }
                current.clear();
            }
            _ => current.push(ch),
        }
    }

    if !current.trim().is_empty() {
        items.push(current.trim().to_string());
    }

    items
}

fn strip_distinct_prefix(clause: &str) -> Option<&str> {
    let keyword = clause.get(.."DISTINCT".len())?;
    if !keyword.eq_ignore_ascii_case("DISTINCT") {
        return None;
    }
    let rest = clause.get("DISTINCT".len()..)?;
    // Whitespace (any amount) and/or parens that WRAP the whole operand —
    // the Postgres-legal DISTINCT id / DISTINCT(id) / DISTINCT (id)
    // spellings. The whitespace test is on the UNTRIMMED rest
    // (trim_start-then-check was always false — every unparenthesized
    // spelling silently lost its dedup).
    let paren_form = rest.starts_with('(');
    if !paren_form && !rest.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let trimmed_rest = rest.trim_start();
    if let Some(inner) = trimmed_rest
        .strip_prefix('(')
        .and_then(|r| r.strip_suffix(')'))
        .filter(|inner| !inner.is_empty())
        .filter(|inner| {
            // Only strip when the leading paren (already stripped) closes
            // EXACTLY at the end — depth starts at 1 for it; hitting 0
            // early ('(price), (tax)') or ending ≠1 ('DISTINCT(a)-(b)')
            // keeps the text intact.
            let mut depth = 1i32;
            for b in inner.bytes() {
                match b {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            return false; // the leading paren closed early
                        }
                    }
                    _ => {}
                }
            }
            depth == 1
        })
    {
        return Some(inner.trim());
    }
    Some(trimmed_rest)
}

pub(crate) fn select_has_distinct(sql: &str) -> bool {
    let Some(select_pos) = find_top_level_keyword(sql, "SELECT") else {
        return false;
    };
    let Some(from_pos) = find_top_level_keyword_from(sql, "FROM", select_pos + 6) else {
        return false;
    };

    strip_distinct_prefix(sql[select_pos + 6..from_pos].trim_start()).is_some()
}

pub(crate) fn extract_select_items(sql: &str) -> Vec<SelectItem> {
    let Some(select_pos) = find_top_level_keyword(sql, "SELECT") else {
        return vec![];
    };
    let Some(from_pos) = find_top_level_keyword_from(sql, "FROM", select_pos + 6) else {
        return vec![];
    };

    let clause = sql[select_pos + 6..from_pos].trim();
    // Fully case-insensitive and token-boundary-aware: a projected column
    // named `Distinctive` must not lose its prefix.
    let clause = strip_distinct_prefix(clause).unwrap_or(clause);

    split_top_level_list(clause)
        .into_iter()
        .map(|item| {
            // Use the shared top-level scanner: CAST(price AS INT) and
            // literals containing ' AS ' are not alias separators, while
            // every SQL whitespace class is accepted around a real alias.
            let mut as_pos: Option<usize> = None;
            let mut search_from = 0usize;
            while let Some(position) = find_top_level_keyword_from(&item, "AS", search_from) {
                as_pos = Some(position); // keep scanning: LAST wins
                search_from = position + "AS".len();
            }
            if let Some(as_pos) = as_pos {
                // An end-of-item AS ('id AS' with FROM terminating the
                // clause) yields an EMPTY alias — treat as no alias (the
                // old inline scanner required a following whitespace byte
                // and never matched at end-of-string).
                let alias_text = item[as_pos + "AS".len()..].trim().to_string();
                let alias = (!alias_text.is_empty()).then_some(alias_text);
                SelectItem {
                    expression: item[..as_pos].trim().to_string(),
                    alias,
                }
            } else {
                SelectItem {
                    expression: item.trim().to_string(),
                    alias: None,
                }
            }
        })
        .collect()
}

#[allow(dead_code)]
pub(crate) fn extract_select_columns(sql: &str) -> Vec<String> {
    extract_select_items(sql)
        .into_iter()
        .map(|item| item.expression)
        .collect()
}

pub(crate) fn extract_group_by_columns(sql: &str) -> Vec<String> {
    let Some(group_by_pos) = find_top_level_keyword(sql, "GROUP BY") else {
        return vec![];
    };
    let end = find_clause_end(
        sql,
        group_by_pos + 8,
        &["ORDER BY", "LIMIT", "OFFSET", "FETCH", "HAVING", ";"],
    );

    split_top_level_list(sql[group_by_pos + 8..end].trim())
}

pub(crate) fn parse_aggregate_expr(item: &SelectItem) -> Option<AggregateExpr> {
    let expression = item.expression.trim();
    let open_paren = expression.find('(')?;
    if !expression.ends_with(')') {
        return None;
    }

    let function_name = expression[..open_paren].trim().to_uppercase();
    let inner = expression[open_paren + 1..expression.len() - 1].trim();
    let alias = item.alias.clone().unwrap_or_else(|| expression.to_string());

    match function_name.as_str() {
        "COUNT" => {
            if inner == "*" {
                Some(AggregateExpr {
                    function: AggregateFunction::Count,
                    column: None,
                    alias,
                })
            } else if let Some(distinct_column) = strip_distinct_prefix(inner) {
                // The ONE distinct predicate (any case + any whitespace —
                // 'DISTINCT\tid' silently fell to a non-distinct count
                // with a phantom column).
                Some(AggregateExpr {
                    function: AggregateFunction::CountDistinct,
                    column: Some(distinct_column.trim().to_string()),
                    alias,
                })
            } else {
                Some(AggregateExpr {
                    function: AggregateFunction::Count,
                    column: Some(inner.to_string()),
                    alias,
                })
            }
        }
        "SUM" => Some(AggregateExpr {
            function: AggregateFunction::Sum,
            column: Some(inner.to_string()),
            alias,
        }),
        "AVG" => Some(AggregateExpr {
            function: AggregateFunction::Avg,
            column: Some(inner.to_string()),
            alias,
        }),
        "MIN" => Some(AggregateExpr {
            function: AggregateFunction::Min,
            column: Some(inner.to_string()),
            alias,
        }),
        "MAX" => Some(AggregateExpr {
            function: AggregateFunction::Max,
            column: Some(inner.to_string()),
            alias,
        }),
        _ => None,
    }
}

/// The numbers of `LIMIT` or `FETCH FIRST`, and of `OFFSET`. A number that is not read
/// is an error: without the limit the answer holds rows that were not asked for.
pub(crate) fn extract_limit_offset(sql: &str) -> Result<(Option<usize>, usize)> {
    let unread = |keyword: &str, text: &dyn std::fmt::Display| {
        InvalidQueryInput(format!(
            "Unsupported {keyword} '{text}'; LIMIT and OFFSET take one whole number of rows"
        ))
    };
    let rows = |keyword: &str, number: &Expr| match read_value(number) {
        Some(PredicateValue::Int(rows)) => {
            usize::try_from(rows).map_err(|_| unread(keyword, number))
        }
        _ => Err(unread(keyword, number)),
    };
    let query = parse_query(sql)?;
    let (limit, offset) = match &query.limit_clause {
        None => (None, None),
        Some(LimitClause::LimitOffset {
            limit,
            offset,
            limit_by,
        }) if limit_by.is_empty() => (limit.as_ref(), offset.as_ref()),
        Some(other) => return Err(unread("LIMIT", other).into()),
    };
    let limit = match limit {
        Some(Expr::Value(none)) if none.value == SqlLiteral::Null => None,
        limit => limit.map(|number| rows("LIMIT", number)).transpose()?,
    };
    let fetch = match &query.fetch {
        None => None,
        Some(Fetch {
            with_ties: false,
            percent: false,
            quantity,
        }) if limit.is_none() => Some(match quantity {
            Some(number) => rows("FETCH", number)?,
            None => 1,
        }),
        Some(other) => return Err(unread("FETCH", other).into()),
    };
    let offset = offset.map(|offset| rows("OFFSET", &offset.value));
    Ok((limit.or(fetch), offset.transpose()?.unwrap_or(0)))
}

pub(crate) fn extract_order_by(sql: &str) -> Vec<OrderByClause> {
    let Some(order_pos) = find_top_level_keyword(sql, "ORDER BY") else {
        return vec![];
    };
    let end = find_clause_end(sql, order_pos + 8, &["LIMIT", "OFFSET", "FETCH", ";"]);
    let clause = sql[order_pos + 8..end].trim();

    split_top_level_list(clause)
        .into_iter()
        .filter_map(|entry| {
            // ASCII-case tail checks on the ORIGINAL — uppercase can
            // change UTF-8 byte lengths, making len()-needle subtraction
            // slice mid-character (the class the sibling scanners fixed).
            // Whitespace-class tails: the needle's LEADING space is any
            // ASCII whitespace (tab/newline padding flipped sort
            // direction silently).
            let ends_ci = |needle: &str| {
                let nb = needle.as_bytes();
                let lead_ws = nb[0].is_ascii_whitespace();
                let kw = if lead_ws { &nb[1..] } else { nb };
                entry.len() >= needle.len() && {
                    let tail = &entry.as_bytes()[entry.len() - kw.len()..];
                    tail.eq_ignore_ascii_case(kw)
                        && (!lead_ws
                            || entry.as_bytes()[entry.len() - kw.len() - 1].is_ascii_whitespace())
                }
            };
            let strip_ci = |needle: &str| {
                let nb = needle.as_bytes();
                let kw_len = if nb[0].is_ascii_whitespace() {
                    nb.len() - 1
                } else {
                    nb.len()
                };
                entry[..entry.len() - kw_len].trim()
            };
            let trimmed = if ends_ci(" NULLS FIRST") {
                strip_ci(" NULLS FIRST")
            } else if ends_ci(" NULLS LAST") {
                strip_ci(" NULLS LAST")
            } else {
                entry.trim()
            };

            // Whitespace-class (the NULLS tails above got the same fix —
            // tab-padded DESC silently ran ascending on a phantom column).
            let ends_trim_ci = |needle: &str| {
                let nb = needle.as_bytes();
                let kw = &nb[1..]; // needle starts with a space
                trimmed.len() > kw.len()
                    && trimmed.as_bytes()[trimmed.len() - kw.len()..].eq_ignore_ascii_case(kw)
                    && trimmed.as_bytes()[trimmed.len() - kw.len() - 1].is_ascii_whitespace()
            };
            let strip_trim_ci = |needle: &str| {
                let kw_len = needle.len() - 1; // the leading space
                trimmed[..trimmed.len() - kw_len].trim()
            };
            let ascending = !ends_trim_ci(" DESC");
            let column = if ends_trim_ci(" ASC") || ends_trim_ci(" DESC") {
                strip_trim_ci(if ends_trim_ci(" ASC") {
                    " ASC"
                } else {
                    " DESC"
                })
                .to_string()
            } else {
                trimmed.to_string()
            };

            if column.is_empty() {
                None
            } else {
                Some(OrderByClause {
                    column,
                    ascending,
                    nulls_first: if ends_ci(" NULLS FIRST") {
                        true
                    } else if ends_ci(" NULLS LAST") {
                        false
                    } else {
                        !ascending
                    },
                })
            }
        })
        .collect()
}

#[cfg(test)]
mod scanner_tests {
    #[test]
    fn distinct_paren_shapes_are_preserved() {
        use super::strip_distinct_prefix;
        // Balanced whole-operand parens strip; composite shapes keep the
        // text INTACT (the inert check gutted them to 'price), (tax').
        assert_eq!(strip_distinct_prefix("DISTINCT (a)"), Some("a"));
        assert_eq!(strip_distinct_prefix("DISTINCT(a)"), Some("a"));
        assert_eq!(
            strip_distinct_prefix("DISTINCT (price), (tax)"),
            Some("(price), (tax)")
        );
        assert_eq!(strip_distinct_prefix("DISTINCT(a)-(b)"), Some("(a)-(b)"));
        assert_eq!(strip_distinct_prefix("DISTINCT id"), Some("id"));
    }

    use super::{
        AggregateFunction, extract_order_by, extract_select_items, extract_where,
        find_top_level_keyword, parse_aggregate_expr, select_has_distinct,
    };

    #[test]
    fn top_level_scanners_keep_original_utf8_offsets() {
        // U+FB00 uppercases to two ASCII bytes. Building an uppercased copy
        // and indexing it with offsets from the original UTF-8 string shifts
        // every token that follows this literal.
        let sql = "SELECT 'ﬀ' AS label FROM documents";
        assert_eq!(
            find_top_level_keyword(sql, "FROM"),
            sql.find("FROM"),
            "keyword offsets must refer to the original SQL"
        );
        let items = extract_select_items(sql);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].expression, "'ﬀ'");
        assert_eq!(items[0].alias.as_deref(), Some("label"));

        let order = extract_order_by("SELECT label FROM documents ORDER BY 'ﬀ' DESC NULLS LAST");
        assert_eq!(order.len(), 1);
        assert_eq!(order[0].column, "'ﬀ'");
        assert!(!order[0].ascending);
        assert!(!order[0].nulls_first);

        let predicate =
            extract_where("SELECT * FROM documents WHERE ﬀ IS NOT NULL").expect("simple predicate");
        assert_eq!(predicate.2[0].column, "ﬀ");
    }

    #[test]
    fn distinct_keyword_requires_a_token_boundary() {
        let sql = "SELECT Distinctive FROM documents";
        assert!(!select_has_distinct(sql));
        let items = extract_select_items(sql);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].expression, "Distinctive");
    }

    #[test]
    fn a_quote_that_is_not_closed_is_an_error() {
        for value in ["'", "\"", "'a", "'a' 'b"] {
            let sql = format!("SELECT * FROM t WHERE a = {value}");
            assert!(extract_where(&sql).is_err(), "{value}");
        }
    }

    #[test]
    fn select_alias_scanner_accepts_whitespace_classes_only_at_top_level() {
        let items = extract_select_items(
            "SELECT CAST(price AS INT)\tAS\tprice_int, 'kept AS literal'\nAS\nlabel FROM sales",
        );

        assert_eq!(items.len(), 2);
        assert_eq!(items[0].expression, "CAST(price AS INT)");
        assert_eq!(items[0].alias.as_deref(), Some("price_int"));
        assert_eq!(items[1].expression, "'kept AS literal'");
        assert_eq!(items[1].alias.as_deref(), Some("label"));

        let aggregate_items = extract_select_items(
            "SELECT COUNT(DISTINCT(customer_id)) AS unique_customers FROM sales",
        );
        let aggregate = parse_aggregate_expr(&aggregate_items[0])
            .expect("parenthesized distinct operand must parse");
        assert!(matches!(
            aggregate.function,
            AggregateFunction::CountDistinct
        ));
        assert_eq!(aggregate.column.as_deref(), Some("customer_id"));
    }
}

/// The one `SELECT` in `sql`, as the SQL parser reads it: no comment, quote or word in
/// the text can hide a clause.
pub(crate) fn parse_query(sql: &str) -> Result<Query> {
    let mut statements = parse_admitted(sql, &PostgreSqlDialect {}).map_err(|error| {
        InvalidQueryInput(format!(
            "cannot parse statement: {error} (SQLSTATE {})",
            error.sqlstate()
        ))
    })?;
    match (statements.pop(), statements.as_slice()) {
        (Some(Statement::Query(query)), []) => Ok(*query),
        _ => Err(InvalidQueryInput("a federated query is one SELECT".to_string()).into()),
    }
}

/// A source that `FROM` reads: a function by its name in capitals and its place in the
/// text, or a table by its name.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NamedSource {
    Function(String, Location),
    Table(String),
}

/// The place of the byte `offset` of `sql`, as the SQL parser counts lines and columns.
pub(crate) fn location(sql: &str, offset: usize) -> Option<Location> {
    let before = sql.get(..offset)?;
    let line = before.rsplit('\n').next()?;
    Some(Location {
        line: before.matches('\n').count() as u64 + 1,
        column: line.chars().count() as u64 + 1,
    })
}

impl std::fmt::Display for NamedSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Function(name, _) | Self::Table(name)) = self;
        f.write_str(name)
    }
}

fn relations(select: &Select) -> impl Iterator<Item = &TableFactor> {
    select.from.iter().flat_map(|table| {
        let joined = table.joins.iter().map(|join| &join.relation);
        std::iter::once(&table.relation).chain(joined)
    })
}

fn has_lateral(select: &Select) -> bool {
    relations(select)
        .any(|relation| matches!(relation, TableFactor::Function { lateral: true, .. }))
}

/// Whether `FROM` calls a function with `LATERAL`: the plan pairs every row with every row
/// then. Without it the plan joins the sources by their `id`.
pub(crate) fn is_lateral(sql: &str) -> Result<bool> {
    let query = parse_query(sql)?;
    Ok(matches!(query.body.as_ref(), SetExpr::Select(select) if has_lateral(select)))
}

/// What `FROM` reads, and the name before a column if it is one source: its alias, or else
/// the name of a table; none for a function without an alias.
///
/// This is the whole list of what a plan can do. A source is a table or a function, with an
/// alias or none. Sources are joined by `JOIN ... ON a.id = b.id`; or, if one of them has
/// `LATERAL`, by a comma, `CROSS JOIN` or `JOIN ... ON true`. All else is an error, as
/// the plan would leave it out.
fn sources(select: &Select) -> Result<(Vec<NamedSource>, Option<String>)> {
    let refused = |what: &dyn std::fmt::Display| {
        InvalidQueryInput(format!(
            "Unsupported in a federated query: '{what}'; FROM takes tables and source functions, \
             each with an alias or none, joined by JOIN ... ON a.id = b.id, or, with LATERAL, by a \
             comma, CROSS JOIN or JOIN ... ON true"
        ))
    };
    let is_lateral = has_lateral(select);
    if let [_, second, ..] = select.from.as_slice()
        && !is_lateral
    {
        return Err(refused(second).into());
    }
    let mut read = Vec::new();
    let mut names: Vec<Option<String>> = Vec::new();
    for relation in relations(select) {
        let (name, alias, is_function) = match relation {
            TableFactor::Table {
                name,
                alias,
                args,
                version: None,
                with_ordinality: false,
                json_path: None,
                sample: None,
                with_hints,
                partitions,
                index_hints,
            } if with_hints.is_empty() && partitions.is_empty() && index_hints.is_empty() => {
                (name, alias, args.is_some())
            }
            TableFactor::Function {
                name,
                alias,
                with_ordinality: false,
                ..
            } => (name, alias, true),
            other => return Err(refused(other).into()),
        };
        if alias
            .as_ref()
            .is_some_and(|alias| !alias.columns.is_empty())
        {
            return Err(refused(relation).into());
        }
        let own_name = match name.0.last().and_then(|part| part.as_ident()) {
            Some(name) if !is_function => Some(name.value.clone()),
            _ => None,
        };
        let own_name = alias
            .as_ref()
            .map(|alias| alias.name.value.clone())
            .or(own_name);
        let is_own = |name: &String| {
            own_name
                .as_ref()
                .is_some_and(|own| own.eq_ignore_ascii_case(name))
        };
        if names.iter().flatten().any(is_own) {
            return Err(refused(&format!("{relation}, a name given twice")).into());
        }
        names.push(own_name);
        read.push(if is_function {
            NamedSource::Function(name.to_string().to_uppercase(), name.span().start)
        } else {
            let parts = name.0.iter().map(|part| match part.as_ident() {
                Some(part) => part.value.clone(),
                None => part.to_string(),
            });
            NamedSource::Table(parts.collect::<Vec<_>>().join("."))
        });
    }
    let mut end = 0;
    for table in &select.from {
        for join in &table.joins {
            end += 1;
            let is_planned = match &join.join_operator {
                JoinOperator::CrossJoin(JoinConstraint::None) => is_lateral,
                JoinOperator::Join(JoinConstraint::On(on))
                | JoinOperator::Inner(JoinConstraint::On(on)) => match on {
                    Expr::Value(value) => is_lateral && value.value == SqlLiteral::Boolean(true),
                    on => !is_lateral && is_join_by_id(on, &names[..end], &names[end]),
                },
                _ => false,
            };
            if !is_planned || join.global {
                return Err(refused(join).into());
            }
        }
        end += 1;
    }
    let name = match names.as_mut_slice() {
        [name] => name.take(),
        _ => None,
    };
    Ok((read, name))
}

/// `a.id = b.id`, where one is the joined source and the other stands before it.
fn is_join_by_id(on: &Expr, before: &[Option<String>], joined: &Option<String>) -> bool {
    let source = |side: &Expr| match side {
        Expr::CompoundIdentifier(parts) => match parts.as_slice() {
            [source, column] if column.value.eq_ignore_ascii_case("id") => {
                Some(source.value.clone())
            }
            _ => None,
        },
        _ => None,
    };
    let Expr::BinaryOp {
        left,
        op: BinaryOperator::Eq,
        right,
    } = on
    else {
        return false;
    };
    let (Some(left), Some(right)) = (source(left), source(right)) else {
        return false;
    };
    let is = |name: &Option<String>, source: &str| {
        name.as_ref()
            .is_some_and(|name| name.eq_ignore_ascii_case(source))
    };
    let is_before = |source: &str| before.iter().any(|name| is(name, source));
    (is(joined, &left) && is_before(&right)) || (is(joined, &right) && is_before(&left))
}

/// An error for each part of the statement that no one reads. What is read is taken out
/// here, and nothing may be left; so a clause that the SQL parser learns is refused too.
fn check_all_is_read(mut query: Query) -> Result<()> {
    query.order_by = None;
    query.limit_clause = None;
    query.fetch = None;
    if let SetExpr::Select(select) = query.body.as_mut() {
        select.from.clear();
        select.selection = None;
        select.group_by = GroupByExpr::Expressions(vec![], vec![]);
        select.projection = vec![SqlSelectItem::Wildcard(Default::default())];
        if select.distinct == Some(Distinct::Distinct) {
            select.distinct = None;
        }
    }
    let left = query.to_string();
    if left != "SELECT *" {
        return Err(InvalidQueryInput(format!(
            "Unsupported in a federated query: '{left}'; it takes SELECT, FROM, WHERE, GROUP BY, \
             ORDER BY, LIMIT, OFFSET and FETCH"
        ))
        .into());
    }
    Ok(())
}

/// The outer `WHERE`: the sources it is over, and the conditions that `AND` joins; none
/// without a `WHERE`.
/// A condition that is not read is an error: the plan would hold no filter for it,
/// and the answer would hold rows that were not asked for.
pub(crate) fn extract_where(
    sql: &str,
) -> Result<(Vec<NamedSource>, Option<String>, Vec<Predicate>)> {
    let refused = |condition: &dyn std::fmt::Display| {
        let condition = condition.to_string();
        let instead = if condition.contains("<->") {
            "; to limit a distance, filter the score of VECTOR_SEARCH(...)"
        } else {
            ""
        };
        InvalidQueryInput(format!(
            "Unsupported WHERE condition '{condition}'; supported are comparisons of a column \
             with one value, LIKE, IS NULL and IS NOT NULL, joined with AND{instead}"
        ))
    };
    let query = parse_query(sql)?;
    check_all_is_read(query.clone())?;
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Err(InvalidQueryInput("a federated query is one SELECT".to_string()).into());
    };
    let (sources, name) = sources(select)?;
    let Some(expression) = &select.selection else {
        return Ok((sources, name, vec![]));
    };
    let mut predicates = Vec::new();
    let mut open = vec![expression];
    while let Some(expression) = open.pop() {
        match expression {
            Expr::BinaryOp {
                left,
                op: BinaryOperator::And,
                right,
            } => open.extend([right.as_ref(), left.as_ref()]),
            condition => {
                predicates.push(read_predicate(condition).ok_or_else(|| refused(condition))?);
            }
        }
    }
    Ok((sources, name, predicates))
}

/// A comparison of a column with one value; `None` for every other expression.
fn read_predicate(condition: &Expr) -> Option<Predicate> {
    let (column, op, value) = match condition {
        Expr::IsNull(column) => (column, PredicateOp::IsNull, PredicateValue::Null),
        Expr::IsNotNull(column) => (column, PredicateOp::IsNotNull, PredicateValue::Null),
        Expr::Like {
            negated: false,
            any: false,
            expr,
            pattern,
            escape_char: None,
        } => {
            let pattern = read_value(pattern)?;
            // A backslash quotes the next character of a pattern; the matcher has no quoting.
            let is_plain = matches!(&pattern, PredicateValue::String(text) if !text.contains('\\'));
            is_plain.then_some((expr, PredicateOp::Like, pattern))?
        }
        Expr::BinaryOp { left, op, right } => {
            let op = match op {
                BinaryOperator::Eq => PredicateOp::Eq,
                BinaryOperator::NotEq => PredicateOp::Ne,
                BinaryOperator::Lt => PredicateOp::Lt,
                BinaryOperator::LtEq => PredicateOp::Le,
                BinaryOperator::Gt => PredicateOp::Gt,
                BinaryOperator::GtEq => PredicateOp::Ge,
                _ => return None,
            };
            (left, op, read_value(right)?)
        }
        _ => return None,
    };
    Some(Predicate {
        column: read_column(column)?,
        op,
        value,
    })
}

/// `a`, `t.a` or `a.b[0]`. A quoted name that would read as more than a name, such as
/// `"a.b"` or `"a[0]"`, is none.
fn read_column(expression: &Expr) -> Option<String> {
    let name = |part: &Ident| {
        let name = &part.value;
        let is_name =
            !name.is_empty() && !name.contains(['.', '[', ']', '(', ')', '*', '\'', '"', '\\']);
        is_name.then(|| name.clone())
    };
    match expression {
        Expr::Identifier(part) => name(part),
        Expr::CompoundIdentifier(parts) => {
            let parts: Option<Vec<_>> = parts.iter().map(name).collect();
            Some(parts?.join("."))
        }
        Expr::CompoundFieldAccess { root, access_chain } => {
            let mut column = read_column(root)?;
            for access in access_chain {
                match access {
                    AccessExpr::Dot(Expr::Identifier(part)) => {
                        column.push('.');
                        column.push_str(&name(part)?);
                    }
                    AccessExpr::Subscript(Subscript::Index { index }) => match read_value(index)? {
                        PredicateValue::Int(index) if index >= 0 => {
                            column.push_str(&format!("[{index}]"));
                        }
                        _ => return None,
                    },
                    _ => return None,
                }
            }
            Some(column)
        }
        _ => None,
    }
}

/// A text, a number or a truth value. A comparison with NULL is never true, so it is none.
fn read_value(expression: &Expr) -> Option<PredicateValue> {
    let (sign, expression) = match expression {
        Expr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => ("-", expr.as_ref()),
        other => ("", other),
    };
    let Expr::Value(value) = expression else {
        return None;
    };
    match &value.value {
        SqlLiteral::Number(digits, false) => {
            let number = format!("{sign}{digits}");
            if let Ok(number) = number.parse() {
                return Some(PredicateValue::Int(number));
            }
            let number: f64 = number.parse().ok()?;
            number.is_finite().then_some(PredicateValue::Float(number))
        }
        SqlLiteral::SingleQuotedString(text) if sign.is_empty() => {
            Some(PredicateValue::String(text.clone()))
        }
        SqlLiteral::Boolean(truth) if sign.is_empty() => Some(PredicateValue::Bool(*truth)),
        _ => None,
    }
}
