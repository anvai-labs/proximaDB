//! SQL frontend parser: wraps sqlparser-rs and produces the internal AST.

use super::admission::parse_admitted;
use anyhow::{Result, anyhow};
use proximadb_catalog::relational::{RelationalConstraintKind, RelationalConstraintViolation};
use sqlparser::ast::{
    BinaryOperator, ConflictTarget, CreateTableOptions, Cte as SqlCte, Expr as SqlExpr,
    FunctionArg, FunctionArgExpr, GroupByExpr, Join as SqlJoin, JoinConstraint, JoinOperator,
    OnConflictAction, OnInsert, OrderByExpr as SqlOrderByExpr, Query as SqlQuery,
    Select as SqlSelect, SelectItem, SetExpr, SetOperator as SqlSetOperator, SqlOption, Statement,
    TableFactor, TableWithJoins, UnaryOperator, Value, With as SqlWith,
};
use sqlparser::ast::{CreateIndex, DataType, IndexOption};
use sqlparser::dialect::GenericDialect;
use std::collections::HashMap;

// DML types for INSERT/UPDATE/DELETE
use crate::services::dml::{
    ComparisonOperator as DmlComparisonOperator, Condition, DmlStatement, LogicalOperator,
    OnConflictAction as DmlOnConflictAction, OnConflictClause, OnConflictTarget, ReturningItem,
    SqlValueLiteral, WhereClause,
};

use crate::query::table_write_plan::{
    ConflictPolicy, CopyIntoPlan, DistributionMode, LogicalTableRef, ReadSource, SnapshotRef,
    WriteMode,
};

use crate::query::ast::{
    BinaryOp, Cte, Expr, Join, JoinType, Literal, OrderByExpr, ProjectionItem, Query, Select,
    SetOp, TableRef, UnaryOp,
};

/// Validate that a transport request contains exactly one syntactically valid
/// SQL statement without lowering or executing it.
///
/// Network RPCs are deliberately single-statement. Keeping this validation on
/// the shared frontend parser prevents REST/gRPC adapters from growing their
/// own quote/semicolon splitters while still allowing every statement kind the
/// execution authority may handle (SELECT, DDL, DML, EXPLAIN, extensions).
pub fn validate_single_statement(sql: &str) -> Result<()> {
    let statements = parse_admitted(sql, &GenericDialect)?;
    match statements.len() {
        1 => Ok(()),
        0 => Err(anyhow!("No SQL statement found")),
        count => Err(anyhow!(
            "Exactly one SQL statement is required, found {count}"
        )),
    }
}

/// Detect and parse an `EXPLAIN [ANALYZE] <inner>` wrapper.
///
/// Returns `Ok(Some((is_analyze, inner)))` when `query` begins with `EXPLAIN`,
/// where `inner` is the wrapped statement text with the `EXPLAIN ANALYZE` /
/// `EXPLAIN (<options>)` prefix stripped and `is_analyze` says whether the
/// statement must EXECUTE the inner statement. `Ok(None)` when `query` is not
/// an EXPLAIN. `Err` for a malformed EXPLAIN (unterminated or invalid option
/// list, an unparenthesized legacy option, no inner statement).
///
/// This is the ONE EXPLAIN-prefix parser (TD-SPINE-6 round 3): the
/// `QueryFacadeAdapter` SQL authority and pgwire both call it —
/// pgwire's former private copy (a substring `contains("ANALYZE")` check that
/// executed `(ANALYZE off)` writes) was deleted.
pub fn parse_explain_kind(query: &str) -> Result<Option<(bool, &str)>> {
    let trimmed = query.trim();
    let upper = trimmed.to_ascii_uppercase();
    if !upper.starts_with("EXPLAIN") {
        return Ok(None);
    }
    let after_keyword = |text: &str| {
        if text.starts_with(|c: char| c.is_alphanumeric() || c == '_' || c == '$') {
            return Err(anyhow!("expected a complete EXPLAIN keyword"));
        }
        Ok(())
    };
    after_keyword(&trimmed["EXPLAIN".len()..])?;
    let mut rest = trimmed["EXPLAIN".len()..].trim_start();
    let mut is_analyze = false;

    if rest.to_ascii_uppercase().starts_with("ANALYZE") {
        is_analyze = true;
        after_keyword(&rest["ANALYZE".len()..])?;
        rest = rest["ANALYZE".len()..].trim_start();
    } else if rest.starts_with('(') && !parenthesized_explain_query(rest) {
        let mut depth = 0usize;
        let mut close = None;
        for (index, ch) in rest.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        close = Some(index);
                        break;
                    }
                }
                _ => {}
            }
        }
        let close = close.ok_or_else(|| anyhow!("unterminated EXPLAIN option list"))?;
        is_analyze = parse_explain_options(&rest[1..close])?;
        rest = rest[close + 1..].trim_start();
    }

    let rest_upper = rest.to_ascii_uppercase();
    for keyword in ["VERBOSE", "COSTS", "BUFFERS", "TIMING", "SUMMARY"] {
        if rest_upper == keyword || rest_upper.starts_with(&format!("{keyword} ")) {
            return Err(anyhow!(
                "EXPLAIN option '{keyword}' must use parenthesized syntax"
            ));
        }
    }
    if rest.is_empty() {
        return Err(anyhow!("EXPLAIN requires an inner statement"));
    }
    Ok(Some((is_analyze, rest)))
}

// The first parenthesis may start the first operand of a set operation.
// Leave the entire query to the SQL parser, including nested parentheses.
fn parenthesized_explain_query(rest: &str) -> bool {
    let word = rest
        .trim_start_matches(|ch: char| ch == '(' || ch.is_ascii_whitespace())
        .split(|ch: char| !ch.is_alphanumeric() && ch != '_' && ch != '$')
        .next()
        .unwrap_or_default();
    word.eq_ignore_ascii_case("SELECT") || word.eq_ignore_ascii_case("WITH")
}

/// Parse a parenthesized EXPLAIN option list with PostgreSQL's grammar —
/// comma-separated `name [value]` — and return whether `ANALYZE` is enabled
/// (the last occurrence wins, as in PostgreSQL).
///
/// Fail-closed (round 3): an option that is not `name [value]` (e.g.
/// `(VERBOSE ANALYZE)`, a syntax error in PostgreSQL), an unrecognized option
/// name, or a boolean option with a value outside PostgreSQL's boolean
/// spellings is an ERROR — never "execute".
fn parse_explain_options(options: &str) -> Result<bool> {
    let mut analyze = false;
    for raw in options.split(',') {
        let option = raw.trim();
        let mut words = option.split_whitespace();
        let name = words
            .next()
            .ok_or_else(|| anyhow!("empty EXPLAIN option"))?
            .to_ascii_uppercase();
        let value = words.next();
        if let Some(extra) = words.next() {
            return Err(anyhow!(
                "invalid EXPLAIN option \"{option}\": unexpected \"{extra}\""
            ));
        }
        match name.as_str() {
            "ANALYZE" | "VERBOSE" | "COSTS" | "SETTINGS" | "GENERIC_PLAN" | "BUFFERS" | "WAL"
            | "TIMING" | "SUMMARY" | "MEMORY" => {
                let enabled = match value {
                    None => true,
                    Some(value) => parse_explain_boolean(value).ok_or_else(|| {
                        anyhow!("EXPLAIN option {name} requires a Boolean value, got \"{value}\"")
                    })?,
                };
                if name == "ANALYZE" {
                    analyze = enabled;
                }
            }
            "FORMAT" | "SERIALIZE" => {
                let value =
                    value.ok_or_else(|| anyhow!("EXPLAIN option {name} requires a value"))?;
                let value = unquote_explain_value(value).to_ascii_uppercase();
                if !matches!(
                    (name.as_str(), value.as_str()),
                    ("FORMAT", "TEXT" | "XML" | "JSON" | "YAML")
                        | ("SERIALIZE", "NONE" | "TEXT" | "BINARY")
                ) {
                    return Err(anyhow!("invalid value for EXPLAIN option {name}"));
                }
            }
            other => return Err(anyhow!("unrecognized EXPLAIN option \"{other}\"")),
        }
    }
    Ok(analyze)
}

fn unquote_explain_value(value: &str) -> &str {
    value
        .strip_prefix('\'')
        .and_then(|v| v.strip_suffix('\''))
        .or_else(|| value.strip_prefix('"').and_then(|v| v.strip_suffix('"')))
        .unwrap_or(value)
}

/// PostgreSQL's Boolean spellings (quoted or unquoted, case-insensitive).
fn parse_explain_boolean(value: &str) -> Option<bool> {
    match unquote_explain_value(value).to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" | "y" | "t" => Some(true),
        "off" | "false" | "0" | "no" | "n" | "f" => Some(false),
        _ => None,
    }
}

/// Best-effort output-column label for a single SELECT projection item: the
/// explicit alias when present, else the trailing identifier of the expression
/// (`a.attname` → `attname`), else the raw expression text. Used to mirror the
/// client's expected result shape for catalog introspection.
fn projection_label(item: &SelectItem) -> String {
    match item {
        SelectItem::ExprWithAlias { alias, .. } => alias.value.clone(),
        SelectItem::UnnamedExpr(expr) => {
            let text = expr.to_string();
            text.rsplit_once('.')
                .map(|(_, last)| last.trim().to_string())
                .unwrap_or(text)
        }
        SelectItem::Wildcard(_) => "*".to_string(),
        _ => item.to_string(),
    }
}

/// Parse a single SELECT's projection list and return the output-column labels
/// the client expects (explicit alias, else a label derived from the
/// expression). Returns `None` for anything that isn't a single SELECT, for any
/// projection containing a wildcard (whose width we cannot determine from our
/// side), or on parse failure — callers fall back to substring-based dispatch
/// and the width-safety net. This lets catalog introspection answer psql-style
/// queries (`SELECT ... AS "Name" ... FROM pg_catalog.pg_class ...`) with a
/// result whose columns match the client's SELECT list by construction.
pub fn parse_select_aliases(sql: &str) -> Option<Vec<String>> {
    let statements = parse_admitted(sql, &GenericDialect).ok()?;
    let [statement] = statements.as_slice() else {
        return None;
    };
    let Statement::Query(query) = statement else {
        return None;
    };
    let SetExpr::Select(select) = &*query.body else {
        return None;
    };
    if select
        .projection
        .iter()
        .any(|item| matches!(item, SelectItem::Wildcard(_)))
    {
        return None;
    }
    Some(select.projection.iter().map(projection_label).collect())
}

/// SQL frontend parser that converts SQL text into internal AST nodes
pub struct SqlFrontendParser {
    dialect: GenericDialect,
}

/// The float type a `CAST` names, as the width its text is read at.
#[derive(Clone, Copy)]
enum FloatWidth {
    Real,
    Double,
}

impl FloatWidth {
    fn of(data_type: &sqlparser::ast::DataType) -> Option<Self> {
        use sqlparser::ast::DataType;
        match data_type {
            DataType::Float4 | DataType::Float32 | DataType::Real => Some(Self::Real),
            DataType::Float8
            | DataType::Float64
            | DataType::Double(_)
            | DataType::DoublePrecision => Some(Self::Double),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExactPredicateCast {
    Numeric,
    SmallInt,
    Integer,
    BigInt,
    /// `CAST(… AS REAL)`; the token is kept exact, as for NUMERIC.
    Real,
    /// `CAST(… AS DOUBLE PRECISION)` — how Bind writes a float8-typed
    /// parameter into a WHERE.
    Double,
}

impl ExactPredicateCast {
    pub(crate) fn from_expr(expression: &SqlExpr) -> Option<Self> {
        use sqlparser::ast::CastKind;

        let SqlExpr::Cast {
            kind: CastKind::Cast | CastKind::DoubleColon,
            data_type,
            format: None,
            ..
        } = expression
        else {
            return None;
        };
        Self::from_type(data_type)
    }

    fn from_type(data_type: &sqlparser::ast::DataType) -> Option<Self> {
        use sqlparser::ast::{DataType, ExactNumberInfo};

        match data_type {
            DataType::Numeric(ExactNumberInfo::None) | DataType::Decimal(ExactNumberInfo::None) => {
                Some(Self::Numeric)
            }
            DataType::Int2(None) | DataType::SmallInt(None) => Some(Self::SmallInt),
            DataType::Int4(None) | DataType::Int(None) | DataType::Integer(None) => {
                Some(Self::Integer)
            }
            DataType::Int8(None) | DataType::BigInt(None) => Some(Self::BigInt),
            // The float spellings are [`FloatWidth`]'s to know.
            DataType::Float4
            | DataType::Float32
            | DataType::Real
            | DataType::Float8
            | DataType::Float64
            | DataType::Double(_)
            | DataType::DoublePrecision => match FloatWidth::of(data_type) {
                Some(FloatWidth::Real) => Some(Self::Real),
                Some(FloatWidth::Double) => Some(Self::Double),
                None => None,
            },
            _ => None,
        }
    }
}

impl SqlFrontendParser {
    /// Create a new SQL frontend parser.
    pub fn new() -> Self {
        Self {
            dialect: GenericDialect {},
        }
    }

    /// Parse SQL text into the internal AST.
    pub fn parse(&self, sql: &str) -> Result<Query> {
        // Parse SQL using sqlparser-rs
        let statements = parse_admitted(sql, &self.dialect)?;

        if statements.is_empty() {
            return Err(anyhow!("No SQL statements found"));
        }

        if statements.len() > 1 {
            return Err(anyhow!(
                "Multiple statements not supported, found {}",
                statements.len()
            ));
        }

        // Convert the first statement to internal AST
        let statement = &statements[0];
        self.convert_statement(statement)
    }

    fn convert_statement(&self, statement: &Statement) -> Result<Query> {
        match statement {
            Statement::Query(query) => self.convert_query(query),
            Statement::Insert { .. } => Err(anyhow!(
                "INSERT statements are parsed but not yet executed. Use REST/gRPC API for insertions."
            )),
            Statement::Update { .. } => Err(anyhow!(
                "UPDATE statements are parsed but not yet executed. Use REST/gRPC API for updates."
            )),
            Statement::Delete { .. } => Err(anyhow!(
                "DELETE statements are parsed but not yet executed. Use REST/gRPC API for deletions."
            )),
            _ => Err(anyhow!(
                "Only SELECT queries are currently supported. For DML operations (INSERT/UPDATE/DELETE), use REST/gRPC API."
            )),
        }
    }

    fn convert_query(&self, query: &SqlQuery) -> Result<Query> {
        // Handle WITH (CTE)
        if let Some(with) = &query.with {
            let ctes = self.convert_with(with)?;
            let inner = self.convert_query_no_with(query)?; // convert body
            return Ok(Query::With {
                ctes,
                query: Box::new(inner),
            });
        }
        self.convert_query_no_with(query)
    }

    /// Convert query without handling WITH (handled by caller)
    fn convert_query_no_with(&self, query: &SqlQuery) -> Result<Query> {
        match &*query.body {
            SetExpr::Select(select) => Ok(Query::Select(self.convert_select(select, query)?)),
            SetExpr::SetOperation {
                left,
                op,
                right,
                set_quantifier,
            } => {
                let (set_op, all) = match op {
                    SqlSetOperator::Union => (
                        SetOp::Union,
                        matches!(set_quantifier, sqlparser::ast::SetQuantifier::All),
                    ),
                    SqlSetOperator::Intersect => (
                        SetOp::Intersect,
                        matches!(set_quantifier, sqlparser::ast::SetQuantifier::All),
                    ),
                    SqlSetOperator::Except | SqlSetOperator::Minus => (
                        SetOp::Except,
                        matches!(set_quantifier, sqlparser::ast::SetQuantifier::All),
                    ),
                };
                let left_q = self.convert_setexpr(left)?;
                let right_q = self.convert_setexpr(right)?;
                Ok(Query::Set {
                    left: Box::new(left_q),
                    op: set_op,
                    all,
                    right: Box::new(right_q),
                })
            }
            other => Err(anyhow!("Unsupported query body: {:?}", other)),
        }
    }

    fn convert_setexpr(&self, expr: &SetExpr) -> Result<Query> {
        match expr {
            SetExpr::Select(sel) => {
                // Minimal wrapper Query for nested select
                Ok(Query::Select(self.convert_select(
                    sel,
                    &SqlQuery {
                        with: None,
                        body: Box::new(SetExpr::Select(sel.clone())),
                        order_by: None,
                        limit_clause: None,
                        fetch: None,
                        locks: vec![],
                        for_clause: None,
                        settings: None,
                        format_clause: None,
                        pipe_operators: vec![],
                    },
                )?))
            }
            SetExpr::SetOperation {
                left,
                op,
                right,
                set_quantifier,
            } => {
                let (set_op, all) = match op {
                    SqlSetOperator::Union => (
                        SetOp::Union,
                        matches!(set_quantifier, sqlparser::ast::SetQuantifier::All),
                    ),
                    SqlSetOperator::Intersect => (
                        SetOp::Intersect,
                        matches!(set_quantifier, sqlparser::ast::SetQuantifier::All),
                    ),
                    SqlSetOperator::Except | SqlSetOperator::Minus => (
                        SetOp::Except,
                        matches!(set_quantifier, sqlparser::ast::SetQuantifier::All),
                    ),
                };
                let left_q = self.convert_setexpr(left)?;
                let right_q = self.convert_setexpr(right)?;
                Ok(Query::Set {
                    left: Box::new(left_q),
                    op: set_op,
                    all,
                    right: Box::new(right_q),
                })
            }
            _ => Err(anyhow!("Unsupported set expression: {:?}", expr)),
        }
    }

    fn convert_with(&self, with: &SqlWith) -> Result<Vec<Cte>> {
        let mut ctes = Vec::new();
        for SqlCte { alias, query, .. } in &with.cte_tables {
            let name = alias.name.value.clone();
            let q = self.convert_query(query)?;
            ctes.push(Cte {
                name,
                query: Box::new(q),
            });
        }
        Ok(ctes)
    }

    fn convert_select(&self, select: &SqlSelect, query: &SqlQuery) -> Result<Select> {
        // Convert projection
        let projection = select
            .projection
            .iter()
            .map(|item| self.convert_select_item_with_alias(item))
            .collect::<Result<Vec<ProjectionItem>>>()?;

        // Convert FROM clause
        let from = select
            .from
            .iter()
            .map(|table_with_joins| self.convert_table_with_joins(table_with_joins))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();

        // Convert JOINs (handled in convert_table_with_joins)
        let joins = select
            .from
            .iter()
            .flat_map(|table_with_joins| &table_with_joins.joins)
            .map(|join| self.convert_join(join))
            .collect::<Result<Vec<_>>>()?;

        // Convert WHERE clause
        let selection = select
            .selection
            .as_ref()
            .map(|expr| self.convert_expr(expr))
            .transpose()?;

        // Convert GROUP BY
        let group_by = match &select.group_by {
            sqlparser::ast::GroupByExpr::All(_) => vec![], // Handle GROUP BY ALL (PostgreSQL extension)
            sqlparser::ast::GroupByExpr::Expressions(exprs, _modifiers) => exprs
                .iter()
                .map(|expr| self.convert_expr(expr))
                .collect::<Result<Vec<_>>>()?,
        };

        // Convert HAVING
        let having = select
            .having
            .as_ref()
            .map(|expr| self.convert_expr(expr))
            .transpose()?;

        // Convert ORDER BY
        let order_by = if let Some(order_by_clause) = &query.order_by {
            match &order_by_clause.kind {
                sqlparser::ast::OrderByKind::Expressions(exprs) => exprs
                    .iter()
                    .map(|order_expr| self.convert_order_by_expr(order_expr))
                    .collect::<Result<Vec<_>>>()?,
                sqlparser::ast::OrderByKind::All(_) => vec![],
            }
        } else {
            vec![]
        };

        // Convert LIMIT and OFFSET (sqlparser 0.59 uses LimitClause enum)
        let (limit, offset) = if let Some(lc) = &query.limit_clause {
            match lc {
                sqlparser::ast::LimitClause::LimitOffset {
                    limit: lim,
                    offset: off,
                    ..
                } => {
                    let limit_val = lim.as_ref().and_then(|expr| {
                        if let SqlExpr::Value(value_with_span) = expr
                            && let Value::Number(n, _) = &value_with_span.value
                        {
                            return n.parse::<u64>().ok();
                        }
                        None
                    });
                    let offset_val = off.as_ref().and_then(|off_expr| {
                        if let SqlExpr::Value(value_with_span) = &off_expr.value
                            && let Value::Number(n, _) = &value_with_span.value
                        {
                            return n.parse::<u64>().ok();
                        }
                        None
                    });
                    (limit_val, offset_val)
                }
                sqlparser::ast::LimitClause::OffsetCommaLimit {
                    offset: off,
                    limit: lim,
                } => {
                    let limit_val = if let SqlExpr::Value(value_with_span) = lim {
                        if let Value::Number(n, _) = &value_with_span.value {
                            n.parse::<u64>().ok()
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let offset_val = if let SqlExpr::Value(value_with_span) = off {
                        if let Value::Number(n, _) = &value_with_span.value {
                            n.parse::<u64>().ok()
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (limit_val, offset_val)
                }
            }
        } else {
            (None, None)
        };

        Ok(Select {
            projection,
            from,
            joins,
            selection,
            group_by,
            having,
            order_by,
            limit,
            offset,
        })
    }

    fn convert_select_item_with_alias(&self, item: &SelectItem) -> Result<ProjectionItem> {
        match item {
            SelectItem::UnnamedExpr(expr) => Ok(ProjectionItem {
                expr: self.convert_expr(expr)?,
                alias: None,
            }),
            SelectItem::ExprWithAlias { expr, alias } => Ok(ProjectionItem {
                expr: self.convert_expr(expr)?,
                alias: Some(alias.value.clone()),
            }),
            SelectItem::Wildcard(_) => Ok(ProjectionItem {
                expr: Expr::Identifier("*".to_string()),
                alias: None,
            }),
            _ => Err(anyhow!("Unsupported select item: {:?}", item)),
        }
    }

    fn convert_table_with_joins(&self, table_with_joins: &TableWithJoins) -> Result<Vec<TableRef>> {
        let tables = vec![self.convert_table_factor(&table_with_joins.relation)?];

        // Note: Joins are handled separately in convert_select
        // This just returns the main table references

        Ok(tables)
    }

    fn convert_table_factor(&self, table_factor: &TableFactor) -> Result<TableRef> {
        match table_factor {
            TableFactor::Table { name, alias, .. } => {
                let table_name = name.to_string();
                let alias_name = alias.as_ref().map(|a| a.name.value.clone());

                Ok(TableRef {
                    name: Some(table_name),
                    subquery: None,
                    alias: alias_name,
                })
            }
            TableFactor::Derived {
                subquery, alias, ..
            } => {
                let converted_subquery = self.convert_query(subquery)?;
                let alias_name = alias.as_ref().map(|a| a.name.value.clone());

                Ok(TableRef {
                    name: None,
                    subquery: Some(Box::new(converted_subquery)),
                    alias: alias_name,
                })
            }
            _ => Err(anyhow!("Unsupported table factor: {:?}", table_factor)),
        }
    }

    fn convert_join(&self, join: &SqlJoin) -> Result<Join> {
        let kind = match &join.join_operator {
            JoinOperator::Join(_) => JoinType::Inner, // Default JOIN is treated as INNER
            JoinOperator::Inner(_) => JoinType::Inner,
            JoinOperator::Left(_) | JoinOperator::LeftOuter(_) => JoinType::LeftOuter,
            JoinOperator::Right(_) | JoinOperator::RightOuter(_) => JoinType::RightOuter,
            JoinOperator::FullOuter(_) => JoinType::FullOuter,
            JoinOperator::CrossJoin(_) => JoinType::Cross,
            _ => return Err(anyhow!("Unsupported join type: {:?}", join.join_operator)),
        };

        let right = self.convert_table_factor(&join.relation)?;

        let on = match &join.join_operator {
            JoinOperator::Join(constraint)
            | JoinOperator::Inner(constraint)
            | JoinOperator::Left(constraint)
            | JoinOperator::LeftOuter(constraint)
            | JoinOperator::Right(constraint)
            | JoinOperator::RightOuter(constraint)
            | JoinOperator::FullOuter(constraint) => match constraint {
                JoinConstraint::On(expr) => Some(self.convert_expr(expr)?),
                JoinConstraint::Using(_) => return Err(anyhow!("USING clause not supported")),
                JoinConstraint::Natural => None,
                JoinConstraint::None => None,
            },
            JoinOperator::CrossJoin(_) => None, // Cross join has no ON condition
            _ => None,
        };

        Ok(Join {
            join_type: kind,
            right_table: right,
            on_condition: on,
        })
    }

    fn convert_expr(&self, expr: &SqlExpr) -> Result<Expr> {
        match expr {
            SqlExpr::Identifier(ident) => Ok(Expr::Identifier(ident.value.clone())),

            SqlExpr::Value(value_with_span) => match &value_with_span.value {
                Value::Placeholder(ph) => Ok(Expr::Param(ph.clone())),
                _ => Ok(Expr::Literal(self.convert_value(&value_with_span.value)?)),
            },

            SqlExpr::BinaryOp { left, op, right } => {
                let left_expr = Box::new(self.convert_expr(left)?);
                let right_expr = Box::new(self.convert_expr(right)?);
                let binary_op = self.convert_binary_op(op)?;

                Ok(Expr::Binary {
                    left: left_expr,
                    op: binary_op,
                    right: right_expr,
                })
            }

            SqlExpr::UnaryOp { op, expr } => {
                let converted_expr = Box::new(self.convert_expr(expr)?);
                let unary_op = self.convert_unary_op(op)?;

                Ok(Expr::Unary {
                    op: unary_op,
                    expr: converted_expr,
                })
            }

            SqlExpr::Function(func) => {
                let name = func.name.to_string();
                // `Expr::AggCall` has no place for a FILTER clause; refuse it
                // rather than aggregate over every row.
                if func.filter.is_some() {
                    return Err(anyhow!(
                        "aggregate FILTER clause is not supported here: {name}"
                    ));
                }
                // In sqlparser 0.59, args is FunctionArguments enum
                let arg_list = match &func.args {
                    sqlparser::ast::FunctionArguments::List(func_arg_list) => &func_arg_list.args,
                    _ => return Err(anyhow!("Unsupported function argument type")),
                };
                let args = arg_list
                    .iter()
                    .map(|arg| self.convert_function_arg(arg))
                    .collect::<Result<Vec<_>>>()?;

                // Check if it's an aggregate function
                if self.is_aggregate_function(&name) {
                    Ok(Expr::AggCall { name, args })
                } else {
                    // Normalize function name for SKS detection
                    let upper = name.to_uppercase();
                    match upper.as_str() {
                        "SIMILAR" => {
                            // Expected: SIMILAR(field, query, metric?, threshold?)
                            if args.len() < 2 {
                                return Err(anyhow!(
                                    "SIMILAR(field, query, metric?, threshold?) requires at least 2 arguments"
                                ));
                            }

                            // Validate field identifier
                            let field = match &args[0] {
                                Expr::Identifier(s) => s.clone(),
                                Expr::FuncCall { .. } | Expr::AggCall { .. } => {
                                    return Err(anyhow!(
                                        "SIMILAR: first argument must be a column identifier (e.g., embedding)"
                                    ));
                                }
                                _ => {
                                    return Err(anyhow!(
                                        "SIMILAR: unsupported first argument; expected identifier (e.g., embedding)"
                                    ));
                                }
                            };

                            // Validate query expression is present (allow literal/param/identifier)
                            let query_expr = Box::new(args[1].clone());
                            if matches!(args[1], Expr::Literal(Literal::Null)) {
                                return Err(anyhow!("SIMILAR: query argument cannot be NULL"));
                            }

                            // Optional metric validation
                            let metric = if args.len() >= 3 {
                                match &args[2] {
                                    Expr::Literal(Literal::String(s)) => {
                                        let m = s.to_lowercase();
                                        match m.as_str() {
                                            "cosine" | "dot" | "euclidean" => Some(m),
                                            _ => {
                                                return Err(anyhow!(
                                                    "SIMILAR: unsupported metric '{}'. Use 'cosine', 'dot', or 'euclidean'",
                                                    s
                                                ));
                                            }
                                        }
                                    }
                                    _ => {
                                        return Err(anyhow!(
                                            "SIMILAR: metric must be a string literal (e.g., 'cosine')"
                                        ));
                                    }
                                }
                            } else {
                                None
                            };

                            // Optional threshold validation
                            let threshold = if args.len() >= 4 {
                                match &args[3] {
                                    Expr::Literal(Literal::Number(n)) => {
                                        if n < &0.0 {
                                            return Err(anyhow!("SIMILAR: threshold must be ≥ 0"));
                                        }
                                        Some(*n)
                                    }
                                    _ => {
                                        return Err(anyhow!(
                                            "SIMILAR: threshold must be numeric (e.g., 0.75)"
                                        ));
                                    }
                                }
                            } else {
                                None
                            };

                            // Extra arguments guard
                            if args.len() > 4 {
                                return Err(anyhow!(
                                    "SIMILAR: too many arguments; expected up to 4"
                                ));
                            }

                            Ok(Expr::SksSimilar {
                                field,
                                query: query_expr,
                                metric,
                                threshold,
                            })
                        }
                        "FOLLOW" => {
                            // Expected: FOLLOW(start, edge_type, max_depth)
                            if args.len() != 3 {
                                return Err(anyhow!(
                                    "FOLLOW(start, edge, max_depth) requires exactly 3 arguments"
                                ));
                            }

                            // start node id (string or identifier)
                            let start = match &args[0] {
                                Expr::Literal(Literal::String(_)) | Expr::Identifier(_) => {
                                    Box::new(args[0].clone())
                                }
                                _ => {
                                    return Err(anyhow!(
                                        "FOLLOW: start must be an identifier or string literal (node id)"
                                    ));
                                }
                            };

                            // edge type (string or identifier)
                            let edge = match &args[1] {
                                Expr::Literal(Literal::String(s)) => s.clone(),
                                Expr::Identifier(s) => s.clone(),
                                _ => {
                                    return Err(anyhow!(
                                        "FOLLOW: edge must be a string literal or identifier (edge type)"
                                    ));
                                }
                            };

                            // depth must be positive integer
                            let max_depth = match &args[2] {
                                Expr::Literal(Literal::Number(n)) => {
                                    if n < &1.0 {
                                        return Err(anyhow!("FOLLOW: max_depth must be ≥ 1"));
                                    }
                                    *n as u32
                                }
                                _ => {
                                    return Err(anyhow!(
                                        "FOLLOW: max_depth must be a number (e.g., 2)"
                                    ));
                                }
                            };

                            Ok(Expr::SksFollow {
                                start,
                                edge,
                                max_depth,
                            })
                        }
                        "GEO_DISTANCE" => {
                            // GEO_DISTANCE(lat1, lon1, lat2, lon2) returns distance in km
                            if args.len() != 4 {
                                return Err(anyhow!(
                                    "GEO_DISTANCE(lat1, lon1, lat2, lon2) requires exactly 4 arguments"
                                ));
                            }
                            Ok(Expr::GeoDistance {
                                lat1: Box::new(args[0].clone()),
                                lon1: Box::new(args[1].clone()),
                                lat2: Box::new(args[2].clone()),
                                lon2: Box::new(args[3].clone()),
                            })
                        }
                        "GEO_WITHIN_DISTANCE" | "GEO_NEAR" => {
                            // GEO_WITHIN_DISTANCE(lat, lon, center_lat, center_lon, radius, unit?)
                            if args.len() < 5 || args.len() > 6 {
                                return Err(anyhow!(
                                    "GEO_WITHIN_DISTANCE(lat, lon, center_lat, center_lon, radius, unit?) requires 5-6 arguments"
                                ));
                            }
                            let unit = if args.len() == 6 {
                                match &args[5] {
                                    Expr::Literal(Literal::String(s)) => {
                                        let u = s.to_lowercase();
                                        match u.as_str() {
                                            "km" | "kilometers" => Some("km".to_string()),
                                            "mi" | "miles" => Some("mi".to_string()),
                                            "m" | "meters" => Some("m".to_string()),
                                            _ => {
                                                return Err(anyhow!(
                                                    "GEO_WITHIN_DISTANCE: unit must be 'km', 'mi', or 'm'"
                                                ));
                                            }
                                        }
                                    }
                                    _ => {
                                        return Err(anyhow!(
                                            "GEO_WITHIN_DISTANCE: unit must be a string literal"
                                        ));
                                    }
                                }
                            } else {
                                Some("km".to_string()) // Default to km
                            };
                            Ok(Expr::GeoWithinDistance {
                                lat: Box::new(args[0].clone()),
                                lon: Box::new(args[1].clone()),
                                center_lat: Box::new(args[2].clone()),
                                center_lon: Box::new(args[3].clone()),
                                radius: Box::new(args[4].clone()),
                                unit,
                            })
                        }
                        "GEO_WITHIN_BOX" | "GEO_BBOX" => {
                            // GEO_WITHIN_BOX(lat, lon, sw_lat, sw_lon, ne_lat, ne_lon)
                            if args.len() != 6 {
                                return Err(anyhow!(
                                    "GEO_WITHIN_BOX(lat, lon, sw_lat, sw_lon, ne_lat, ne_lon) requires exactly 6 arguments"
                                ));
                            }
                            Ok(Expr::GeoWithinBox {
                                lat: Box::new(args[0].clone()),
                                lon: Box::new(args[1].clone()),
                                sw_lat: Box::new(args[2].clone()),
                                sw_lon: Box::new(args[3].clone()),
                                ne_lat: Box::new(args[4].clone()),
                                ne_lon: Box::new(args[5].clone()),
                            })
                        }
                        "GEO_POINT" => {
                            // GEO_POINT(lat, lon) creates a geo point
                            if args.len() != 2 {
                                return Err(anyhow!(
                                    "GEO_POINT(lat, lon) requires exactly 2 arguments"
                                ));
                            }
                            Ok(Expr::GeoPoint {
                                lat: Box::new(args[0].clone()),
                                lon: Box::new(args[1].clone()),
                            })
                        }
                        _ => Ok(Expr::FuncCall { name, args }),
                    }
                }
            }

            SqlExpr::CompoundIdentifier(idents) => {
                let combined = idents
                    .iter()
                    .map(|i| i.value.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                Ok(Expr::Identifier(combined))
            }

            SqlExpr::Case {
                operand,
                conditions,
                else_result,
                case_token: _,
                end_token: _,
            } => {
                // Convert CASE expression
                let lowered_operand = if let Some(op) = operand {
                    Some(Box::new(self.convert_expr(op)?))
                } else {
                    None
                };

                let mut lowered_conditions = Vec::new();
                // In sqlparser 0.59, conditions is Vec<CaseWhen>
                for case_when in conditions {
                    let when_expr = self.convert_expr(&case_when.condition)?;
                    let then_expr = self.convert_expr(&case_when.result)?;
                    lowered_conditions.push((when_expr, then_expr));
                }

                let lowered_else_expr = if let Some(el) = else_result {
                    Some(Box::new(self.convert_expr(el)?))
                } else {
                    None
                };

                Ok(Expr::Case {
                    operand: lowered_operand,
                    conditions: lowered_conditions,
                    else_expr: lowered_else_expr,
                })
            }

            SqlExpr::Subquery(subquery) => {
                // Convert subquery expression
                let converted_subquery = self.convert_query(subquery)?;
                Ok(Expr::Subquery(Box::new(converted_subquery)))
            }

            SqlExpr::InSubquery {
                expr,
                subquery,
                negated,
            } => {
                // Convert IN (SELECT ...) expression as a binary operation
                let left_expr = Box::new(self.convert_expr(expr)?);
                let subquery_expr =
                    Box::new(Expr::Subquery(Box::new(self.convert_query(subquery)?)));

                // Create a binary expression with IN operator
                Ok(Expr::Binary {
                    left: left_expr,
                    op: if *negated {
                        BinaryOp::NotIn
                    } else {
                        BinaryOp::In
                    },
                    right: subquery_expr,
                })
            }

            SqlExpr::Array(sqlparser::ast::Array { elem, named }) => {
                // Convert array literal [0.1, 0.2, ...] to Expr::Array
                let converted_elements: Result<Vec<Expr>> =
                    elem.iter().map(|e| self.convert_expr(e)).collect();

                Ok(Expr::Array {
                    elem: converted_elements?,
                    named: *named,
                })
            }

            // EXISTS (SELECT ...) / NOT EXISTS (SELECT ...)
            SqlExpr::Exists { subquery, negated } => {
                let converted_subquery = self.convert_query(subquery)?;
                Ok(Expr::Exists {
                    subquery: Box::new(converted_subquery),
                    negated: *negated,
                })
            }

            // expr LIKE pattern / expr NOT LIKE pattern
            SqlExpr::Like {
                negated,
                expr,
                pattern,
                ..
            } => {
                let left_expr = Box::new(self.convert_expr(expr)?);
                let right_expr = Box::new(self.convert_expr(pattern)?);
                Ok(Expr::Binary {
                    left: left_expr,
                    op: if *negated {
                        BinaryOp::NotLike
                    } else {
                        BinaryOp::Like
                    },
                    right: right_expr,
                })
            }

            // Case-insensitive LIKE (ILIKE) - treat as regular LIKE for now
            SqlExpr::ILike {
                negated,
                expr,
                pattern,
                ..
            } => {
                let left_expr = Box::new(self.convert_expr(expr)?);
                let right_expr = Box::new(self.convert_expr(pattern)?);
                Ok(Expr::Binary {
                    left: left_expr,
                    op: if *negated {
                        BinaryOp::NotLike
                    } else {
                        BinaryOp::Like
                    },
                    right: right_expr,
                })
            }

            // expr BETWEEN low AND high
            SqlExpr::Between {
                expr,
                negated,
                low,
                high,
            } => {
                let converted_expr = Box::new(self.convert_expr(expr)?);
                let converted_low = Box::new(self.convert_expr(low)?);
                let converted_high = Box::new(self.convert_expr(high)?);
                Ok(Expr::Between {
                    expr: converted_expr,
                    low: converted_low,
                    high: converted_high,
                    negated: *negated,
                })
            }

            // expr IS NULL
            SqlExpr::IsNull(expr) => {
                let converted_expr = Box::new(self.convert_expr(expr)?);
                Ok(Expr::IsNull {
                    expr: converted_expr,
                    negated: false,
                })
            }

            // expr IS NOT NULL
            SqlExpr::IsNotNull(expr) => {
                let converted_expr = Box::new(self.convert_expr(expr)?);
                Ok(Expr::IsNull {
                    expr: converted_expr,
                    negated: true,
                })
            }

            // expr IN (val1, val2, ...)
            SqlExpr::InList {
                expr,
                list,
                negated,
            } => {
                let converted_expr = Box::new(self.convert_expr(expr)?);
                let converted_list: Result<Vec<Expr>> =
                    list.iter().map(|e| self.convert_expr(e)).collect();
                Ok(Expr::InList {
                    expr: converted_expr,
                    list: converted_list?,
                    negated: *negated,
                })
            }

            // Parenthesized expression (nested)
            SqlExpr::Nested(inner) => self.convert_expr(inner),

            _ => Err(anyhow!("Unsupported expression: {:?}", expr)),
        }
    }

    fn convert_value(&self, value: &Value) -> Result<Literal> {
        match value {
            Value::Number(n, _) => {
                // Try to parse as integer first, then as float
                if let Ok(int_val) = n.parse::<i64>() {
                    Ok(Literal::Number(int_val as f64))
                } else if let Ok(float_val) = n.parse::<f64>() {
                    Ok(Literal::Number(float_val))
                } else {
                    Err(anyhow!("Invalid number: {}", n))
                }
            }
            Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => {
                Ok(Literal::String(s.clone()))
            }
            Value::Boolean(b) => Ok(Literal::Bool(*b)),
            Value::Null => Ok(Literal::Null),
            _ => Err(anyhow!("Unsupported literal value: {:?}", value)),
        }
    }

    fn convert_binary_op(&self, op: &BinaryOperator) -> Result<BinaryOp> {
        match op {
            BinaryOperator::Eq => Ok(BinaryOp::Eq),
            BinaryOperator::NotEq => Ok(BinaryOp::Ne),
            BinaryOperator::Lt => Ok(BinaryOp::Lt),
            BinaryOperator::LtEq => Ok(BinaryOp::Le),
            BinaryOperator::Gt => Ok(BinaryOp::Gt),
            BinaryOperator::GtEq => Ok(BinaryOp::Ge),
            BinaryOperator::And => Ok(BinaryOp::And),
            BinaryOperator::Or => Ok(BinaryOp::Or),
            BinaryOperator::Plus => Ok(BinaryOp::Add),
            BinaryOperator::Minus => Ok(BinaryOp::Sub),
            BinaryOperator::Multiply => Ok(BinaryOp::Mul),
            BinaryOperator::Divide => Ok(BinaryOp::Div),
            BinaryOperator::Modulo => Ok(BinaryOp::Mod),
            _ => Err(anyhow!("Unsupported binary operator: {:?}", op)),
        }
    }

    fn convert_unary_op(&self, op: &UnaryOperator) -> Result<UnaryOp> {
        match op {
            UnaryOperator::Not => Ok(UnaryOp::Not),
            UnaryOperator::Minus => Ok(UnaryOp::Neg),
            _ => Err(anyhow!("Unsupported unary operator: {:?}", op)),
        }
    }

    fn convert_function_arg(&self, arg: &FunctionArg) -> Result<Expr> {
        match arg {
            FunctionArg::Named { .. } => Err(anyhow!("Named function arguments not supported")),
            FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => self.convert_expr(expr),
            FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => {
                Ok(Expr::Identifier("*".to_string()))
            }
            _ => Err(anyhow!("Unsupported function argument: {:?}", arg)),
        }
    }

    fn convert_order_by_expr(&self, order_expr: &SqlOrderByExpr) -> Result<OrderByExpr> {
        let expr = self.convert_expr(&order_expr.expr)?;
        let asc = match &order_expr.options.sort {
            None | Some(sqlparser::ast::OrderBySort::Asc) => true,
            Some(sqlparser::ast::OrderBySort::Desc) => false,
            Some(sqlparser::ast::OrderBySort::Using(_)) => {
                return Err(anyhow!("ORDER BY USING is unsupported"));
            }
        };

        Ok(OrderByExpr { expr, asc })
    }

    fn is_aggregate_function(&self, name: &str) -> bool {
        matches!(
            name.to_lowercase().as_str(),
            "count" | "sum" | "avg" | "min" | "max" | "stddev" | "variance"
        )
    }

    // ========================
    // DML Statement Parsing
    // ========================

    /// Parse SQL text and return a DML statement if it's INSERT/UPDATE/DELETE
    pub fn parse_dml(&self, sql: &str) -> Result<Option<DmlStatement>> {
        let statements = parse_admitted(sql, &self.dialect)?;

        if statements.is_empty() {
            return Err(anyhow!("No SQL statements found"));
        }

        if statements.len() > 1 {
            return Err(anyhow!(
                "Multiple statements not supported, found {}",
                statements.len()
            ));
        }

        let statement = &statements[0];
        self.try_convert_dml(statement)
    }

    /// [`Self::parse_dml`] with the statement's `RETURNING` list: the DML
    /// conversion keeps the write and drops the clause (nothing else consumes
    /// it); the pgwire DML paths take both from here. `Ok(None)` for a SELECT.
    pub fn parse_dml_with_returning(
        &self,
        sql: &str,
    ) -> Result<Option<(DmlStatement, Vec<ReturningItem>)>> {
        let statements = parse_admitted(sql, &self.dialect)?;
        if statements.is_empty() {
            return Err(anyhow!("No SQL statements found"));
        }
        if statements.len() > 1 {
            return Err(anyhow!(
                "Multiple statements not supported, found {}",
                statements.len()
            ));
        }
        let statement = &statements[0];
        let Some(converted) = self.try_convert_dml(statement)? else {
            return Ok(None);
        };
        let (_, returning) = self
            .dml_returning_target(statement)?
            .ok_or_else(|| anyhow!("Unsupported statement type for DML"))?;
        Ok(Some((converted, returning)))
    }

    /// The target table and `RETURNING` list of an INSERT/UPDATE/DELETE, read
    /// from the statement's parse tree alone — no value conversion, so Parse
    /// can describe a statement whose VALUES still hold `$n` placeholders.
    /// `Ok(None)` for any other statement; more than one statement is an error.
    pub fn parse_dml_returning_target(
        &self,
        sql: &str,
    ) -> Result<Option<(String, Vec<ReturningItem>)>> {
        let statements = parse_admitted(sql, &self.dialect)?;
        let [statement] = statements.as_slice() else {
            return Ok(None);
        };
        self.dml_returning_target(statement)
    }

    fn dml_returning_target(
        &self,
        statement: &Statement,
    ) -> Result<Option<(String, Vec<ReturningItem>)>> {
        use sqlparser::ast::FromTable;
        let (table, returning): (String, &Option<Vec<SelectItem>>) = match statement {
            Statement::Insert(insert) => (
                unquote_object_name(&insert.table.to_string()),
                &insert.returning,
            ),
            Statement::Update(update) => (
                unquote_object_name(&update.table.to_string()),
                &update.returning,
            ),
            Statement::Delete(delete) => {
                let table = match &delete.from {
                    FromTable::WithFromKeyword(tables) | FromTable::WithoutKeyword(tables) => {
                        match tables.first().map(|from| &from.relation) {
                            Some(TableFactor::Table { name, .. }) => {
                                unquote_object_name(&name.to_string())
                            }
                            _ => return Err(anyhow!("DELETE requires a table name")),
                        }
                    }
                };
                (table, &delete.returning)
            }
            _ => return Ok(None),
        };
        let returning = match returning {
            Some(items) if !items.is_empty() => ReturningItem::parse_list(items, &table)?,
            _ => Vec::new(),
        };
        Ok(Some((table, returning)))
    }

    /// Parse a `SELECT` statement and return its `WHERE` clause as the same
    /// faithful boolean [`WhereClause`] IR that UPDATE/DELETE use — so the
    /// pgwire relational SELECT path can push OR / mixed-AND-OR / grouped
    /// predicates into the record scan instead of degrading to a full scan.
    ///
    /// Returns `Ok(None)` when the statement is a well-formed SELECT with no
    /// `WHERE`. Returns `Err` when the text is not a single SELECT, fails to
    /// parse, or its `WHERE` contains an expression the DML converter rejects.
    /// Fold unquoted predicate columns using the same rules as the PgWire
    /// projection parser. Quoted column spelling is preserved.
    pub fn parse_select_where_clause(&self, sql: &str) -> Result<Option<WhereClause>> {
        let statements = parse_admitted(sql, &self.dialect)?;
        let [statement] = statements.as_slice() else {
            return Err(anyhow!(
                "expected exactly one statement, found {}",
                statements.len()
            ));
        };
        let Statement::Query(query) = statement else {
            return Err(anyhow!("statement is not a SELECT query"));
        };
        let SetExpr::Select(select) = &*query.body else {
            return Err(anyhow!("query body is not a simple SELECT"));
        };
        let Some(mut predicate) = select.selection.clone() else {
            return Ok(None);
        };
        let _ = sqlparser::ast::visit_expressions_mut(&mut predicate, |expr| {
            let column = match expr {
                SqlExpr::Identifier(column) => Some(column),
                SqlExpr::CompoundIdentifier(parts) => parts.last_mut(),
                _ => None,
            };
            if let Some(column) = column
                && column.quote_style.is_none()
            {
                column.value.make_ascii_lowercase();
            }
            std::ops::ControlFlow::<()>::Continue(())
        });
        self.convert_where_clause_dml(&predicate).map(Some)
    }

    /// Try to convert a statement to DML, returning None for SELECT queries
    fn try_convert_dml(&self, statement: &Statement) -> Result<Option<DmlStatement>> {
        match statement {
            Statement::Insert(insert) => Ok(Some(self.convert_insert(insert)?)),
            Statement::Update(update) => Ok(Some(self.convert_update(
                &update.table,
                &update.assignments,
                &update.selection,
            )?)),
            Statement::Delete(delete) => Ok(Some(self.convert_delete(delete)?)),
            Statement::Query(_) => Ok(None), // SELECT query, not DML
            _ => Err(anyhow!("Unsupported statement type for DML")),
        }
    }

    /// Convert INSERT statement to DmlStatement
    fn convert_insert(&self, insert: &sqlparser::ast::Insert) -> Result<DmlStatement> {
        // Get table name
        let table_name = unquote_object_name(&insert.table.to_string());

        // Get column names
        let columns: Vec<String> = insert
            .columns
            .iter()
            .map(|c| unquote_identifier_text(&c.to_string()))
            .collect();

        let Some(source) = &insert.source else {
            return Err(anyhow!("INSERT requires VALUES or SELECT source"));
        };

        if !matches!(&*source.body, SetExpr::Values(_)) {
            if insert.on.is_some() {
                return Err(anyhow!(
                    "INSERT ... SELECT with ON CONFLICT is not supported yet"
                ));
            }
            let target = LogicalTableRef::new(table_name.clone());
            let source = self
                .simple_catalog_table_source(source)
                .unwrap_or_else(|| ReadSource::QuerySql(source.to_string()));
            let plan = CopyIntoPlan {
                source,
                target,
                write_mode: if insert.overwrite {
                    WriteMode::OverwriteTable
                } else {
                    WriteMode::Append
                },
                conflict_policy: if insert.overwrite {
                    ConflictPolicy::Upsert
                } else {
                    ConflictPolicy::Error
                },
                distribution: DistributionMode::Auto,
            };
            return if insert.overwrite {
                Ok(DmlStatement::InsertOverwrite { plan, columns })
            } else {
                Ok(DmlStatement::InsertSelect { plan, columns })
            };
        }

        let values = self.extract_values_from_source(source)?;

        if let Some(on_insert) = &insert.on {
            // TD-DML-3: DO UPDATE expressions name the existing row by the
            // unqualified table name (or an `AS alias`, should the dialect
            // parse one — GenericDialect does not, so `INSERT INTO t AS a`
            // is still a parse error, tracked in TD-DML-3).
            let target_qualifier = match &insert.table_alias {
                Some(alias) => unquote_identifier_text(&alias.alias.to_string()),
                None => table_name
                    .rsplit('.')
                    .next()
                    .unwrap_or(table_name.as_str())
                    .to_string(),
            };
            let on_conflict = self.convert_insert_conflict_clause(on_insert, target_qualifier)?;
            return Ok(DmlStatement::Upsert {
                table_name,
                columns,
                values,
                on_conflict,
            });
        }

        Ok(DmlStatement::Insert {
            table_name,
            columns,
            values,
        })
    }

    /// Extract values from INSERT source (VALUES clause)
    fn extract_values_from_source(
        &self,
        source: &sqlparser::ast::Query,
    ) -> Result<Vec<Vec<SqlValueLiteral>>> {
        match &*source.body {
            SetExpr::Values(values) => values
                .rows
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|expr| self.convert_expr_to_dml_literal(expr))
                        .collect()
                })
                .collect(),
            _ => Err(anyhow!("INSERT source must be VALUES clause")),
        }
    }

    fn simple_catalog_table_source(&self, source: &SqlQuery) -> Option<ReadSource> {
        if source.with.is_some()
            || source.order_by.is_some()
            || source.limit_clause.is_some()
            || source.fetch.is_some()
            || !source.locks.is_empty()
            || source.for_clause.is_some()
            || source.settings.is_some()
            || source.format_clause.is_some()
            || !source.pipe_operators.is_empty()
        {
            return None;
        }

        let SetExpr::Select(select) = &*source.body else {
            return None;
        };
        if select.distinct.is_some()
            || select.top.is_some()
            || select.into.is_some()
            || select.prewhere.is_some()
            || select.selection.is_some()
            || select.having.is_some()
            || select.qualify.is_some()
            || !select.connect_by.is_empty()
            || !select.lateral_views.is_empty()
            || !select.cluster_by.is_empty()
            || !select.distribute_by.is_empty()
            || !select.sort_by.is_empty()
            || !select.named_window.is_empty()
            || select.value_table_mode.is_some()
        {
            return None;
        }
        if !matches!(&select.group_by, GroupByExpr::Expressions(exprs, modifiers) if exprs.is_empty() && modifiers.is_empty())
        {
            return None;
        }
        if !matches!(select.projection.as_slice(), [SelectItem::Wildcard(_)]) {
            return None;
        }

        let [from] = select.from.as_slice() else {
            return None;
        };
        if !from.joins.is_empty() {
            return None;
        }
        let TableFactor::Table {
            name,
            alias: None,
            args: None,
            with_hints,
            version: None,
            with_ordinality: false,
            partitions,
            json_path: None,
            sample: None,
            index_hints,
        } = &from.relation
        else {
            return None;
        };
        if !with_hints.is_empty() || !partitions.is_empty() || !index_hints.is_empty() {
            return None;
        }

        let mut parts = unquote_object_name(&name.to_string())
            .split('.')
            .map(|part| part.to_string())
            .collect::<Vec<_>>();
        let table_name = parts.pop()?;
        Some(ReadSource::CatalogTable {
            table: LogicalTableRef {
                namespace: parts,
                name: table_name,
            },
            snapshot: SnapshotRef::Latest,
        })
    }

    /// TD-DML-3: lower an INSERT conflict clause to the DML service's
    /// [`OnConflictClause`]. `DO UPDATE` keeps its SET values and `WHERE` as
    /// SQL expressions; the DML service binds them against the table schema
    /// with the canonical relational frontend.
    fn convert_insert_conflict_clause(
        &self,
        on_insert: &OnInsert,
        target_qualifier: String,
    ) -> Result<OnConflictClause> {
        let assignments_of = |assignments: &[sqlparser::ast::Assignment]| {
            assignments
                .iter()
                .map(|assignment| {
                    if matches!(
                        assignment.target,
                        sqlparser::ast::AssignmentTarget::Tuple(_)
                    ) {
                        return Err(anyhow!(
                            "ON CONFLICT DO UPDATE SET (a, b) = (...) tuple assignment is not supported"
                        ));
                    }
                    Ok((
                        self.assignment_target_to_string(&assignment.target)?,
                        assignment.value.clone(),
                    ))
                })
                .collect::<Result<Vec<_>>>()
        };
        match on_insert {
            OnInsert::OnConflict(on_conflict) => {
                let target = match &on_conflict.conflict_target {
                    Some(ConflictTarget::Columns(columns)) => OnConflictTarget::Columns(
                        columns
                            .iter()
                            .map(|column| unquote_identifier_text(&column.to_string()))
                            .collect(),
                    ),
                    Some(ConflictTarget::OnConstraint(name)) => {
                        OnConflictTarget::Constraint(unquote_object_name(&name.to_string()))
                    }
                    None => OnConflictTarget::AnyUnique,
                };
                let action = match &on_conflict.action {
                    OnConflictAction::DoNothing => DmlOnConflictAction::DoNothing,
                    OnConflictAction::DoUpdate(update) => {
                        if target == OnConflictTarget::AnyUnique {
                            // PostgreSQL rejects this at analysis (42601).
                            return Err(anyhow!(
                                "ON CONFLICT DO UPDATE requires inference specification or constraint name"
                            ));
                        }
                        DmlOnConflictAction::DoUpdate {
                            assignments: assignments_of(&update.assignments)?,
                            selection: update.selection.clone().map(Box::new),
                        }
                    }
                };
                Ok(OnConflictClause {
                    target,
                    action,
                    target_qualifier,
                    caller_identity: None,
                })
            }
            OnInsert::DuplicateKeyUpdate(assignments) => {
                // MySQL spelling: any unique key arbitrates; `VALUES(col)` names
                // the proposed row, i.e. PostgreSQL's `EXCLUDED.col`.
                let mut assignments = assignments_of(assignments)?;
                for (_, value) in &mut assignments {
                    let _ = sqlparser::ast::visit_expressions_mut(value, |expr| {
                        if let SqlExpr::Function(func) = expr
                            && func.name.to_string().eq_ignore_ascii_case("VALUES")
                            && let sqlparser::ast::FunctionArguments::List(list) = &func.args
                            && let [
                                FunctionArg::Unnamed(FunctionArgExpr::Expr(SqlExpr::Identifier(
                                    column,
                                ))),
                            ] = list.args.as_slice()
                        {
                            *expr = SqlExpr::CompoundIdentifier(vec![
                                sqlparser::ast::Ident::new("excluded"),
                                column.clone(),
                            ]);
                        }
                        std::ops::ControlFlow::<()>::Continue(())
                    });
                }
                Ok(OnConflictClause {
                    target: OnConflictTarget::AnyUnique,
                    action: DmlOnConflictAction::DoUpdate {
                        assignments,
                        selection: None,
                    },
                    target_qualifier,
                    caller_identity: None,
                })
            }
            _ => Err(anyhow!(
                "Unsupported INSERT conflict clause: {:?}",
                on_insert
            )),
        }
    }

    /// Convert expression to SQL value literal (for DML)
    pub(crate) fn convert_expr_to_dml_literal(&self, expr: &SqlExpr) -> Result<SqlValueLiteral> {
        match expr {
            SqlExpr::Nested(inner) => self.convert_expr_to_dml_literal(inner),
            SqlExpr::BinaryOp { left, op, right } => {
                // Check each operator at its SQL width before conversion to
                // the widthless Integer literal used for assignment.
                if let FoldedInteger::Value(result) = self.fold_integer_constant(expr)? {
                    return Ok(SqlValueLiteral::Integer(result.value));
                }
                let left = self.convert_expr_to_dml_literal(left)?;
                let right = self.convert_expr_to_dml_literal(right)?;
                Self::fold_dml_arithmetic(op.clone(), left, right)
            }
            SqlExpr::Value(value_with_span) => {
                // In sqlparser 0.59, Value is wrapped in ValueWithSpan
                self.convert_value_to_dml_literal(&value_with_span.value)
            }
            SqlExpr::Array(arr) => {
                let elements: Result<Vec<SqlValueLiteral>> = arr
                    .elem
                    .iter()
                    .map(|e| self.convert_expr_to_dml_literal(e))
                    .collect();
                Ok(SqlValueLiteral::Array(elements?))
            }
            signed @ SqlExpr::UnaryOp {
                op: UnaryOperator::Minus,
                expr,
            } => {
                // Unary negation must be checked before assignment widens it.
                if let FoldedInteger::Value(result) = self.fold_integer_constant(signed)? {
                    return Ok(SqlValueLiteral::Integer(result.value));
                }
                // Handle negative numbers. The exact token is negated as
                // text: its magnitude can exceed i64, and an f64 round trip
                // wrapped -9223372036854775809 into i64::MIN.
                match self.convert_expr_to_dml_literal(expr)? {
                    SqlValueLiteral::Integer(i) => Ok(SqlValueLiteral::Integer(
                        i.checked_neg()
                            .ok_or_else(|| anyhow!("integer out of range"))?,
                    )),
                    SqlValueLiteral::Float(f) => Ok(SqlValueLiteral::Float(-f)),
                    SqlValueLiteral::Float32(f) => Ok(SqlValueLiteral::Float32(-f)),
                    SqlValueLiteral::NumericText(text) => Ok(SqlValueLiteral::NumericText(
                        Self::negate_numeric_text(&text),
                    )),
                    _ => Err(anyhow!("Unary minus only supported for numbers")),
                }
            }
            // PostgreSQL folds `+7` to `7`.
            SqlExpr::UnaryOp {
                op: UnaryOperator::Plus,
                expr,
            } => self.convert_expr_to_dml_literal(expr),
            SqlExpr::Function(func) => {
                let name = func.name.to_string();
                // Extract function args based on sqlparser 0.59 API
                let args = self.extract_function_args_dml(&func.args)?;
                Ok(SqlValueLiteral::Function { name, args })
            }
            SqlExpr::Cast {
                expr, data_type, ..
            } => {
                let inner = self.convert_expr_to_dml_literal(expr)?;
                // `2.5::float8` is a double in PostgreSQL: assigned to an
                // integer column it rounds half to even, unlike the bare
                // NUMERIC literal, so it must not masquerade as one.
                if let Some(width) = FloatWidth::of(data_type) {
                    return match Self::numeric_literal_text(&inner) {
                        Some(text) => Self::float_literal(width, &text),
                        None => Ok(inner),
                    };
                }
                // A character cast is text, not its operand's numeric
                // kind: assigned to an integer column it is refused rather
                // than rounded (`CAST(3.5 AS text)` stored 4).
                if matches!(
                    data_type,
                    DataType::Text
                        | DataType::Varchar(_)
                        | DataType::Char(_)
                        | DataType::Character(_)
                        | DataType::CharVarying(_)
                        | DataType::CharacterVarying(_)
                        | DataType::Nvarchar(_)
                        | DataType::String(_)
                        | DataType::Clob(_)
                ) {
                    return Self::literal_as_text(&inner);
                }
                // A boolean cast reads its operand with boolean's input
                // function: `'true'`/`'1'`/`'off'` are values, `'2.5'` 22P02.
                if matches!(data_type, DataType::Boolean | DataType::Bool) {
                    return Self::boolean_literal(&inner);
                }
                // An integer cast is an integer value — how Bind writes an
                // int2/int8-typed parameter — read by the type's input
                // function, so a TEXT column receives the integer's text.
                match ExactPredicateCast::from_type(data_type) {
                    Some(
                        target @ (ExactPredicateCast::SmallInt
                        | ExactPredicateCast::Integer
                        | ExactPredicateCast::BigInt),
                    ) => Self::integer_literal(target, &inner),
                    _ => Ok(inner),
                }
            }
            SqlExpr::TypedString(typed) => {
                // Typed string literals: DATE '1995-02-15', TIMESTAMP '...',
                // TIME '...'. Carry the inner string; the target column's declared
                // type drives coercion, and ISO-8601 values sort chronologically as
                // strings. (TPC-H is dense with DATE literals in INSERT ... VALUES.)
                self.convert_value_to_dml_literal(&typed.value.value)
            }
            SqlExpr::Identifier(ident) => {
                // Could be DEFAULT or a column reference
                if ident.value.eq_ignore_ascii_case("DEFAULT") {
                    Ok(SqlValueLiteral::Default)
                } else {
                    Ok(SqlValueLiteral::Column(ident.value.clone()))
                }
            }
            SqlExpr::CompoundIdentifier(parts) => Ok(SqlValueLiteral::Column(
                parts
                    .iter()
                    .map(|part| unquote_identifier_text(&part.to_string()))
                    .collect::<Vec<_>>()
                    .join("."),
            )),
            _ => Err(anyhow!("Unsupported expression in VALUES: {:?}", expr)),
        }
    }

    /// Fold constant `left op right` over DML literals, as PostgreSQL types
    /// the arithmetic: two integers stay integers (division truncates toward
    /// zero, `%` keeps the dividend's sign, a zero divisor is 22012, an
    /// overflow 22003); a NUMERIC operand makes the result an exact decimal
    /// (half away from zero when it later lands in an integer column); a
    /// float operand makes it a float. A non-numeric operand is refused, as
    /// before.
    fn fold_dml_arithmetic(
        op: BinaryOperator,
        left: SqlValueLiteral,
        right: SqlValueLiteral,
    ) -> Result<SqlValueLiteral> {
        use sqlparser::ast::BinaryOperator as BO;
        let division_by_zero = || -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::DivisionByZero,
                "division by zero",
            )
            .into()
        };
        let overflow = || -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::NumericValueOutOfRange,
                "bigint out of range",
            )
            .into()
        };
        let unsupported = |left: &SqlValueLiteral, right: &SqlValueLiteral| {
            anyhow!(
                "Unsupported expression in VALUES: {:?} {:?} {:?}",
                left,
                op,
                right
            )
        };
        let as_f64 = |v: &SqlValueLiteral| match v {
            SqlValueLiteral::Integer(i) => Some(*i as f64),
            SqlValueLiteral::Float(f) => Some(*f),
            SqlValueLiteral::Float32(f) => Some(f64::from(*f)),
            SqlValueLiteral::NumericText(t) => t.parse().ok(),
            _ => None,
        };
        if matches!(
            op,
            BO::Plus | BO::Minus | BO::Multiply | BO::Divide | BO::Modulo
        ) && (matches!(left, SqlValueLiteral::Null) || matches!(right, SqlValueLiteral::Null))
        {
            if [&left, &right]
                .into_iter()
                .all(|v| matches!(v, SqlValueLiteral::Null) || as_f64(v).is_some())
            {
                return Ok(SqlValueLiteral::Null);
            }
            return Err(unsupported(&left, &right));
        }
        // Integer / integer: exact integer arithmetic.
        if let (SqlValueLiteral::Integer(l), SqlValueLiteral::Integer(r)) = (&left, &right) {
            let (l, r) = (i128::from(*l), i128::from(*r));
            // Only the arithmetic operators fold; a comparison (`VALUES (1 = 1)`)
            // is not an overflow and stays for the frontend, as before.
            let value = match op {
                BO::Plus => l.checked_add(r),
                BO::Minus => l.checked_sub(r),
                BO::Multiply => l.checked_mul(r),
                BO::Divide | BO::Modulo => {
                    if r == 0 {
                        return Err(division_by_zero());
                    }
                    if matches!(op, BO::Divide) {
                        l.checked_div(r)
                    } else {
                        // `x % -1` is 0 for every x: `checked_rem` reports
                        // `MIN % -1` as an overflow, the remainder is exactly 0.
                        l.checked_rem(r).or(Some(0))
                    }
                }
                _ => return Err(unsupported(&left, &right)),
            }
            .ok_or_else(overflow)?;
            let value = i64::try_from(value).map_err(|_| overflow())?;
            return Ok(SqlValueLiteral::Integer(value));
        }
        // A float operand: float arithmetic (half to even on a later int cast).
        if matches!(
            left,
            SqlValueLiteral::Float(_) | SqlValueLiteral::Float32(_)
        ) || matches!(
            right,
            SqlValueLiteral::Float(_) | SqlValueLiteral::Float32(_)
        ) {
            let (Some(l), Some(r)) = (as_f64(&left), as_f64(&right)) else {
                return Err(unsupported(&left, &right));
            };
            let value = match op {
                BO::Plus => l + r,
                BO::Minus => l - r,
                BO::Multiply => l * r,
                BO::Divide | BO::Modulo => {
                    if r == 0.0 {
                        return Err(division_by_zero());
                    }
                    if matches!(op, BO::Divide) {
                        l / r
                    } else {
                        l % r
                    }
                }
                _ => return Err(unsupported(&left, &right)),
            };
            // An explicitly supplied infinity is legal. Finite inputs may
            // neither overflow to infinity nor underflow a nonzero product
            // or quotient to zero.
            let real = matches!(
                (&left, &right),
                (SqlValueLiteral::Float32(_), SqlValueLiteral::Float32(_))
            );
            let value = if real { f64::from(value as f32) } else { value };
            if l.is_finite() && r.is_finite() {
                let underflow =
                    matches!(op, BO::Multiply | BO::Divide) && l != 0.0 && r != 0.0 && value == 0.0;
                if value.is_infinite() || underflow {
                    let reason = if underflow { "underflow" } else { "overflow" };
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::NumericValueOutOfRange,
                        format!("value out of range: {reason}"),
                    )
                    .into());
                }
            }
            return Ok(if real {
                SqlValueLiteral::Float32(value as f32)
            } else {
                SqlValueLiteral::Float(value)
            });
        }
        // NUMERIC arithmetic: an exact decimal result.
        let numeric = |v: &SqlValueLiteral| {
            matches!(
                v,
                SqlValueLiteral::Integer(_) | SqlValueLiteral::NumericText(_)
            )
        };
        if numeric(&left) && numeric(&right) {
            let l = DecimalFrac::from_literal(&left).ok_or_else(|| unsupported(&left, &right))?;
            let r = DecimalFrac::from_literal(&right).ok_or_else(|| unsupported(&left, &right))?;
            let value = match op {
                BO::Plus => l.add(r),
                BO::Minus => l.sub(r),
                BO::Multiply => l.mul(r),
                BO::Divide | BO::Modulo => {
                    if r.is_zero() {
                        return Err(division_by_zero());
                    }
                    if matches!(op, BO::Divide) {
                        l.div(r)
                    } else {
                        l.rem(r)
                    }
                }
                _ => None,
            }
            .ok_or_else(|| unsupported(&left, &right))?;
            let scale = if matches!(op, BO::Divide) {
                l.division_scale(r)
            } else {
                (-value.exp).max(0)
            };
            return Ok(SqlValueLiteral::NumericText(value.to_text(scale)));
        }
        Err(unsupported(&left, &right))
    }

    /// Extract function arguments for DML
    fn extract_function_args_dml(
        &self,
        args: &sqlparser::ast::FunctionArguments,
    ) -> Result<Vec<SqlValueLiteral>> {
        use sqlparser::ast::FunctionArguments;
        match args {
            FunctionArguments::List(list) => list
                .args
                .iter()
                .filter_map(|arg| match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => {
                        self.convert_expr_to_dml_literal(e).ok()
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(Ok)
                .collect(),
            FunctionArguments::None => Ok(Vec::new()),
            FunctionArguments::Subquery(_) => Err(anyhow!("Subquery function args not supported")),
        }
    }

    /// The numeric text of an integer-or-numeric literal, for an explicit float
    /// cast: `None` when the literal is not a number (`CAST('abc' AS float8)`
    /// stays whatever it was and fails where it lands).
    fn numeric_literal_text(literal: &SqlValueLiteral) -> Option<String> {
        match literal {
            SqlValueLiteral::Integer(value) => Some(value.to_string()),
            SqlValueLiteral::Float(value) => Some(value.to_string()),
            SqlValueLiteral::Float32(value) => Some(value.to_string()),
            SqlValueLiteral::NumericText(text) | SqlValueLiteral::String(text) => {
                Some(text.clone())
            }
            _ => None,
        }
    }

    /// A cast to an integer type, as PostgreSQL reads it: text is read by
    /// the type's input function (white space skipped, a sign, decimal or
    /// `0x`/`0o`/`0b` digits an `_` may separate: `' 7 '`, `'+7'`, `'1_000'`
    /// and `'0x1F'` are 7, 7, 1000 and 31, `'x'` 22P02, a value past the type
    /// 22003 with the value quoted); a NUMERIC token rounds half away from zero
    /// (`CAST(2.5 AS int)` is 3); a float rounds half to even
    /// (`CAST(2.5::float8 AS int)` is 2). The result is an integer literal,
    /// so a TEXT column stores the integer output function's text — never the
    /// operand's own (`007`, `7.0`).
    fn integer_literal(
        target: ExactPredicateCast,
        inner: &SqlValueLiteral,
    ) -> Result<SqlValueLiteral> {
        let (type_name, min, max): (&str, i64, i64) = match target {
            ExactPredicateCast::SmallInt => ("smallint", i64::from(i16::MIN), i64::from(i16::MAX)),
            ExactPredicateCast::Integer => ("integer", i64::from(i32::MIN), i64::from(i32::MAX)),
            _ => ("bigint", i64::MIN, i64::MAX),
        };
        let out_of_range = |text: Option<&str>| -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::NumericValueOutOfRange,
                match text {
                    Some(text) => format!("value \"{text}\" is out of range for type {type_name}"),
                    None => format!("{type_name} out of range"),
                },
            )
            .into()
        };
        let invalid = |text: &str| -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::InvalidTextRepresentation,
                format!("invalid input syntax for type {type_name}: \"{text}\""),
            )
            .into()
        };
        // The rounded magnitude, checked against the type's range.
        let checked = |magnitude: i128, negative: bool| -> Result<i64> {
            let signed = if negative { -magnitude } else { magnitude };
            let value = i64::try_from(signed).map_err(|_| out_of_range(None))?;
            if (min..=max).contains(&value) {
                Ok(value)
            } else {
                Err(out_of_range(None))
            }
        };
        // A float: half to even, a non-finite value out of range. The
        // rounded value is already signed, so its magnitude carries the
        // sign: passing the signed value as a magnitude negated it twice
        // (`-2.5::float8::int` stored 2 instead of -2).
        let from_float = |value: f64| -> Result<i64> {
            let rounded = value.round_ties_even();
            if !rounded.is_finite() {
                return Err(out_of_range(None));
            }
            checked(rounded.abs() as i128, rounded < 0.0)
        };
        let value = match inner {
            SqlValueLiteral::Integer(value) => checked(i128::from(*value), false)?,
            SqlValueLiteral::Float(value) => from_float(*value)?,
            SqlValueLiteral::Float32(value) => from_float(f64::from(*value))?,
            // A NUMERIC token: exact, rounded half away from zero.
            SqlValueLiteral::NumericText(text) => {
                match crate::services::dml::DmlService::exact_decimal_parts(text.trim()) {
                    Some((magnitude, negative)) => checked(magnitude, negative)?,
                    None => return Err(invalid(text)),
                }
            }
            // Text: the input function's reading (`pg_integer_input`: white
            // space skipped, a sign, decimal or `0x`/`0o`/`0b` digits an `_`
            // may separate).
            SqlValueLiteral::String(text) => {
                use crate::services::dml::{IntegerInput, pg_integer_input};
                match pg_integer_input(text) {
                    IntegerInput::Value(value) if (min..=max).contains(&value) => value,
                    IntegerInput::Value(_) | IntegerInput::OutOfRange => {
                        return Err(out_of_range(Some(text)));
                    }
                    IntegerInput::Invalid => return Err(invalid(text)),
                }
            }
            other => return Ok(other.clone()),
        };
        Ok(SqlValueLiteral::Integer(value))
    }

    /// A cast to a character type: the operand's text as its type's output
    /// function writes it (integer decimal, NUMERIC scale without an
    /// exponent, float shortest round-trip, boolean `true`/`false`), so the
    /// value stays text (`CAST(3.5 AS text)` into an integer column is
    /// refused instead of rounded to 4).
    fn literal_as_text(literal: &SqlValueLiteral) -> Result<SqlValueLiteral> {
        let text = match literal {
            SqlValueLiteral::String(text) => text.clone(),
            SqlValueLiteral::Integer(value) => value.to_string(),
            SqlValueLiteral::NumericText(text) => {
                crate::services::dml::DmlService::numeric_output_text(text)
                    .unwrap_or_else(|| text.clone())
            }
            SqlValueLiteral::Float(value) => value.to_string(),
            SqlValueLiteral::Float32(value) => value.to_string(),
            SqlValueLiteral::Boolean(value) => value.to_string(),
            SqlValueLiteral::Null => return Ok(SqlValueLiteral::Null),
            other => return Ok(other.clone()),
        };
        Ok(SqlValueLiteral::String(text))
    }

    /// A cast to boolean, read as PostgreSQL's boolean input function reads
    /// text (`t`/`true`/`y`/`yes`/`on`/`1` true, `f`/`false`/`n`/`no`/`off`/
    /// `0` false, surrounding white space skipped, anything else 22P02) and
    /// from an integer (`0` false, anything else true). Other operands are
    /// not constant text and stay as they were.
    fn boolean_literal(inner: &SqlValueLiteral) -> Result<SqlValueLiteral> {
        let parse = |text: &str| -> Result<bool> {
            crate::services::dml::pg_boolean_input(text).ok_or_else(|| {
                RelationalConstraintViolation::new(
                    RelationalConstraintKind::InvalidTextRepresentation,
                    format!("invalid input syntax for type boolean: \"{text}\""),
                )
                .into()
            })
        };
        Ok(match inner {
            SqlValueLiteral::Boolean(value) => SqlValueLiteral::Boolean(*value),
            SqlValueLiteral::String(text) => SqlValueLiteral::Boolean(parse(text)?),
            SqlValueLiteral::Integer(value) => SqlValueLiteral::Boolean(*value != 0),
            SqlValueLiteral::Null => SqlValueLiteral::Null,
            other => other.clone(),
        })
    }

    /// A cast to a float type, read as that type's input function reads its
    /// text (float4in / float8in): the value becomes a float of that width
    /// (`2.50` is `2.5`, `1e3` is `1000`), text that is not a number is 22P02,
    /// and a text that overflows or underflows the width is 22003 with the
    /// token quoted — never an infinity or a zero stored. The spellings
    /// `inf`/`infinity`/`nan` are the input function's own and pass as the
    /// non-finite values they name.
    fn float_literal(width: FloatWidth, text: &str) -> Result<SqlValueLiteral> {
        let token = crate::services::dml::pg_trim_space(text);
        let invalid_input = |type_name: &str| -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::InvalidTextRepresentation,
                format!("invalid input syntax for type {type_name}: \"{text}\""),
            )
            .into()
        };
        let (type_name, value, infinite, zero, literal): (&str, f64, bool, bool, SqlValueLiteral) =
            match width {
                FloatWidth::Real => {
                    let real: f32 = token.parse().map_err(|_| invalid_input("real"))?;
                    (
                        "real",
                        f64::from(real),
                        real.is_infinite(),
                        real == 0.0,
                        SqlValueLiteral::Float32(real),
                    )
                }
                FloatWidth::Double => {
                    let value: f64 = token
                        .parse()
                        .map_err(|_| invalid_input("double precision"))?;
                    (
                        "double precision",
                        value,
                        value.is_infinite(),
                        value == 0.0,
                        SqlValueLiteral::Float(value),
                    )
                }
            };
        // A non-finite spelling (`inf`, `-Infinity`, `NaN`) is a value; any
        // other text that became infinite, or whose non-zero mantissa became
        // zero, is out of range.
        let non_finite_spelling = value.is_nan()
            || token
                .trim_start_matches(['+', '-'])
                .eq_ignore_ascii_case("inf")
            || token
                .trim_start_matches(['+', '-'])
                .eq_ignore_ascii_case("infinity");
        if (infinite && !non_finite_spelling) || (zero && !Self::mantissa_is_zero(text)) {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::NumericValueOutOfRange,
                format!("\"{text}\" is out of range for type {type_name}"),
            )
            .into());
        }
        Ok(literal)
    }

    /// Whether a numeric token's mantissa is all zeros (`0e200`): zero
    /// whatever its exponent, never an underflow.
    fn mantissa_is_zero(text: &str) -> bool {
        text.split(['e', 'E'])
            .next()
            .unwrap_or(text)
            .bytes()
            .all(|byte| !byte.is_ascii_digit() || byte == b'0')
    }

    /// The negated numeric text: `-9223372036854775809` must stay exact.
    fn negate_numeric_text(text: &str) -> String {
        let trimmed = text.trim();
        match trimmed.strip_prefix('-') {
            Some(magnitude) => magnitude.to_string(),
            None => format!("-{}", trimmed.strip_prefix('+').unwrap_or(trimmed)),
        }
    }

    /// Convert sqlparser Value to SqlValueLiteral (for DML)
    fn convert_value_to_dml_literal(&self, value: &Value) -> Result<SqlValueLiteral> {
        match value {
            Value::Null => Ok(SqlValueLiteral::Null),
            Value::Boolean(b) => Ok(SqlValueLiteral::Boolean(*b)),
            Value::Number(n, _) => {
                // An integer token stays exact; anything wider keeps its
                // exact text (a NUMERIC literal): -9223372036854775809 and
                // 4611686018427387904.5 must reach the write path without
                // the rounding an f64 parse applies.
                if let Ok(i) = n.parse::<i64>() {
                    Ok(SqlValueLiteral::Integer(i))
                } else {
                    Ok(SqlValueLiteral::NumericText(n.clone()))
                }
            }
            Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => {
                Ok(SqlValueLiteral::String(s.clone()))
            }
            Value::HexStringLiteral(h) => {
                // Simple hex decode
                let bytes: Vec<u8> = h
                    .as_bytes()
                    .chunks(2)
                    .filter_map(|chunk| {
                        if chunk.len() == 2 {
                            u8::from_str_radix(std::str::from_utf8(chunk).ok()?, 16).ok()
                        } else {
                            None
                        }
                    })
                    .collect();
                Ok(SqlValueLiteral::Binary(bytes))
            }
            _ => Err(anyhow!("Unsupported value type: {:?}", value)),
        }
    }

    /// Convert UPDATE statement to DmlStatement
    fn convert_update(
        &self,
        table: &sqlparser::ast::TableWithJoins,
        assignments: &[sqlparser::ast::Assignment],
        selection: &Option<SqlExpr>,
    ) -> Result<DmlStatement> {
        // Get table name
        let table_name = match &table.relation {
            TableFactor::Table { name, .. } => unquote_object_name(&name.to_string()),
            _ => return Err(anyhow!("UPDATE requires a table name")),
        };

        // Convert assignments
        let mut update_assignments = Vec::new();
        for assignment in assignments {
            let column = self.assignment_target_to_string(&assignment.target)?;
            let value = self.convert_expr_to_dml_literal(&assignment.value)?;
            update_assignments.push((column, value));
        }

        // Convert WHERE clause
        let where_clause = if let Some(selection) = selection {
            Some(self.convert_where_clause_dml(selection)?)
        } else {
            None
        };

        Ok(DmlStatement::Update {
            table_name,
            assignments: update_assignments,
            where_clause,
        })
    }

    /// Convert assignment target to string
    fn assignment_target_to_string(
        &self,
        target: &sqlparser::ast::AssignmentTarget,
    ) -> Result<String> {
        use sqlparser::ast::AssignmentTarget;
        match target {
            AssignmentTarget::ColumnName(names) => {
                // ObjectName is a newtype around Vec<Ident>, access inner with .0
                Ok(names
                    .0
                    .iter()
                    .map(|n| unquote_identifier_text(&n.to_string()))
                    .collect::<Vec<_>>()
                    .join("."))
            }
            AssignmentTarget::Tuple(cols) => {
                // For tuple assignment, join column names
                Ok(cols
                    .iter()
                    .map(|c| c.to_string())
                    .collect::<Vec<_>>()
                    .join(", "))
            }
        }
    }

    /// Convert DELETE statement to DmlStatement
    fn convert_delete(&self, delete: &sqlparser::ast::Delete) -> Result<DmlStatement> {
        use sqlparser::ast::FromTable;

        // Get table name from FROM clause
        let table_name = match &delete.from {
            FromTable::WithFromKeyword(tables) => {
                if let Some(first) = tables.first() {
                    match &first.relation {
                        TableFactor::Table { name, .. } => unquote_object_name(&name.to_string()),
                        _ => return Err(anyhow!("DELETE requires a table name")),
                    }
                } else {
                    return Err(anyhow!("DELETE requires FROM clause"));
                }
            }
            FromTable::WithoutKeyword(tables) => {
                if let Some(first) = tables.first() {
                    match &first.relation {
                        TableFactor::Table { name, .. } => unquote_object_name(&name.to_string()),
                        _ => return Err(anyhow!("DELETE requires a table name")),
                    }
                } else {
                    return Err(anyhow!("DELETE requires FROM clause"));
                }
            }
        };

        // Convert WHERE clause
        let where_clause = if let Some(selection) = &delete.selection {
            Some(self.convert_where_clause_dml(selection)?)
        } else {
            None
        };

        Ok(DmlStatement::Delete {
            table_name,
            where_clause,
        })
    }

    /// Convert WHERE clause expression to WhereClause (for DML)
    fn convert_where_clause_dml(&self, expr: &SqlExpr) -> Result<WhereClause> {
        let operator = self.determine_logical_operator_dml(expr);
        let conditions = self.flatten_conditions_for_op(expr, operator)?;
        Ok(WhereClause {
            conditions,
            operator,
        })
    }

    /// Flatten a boolean WHERE expression into the operands of `target_op`,
    /// preserving any differently-combined subtree as a single
    /// `Condition::Nested`. This keeps the boolean tree faithful — e.g.
    /// `A OR (B AND C)` → `[A, Nested{And,[B,C]}]` — instead of flattening every
    /// AND/OR into one list (which silently mis-evaluated mixed clauses).
    fn flatten_conditions_for_op(
        &self,
        expr: &SqlExpr,
        target_op: LogicalOperator,
    ) -> Result<Vec<Condition>> {
        match expr {
            SqlExpr::Nested(inner) => self.flatten_conditions_for_op(inner, target_op),
            SqlExpr::BinaryOp { left, op, right }
                if Self::binary_op_matches_logical(op, target_op) =>
            {
                let mut conditions = self.flatten_conditions_for_op(left, target_op)?;
                conditions.extend(self.flatten_conditions_for_op(right, target_op)?);
                Ok(conditions)
            }
            _ => Ok(vec![self.expr_to_condition_dml(expr)?]),
        }
    }

    /// The value of constant integer arithmetic: `+`, `-`, `*`, `/` and `%`
    /// over integer literals, quoted integer text (an untyped operand, which
    /// PostgreSQL reads as the other operand's integer type — how a bound
    /// parameter arrives) and casts to an integer type (a typed parameter,
    /// `CAST('2147483647' AS BIGINT)`). Each operand keeps its width — a bare
    /// literal is int4 while it fits, else int8 — and the result must fit the
    /// widest: `2147483647 + 1` is 22003 `integer out of range` where
    /// `2147483647::bigint + 1` is 2147483648; a zero divisor is 22012. `None`
    /// when the expression is anything else.
    fn fold_integer_constant(&self, expr: &SqlExpr) -> Result<FoldedInteger> {
        Ok(match expr {
            SqlExpr::Nested(inner) => return self.fold_integer_constant(inner),
            SqlExpr::Value(value) => match &value.value {
                Value::Number(number, _) => number
                    .parse::<i64>()
                    .ok()
                    .map(|value| FoldedInteger::Value(FoldedInt::literal(value)))
                    .unwrap_or(FoldedInteger::NotConstant),
                Value::SingleQuotedString(text) => crate::services::dml::pg_trim_space(text)
                    .parse::<i64>()
                    .ok()
                    .map(FoldedInteger::Untyped)
                    .unwrap_or(FoldedInteger::NotConstant),
                Value::Null => FoldedInteger::Null,
                _ => FoldedInteger::NotConstant,
            },
            SqlExpr::UnaryOp {
                op: UnaryOperator::Minus,
                expr,
            } => {
                // PostgreSQL reads a negated literal as one signed constant:
                // `-2147483648` is int4 (where `2147483648` alone is int8),
                // so `0 - -2147483648` overflows int4.
                if let SqlExpr::Value(value) = expr.as_ref()
                    && let Value::Number(number, _) = &value.value
                    && let Ok(signed) = format!("-{number}").parse::<i64>()
                {
                    return Ok(FoldedInteger::Value(FoldedInt::literal(signed)));
                }
                match self.fold_integer_constant(expr)? {
                    FoldedInteger::Value(value) => FoldedInteger::Value(value.negated()?),
                    // `- '1'` is `- unknown`: with no other operand to take a
                    // type from, no operator is chosen (42725) — unlike
                    // `0 - '-5'`, where the untyped text takes int4.
                    FoldedInteger::Untyped(_) => return Err(unary_minus_unknown()),
                    other => other,
                }
            }
            SqlExpr::UnaryOp {
                op: UnaryOperator::Plus,
                expr,
            } => self.fold_integer_constant(expr)?,
            // A cast fixes its operand's width.
            expr_cast @ SqlExpr::Cast { data_type, .. } => {
                let width = match ExactPredicateCast::from_type(data_type) {
                    Some(ExactPredicateCast::SmallInt) => IntWidth::Int2,
                    Some(ExactPredicateCast::Integer) => IntWidth::Int4,
                    Some(ExactPredicateCast::BigInt) => IntWidth::Int8,
                    _ => return Ok(FoldedInteger::NotConstant),
                };
                // Convert the cast itself so NUMERIC and floating inputs
                // retain their distinct rounding rules before arithmetic.
                match self.convert_expr_to_dml_literal(expr_cast)? {
                    SqlValueLiteral::Integer(value) => {
                        FoldedInteger::Value(FoldedInt { value, width }.checked()?)
                    }
                    SqlValueLiteral::Null => FoldedInteger::Null,
                    _ => FoldedInteger::NotConstant,
                }
            }
            SqlExpr::BinaryOp { left, op, right } => {
                return self
                    .fold_integer_constant(left)?
                    .arithmetic(op.clone(), self.fold_integer_constant(right)?);
            }
            _ => FoldedInteger::NotConstant,
        })
    }

    /// Keep the numeric token until the predicate is resolved to its column
    /// type. Converting it to a float here can change an integer or decimal comparison.
    fn convert_predicate_literal(&self, expression: &SqlExpr) -> Result<SqlValueLiteral> {
        use crate::core::numeric_order::DecimalRef;

        let mut operand = expression;
        let mut negative = false;
        let mut contains_negation = false;
        loop {
            match operand {
                SqlExpr::Nested(expr) => operand = expr,
                SqlExpr::UnaryOp {
                    op: UnaryOperator::Minus,
                    expr,
                } => {
                    operand = expr;
                    negative = !negative;
                    contains_negation = true;
                }
                SqlExpr::UnaryOp {
                    op: UnaryOperator::Plus,
                    expr,
                } => {
                    operand = expr;
                }
                _ => break,
            }
        }

        // A negated quoted text is `- unknown`: no operator to choose (42725).
        if negative
            && matches!(
                operand,
                SqlExpr::Value(value) if matches!(value.value, Value::SingleQuotedString(_))
            )
        {
            return Err(unary_minus_unknown());
        }
        let (lexical, cast) = match operand {
            SqlExpr::Value(value) => match &value.value {
                Value::Number(number, _) => (number.clone(), None),
                _ => return self.convert_expr_to_dml_literal(expression),
            },
            // Constant integer arithmetic (`0 - -5`, or `0 - $1` once Bind has
            // put the value in as `'-5'`) is evaluated here, as PostgreSQL
            // folds it; NULL folds to NULL (the comparison answers no row);
            // any other arithmetic is refused, never read as text.
            SqlExpr::BinaryOp { .. } => match self.fold_integer_constant(expression)? {
                FoldedInteger::Value(value) => return Ok(SqlValueLiteral::Integer(value.value)),
                FoldedInteger::Untyped(value) => (value.to_string(), None),
                FoldedInteger::Null => return Ok(SqlValueLiteral::Null),
                // Refused as a feature this reader lacks (0A000), on every
                // statement that carries the WHERE — a SELECT, an UPDATE, a
                // DELETE alike — never compared as text.
                FoldedInteger::NotConstant => {
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::FeatureNotSupported,
                        "only constant integer arithmetic is supported in this WHERE predicate",
                    )
                    .into());
                }
            },
            SqlExpr::Cast { expr, .. } => {
                let target = ExactPredicateCast::from_expr(operand)
                    .ok_or_else(|| anyhow!("unsupported cast in WHERE predicate"))?;
                if matches!(
                    target,
                    ExactPredicateCast::SmallInt
                        | ExactPredicateCast::Integer
                        | ExactPredicateCast::BigInt
                ) {
                    return match self.fold_integer_constant(expression)? {
                        FoldedInteger::Value(v) => Ok(SqlValueLiteral::Integer(v.value)),
                        FoldedInteger::Null => Ok(SqlValueLiteral::Null),
                        _ => Err(anyhow!("unsupported numeric predicate operand")),
                    };
                }
                let inner = self.convert_predicate_literal(expr)?;
                let lexical = match inner {
                    SqlValueLiteral::Integer(number) => number.to_string(),
                    SqlValueLiteral::NumericText(text) | SqlValueLiteral::String(text) => text,
                    _ => return Err(anyhow!("unsupported numeric predicate operand")),
                };
                (lexical, Some(target))
            }
            SqlExpr::TypedString(typed) => {
                use sqlparser::ast::DataType;

                if matches!(
                    typed.data_type,
                    DataType::Date
                        | DataType::Time(..)
                        | DataType::Timestamp(..)
                        | DataType::Datetime(..)
                ) {
                    return self.convert_expr_to_dml_literal(expression);
                }

                let target = ExactPredicateCast::from_type(&typed.data_type)
                    .ok_or_else(|| anyhow!("unsupported typed literal in WHERE predicate"))?;
                let SqlValueLiteral::String(lexical) =
                    self.convert_value_to_dml_literal(&typed.value.value)?
                else {
                    return Err(anyhow!("unsupported numeric predicate operand"));
                };
                (lexical, Some(target))
            }
            _ => return self.convert_expr_to_dml_literal(expression),
        };
        let (lexical, is_integral_token) = if let Some(target) = cast {
            let text = lexical.trim();
            // An integer cast's text is read by the type's input function, as
            // everywhere else (`1_000`, `0x1F`), and the negation of the
            // width's minimum is that width's arithmetic overflow (22003).
            let integer = match target {
                ExactPredicateCast::SmallInt
                | ExactPredicateCast::Integer
                | ExactPredicateCast::BigInt => {
                    let SqlValueLiteral::Integer(value) =
                        Self::integer_literal(target, &SqlValueLiteral::String(text.to_owned()))?
                    else {
                        return Err(anyhow!("unsupported numeric predicate operand"));
                    };
                    let (min, name) = match target {
                        ExactPredicateCast::SmallInt => (i64::from(i16::MIN), "smallint"),
                        ExactPredicateCast::Integer => (i64::from(i32::MIN), "integer"),
                        _ => (i64::MIN, "bigint"),
                    };
                    Some((value, min, name))
                }
                ExactPredicateCast::Numeric if DecimalRef::parse(text).is_some() => None,
                // A float cast keeps its token too: a comparison reads it as a
                // number, and nothing rounds here.
                ExactPredicateCast::Real | ExactPredicateCast::Double => None,
                ExactPredicateCast::Numeric => {
                    return Err(anyhow!("invalid NUMERIC predicate operand"));
                }
            };
            match integer {
                Some((integer, min, type_name)) => {
                    if contains_negation && integer == min {
                        return Err(RelationalConstraintViolation::new(
                            RelationalConstraintKind::NumericValueOutOfRange,
                            format!("{type_name} out of range"),
                        )
                        .into());
                    }
                    (integer.to_string(), true)
                }
                None => (lexical, false),
            }
        } else {
            (lexical, true)
        };
        let lexical = if negative {
            let lexical = lexical.trim();
            match lexical.strip_prefix('-') {
                Some(magnitude) => magnitude.to_string(),
                None => format!("-{}", lexical.strip_prefix('+').unwrap_or(lexical)),
            }
        } else {
            lexical
        };
        if is_integral_token && let Ok(integer) = lexical.parse::<i64>() {
            return Ok(SqlValueLiteral::Integer(integer));
        }
        Ok(SqlValueLiteral::NumericText(lexical))
    }

    /// Convert one `SqlExpr` into a single `Condition` — a `Nested` node for an
    /// AND/OR subtree, a leaf otherwise.
    fn expr_to_condition_dml(&self, expr: &SqlExpr) -> Result<Condition> {
        match expr {
            SqlExpr::Nested(inner) => self.expr_to_condition_dml(inner),
            SqlExpr::BinaryOp {
                op: BinaryOperator::And,
                ..
            } => Ok(Condition::Nested {
                conditions: self.flatten_conditions_for_op(expr, LogicalOperator::And)?,
                operator: LogicalOperator::And,
            }),
            SqlExpr::BinaryOp {
                op: BinaryOperator::Or,
                ..
            } => Ok(Condition::Nested {
                conditions: self.flatten_conditions_for_op(expr, LogicalOperator::Or)?,
                operator: LogicalOperator::Or,
            }),
            SqlExpr::BinaryOp { left, op, right } => {
                let column = self.expr_to_column_name_dml(left)?;
                let operator = self.convert_comparison_op_dml(op)?;
                let value = self.convert_predicate_literal(right)?;
                Ok(Condition::Comparison {
                    column,
                    operator,
                    value,
                })
            }
            SqlExpr::InList {
                expr,
                list,
                negated,
            } => {
                let column = self.expr_to_column_name_dml(expr)?;
                let values = list
                    .iter()
                    .map(|e| self.convert_predicate_literal(e))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Condition::In {
                    column,
                    values,
                    negated: *negated,
                })
            }
            SqlExpr::Between {
                expr,
                negated,
                low,
                high,
            } => {
                let column = self.expr_to_column_name_dml(expr)?;
                Ok(Condition::Between {
                    column,
                    low: self.convert_predicate_literal(low)?,
                    high: self.convert_predicate_literal(high)?,
                    negated: *negated,
                })
            }
            SqlExpr::IsNull(inner) => Ok(Condition::IsNull {
                column: self.expr_to_column_name_dml(inner)?,
                negated: false,
            }),
            SqlExpr::IsNotNull(inner) => Ok(Condition::IsNull {
                column: self.expr_to_column_name_dml(inner)?,
                negated: true,
            }),
            SqlExpr::Like {
                expr,
                pattern,
                negated,
                ..
            } => Ok(Condition::Like {
                column: self.expr_to_column_name_dml(expr)?,
                pattern: self.extract_like_pattern(pattern)?,
                negated: *negated,
            }),
            _ => Err(anyhow!("Unsupported WHERE expression: {:?}", expr)),
        }
    }

    fn binary_op_matches_logical(op: &BinaryOperator, logical: LogicalOperator) -> bool {
        matches!(
            (op, logical),
            (BinaryOperator::And, LogicalOperator::And) | (BinaryOperator::Or, LogicalOperator::Or)
        )
    }

    /// Extract LIKE pattern string; `None` for a NULL pattern, which makes
    /// LIKE and NOT LIKE unknown (it used to be a parse error).
    fn extract_like_pattern(&self, pattern: &SqlExpr) -> Result<Option<String>> {
        match pattern {
            SqlExpr::Value(value_with_span) => match &value_with_span.value {
                Value::SingleQuotedString(s) => Ok(Some(s.clone())),
                Value::DoubleQuotedString(s) => Ok(Some(s.clone())),
                Value::Null => Ok(None),
                _ => Err(anyhow!("LIKE pattern must be a string")),
            },
            _ => Err(anyhow!("LIKE pattern must be a string literal")),
        }
    }

    /// Extract column name from expression (for DML)
    fn expr_to_column_name_dml(&self, expr: &SqlExpr) -> Result<String> {
        match expr {
            SqlExpr::Identifier(ident) => Ok(ident.value.clone()),
            SqlExpr::CompoundIdentifier(parts) => Ok(parts
                .iter()
                .map(|p| p.value.clone())
                .collect::<Vec<_>>()
                .join(".")),
            _ => Err(anyhow!("Expected column name, got {:?}", expr)),
        }
    }

    /// Convert comparison operator (for DML)
    fn convert_comparison_op_dml(&self, op: &BinaryOperator) -> Result<DmlComparisonOperator> {
        match op {
            BinaryOperator::Eq => Ok(DmlComparisonOperator::Equal),
            BinaryOperator::NotEq => Ok(DmlComparisonOperator::NotEqual),
            BinaryOperator::Lt => Ok(DmlComparisonOperator::LessThan),
            BinaryOperator::LtEq => Ok(DmlComparisonOperator::LessThanOrEqual),
            BinaryOperator::Gt => Ok(DmlComparisonOperator::GreaterThan),
            BinaryOperator::GtEq => Ok(DmlComparisonOperator::GreaterThanOrEqual),
            _ => Err(anyhow!("Not a comparison operator: {:?}", op)),
        }
    }

    /// Determine the logical operator from an expression (for DML)
    fn determine_logical_operator_dml(&self, expr: &SqlExpr) -> LogicalOperator {
        match expr {
            SqlExpr::BinaryOp {
                op: BinaryOperator::Or,
                ..
            } => LogicalOperator::Or,
            _ => LogicalOperator::And, // Default to AND
        }
    }
}

/// An exact decimal for folding `NUMERIC` arithmetic: the value
/// `coeff * 10^exp`. Kept as an i128 coefficient and a small exponent so the
/// fold is exact where a terminating decimal is; beyond that range the fold
/// declines and the caller keeps its previous behavior.
#[derive(Clone, Copy)]
struct DecimalFrac {
    coeff: i128,
    exp: i32,
}

impl DecimalFrac {
    fn from_literal(value: &SqlValueLiteral) -> Option<Self> {
        match value {
            SqlValueLiteral::Integer(i) => Some(Self {
                coeff: i128::from(*i),
                exp: 0,
            }),
            SqlValueLiteral::NumericText(text) => Self::parse(text),
            _ => None,
        }
    }

    fn parse(text: &str) -> Option<Self> {
        let (negative, integer_part, fraction_part, exponent) =
            crate::services::dml::DmlService::decimal_token(text)?;
        let exponent = i32::try_from(exponent).ok()?;
        let coeff: i128 = format!("{integer_part}{fraction_part}").parse().ok()?;
        let coeff = if negative { -coeff } else { coeff };
        let exp = exponent.checked_sub(i32::try_from(fraction_part.len()).ok()?)?;
        // Keep any later 10^exp widening within i128's ~38 digits.
        if !(-38..=38).contains(&exp) {
            return None;
        }
        Some(Self { coeff, exp })
    }

    fn is_zero(self) -> bool {
        self.coeff == 0
    }

    fn pow10(exp: u32) -> Option<i128> {
        i128::from(10).checked_pow(exp)
    }

    fn aligned(self, other: Self) -> Option<(i128, i128, i32)> {
        let exp = self.exp.min(other.exp);
        let a = self
            .coeff
            .checked_mul(Self::pow10((self.exp - exp) as u32)?)?;
        let b = other
            .coeff
            .checked_mul(Self::pow10((other.exp - exp) as u32)?)?;
        Some((a, b, exp))
    }

    fn add(self, other: Self) -> Option<Self> {
        let (a, b, exp) = self.aligned(other)?;
        Some(Self {
            coeff: a.checked_add(b)?,
            exp,
        })
    }

    fn sub(self, other: Self) -> Option<Self> {
        let (a, b, exp) = self.aligned(other)?;
        Some(Self {
            coeff: a.checked_sub(b)?,
            exp,
        })
    }

    fn mul(self, other: Self) -> Option<Self> {
        Some(Self {
            coeff: self.coeff.checked_mul(other.coeff)?,
            exp: self.exp.checked_add(other.exp)?,
        })
    }

    fn div(self, other: Self) -> Option<Self> {
        // Long division counts significant digits, not leading zeroes.
        // A fixed multiplier can turn 1e25 / 2e25 into zero before the
        // exponents are applied. Keep up to 38 significant digits in i128.
        let divisor = other.coeff.unsigned_abs();
        let mut rem = self.coeff.unsigned_abs().checked_rem(divisor)?;
        let mut coeff = self.coeff.checked_div(other.coeff)?;
        let mut exp = self.exp.checked_sub(other.exp)?;
        let negative = (self.coeff < 0) != (other.coeff < 0);
        while rem != 0 && coeff.unsigned_abs() < 10_u128.pow(37) {
            // Compute (10 * rem) / divisor without overflowing u128.
            // Each sum is below twice the magnitude of an i128.
            let mut digit = 0;
            let mut next = 0;
            for _ in 0..10 {
                next += rem;
                if next >= divisor {
                    next -= divisor;
                    digit += 1;
                }
            }
            rem = next;
            coeff = coeff
                .checked_mul(10)?
                .checked_add(if negative { -digit } else { digit })?;
            exp = exp.checked_sub(1)?;
        }
        Some(Self { coeff, exp })
    }

    /// `self % other` as numeric_mod: the remainder of the quotient truncated
    /// toward zero, at the larger of the two scales (`5 % 2.0` is `1.0`,
    /// `-7.5 % 2` is `-1.5`, `MIN % -1` is `0`).
    fn rem(self, other: Self) -> Option<Self> {
        let (a, b, exp) = self.aligned(other)?;
        let quotient = a.checked_div(b)?;
        Some(Self {
            coeff: a.checked_sub(quotient.checked_mul(b)?)?,
            exp,
        })
    }

    // PostgreSQL estimates the quotient weight from the leading base-10000
    // digits and retains at least 16 significant digits and both input scales.
    fn division_scale(self, other: Self) -> i32 {
        let leading = |v: Self| {
            if v.coeff == 0 {
                return (0, 0);
            }
            let digits = v.coeff.unsigned_abs().to_string();
            let power = digits.len() as i32 - 1 + v.exp;
            let width = power.rem_euclid(4) as usize + 1;
            let first = digits
                .bytes()
                .chain(std::iter::repeat(b'0'))
                .take(width)
                .fold(0, |n, b| n * 10 + i32::from(b - b'0'));
            (power.div_euclid(4), first)
        };
        let (lw, ld) = leading(self);
        let (rw, rd) = leading(other);
        let weight = lw - rw - i32::from(ld <= rd);
        (16 - 4 * weight).max(-self.exp).max(-other.exp).max(0)
    }

    // Numeric output retains the result scale, including trailing zeroes.
    fn to_text(mut self, scale: i32) -> String {
        if self.exp < -scale {
            let removed = (-scale - self.exp) as u32;
            self.coeff = match Self::pow10(removed) {
                Some(divisor) => {
                    let round = (self.coeff % divisor).abs() >= divisor / 2;
                    self.coeff / divisor + if round { self.coeff.signum() } else { 0 }
                }
                None => 0,
            };
            self.exp = -scale;
        }
        let negative = self.coeff < 0;
        let mut digits = self.coeff.unsigned_abs().to_string();
        digits.extend(std::iter::repeat_n('0', (self.exp + scale) as usize));
        let fraction = scale as usize;
        if digits.len() <= fraction {
            digits = format!("{}{}", "0".repeat(fraction + 1 - digits.len()), digits);
        }
        let at = digits.len() - fraction;
        let integer_part = digits[..at].trim_start_matches('0');
        let integer_part = if integer_part.is_empty() {
            "0"
        } else {
            integer_part
        };
        let fraction_part = &digits[at..];
        let mut out = if fraction_part.is_empty() {
            integer_part.to_string()
        } else {
            format!("{integer_part}.{fraction_part}")
        };
        if negative {
            out.insert(0, '-');
        }
        out
    }
}

/// The outcome of folding constant integer arithmetic in a predicate.
enum FoldedInteger {
    Value(FoldedInt),
    /// Quoted integer text on its own: untyped, it takes the width of the
    /// operand it is combined with (both untyped: int4, as PostgreSQL infers).
    Untyped(i64),
    /// Any NULL operand: the arithmetic, and the comparison that reads it,
    /// are NULL — no row satisfies them.
    Null,
    /// Not constant integer arithmetic: the caller refuses it.
    NotConstant,
}

impl FoldedInteger {
    /// `self op rhs` at the widest operand's width, as PostgreSQL types the
    /// arithmetic: a result the width cannot hold is 22003 `<type> out of
    /// range`, a zero divisor 22012 `division by zero`.
    fn arithmetic(self, op: BinaryOperator, rhs: FoldedInteger) -> Result<Self> {
        if matches!(self, Self::Null) || matches!(rhs, Self::Null) {
            return Ok(Self::Null);
        }
        // Each side as its value and its width (`None`: untyped text).
        let side = |side: &Self| match side {
            Self::Value(folded) => Some((folded.value, Some(folded.width))),
            Self::Untyped(value) => Some((*value, None)),
            // NULL is settled above; anything else is not constant.
            _ => None,
        };
        let Some((left, left_width)) = side(&self) else {
            return Ok(Self::NotConstant);
        };
        let Some((right, right_width)) = side(&rhs) else {
            return Ok(Self::NotConstant);
        };
        let width = match (left_width, right_width) {
            (Some(left), Some(right)) => left.max(right),
            (Some(width), None) | (None, Some(width)) => width,
            // Two untyped operands choose no operator, as PostgreSQL says
            // (`'2' - '1'` is 42725; the fold used to read both as int4).
            (None, None) => {
                return match op {
                    BinaryOperator::Plus
                    | BinaryOperator::Minus
                    | BinaryOperator::Multiply
                    | BinaryOperator::Divide
                    | BinaryOperator::Modulo => Err(operator_not_unique(&op, "unknown")),
                    _ => Ok(Self::NotConstant),
                };
            }
        };
        // An untyped text takes the other operand's type: a value that type
        // cannot hold is PostgreSQL's coercion error.
        for (value, typed) in [(left, left_width), (right, right_width)] {
            if typed.is_none() && !width.holds(value) {
                return Err(untyped_out_of_range(value, width));
            }
        }
        let value = match op {
            BinaryOperator::Plus => left.checked_add(right),
            BinaryOperator::Minus => left.checked_sub(right),
            BinaryOperator::Multiply => left.checked_mul(right),
            BinaryOperator::Divide | BinaryOperator::Modulo => {
                if right == 0 {
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::DivisionByZero,
                        "division by zero",
                    )
                    .into());
                }
                if matches!(op, BinaryOperator::Divide) {
                    left.checked_div(right)
                } else {
                    // `x % -1` is 0 for every x (int8mod special-cases -1);
                    // `checked_rem` reports i64::MIN % -1 as an overflow
                    // because the quotient would be, the remainder is 0.
                    left.checked_rem(right).or(Some(0))
                }
            }
            _ => return Ok(Self::NotConstant),
        }
        .ok_or_else(int64_out_of_range)?;
        FoldedInt { value, width }.checked().map(Self::Value)
    }
}

/// The integer width a folded operand or result has: the type PostgreSQL
/// gives it, whose range the result must fit.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum IntWidth {
    Int2,
    Int4,
    Int8,
}

impl IntWidth {
    fn name(self) -> &'static str {
        match self {
            Self::Int2 => "smallint",
            Self::Int4 => "integer",
            Self::Int8 => "bigint",
        }
    }

    fn holds(self, value: i64) -> bool {
        match self {
            Self::Int2 => i16::try_from(value).is_ok(),
            Self::Int4 => i32::try_from(value).is_ok(),
            Self::Int8 => true,
        }
    }
}

/// A folded integer value and the width it was typed at.
struct FoldedInt {
    value: i64,
    width: IntWidth,
}

impl FoldedInt {
    /// A bare integer literal: int4 while it fits, int8 beyond.
    fn literal(value: i64) -> Self {
        Self {
            value,
            width: if IntWidth::Int4.holds(value) {
                IntWidth::Int4
            } else {
                IntWidth::Int8
            },
        }
    }

    fn checked(self) -> Result<Self> {
        if self.width.holds(self.value) {
            Ok(self)
        } else {
            Err(out_of_range(self.width))
        }
    }

    fn negated(self) -> Result<Self> {
        Self {
            value: self.value.checked_neg().ok_or_else(int64_out_of_range)?,
            width: self.width,
        }
        .checked()
    }
}

/// 42725: an operator whose operands are all unknown — two quoted texts —
/// chooses no candidate (`operator is not unique: unknown - unknown`).
fn operator_not_unique(op: &BinaryOperator, operand: &str) -> anyhow::Error {
    let symbol = match op {
        BinaryOperator::Plus => "+",
        BinaryOperator::Minus => "-",
        BinaryOperator::Multiply => "*",
        BinaryOperator::Divide => "/",
        BinaryOperator::Modulo => "%",
        _ => "op",
    };
    RelationalConstraintViolation::new(
        RelationalConstraintKind::AmbiguousFunction,
        format!("operator is not unique: {operand} {symbol} {operand}"),
    )
    .into()
}

/// 42725 for `- '1'`: a negation of an unknown operand, with no other operand
/// to take a type from (`operator is not unique: - unknown`).
fn unary_minus_unknown() -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::AmbiguousFunction,
        "operator is not unique: - unknown",
    )
    .into()
}

fn out_of_range(width: IntWidth) -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::NumericValueOutOfRange,
        format!("{} out of range", width.name()),
    )
    .into()
}

fn untyped_out_of_range(value: i64, width: IntWidth) -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::NumericValueOutOfRange,
        format!(
            "value \"{value}\" is out of range for type {}",
            width.name()
        ),
    )
    .into()
}

/// The one 64-bit overflow integer arithmetic has: `i64::MIN / -1`.
fn int64_out_of_range() -> anyhow::Error {
    out_of_range(IntWidth::Int8)
}

impl Default for SqlFrontendParser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ddl_alter_table_set_data_type_supports_jsonb() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_ddl("ALTER TABLE demo ALTER COLUMN payload SET DATA TYPE JSONB;")
            .expect("expected ddl parse to succeed")
            .expect("expected alter table ddl");

        if let DdlStatement::AlterTable {
            table_name,
            changes,
            ..
        } = statement
        {
            assert_eq!(table_name, "demo");
            assert_eq!(changes.len(), 1);

            match &changes[0] {
                AlterTableChange::ChangeType {
                    column_name,
                    new_type,
                } => {
                    assert_eq!(column_name, "payload");
                    assert!(matches!(new_type, SqlDataType::Jsonb));
                }
                _ => panic!("expected change type for JSONB"),
            }
        } else {
            panic!("expected alter table statement");
        }
    }

    #[test]
    fn parse_ddl_alter_table_normalizes_quoted_identifiers() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_ddl(
                "ALTER TABLE \"Tenant One\".\"Event Store\" \
                 ALTER COLUMN \"Payload Field\" SET DATA TYPE JSONB;",
            )
            .expect("expected ddl parse to succeed")
            .expect("expected alter table ddl");

        match statement {
            DdlStatement::AlterTable {
                table_name,
                changes,
            } => {
                assert_eq!(table_name, "Tenant One.Event Store");
                assert_eq!(changes.len(), 1);
                match &changes[0] {
                    AlterTableChange::ChangeType {
                        column_name,
                        new_type,
                    } => {
                        assert_eq!(column_name, "Payload Field");
                        assert!(matches!(new_type, SqlDataType::Jsonb));
                    }
                    other => panic!("expected ChangeType, got {other:?}"),
                }
            }
            other => panic!("expected AlterTable, got {other:?}"),
        }

        let statement = parser
            .parse_ddl(
                "ALTER TABLE \"Tenant One\".\"Event Store\" \
                 RENAME COLUMN \"Payload Field\" TO \"Payload Body\";",
            )
            .expect("expected ddl parse to succeed")
            .expect("expected alter table ddl");

        match statement {
            DdlStatement::AlterTable {
                table_name,
                changes,
            } => {
                assert_eq!(table_name, "Tenant One.Event Store");
                assert_eq!(changes.len(), 1);
                match &changes[0] {
                    AlterTableChange::RenameColumn { old_name, new_name } => {
                        assert_eq!(old_name, "Payload Field");
                        assert_eq!(new_name, "Payload Body");
                    }
                    other => panic!("expected RenameColumn, got {other:?}"),
                }
            }
            other => panic!("expected AlterTable, got {other:?}"),
        }

        let statement = parser
            .parse_ddl(
                "ALTER TABLE \"Tenant One\".\"Event Store\" \
                 ADD CONSTRAINT \"Unique Payload\" UNIQUE (\"Payload Field\");",
            )
            .expect("expected ddl parse to succeed")
            .expect("expected alter table ddl");

        match statement {
            DdlStatement::AlterTable {
                table_name,
                changes,
            } => {
                assert_eq!(table_name, "Tenant One.Event Store");
                assert_eq!(changes.len(), 1);
                match &changes[0] {
                    AlterTableChange::AddConstraint {
                        constraint_name,
                        constraint: TableConstraint::Unique { columns },
                    } => {
                        assert_eq!(constraint_name.as_deref(), Some("Unique Payload"));
                        assert_eq!(columns, &vec!["Payload Field".to_string()]);
                    }
                    other => panic!("expected UNIQUE AddConstraint, got {other:?}"),
                }
            }
            other => panic!("expected AlterTable, got {other:?}"),
        }

        let statement = parser
            .parse_ddl(
                "ALTER TABLE \"Tenant One\".\"Event Store\" \
                 ADD CONSTRAINT \"FK Payload Parent\" FOREIGN KEY (\"Payload Field\") \
                 REFERENCES \"Tenant One\".\"Parent Store\" (\"Parent Id\");",
            )
            .expect("expected ddl parse to succeed")
            .expect("expected alter table ddl");

        match statement {
            DdlStatement::AlterTable {
                table_name,
                changes,
            } => {
                assert_eq!(table_name, "Tenant One.Event Store");
                assert_eq!(changes.len(), 1);
                match &changes[0] {
                    AlterTableChange::AddConstraint {
                        constraint_name,
                        constraint:
                            TableConstraint::ForeignKey {
                                columns,
                                references_table,
                                references_columns,
                                ..
                            },
                    } => {
                        assert_eq!(constraint_name.as_deref(), Some("FK Payload Parent"));
                        assert_eq!(columns, &vec!["Payload Field".to_string()]);
                        assert_eq!(references_table, "Tenant One.Parent Store");
                        assert_eq!(references_columns, &vec!["Parent Id".to_string()]);
                    }
                    other => panic!("expected FOREIGN KEY AddConstraint, got {other:?}"),
                }
            }
            other => panic!("expected AlterTable, got {other:?}"),
        }

        let statement = parser
            .parse_ddl(
                "ALTER TABLE \"Tenant One\".\"Event Store\" \
                 DROP CONSTRAINT \"Unique Payload\";",
            )
            .expect("expected ddl parse to succeed")
            .expect("expected alter table ddl");

        match statement {
            DdlStatement::AlterTable {
                table_name,
                changes,
            } => {
                assert_eq!(table_name, "Tenant One.Event Store");
                assert_eq!(changes.len(), 1);
                match &changes[0] {
                    AlterTableChange::DropConstraint { constraint_name } => {
                        assert_eq!(constraint_name, "Unique Payload");
                    }
                    other => panic!("expected DropConstraint, got {other:?}"),
                }
            }
            other => panic!("expected AlterTable, got {other:?}"),
        }
    }

    #[test]
    fn parse_ddl_create_table_supports_jsonb() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_ddl("CREATE TABLE demo (payload JSONB);")
            .expect("expected ddl parse to succeed")
            .expect("expected create table ddl");

        if let DdlStatement::CreateTable {
            table_name,
            columns,
            ..
        } = statement
        {
            assert_eq!(table_name, "demo");
            assert_eq!(columns.len(), 1);
            assert_eq!(columns[0].name, "payload");
            assert!(matches!(columns[0].data_type, SqlDataType::Jsonb));
        } else {
            panic!("expected create table statement");
        }
    }

    #[test]
    fn parse_ddl_create_table_supports_jsonb_with_additional_columns() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_ddl("CREATE TABLE demo (id INT, payload JSONB);")
            .expect("expected ddl parse to succeed")
            .expect("expected create table ddl");

        if let DdlStatement::CreateTable {
            table_name,
            columns,
            ..
        } = statement
        {
            assert_eq!(table_name, "demo");
            assert_eq!(columns.len(), 2);
            assert_eq!(columns[0].name, "id");
            assert_eq!(columns[1].name, "payload");
            assert!(matches!(columns[1].data_type, SqlDataType::Jsonb));
        } else {
            panic!("expected create table statement");
        }
    }

    #[test]
    fn parse_ddl_create_table_lowers_catalog_options_and_table_primary_key() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_ddl(
                "CREATE TABLE IF NOT EXISTS \"agent_store\" (
                    \"record_id\" TEXT NOT NULL,
                    \"payload\" JSONB NOT NULL DEFAULT '{}'::jsonb,
                    \"embedding\" VECTOR(384),
                    PRIMARY KEY (\"record_id\")
                ) WITH (
                    storage_engine = 'VIPER',
                    layout = 'columnar',
                    xcatalog_namespace = 'agentic.demo',
                    schema_kind = 'agentic_mixed'
                );",
            )
            .expect("expected ddl parse to succeed")
            .expect("expected create table ddl");

        if let DdlStatement::CreateTable {
            table_name,
            columns,
            if_not_exists,
            properties,
            ..
        } = statement
        {
            assert_eq!(table_name, "agent_store");
            assert!(if_not_exists);
            assert_eq!(
                properties.get("storage_engine").map(String::as_str),
                Some("VIPER")
            );
            assert_eq!(
                properties.get("layout").map(String::as_str),
                Some("columnar")
            );
            assert_eq!(
                properties.get("xcatalog_namespace").map(String::as_str),
                Some("agentic.demo")
            );
            let record_id = columns
                .iter()
                .find(|column| column.name == "record_id")
                .expect("record_id column should parse");
            assert!(record_id.primary_key);
            assert!(!record_id.nullable);
            assert!(matches!(
                columns
                    .iter()
                    .find(|column| column.name == "payload")
                    .expect("payload column")
                    .data_type,
                SqlDataType::Jsonb
            ));
            assert!(matches!(
                columns
                    .iter()
                    .find(|column| column.name == "embedding")
                    .expect("embedding column")
                    .data_type,
                SqlDataType::Vector { dimension: 384 }
            ));
        } else {
            panic!("expected create table statement");
        }
    }

    #[test]
    fn parse_ddl_create_table_supports_tpcc_constraints() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_ddl(
                "CREATE TABLE customer (
                    c_w_id int NOT NULL,
                    c_d_id int NOT NULL,
                    c_id int NOT NULL,
                    c_credit char(2) NOT NULL,
                    c_since timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (c_w_id, c_d_id) REFERENCES district (d_w_id, d_id) ON DELETE CASCADE,
                    PRIMARY KEY (c_w_id, c_d_id, c_id),
                    UNIQUE (c_w_id, c_d_id, c_id)
                );",
            )
            .expect("expected tpcc ddl parse to succeed")
            .expect("expected create table ddl");

        let DdlStatement::CreateTable {
            table_name,
            columns,
            constraints,
            ..
        } = statement
        else {
            panic!("expected create table statement");
        };

        assert_eq!(table_name, "customer");
        assert!(matches!(
            columns
                .iter()
                .find(|column| column.name == "c_credit")
                .expect("char column")
                .data_type,
            SqlDataType::Varchar {
                max_length: Some(2)
            }
        ));
        assert_eq!(
            columns
                .iter()
                .filter(|column| column.primary_key)
                .map(|column| column.name.as_str())
                .collect::<Vec<_>>(),
            vec!["c_w_id", "c_d_id", "c_id"]
        );
        assert!(constraints.iter().any(|constraint| matches!(
            constraint,
            TableConstraint::ForeignKey {
                columns,
                references_table,
                references_columns,
                ..
            } if columns == &vec!["c_w_id".to_string(), "c_d_id".to_string()]
                && references_table == "district"
                && references_columns == &vec!["d_w_id".to_string(), "d_id".to_string()]
        )));
        assert!(constraints.iter().any(|constraint| matches!(
            constraint,
            TableConstraint::Unique { columns }
                if columns == &vec![
                    "c_w_id".to_string(),
                    "c_d_id".to_string(),
                    "c_id".to_string()
                ]
        )));
    }

    #[test]
    fn parse_dml_insert_supports_jsonb_cast_default_and_vector_literal() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml(
                "INSERT INTO \"agent_store\" (\"record_id\", payload, embedding)
                 VALUES ('r1', '{}'::jsonb, '[0.1, 0.2]'::vector(2)),
                        ('r2', DEFAULT, '[0.3, 0.4]'::vector);",
            )
            .expect("expected dml parse to succeed")
            .expect("expected insert dml");

        match statement {
            DmlStatement::Insert {
                table_name,
                columns,
                values,
            } => {
                assert_eq!(table_name, "agent_store");
                assert_eq!(columns, vec!["record_id", "payload", "embedding"]);
                assert_eq!(values.len(), 2);
                assert!(matches!(values[0][1], SqlValueLiteral::String(_)));
                assert!(matches!(values[1][1], SqlValueLiteral::Default));
                assert!(matches!(values[0][2], SqlValueLiteral::String(_)));
            }
            other => panic!("expected insert statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_upsert_preserves_conflict_columns_and_update_assignments() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml(
                "INSERT INTO \"agent_store\" (\"record_id\", payload, embedding)
                 VALUES ('r1', '{\"kind\":\"memory\"}'::jsonb, '[0.1, 0.2]'::vector(2))
                 ON CONFLICT (\"record_id\") DO UPDATE
                 SET \"payload\" = excluded.payload,
                     \"embedding\" = excluded.embedding;",
            )
            .expect("expected dml parse to succeed")
            .expect("expected upsert dml");

        match statement {
            DmlStatement::Upsert {
                table_name,
                columns,
                on_conflict,
                ..
            } => {
                assert_eq!(table_name, "agent_store");
                assert_eq!(columns, vec!["record_id", "payload", "embedding"]);
                assert_eq!(
                    on_conflict.target,
                    OnConflictTarget::Columns(vec!["record_id".to_string()])
                );
                assert_eq!(on_conflict.target_qualifier, "agent_store");
                let DmlOnConflictAction::DoUpdate {
                    assignments,
                    selection,
                } = on_conflict.action
                else {
                    panic!("expected DO UPDATE");
                };
                assert!(selection.is_none());
                assert_eq!(assignments.len(), 2);
                assert_eq!(assignments[0].0, "payload");
                assert_eq!(assignments[0].1.to_string(), "excluded.payload");
                assert_eq!(assignments[1].0, "embedding");
                assert_eq!(assignments[1].1.to_string(), "excluded.embedding");
            }
            other => panic!("expected upsert statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_upsert_do_nothing_preserves_conflict_columns() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml(
                "INSERT INTO agent_store (record_id, payload)
                 VALUES ('r1', DEFAULT)
                 ON CONFLICT (record_id) DO NOTHING;",
            )
            .expect("expected dml parse to succeed")
            .expect("expected upsert dml");

        match statement {
            DmlStatement::Upsert { on_conflict, .. } => {
                assert_eq!(
                    on_conflict.target,
                    OnConflictTarget::Columns(vec!["record_id".to_string()])
                );
                assert!(matches!(on_conflict.action, DmlOnConflictAction::DoNothing));
            }
            other => panic!("expected upsert statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_insert_select_lowers_to_copy_plan() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml(
                "INSERT INTO facts (id, payload)
                 SELECT id, payload FROM staging WHERE tenant_id = 'acme';",
            )
            .expect("expected dml parse to succeed")
            .expect("expected insert-select dml");

        match statement {
            DmlStatement::InsertSelect { plan, columns } => {
                assert_eq!(columns, vec!["id", "payload"]);
                assert_eq!(plan.target.name, "facts");
                assert!(matches!(
                    plan.write_mode,
                    crate::query::table_write_plan::WriteMode::Append
                ));
                match plan.source {
                    crate::query::table_write_plan::ReadSource::QuerySql(sql) => {
                        assert!(sql.contains("SELECT id, payload FROM staging"));
                    }
                    other => panic!("expected query source, got {other:?}"),
                }
            }
            other => panic!("expected insert-select statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_simple_insert_select_star_lowers_to_catalog_table_source() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml("INSERT INTO facts SELECT * FROM staging;")
            .expect("expected dml parse to succeed")
            .expect("expected insert-select dml");

        match statement {
            DmlStatement::InsertSelect { plan, columns } => {
                assert!(columns.is_empty());
                assert_eq!(plan.target.name, "facts");
                match plan.source {
                    crate::query::table_write_plan::ReadSource::CatalogTable {
                        table,
                        snapshot,
                    } => {
                        assert_eq!(table.name, "staging");
                        assert!(table.namespace.is_empty());
                        assert!(matches!(
                            snapshot,
                            crate::query::table_write_plan::SnapshotRef::Latest
                        ));
                    }
                    other => panic!("expected catalog-table source, got {other:?}"),
                }
            }
            other => panic!("expected insert-select statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_insert_overwrite_select_lowers_to_overwrite_plan() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml("INSERT OVERWRITE facts SELECT * FROM staging;")
            .expect("expected dml parse to succeed")
            .expect("expected insert-overwrite dml");

        match statement {
            DmlStatement::InsertOverwrite { plan, columns } => {
                assert!(columns.is_empty());
                assert_eq!(plan.target.name, "facts");
                assert!(matches!(
                    plan.write_mode,
                    crate::query::table_write_plan::WriteMode::OverwriteTable
                ));
            }
            other => panic!("expected insert-overwrite statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_update_supports_quoted_catalog_names_jsonb_and_vector_literal() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml(
                "UPDATE \"agent_store\"
                 SET \"payload\" = '{\"kind\":\"updated\"}'::jsonb,
                     \"embedding\" = '[0.1, 0.2]'::vector(2)
                 WHERE \"record_id\" = 'r1';",
            )
            .expect("expected dml parse to succeed")
            .expect("expected update dml");

        match statement {
            DmlStatement::Update {
                table_name,
                assignments,
                where_clause: Some(where_clause),
            } => {
                assert_eq!(table_name, "agent_store");
                assert_eq!(assignments.len(), 2);
                assert_eq!(assignments[0].0, "payload");
                assert!(matches!(assignments[0].1, SqlValueLiteral::String(_)));
                assert_eq!(assignments[1].0, "embedding");
                assert!(matches!(assignments[1].1, SqlValueLiteral::String(_)));
                match &where_clause.conditions[0] {
                    Condition::Comparison { column, value, .. } => {
                        assert_eq!(column, "record_id");
                        assert!(matches!(value, SqlValueLiteral::String(id) if id == "r1"));
                    }
                    other => panic!("expected comparison condition, got {other:?}"),
                }
            }
            other => panic!("expected update statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_delete_preserves_catalog_primary_key_column() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml("DELETE FROM agent_store WHERE record_id IN ('r1', 'r2');")
            .expect("expected dml parse to succeed")
            .expect("expected delete dml");

        match statement {
            DmlStatement::Delete {
                table_name,
                where_clause: Some(where_clause),
            } => {
                assert_eq!(table_name, "agent_store");
                match &where_clause.conditions[0] {
                    Condition::In {
                        column,
                        values,
                        negated,
                    } => {
                        assert_eq!(column, "record_id");
                        assert_eq!(values.len(), 2);
                        assert!(!negated);
                    }
                    other => panic!("expected IN condition, got {other:?}"),
                }
            }
            other => panic!("expected delete statement, got {other:?}"),
        }
    }

    #[test]
    fn parse_dml_delete_unquotes_catalog_table_name() {
        let parser = SqlFrontendParser::new();

        let statement = parser
            .parse_dml("DELETE FROM \"agent_store\" WHERE record_id = 'r1';")
            .expect("expected dml parse to succeed")
            .expect("expected delete dml");

        match statement {
            DmlStatement::Delete { table_name, .. } => {
                assert_eq!(table_name, "agent_store");
            }
            other => panic!("expected delete statement, got {other:?}"),
        }
    }

    /// Constant integer arithmetic on a predicate's right side is evaluated
    /// (`0 - -5` is 5, and so is `0 - '-5'`, a bound `$1` of `-5`); other
    /// arithmetic is refused, and an overflow is an error.
    #[test]
    fn parse_select_where_clause_folds_constant_integer_arithmetic() {
        let parser = SqlFrontendParser::new();
        let value = |sql: &str| {
            let wc = parser
                .parse_select_where_clause(sql)
                .unwrap_or_else(|e| panic!("{sql}: {e}"))
                .expect("has WHERE");
            match &wc.conditions[0] {
                Condition::Comparison { value, .. } => value.clone(),
                other => panic!("{sql}: {other:?}"),
            }
        };
        for (sql, expected) in [
            ("SELECT id FROM t WHERE fl > 0 - -5", 5),
            ("SELECT id FROM t WHERE fl > 0-'-5'", 5),
            ("SELECT id FROM t WHERE fl > 0 - ' -5 '", 5),
            ("SELECT id FROM t WHERE fl > -(2 * 3 + 1)", -7),
            ("SELECT id FROM t WHERE fl > (10 - 4) - 1", 5),
            // Integer division truncates; a cast to bigint, or a literal past
            // int4, makes the arithmetic int8; an untyped operand takes the
            // other's type.
            ("SELECT id FROM t WHERE fl > 4 / 2", 2),
            ("SELECT id FROM t WHERE id = 7 / 2", 3),
            ("SELECT id FROM t WHERE id = CAST(2.5 AS INTEGER)", 3),
            (
                "SELECT id FROM t WHERE id = CAST(CAST(2.5 AS DOUBLE PRECISION) AS INTEGER)",
                2,
            ),
            ("SELECT id FROM t WHERE id = 7 % 4", 3),
            (
                "SELECT id FROM t WHERE id = 2147483647::bigint + 1",
                2_147_483_648,
            ),
            ("SELECT id FROM t WHERE id = 32767::smallint + 1", 32_768),
            (
                "SELECT id FROM t WHERE id = 9223372036854775806 + 1",
                9_223_372_036_854_775_807,
            ),
            (
                "SELECT id FROM t WHERE id = 2147483646 + '1'",
                2_147_483_647,
            ),
            // An untyped text takes the other operand's type: `'2' - 1` is 1.
            ("SELECT id FROM t WHERE id = '2' - 1", 1),
            // `x % -1` is 0 for every x (`int8mod` special-cases -1).
            ("SELECT id FROM t WHERE id = -9223372036854775808 % -1", 0),
            ("SELECT id FROM t WHERE id = -2147483648 % -1", 0),
        ] {
            assert!(
                matches!(value(sql), SqlValueLiteral::Integer(v) if v == expected),
                "{sql}: {:?}",
                value(sql)
            );
        }
        // The fold range-checks by its operands' type: int4 unless an operand
        // is int8 (22003), and a zero divisor is 22012 — PostgreSQL's answers.
        let sqlstate = |sql: &str| {
            let error = parser.parse_select_where_clause(sql).expect_err("refused");
            proximadb_catalog::relational::find_relational_constraint_violation(&error)
                .map(|violation| violation.sqlstate().to_string())
                .unwrap_or_else(|| format!("untyped: {error}"))
        };
        for (sql, code) in [
            ("SELECT id FROM t WHERE id = 2147483647 + 1", "22003"),
            ("SELECT id FROM t WHERE id = 2147483647 * 2", "22003"),
            ("SELECT id FROM t WHERE id = -(-2147483647 - 1)", "22003"),
            ("SELECT id FROM t WHERE id = 0 - -2147483648", "22003"),
            ("SELECT id FROM t WHERE id = -2147483648 / -1", "22003"),
            (
                "SELECT id FROM t WHERE id = 9223372036854775807 + 1",
                "22003",
            ),
            (
                "SELECT id FROM t WHERE id = 32767::smallint + 1::smallint",
                "22003",
            ),
            ("SELECT id FROM t WHERE id = '3000000000' + 1", "22003"),
            ("SELECT id FROM t WHERE id = 1 / 0", "22012"),
            ("SELECT id FROM t WHERE id = 1 % 0", "22012"),
            (
                "SELECT id FROM t WHERE fl > 9223372036854775807 + 1",
                "22003",
            ),
            // Two untyped texts choose no operator (`operator is not unique`).
            ("SELECT id FROM t WHERE id = '2' - '1'", "42725"),
            ("SELECT id FROM t WHERE id = '1' + '1'", "42725"),
            ("SELECT id FROM t WHERE id = - '1'", "42725"),
        ] {
            assert_eq!(sqlstate(sql), code, "{sql}");
        }
        for sql in [
            "SELECT id FROM t WHERE fl > 1.5 * 2",
            "SELECT id FROM t WHERE fl > 0 - 'x'",
            "SELECT id FROM t WHERE id = 7.0 / 2",
        ] {
            assert!(parser.parse_select_where_clause(sql).is_err(), "{sql}");
        }
        // NULL arithmetic folds to NULL: the comparison answers no row.
        for sql in [
            "SELECT id FROM t WHERE id = 0 - NULL",
            "SELECT id FROM t WHERE id = NULL + 1",
            "SELECT id FROM t WHERE fl > 1 + NULL",
        ] {
            let wc = parser
                .parse_select_where_clause(sql)
                .unwrap_or_else(|e| panic!("{sql}: {e}"))
                .expect("has WHERE");
            match &wc.conditions[0] {
                Condition::Comparison { value, .. } => {
                    assert!(matches!(value, SqlValueLiteral::Null), "{sql}: {value:?}")
                }
                other => panic!("{sql}: {other:?}"),
            }
        }
    }

    /// A cast to a float type makes its operand a float of that width — how
    /// Bind writes a float-typed parameter (`CAST('2.50' AS DOUBLE PRECISION)`,
    /// `CAST('1e3' AS REAL)`) — never the NUMERIC text it would otherwise be.
    #[test]
    fn parse_dml_float_casts_carry_the_width() {
        let parser = SqlFrontendParser::new();
        let DmlStatement::Insert { values, .. } = parser
            .parse_dml(
                "INSERT INTO t (a, b, c, d) VALUES (CAST('2.50' AS DOUBLE PRECISION), \
                 1e3::float8, CAST('0.10' AS REAL), 2.50)",
            )
            .expect("parse")
            .expect("insert")
        else {
            panic!("an INSERT");
        };
        assert!(
            matches!(&values[0][0], SqlValueLiteral::Float(f) if *f == 2.5),
            "{:?}",
            values[0][0]
        );
        assert!(
            matches!(&values[0][1], SqlValueLiteral::Float(f) if *f == 1000.0),
            "{:?}",
            values[0][1]
        );
        assert!(
            matches!(&values[0][2], SqlValueLiteral::Float32(f) if *f == 0.1),
            "{:?}",
            values[0][2]
        );
        assert!(
            matches!(&values[0][3], SqlValueLiteral::NumericText(text) if text == "2.50"),
            "{:?}",
            values[0][3]
        );
    }

    fn inserted_literal(sql: &str) -> Result<SqlValueLiteral> {
        match SqlFrontendParser::new().parse_dml(sql)? {
            Some(DmlStatement::Insert { values, .. }) => Ok(values[0][0].clone()),
            _ => Err(anyhow!("expected INSERT")),
        }
    }

    /// A cast to an integer type is an integer value, as PostgreSQL reads it:
    /// a NUMERIC token rounds half AWAY from zero (`CAST(2.5 AS int)` is 3),
    /// a float half to even (`CAST(2.5::float8 AS int)` is 2), text is read by
    /// the input function (`' 7 '` is 7, `'x'` 22P02) and a value past the type
    /// is 22003 — so a TEXT column receives `7`, never `7.0` or `007`.
    #[test]
    fn parse_dml_integer_casts_round_and_read_as_postgresql() {
        let value = inserted_literal;
        for (expression, expected) in [
            ("CAST(2.5 AS int)", 3),
            ("CAST(-2.5 AS bigint)", -3),
            ("CAST(0.5 AS int)", 1),
            ("CAST(2.5::float8 AS int)", 2),
            ("CAST(7.0 AS int)", 7),
            ("CAST(1e3 AS bigint)", 1000),
            ("CAST(' 7 ' AS int)", 7),
            ("CAST('+7' AS smallint)", 7),
            ("007::bigint", 7),
            ("40000::bigint", 40000),
            // A negative float rounded half to even keeps its sign.
            ("CAST('-2.5' AS DOUBLE PRECISION)::int", -2),
            ("CAST('-3.5' AS DOUBLE PRECISION)::int", -4),
            (
                "CAST('-2147483648.5' AS DOUBLE PRECISION)::int",
                -2147483648,
            ),
            ("CAST('-2.5' AS REAL)::int", -2),
            ("CAST('-0.5' AS DOUBLE PRECISION)::int", 0),
            // Text is read as the input function reads it: `_` separators and
            // the `0x` / `0o` / `0b` radix prefixes.
            ("CAST('1_000' AS int)", 1000),
            ("CAST('0x1F' AS int)", 31),
            ("CAST('0o17' AS smallint)", 15),
            ("CAST('0b101' AS bigint)", 5),
        ] {
            let got = value(&format!("INSERT INTO t (a) VALUES ({expression})"))
                .unwrap_or_else(|e| panic!("{expression}: {e}"));
            assert!(
                matches!(&got, SqlValueLiteral::Integer(v) if *v == expected),
                "{expression}: {got:?}"
            );
        }
        let sqlstate = |expression: &str| {
            value(&format!("INSERT INTO t (a) VALUES ({expression})")).expect_err("refused")
        };
        for (expression, code, message) in [
            (
                "CAST('x' AS int)",
                "22P02",
                "invalid input syntax for type integer: \"x\"",
            ),
            (
                "CAST('2.5' AS int)",
                "22P02",
                "invalid input syntax for type integer: \"2.5\"",
            ),
            (
                "CAST('' AS bigint)",
                "22P02",
                "invalid input syntax for type bigint: \"\"",
            ),
            (
                "CAST('3000000000' AS int)",
                "22003",
                "value \"3000000000\" is out of range for type integer",
            ),
            (
                "CAST('0x80000000' AS int)",
                "22003",
                "value \"0x80000000\" is out of range for type integer",
            ),
            (
                "CAST('1__000' AS int)",
                "22P02",
                "invalid input syntax for type integer: \"1__000\"",
            ),
            ("CAST(40000 AS smallint)", "22003", "smallint out of range"),
            ("CAST(2147483647.5 AS int)", "22003", "integer out of range"),
            (
                "CAST(1e30::float8 AS bigint)",
                "22003",
                "bigint out of range",
            ),
        ] {
            let error = sqlstate(expression);
            let violation =
                proximadb_catalog::relational::find_relational_constraint_violation(&error)
                    .unwrap_or_else(|| panic!("{expression}: untyped: {error}"));
            assert_eq!(violation.sqlstate(), code, "{expression}: {violation:?}");
            assert!(
                violation.message.ends_with(message),
                "{expression}: {}",
                violation.message
            );
        }
    }

    /// A cast to text or boolean keeps that type: `CAST(3.5 AS text)` is the
    /// text `3.5` (an integer column refuses it), `CAST(7.0 AS text)` is
    /// `7.0`, `CAST(1e3 AS text)` is `1000`, and `CAST('1' AS boolean)` is
    /// true where `CAST('2.5' AS boolean)` is 22P02.
    #[test]
    fn parse_dml_text_and_boolean_casts_keep_their_type() {
        let value = |expression: &str| {
            inserted_literal(&format!("INSERT INTO t (a) VALUES ({expression})"))
        };
        for (expression, expected) in [
            ("CAST(7.0 AS text)", "7.0"),
            ("CAST(7 AS text)", "7"),
            ("CAST(1e3 AS text)", "1000"),
            ("CAST(true AS text)", "true"),
            ("CAST('x' AS text)", "x"),
        ] {
            let got = value(expression).unwrap_or_else(|e| panic!("{expression}: {e}"));
            assert!(
                matches!(&got, SqlValueLiteral::String(text) if text == expected),
                "{expression}: {got:?}"
            );
        }
        for (expression, expected) in [
            ("CAST('true' AS boolean)", true),
            ("CAST(' off ' AS boolean)", false),
            ("CAST('1' AS boolean)", true),
            ("CAST(2 AS boolean)", true),
            ("CAST(0 AS boolean)", false),
        ] {
            let got = value(expression).unwrap_or_else(|e| panic!("{expression}: {e}"));
            assert!(
                matches!(&got, SqlValueLiteral::Boolean(flag) if *flag == expected),
                "{expression}: {got:?}"
            );
        }
        let error = value("CAST('2.5' AS boolean)").expect_err("refused");
        let violation = proximadb_catalog::relational::find_relational_constraint_violation(&error)
            .unwrap_or_else(|| panic!("CAST('2.5' AS boolean): untyped: {error}"));
        assert_eq!(violation.sqlstate(), "22P02", "{violation:?}");
        assert!(
            violation
                .message
                .ends_with("invalid input syntax for type boolean: \"2.5\""),
            "{}",
            violation.message
        );
    }

    /// Constant arithmetic in VALUES folds as PostgreSQL types it: two
    /// integers stay integers (division truncates, a zero divisor is 22012,
    /// an overflow 22003), a NUMERIC operand makes an exact decimal (`5 / 2.0`
    /// is `2.5`, which an integer column then rounds half away from zero), a
    /// float operand a float; a comparison is not arithmetic and is left for
    /// the frontend rather than reported as an overflow.
    #[test]
    fn parse_dml_folds_constant_arithmetic_with_sql_number_semantics() {
        let value = inserted_literal;
        let sql = |expression: &str| format!("INSERT INTO t (a) VALUES ({expression})");
        for (expression, expected) in [
            ("5 / 2", 2),
            ("-9223372036854775808 % -1", 0),
            ("2147483647::bigint + 1", 2147483648),
            ("-5 / 2", -2),
            ("7 % 4", 3),
            ("2 + 0.5::int", 3),
            ("2.5::int * 1", 3),
        ] {
            let got = value(&sql(expression)).unwrap_or_else(|e| panic!("{expression}: {e}"));
            assert!(
                matches!(&got, SqlValueLiteral::Integer(v) if *v == expected),
                "{expression}: {got:?}"
            );
        }
        for (expression, text) in [
            ("1.20 + 2.30", "3.50"),
            ("5 / 2.0", "2.5000000000000000"),
            (
                "1e25 / 20000000000000000000000000",
                "0.50000000000000000000",
            ),
            ("5.0 / 2", "2.5000000000000000"),
            ("-5.0 / 2", "-2.5000000000000000"),
            ("1e3 + 1", "1001"),
            ("5e-1 + 1", "1.5"),
            ("-7.5 % 2", "-1.5"),
            ("5.5 % 2.5", "0.5"),
        ] {
            let got = value(&sql(expression)).unwrap_or_else(|e| panic!("{expression}: {e}"));
            assert!(
                matches!(&got, SqlValueLiteral::NumericText(t) if t == text),
                "{expression}: {got:?}"
            );
        }
        assert!(matches!(value(&sql("NULL + 1")), Ok(SqlValueLiteral::Null)));
        let got = value(&sql("2.5::float8 + 1")).expect("a float");
        assert!(
            matches!(&got, SqlValueLiteral::Float(f) if *f == 3.5),
            "{got:?}"
        );
        for (expression, code) in [
            ("1 / 0", "22012"),
            ("1 % 0", "22012"),
            ("1.0 / 0", "22012"),
            ("1.0 / 0.0", "22012"),
            ("2147483647 + 1", "22003"),
            ("32767::smallint + 1::smallint", "22003"),
            ("32767.0::smallint + 1::smallint", "22003"),
            ("-CAST('-32768' AS SMALLINT)", "22003"),
            ("-CAST('-9223372036854775808' AS BIGINT)", "22003"),
            ("1e308::float8 * 2::float8", "22003"),
            ("1e-300::float8 * 1e-300::float8", "22003"),
            ("9223372036854775807 + 1", "22003"),
            ("-9223372036854775807 - 2", "22003"),
        ] {
            let error = value(&sql(expression)).expect_err("refused");
            let violation =
                proximadb_catalog::relational::find_relational_constraint_violation(&error)
                    .unwrap_or_else(|| panic!("{expression}: untyped: {error}"));
            assert_eq!(violation.sqlstate(), code, "{expression}: {violation:?}");
        }
        // Not arithmetic: no typed violation, the frontend's to lower.
        for expression in ["1 = 1", "1 AND 1", "'a' - 'b'", "TRUE + NULL"] {
            let error = value(&sql(expression)).expect_err("not folded");
            assert!(
                proximadb_catalog::relational::find_relational_constraint_violation(&error)
                    .is_none(),
                "{expression}: {error}"
            );
        }
    }

    /// A NULL LIKE pattern is a NULL pattern, not the string "NULL", and a
    /// cast to a float type in a WHERE is admitted like a numeric cast, as the
    /// exact token it carries.
    #[test]
    fn a_null_like_pattern_is_null_and_a_float_cast_is_admitted_in_where() {
        let parser = SqlFrontendParser::new();
        for (sql, negated) in [
            ("SELECT id FROM t WHERE txt NOT LIKE NULL", true),
            ("SELECT id FROM t WHERE txt LIKE NULL", false),
        ] {
            let clause = parser
                .parse_select_where_clause(sql)
                .unwrap_or_else(|e| panic!("{sql}: {e}"))
                .expect("has WHERE");
            let rendered = format!("{:?}", clause.conditions[0]);
            assert!(
                rendered.contains(&format!("pattern: None, negated: {negated}")),
                "{sql}: {rendered}"
            );
        }
        for (sql, expected) in [
            ("SELECT id FROM t WHERE fl > 2.5::float8", "2.5"),
            (
                "SELECT id FROM t WHERE fl > CAST('1e3' AS DOUBLE PRECISION)",
                "1e3",
            ),
            ("SELECT id FROM t WHERE fl > CAST('-2.5' AS REAL)", "-2.5"),
        ] {
            let clause = parser
                .parse_select_where_clause(sql)
                .unwrap_or_else(|e| panic!("{sql}: {e}"))
                .expect("has WHERE");
            let text = match &clause.conditions[0] {
                Condition::Comparison { value, .. } => match value {
                    SqlValueLiteral::NumericText(text) | SqlValueLiteral::String(text) => {
                        text.clone()
                    }
                    SqlValueLiteral::Float(f) => f.to_string(),
                    other => panic!("{sql}: {other:?}"),
                },
                other => panic!("{sql}: {other:?}"),
            };
            assert_eq!(text, expected, "{sql}");
        }
    }

    #[test]
    fn parse_select_where_clause_preserves_or_and_nested_grouping() {
        let parser = SqlFrontendParser::new();

        // Flat OR: faithful top-level Or operator + two conditions.
        let wc = parser
            .parse_select_where_clause("SELECT id FROM inv WHERE a = 1 OR b = 2")
            .expect("parse")
            .expect("has WHERE");
        assert!(matches!(wc.operator, LogicalOperator::Or));
        assert_eq!(wc.conditions.len(), 2);

        // Mixed AND/OR must NOT flatten: `a AND (b OR c)` →
        // top-level And of [Comparison(a), Nested{Or,[b,c]}].
        let wc = parser
            .parse_select_where_clause("SELECT id FROM inv WHERE a = 1 AND (b = 2 OR c = 3)")
            .expect("parse")
            .expect("has WHERE");
        assert!(matches!(wc.operator, LogicalOperator::And));
        assert_eq!(wc.conditions.len(), 2);
        assert!(matches!(wc.conditions[0], Condition::Comparison { .. }));
        match &wc.conditions[1] {
            Condition::Nested {
                conditions,
                operator,
            } => {
                assert!(matches!(operator, LogicalOperator::Or));
                assert_eq!(conditions.len(), 2);
            }
            other => panic!("expected nested OR subtree, got {other:?}"),
        }
    }

    #[test]
    fn postgres_select_where_keeps_quoted_case_and_folds_unquoted_columns() -> Result<()> {
        let parser = SqlFrontendParser::new();
        let clause = parser
            .parse_select_where_clause(
                r#"SELECT t.score FROM t WHERE t.SCORE = 3 AND "Score" = 7"#,
            )?
            .ok_or_else(|| anyhow!("expected a WHERE clause"))?;
        let [
            Condition::Comparison { column: folded, .. },
            Condition::Comparison { column: quoted, .. },
        ] = clause.conditions.as_slice()
        else {
            panic!("expected two predicates");
        };
        assert_eq!(folded, "t.score");
        assert_eq!(quoted, "Score");
        Ok(())
    }

    #[test]
    fn parse_select_where_clause_handles_no_where_and_non_select() {
        let parser = SqlFrontendParser::new();

        // Well-formed SELECT with no WHERE → Ok(None) (scan all).
        assert!(
            parser
                .parse_select_where_clause("SELECT id FROM inv")
                .expect("parse")
                .is_none()
        );

        // Non-SELECT statement → Err so the caller falls back to the legacy
        // string-predicate path rather than treating it as a query error.
        assert!(
            parser
                .parse_select_where_clause("UPDATE inv SET status = 'x' WHERE id = '1'")
                .is_err()
        );
    }

    #[test]
    fn parse_ddl_create_index_supports_default_btree() {
        let parser = SqlFrontendParser::new();

        let cases = [
            (
                "CREATE INDEX demo_payload_idx ON demo (payload);",
                "demo_payload_idx",
                "demo",
                vec!["payload".to_string()],
                false,
            ),
            (
                "CREATE INDEX IF NOT EXISTS \"Payload Index\" ON \"Tenant One\".\"Event Store\" (\"Payload Field\");",
                "Payload Index",
                "Tenant One.Event Store",
                vec!["Payload Field".to_string()],
                true,
            ),
        ];

        for (
            sql,
            expected_index_name,
            expected_table_name,
            expected_columns,
            expected_if_not_exists,
        ) in cases
        {
            let statement = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("parse failed for `{sql}`: {e}"))
                .expect("expected create index ddl");

            if let DdlStatement::CreateIndex {
                index_name,
                table_name,
                columns,
                index_type,
                if_not_exists,
                ..
            } = statement
            {
                assert_eq!(
                    index_name, expected_index_name,
                    "index mismatch for `{sql}`"
                );
                assert_eq!(
                    table_name, expected_table_name,
                    "table mismatch for `{sql}`"
                );
                assert_eq!(columns, expected_columns, "columns mismatch for `{sql}`");
                assert!(matches!(index_type, IndexType::BTree));
                assert_eq!(
                    if_not_exists, expected_if_not_exists,
                    "IF NOT EXISTS mismatch for `{sql}`"
                );
            } else {
                panic!("expected create index statement");
            }
        }
    }

    #[test]
    fn parse_ddl_create_index_supports_gin_and_hnsw() {
        let parser = SqlFrontendParser::new();

        let gin = parser
            .parse_ddl("CREATE INDEX idx_payload ON agent_store USING GIN (payload);")
            .expect("gin parse should succeed")
            .expect("expected create index");
        let hnsw = parser
            .parse_ddl("CREATE INDEX idx_embedding ON agent_store USING HNSW (embedding);")
            .expect("hnsw parse should succeed")
            .expect("expected create index");

        assert!(matches!(
            gin,
            DdlStatement::CreateIndex {
                index_type: IndexType::Gin,
                ..
            }
        ));
        assert!(matches!(
            hnsw,
            DdlStatement::CreateIndex {
                index_type: IndexType::Hnsw { .. },
                ..
            }
        ));
    }

    #[test]
    fn parse_ddl_drop_table_supports_table_name() {
        let parser = SqlFrontendParser::new();

        let cases = [
            ("DROP TABLE demo;", "demo", false, false),
            (
                "DROP TABLE IF EXISTS \"Tenant One\".\"Event Store\";",
                "Tenant One.Event Store",
                true,
                false,
            ),
        ];

        for (sql, expected_table_name, expected_if_exists, expected_purge) in cases {
            let statement = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("parse failed for `{sql}`: {e}"))
                .expect("expected drop table ddl");

            if let DdlStatement::DropTable {
                table_name,
                if_exists,
                purge,
            } = statement
            {
                assert_eq!(
                    table_name, expected_table_name,
                    "table mismatch for `{sql}`"
                );
                assert_eq!(
                    if_exists, expected_if_exists,
                    "IF EXISTS mismatch for `{sql}`"
                );
                assert_eq!(purge, expected_purge, "PURGE mismatch for `{sql}`");
            } else {
                panic!("expected drop table statement");
            }
        }
    }

    #[test]
    fn parse_ddl_create_namespace_routes_through_pre_parser() {
        let parser = SqlFrontendParser::new();

        let cases = [
            ("CREATE NAMESPACE analytics", vec!["analytics"], false),
            (
                "CREATE NAMESPACE IF NOT EXISTS acmecorp.analytics;",
                vec!["acmecorp", "analytics"],
                true,
            ),
            (
                "create namespace if not exists \"Tenant One\".\"Event Store\"",
                vec!["Tenant One", "Event Store"],
                true,
            ),
        ];

        for (sql, expected_namespace, expected_if_not_exists) in cases {
            let statement = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("parse failed for `{sql}`: {e}"))
                .expect("expected create namespace ddl");

            match statement {
                DdlStatement::CreateNamespace {
                    namespace,
                    if_not_exists,
                    properties,
                } => {
                    assert_eq!(
                        namespace, expected_namespace,
                        "namespace mismatch for `{sql}`"
                    );
                    assert_eq!(
                        if_not_exists, expected_if_not_exists,
                        "IF NOT EXISTS mismatch for `{sql}`"
                    );
                    assert!(properties.is_empty());
                }
                other => panic!("expected CreateNamespace for `{sql}`, got {:?}", other),
            }
        }
    }

    #[test]
    fn parse_ddl_drop_namespace_routes_through_pre_parser() {
        let parser = SqlFrontendParser::new();

        let cases = [
            ("DROP NAMESPACE analytics", vec!["analytics"], false, false),
            (
                "DROP NAMESPACE IF EXISTS acmecorp.analytics CASCADE;",
                vec!["acmecorp", "analytics"],
                true,
                true,
            ),
            (
                "drop namespace if exists \"Tenant One\".\"Event Store\" restrict",
                vec!["Tenant One", "Event Store"],
                true,
                false,
            ),
        ];

        for (sql, expected_namespace, expected_if_exists, expected_cascade) in cases {
            let statement = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("parse failed for `{sql}`: {e}"))
                .expect("expected drop namespace ddl");

            match statement {
                DdlStatement::DropNamespace {
                    namespace,
                    if_exists,
                    cascade,
                } => {
                    assert_eq!(
                        namespace, expected_namespace,
                        "namespace mismatch for `{sql}`"
                    );
                    assert_eq!(
                        if_exists, expected_if_exists,
                        "IF EXISTS mismatch for `{sql}`"
                    );
                    assert_eq!(cascade, expected_cascade, "CASCADE mismatch for `{sql}`");
                }
                other => panic!("expected DropNamespace for `{sql}`, got {:?}", other),
            }
        }
    }

    #[test]
    fn parse_ddl_compact_table_routes_through_pre_parser() {
        let parser = SqlFrontendParser::new();

        for (sql, expect_full, expect_name) in [
            ("COMPACT TABLE inv", false, "inv"),
            ("compact table \"inv\";", false, "inv"),
            (
                "COMPACT TABLE \"Tenant One\".\"Event Store\" FULL",
                true,
                "Tenant One.Event Store",
            ),
            ("COMPACT TABLE events FULL", true, "events"),
        ] {
            let statement = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("{sql}: {e}"))
                .unwrap_or_else(|| panic!("{sql}: expected a compact ddl"));
            match statement {
                DdlStatement::CompactTable { name, full } => {
                    assert_eq!(name, expect_name, "{sql}");
                    assert_eq!(full, expect_full, "{sql}");
                }
                other => panic!("{sql}: wrong statement {other:?}"),
            }
        }

        // Not this statement's shape: falls through to sqlparser (and errors
        // there), never silently mis-parses.
        for sql in [
            "DROP TABLE inv;",
            "COMPACT TABLE inv FULL NOW",
            "COMPACT INDEX inv",
        ] {
            let fell_through = match parser.parse_ddl(sql) {
                Ok(Some(DdlStatement::DropTable { .. })) => true,
                Ok(_) => false,
                Err(_) => true,
            };
            assert!(fell_through, "{sql}: must fall through to sqlparser");
        }
    }

    #[test]
    fn parse_ddl_alter_table_materialize_routes_through_pre_parser() {
        let parser = SqlFrontendParser::new();

        for sql in [
            "ALTER TABLE inv MATERIALIZE",
            "alter table \"inv\" materialize;",
            "ALTER TABLE \"Tenant One\".\"Event Store\" MATERIALIZE",
            "ALTER TABLE \"tenant.with.dot\".\"events.with.dot\" MATERIALIZE",
        ] {
            let statement = parser
                .parse_ddl(sql)
                .expect("expected ddl parse to succeed")
                .expect("expected materialize ddl");
            match statement {
                DdlStatement::MaterializeTable { name } => {
                    let expected = if sql.contains("Tenant One") {
                        "Tenant One.Event Store"
                    } else if sql.contains("tenant.with.dot") {
                        "tenant.with.dot.events.with.dot"
                    } else {
                        "inv"
                    };
                    assert_eq!(name, expected, "table mismatch for `{sql}`");
                }
                other => panic!("expected MaterializeTable, got {:?}", other),
            }
        }

        // Not a MATERIALIZE statement → the pre-parser declines (sqlparser handles it).
        assert!(matches!(
            parser.parse_ddl("DROP TABLE inv;"),
            Ok(Some(DdlStatement::DropTable { .. }))
        ));
        // Malformed MATERIALIZE (extra tokens) → pre-parser declines, sqlparser then errors.
        assert!(parser.parse_ddl("ALTER TABLE inv MATERIALIZE NOW").is_err());
    }

    #[test]
    fn parse_ddl_drop_index_supports_drop_index() {
        let parser = SqlFrontendParser::new();

        let cases = [
            (
                "DROP INDEX demo_payload_idx ON demo;",
                "demo_payload_idx",
                "demo",
                false,
            ),
            (
                "DROP INDEX IF EXISTS \"Payload Index\" ON \"Tenant One\".\"Event Store\";",
                "Payload Index",
                "Tenant One.Event Store",
                true,
            ),
        ];

        for (sql, expected_index_name, expected_table_name, expected_if_exists) in cases {
            let statement = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("parse failed for `{sql}`: {e}"))
                .expect("expected drop index ddl");

            if let DdlStatement::DropIndex {
                index_name,
                table_name,
                if_exists,
            } = statement
            {
                assert_eq!(
                    index_name, expected_index_name,
                    "index mismatch for `{sql}`"
                );
                assert_eq!(
                    table_name, expected_table_name,
                    "table mismatch for `{sql}`"
                );
                assert_eq!(
                    if_exists, expected_if_exists,
                    "IF EXISTS mismatch for `{sql}`"
                );
            } else {
                panic!("expected drop index statement");
            }
        }
    }

    #[test]
    fn parse_ddl_unsupported_statements_still_fail_fast() {
        let parser = SqlFrontendParser::new();
        let unsupported = [
            (
                "CREATE TABLE demo AS SELECT * FROM events;",
                "CREATE TABLE with query/LIKE/CLONE clauses is not supported",
                true,
            ),
            ("DROP TABLE;", "sql parser error", false),
            (
                "CREATE TABLE demo LIKE users;",
                "CREATE TABLE with query/LIKE/CLONE clauses is not supported",
                true,
            ),
            (
                "CREATE TABLE demo CLONE users;",
                "CREATE TABLE with query/LIKE/CLONE clauses is not supported",
                true,
            ),
            ("DROP TABLESPACE sample_space;", "sql parser error", false),
            ("DROP VIEW demo;", "Unsupported DROP object type", false),
            (
                "DROP INDEX demo_payload_idx;",
                "DROP INDEX requires a table name",
                true,
            ),
        ];

        for (sql, expected, exact) in unsupported {
            let err = parser
                .parse_ddl(sql)
                .expect_err("expected unsupported ddl to be rejected");
            let err_msg = err.to_string();
            if exact {
                assert_eq!(err_msg, expected, "unexpected parse error for `{sql}`");
            } else {
                assert!(
                    err_msg.contains(expected),
                    "unexpected parse error for `{sql}`: {err_msg}"
                );
            }
        }

        let non_ddl = ["INSERT INTO users (id) VALUES (1);", "SELECT * FROM users;"];

        for sql in non_ddl {
            assert!(
                parser.parse_ddl(sql).is_ok_and(|s| s.is_none()),
                "expected `{sql}` to parse as non-DDL (`None`)"
            );
        }
    }

    #[test]
    fn parse_ddl_promote_props_key_basic_types() {
        let parser = SqlFrontendParser::new();

        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "ALTER TABLE events PROMOTE PROPS KEY user_id TYPE BIGINT",
                "events",
                "user_id",
                "BigInt",
            ),
            (
                "ALTER TABLE events PROMOTE PROPS KEY label TYPE TEXT;",
                "events",
                "label",
                "Text",
            ),
            (
                "ALTER TABLE logs PROMOTE PROPS KEY score TYPE FLOAT",
                "logs",
                "score",
                "Float",
            ),
            (
                "ALTER TABLE docs PROMOTE PROPS KEY meta TYPE JSONB",
                "docs",
                "meta",
                "Jsonb",
            ),
            (
                "ALTER TABLE \"Tenant One\".\"Event Store\" PROMOTE PROPS KEY payload TYPE JSONB",
                "Tenant One.Event Store",
                "payload",
                "Jsonb",
            ),
            (
                "ALTER TABLE \"tenant.with.dot\".\"events.with.dot\" PROMOTE PROPS KEY payload TYPE JSONB",
                "tenant.with.dot.events.with.dot",
                "payload",
                "Jsonb",
            ),
        ];

        for (sql, expected_table, expected_key, expected_type_fragment) in cases {
            let result = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("parse failed for `{sql}`: {e}"));

            let stmt = result.expect("expected DdlStatement");
            match stmt {
                crate::services::ddl::DdlStatement::AlterTable {
                    table_name,
                    changes,
                } => {
                    assert_eq!(table_name, *expected_table, "table mismatch for `{sql}`");
                    assert_eq!(changes.len(), 1, "expected exactly one change");
                    match &changes[0] {
                        crate::services::ddl::AlterTableChange::PromotePropsKey {
                            key,
                            column_type,
                            comment,
                        } => {
                            assert_eq!(key, expected_key, "key mismatch for `{sql}`");
                            assert!(
                                format!("{:?}", column_type).contains(expected_type_fragment),
                                "type mismatch for `{sql}`: got {:?}",
                                column_type
                            );
                            assert!(comment.is_none());
                        }
                        other => panic!("expected PromotePropsKey, got {:?}", other),
                    }
                }
                other => panic!("expected AlterTable, got {:?}", other),
            }
        }
    }

    #[test]
    fn parse_ddl_set_table_option_props_auto_promotion() {
        let parser = SqlFrontendParser::new();

        let cases = [
            (
                "ALTER TABLE events SET (props_auto_promotion = 'enabled')",
                "events",
                "props_auto_promotion",
                "enabled",
            ),
            (
                "ALTER TABLE logs SET (props_auto_promotion = 'disabled');",
                "logs",
                "props_auto_promotion",
                "disabled",
            ),
            // A quoted key names the property itself, without its quotes.
            (
                "ALTER TABLE logs SET (\"Collection.Id\" = '7')",
                "logs",
                "Collection.Id",
                "7",
            ),
        ];

        for (sql, expected_table, expected_key, expected_value) in cases {
            let stmt = parser
                .parse_ddl(sql)
                .unwrap_or_else(|e| panic!("parse failed for `{sql}`: {e}"))
                .expect("expected DdlStatement");

            match stmt {
                crate::services::ddl::DdlStatement::AlterTable {
                    table_name,
                    changes,
                } => {
                    assert_eq!(table_name, expected_table, "table mismatch for `{sql}`");
                    assert_eq!(changes.len(), 1, "expected one change for `{sql}`");
                    match &changes[0] {
                        crate::services::ddl::AlterTableChange::SetTableOption { key, value } => {
                            assert_eq!(key, expected_key, "key mismatch for `{sql}`");
                            assert_eq!(value, expected_value, "value mismatch for `{sql}`");
                        }
                        other => panic!("expected SetTableOption, got {:?}", other),
                    }
                }
                other => panic!("expected AlterTable, got {:?}", other),
            }
        }
    }

    #[test]
    fn parse_ddl_promote_props_key_varchar() {
        let parser = SqlFrontendParser::new();
        let sql = "ALTER TABLE users PROMOTE PROPS KEY email TYPE VARCHAR(255);";
        let stmt = parser.parse_ddl(sql).unwrap().unwrap();
        match stmt {
            crate::services::ddl::DdlStatement::AlterTable { changes, .. } => match &changes[0] {
                crate::services::ddl::AlterTableChange::PromotePropsKey {
                    key,
                    column_type,
                    ..
                } => {
                    assert_eq!(key, "email");
                    assert!(
                        matches!(
                            column_type,
                            crate::services::ddl::SqlDataType::Varchar { .. }
                        ),
                        "expected Varchar, got {:?}",
                        column_type
                    );
                }
                other => panic!("expected PromotePropsKey, got {:?}", other),
            },
            other => panic!("expected AlterTable, got {:?}", other),
        }
    }
}

// ========================
// DDL Statement Parsing
// ========================

use crate::services::ddl::{
    AlterTableChange, ColumnDefinition, ColumnPosition, DdlStatement, IndexType, SqlDataType,
    TableConstraint,
};
use proximadb_data_model::ProximaType;

impl SqlFrontendParser {
    /// Parse SQL text and return a DDL statement if it's CREATE/ALTER/DROP
    pub fn parse_ddl(&self, sql: &str) -> Result<Option<DdlStatement>> {
        // Pre-parse: intercept ProximaDB-specific DDL that sqlparser does not understand.
        // Pattern: ALTER TABLE <name> PROMOTE PROPS KEY <key> TYPE <type>[;]
        if let Some(result) = self.try_parse_promote_props_key(sql)? {
            return Ok(Some(result));
        }
        // Pattern: CREATE RANK PROFILE [IF NOT EXISTS] <ident> AS '<toml>'
        if let Some(result) = try_parse_create_rank_profile(sql)? {
            return Ok(Some(result));
        }
        // Pattern: DROP RANK PROFILE [IF EXISTS] <ident>
        if let Some(result) = try_parse_drop_rank_profile(sql)? {
            return Ok(Some(result));
        }
        // Pattern: CREATE [OR REPLACE] FUNCTION <name>(params) RETURNS <ty> AS '<body>' (F5)
        if let Some(result) = try_parse_create_function(sql)? {
            return Ok(Some(result));
        }
        // Pattern: CREATE NAMESPACE [IF NOT EXISTS] <qualified_namespace>
        if let Some(result) = try_parse_create_namespace(sql)? {
            return Ok(Some(result));
        }
        // Pattern: DROP NAMESPACE [IF EXISTS] <qualified_namespace> [CASCADE|RESTRICT]
        if let Some(result) = try_parse_drop_namespace(sql)? {
            return Ok(Some(result));
        }
        // Pattern: ALTER TABLE <name> MATERIALIZE (warehouse publish → Parquet-backed)
        if let Some(result) = self.try_parse_materialize_table(sql)? {
            return Ok(Some(result));
        }
        // Pattern: COMPACT TABLE <name> [FULL] (operator compaction; TD-COMPACT-14)
        if let Some(result) = self.try_parse_compact_table(sql)? {
            return Ok(Some(result));
        }

        let statements = parse_admitted(sql, &self.dialect)?;

        if statements.is_empty() {
            return Err(anyhow!("No SQL statements found"));
        }

        if statements.len() > 1 {
            return Err(anyhow!(
                "Multiple statements not supported, found {}",
                statements.len()
            ));
        }

        let statement = &statements[0];
        self.try_convert_ddl(statement)
    }

    /// Intercept `ALTER TABLE <name> MATERIALIZE` before sqlparser (MATERIALIZE is a
    /// ProximaDB extension sqlparser does not understand). Publishes the table's
    /// current rows as a Parquet snapshot and marks it Parquet-backed for the OLAP
    /// route. Returns `Ok(Some(..))` on match, `Ok(None)` otherwise.
    /// `COMPACT TABLE <name> [FULL]` — ProximaDB extension (PG `VACUUM` /
    /// Delta `OPTIMIZE` analog). FULL collapses the collection toward
    /// `[storage.compaction_config] full_target_segments`, crossing levels
    /// the background policy never crosses.
    fn try_parse_compact_table(&self, sql: &str) -> Result<Option<DdlStatement>> {
        let normalised = sql.trim().trim_end_matches(';').trim();
        let upper = normalised.to_uppercase();
        if !upper.contains("COMPACT") {
            return Ok(None);
        }
        let tokens = split_sql_words_respecting_quotes(normalised, "COMPACT TABLE FULL")?;
        if !(tokens.len() == 3 || tokens.len() == 4) {
            return Ok(None);
        }
        let word = |index: usize| tokens.get(index).map(|token| token.to_uppercase());
        if word(0).as_deref() != Some("COMPACT") || word(1).as_deref() != Some("TABLE") {
            return Ok(None);
        }
        let full = word(3).as_deref() == Some("FULL");
        if tokens.len() == 4 && !full {
            return Ok(None);
        }
        let name = unquote_object_name(&tokens[2]);
        if name.is_empty() {
            return Ok(None);
        }
        Ok(Some(DdlStatement::CompactTable { name, full }))
    }

    fn try_parse_materialize_table(&self, sql: &str) -> Result<Option<DdlStatement>> {
        let normalised = sql.trim().trim_end_matches(';').trim();
        let upper = normalised.to_uppercase();

        // Fast path: skip anything that is not a MATERIALIZE statement.
        if !upper.contains("MATERIALIZE") {
            return Ok(None);
        }

        // Expected exactly: ALTER TABLE <name> MATERIALIZE
        let tokens = split_sql_words_respecting_quotes(normalised, "ALTER TABLE MATERIALIZE")?;
        if tokens.len() != 4 {
            return Ok(None);
        }
        let t = |i: usize| tokens.get(i).map(|s| s.to_uppercase());
        if t(0).as_deref() != Some("ALTER")
            || t(1).as_deref() != Some("TABLE")
            || t(3).as_deref() != Some("MATERIALIZE")
        {
            return Ok(None);
        }

        let name = unquote_object_name(&tokens[2]);
        if name.is_empty() {
            return Ok(None);
        }
        Ok(Some(DdlStatement::MaterializeTable { name }))
    }

    /// Intercept `ALTER TABLE <name> PROMOTE PROPS KEY <key> TYPE <type>` before sqlparser.
    /// Returns `Ok(Some(...))` when the pattern matches, `Ok(None)` when it does not.
    fn try_parse_promote_props_key(&self, sql: &str) -> Result<Option<DdlStatement>> {
        // Normalise: collapse whitespace, strip trailing semicolon.
        let normalised = sql.trim().trim_end_matches(';').trim();
        let upper = normalised.to_uppercase();

        // Fast path: skip anything that is not an ALTER TABLE … PROMOTE … statement.
        if !upper.contains("PROMOTE") {
            return Ok(None);
        }

        // Expected token sequence (case-insensitive):
        //   ALTER TABLE <name> PROMOTE PROPS KEY <key> TYPE <type…>
        let tokens =
            split_sql_words_respecting_quotes(normalised, "ALTER TABLE PROMOTE PROPS KEY")?;

        // Need at least 9 tokens: ALTER TABLE name PROMOTE PROPS KEY key TYPE type
        if tokens.len() < 9 {
            return Ok(None);
        }

        let t = |i: usize| tokens.get(i).map(|s| s.to_uppercase());

        if t(0).as_deref() != Some("ALTER")
            || t(1).as_deref() != Some("TABLE")
            || t(3).as_deref() != Some("PROMOTE")
            || t(4).as_deref() != Some("PROPS")
            || t(5).as_deref() != Some("KEY")
            || t(7).as_deref() != Some("TYPE")
        {
            return Ok(None);
        }

        let table_name = unquote_object_name(&tokens[2]);
        let key = unquote_identifier_text(&tokens[6]);
        // Remaining tokens after TYPE form the type string (e.g. "VARCHAR(255)").
        let type_str = tokens[8..].join(" ");

        // Parse the type via a dummy CREATE TABLE so we reuse convert_data_type.
        let dummy_sql = format!("CREATE TABLE _proxima_dummy (x {type_str});");
        let dummy_stmts = parse_admitted(&dummy_sql, &self.dialect)
            .map_err(|e| anyhow!("Invalid type '{}' in PROMOTE PROPS KEY: {}", type_str, e))?;

        let column_type = match dummy_stmts.first() {
            Some(Statement::CreateTable(ct)) => {
                let col = ct
                    .columns
                    .first()
                    .ok_or_else(|| anyhow!("Internal: dummy table has no columns"))?;
                self.convert_data_type(&col.data_type)?
            }
            _ => return Err(anyhow!("Internal: dummy CREATE TABLE parse failed")),
        };

        Ok(Some(DdlStatement::AlterTable {
            table_name,
            changes: vec![AlterTableChange::PromotePropsKey {
                key,
                column_type,
                comment: None,
            }],
        }))
    }

    /// Try to convert a statement to DDL, returning None for non-DDL statements
    fn try_convert_ddl(&self, statement: &Statement) -> Result<Option<DdlStatement>> {
        use sqlparser::ast::{AlterTableOperation, ColumnOption, ObjectType as SqlObjectType};

        match statement {
            Statement::AlterTable(alter) => {
                let (name, operations) = (&alter.name, &alter.operations);
                let table_name = unquote_object_name(&name.to_string());
                let mut changes = Vec::new();

                for op in operations {
                    match op {
                        AlterTableOperation::AddColumn { column_def, .. } => {
                            let col = self.convert_column_def(column_def)?;
                            changes.push(AlterTableChange::AddColumn(col));
                        }
                        AlterTableOperation::DropColumn { column_names, .. } => {
                            // Take the first column name (most ALTER DROP COLUMN has single column)
                            if let Some(col_name) = column_names.first() {
                                changes.push(AlterTableChange::DropColumn(
                                    unquote_identifier_text(&col_name.to_string()),
                                ));
                            }
                        }
                        AlterTableOperation::RenameColumn {
                            old_column_name,
                            new_column_name,
                        } => {
                            changes.push(AlterTableChange::RenameColumn {
                                old_name: unquote_identifier_text(&old_column_name.to_string()),
                                new_name: unquote_identifier_text(&new_column_name.to_string()),
                            });
                        }
                        AlterTableOperation::AlterColumn { column_name, op } => {
                            use sqlparser::ast::AlterColumnOperation;
                            let column_name = unquote_identifier_text(&column_name.to_string());
                            match op {
                                AlterColumnOperation::SetNotNull => {
                                    changes.push(AlterTableChange::SetNullable {
                                        column_name: column_name.clone(),
                                        nullable: false,
                                    });
                                }
                                AlterColumnOperation::DropNotNull => {
                                    changes.push(AlterTableChange::SetNullable {
                                        column_name: column_name.clone(),
                                        nullable: true,
                                    });
                                }
                                AlterColumnOperation::SetDefault { value } => {
                                    changes.push(AlterTableChange::SetDefault {
                                        column_name: column_name.clone(),
                                        default_value: Some(format!("{}", value)),
                                    });
                                }
                                AlterColumnOperation::DropDefault => {
                                    changes.push(AlterTableChange::SetDefault {
                                        column_name: column_name.clone(),
                                        default_value: None,
                                    });
                                }
                                AlterColumnOperation::SetDataType { data_type, .. } => {
                                    let new_type = self.convert_data_type(data_type)?;
                                    changes.push(AlterTableChange::ChangeType {
                                        column_name: column_name.clone(),
                                        new_type,
                                    });
                                }
                                _ => {
                                    return Err(anyhow!(
                                        "Unsupported ALTER COLUMN operation: {:?}",
                                        op
                                    ));
                                }
                            }
                        }
                        AlterTableOperation::AddConstraint { constraint, .. } => {
                            use sqlparser::ast::TableConstraint as SqlConstraint;
                            match constraint {
                                // 0.62 wraps each variant's fields in a named
                                // struct; the field names are unchanged.
                                SqlConstraint::Unique(u) => {
                                    let (name, columns) = (&u.name, &u.columns);
                                    let cols: Vec<String> = columns
                                        .iter()
                                        .map(|c| unquote_identifier_text(&c.to_string()))
                                        .collect();
                                    changes.push(AlterTableChange::AddConstraint {
                                        constraint_name: name
                                            .as_ref()
                                            .map(|n| unquote_identifier_text(&n.to_string())),
                                        constraint: TableConstraint::Unique { columns: cols },
                                    });
                                }
                                SqlConstraint::Check(c) => {
                                    let (name, expr) = (&c.name, &c.expr);
                                    changes.push(AlterTableChange::AddConstraint {
                                        constraint_name: name
                                            .as_ref()
                                            .map(|n| unquote_identifier_text(&n.to_string())),
                                        constraint: TableConstraint::Check {
                                            expression: format!("{}", expr),
                                        },
                                    });
                                }
                                SqlConstraint::ForeignKey(fk) => {
                                    let (name, columns, foreign_table, referred_columns) = (
                                        &fk.name,
                                        &fk.columns,
                                        &fk.foreign_table,
                                        &fk.referred_columns,
                                    );
                                    let (on_delete, on_update) = (fk.on_delete, fk.on_update);
                                    let cols: Vec<String> = columns
                                        .iter()
                                        .map(|c| unquote_identifier_text(&c.to_string()))
                                        .collect();
                                    let ref_cols: Vec<String> = referred_columns
                                        .iter()
                                        .map(|c| unquote_identifier_text(&c.to_string()))
                                        .collect();
                                    changes.push(AlterTableChange::AddConstraint {
                                        constraint_name: name
                                            .as_ref()
                                            .map(|n| unquote_identifier_text(&n.to_string())),
                                        constraint: TableConstraint::ForeignKey {
                                            columns: cols,
                                            references_table: unquote_object_name(
                                                &foreign_table.to_string(),
                                            ),
                                            references_columns: ref_cols,
                                            on_delete: on_delete.map(map_referential_action),
                                            on_update: on_update.map(map_referential_action),
                                        },
                                    });
                                }
                                _ => {
                                    return Err(anyhow!("Unsupported constraint type"));
                                }
                            }
                        }
                        AlterTableOperation::DropConstraint { name, .. } => {
                            changes.push(AlterTableChange::DropConstraint {
                                constraint_name: unquote_identifier_text(&name.to_string()),
                            });
                        }
                        AlterTableOperation::ChangeColumn {
                            old_name,
                            new_name,
                            data_type,
                            options,
                            ..
                        } => {
                            // MySQL-style CHANGE COLUMN (rename + type change)
                            let old_name = unquote_identifier_text(&old_name.to_string());
                            let new_name = unquote_identifier_text(&new_name.to_string());
                            if old_name != new_name {
                                changes.push(AlterTableChange::RenameColumn {
                                    old_name: old_name.clone(),
                                    new_name: new_name.clone(),
                                });
                            }
                            let new_type = self.convert_data_type(data_type)?;
                            changes.push(AlterTableChange::ChangeType {
                                column_name: new_name.clone(),
                                new_type,
                            });
                            // Handle FIRST/AFTER positioning
                            for opt in options {
                                if let ColumnOption::CharacterSet(cs) = opt {
                                    // Check for FIRST/AFTER in the raw string
                                    let cs_str = cs.to_string().to_uppercase();
                                    if cs_str == "FIRST" {
                                        changes.push(AlterTableChange::MoveColumn {
                                            column_name: new_name.clone(),
                                            position: ColumnPosition::First,
                                        });
                                    }
                                }
                            }
                        }
                        AlterTableOperation::SetOptionsParens { options } => {
                            // ALTER TABLE <name> SET (key = 'value', ...)
                            use sqlparser::ast::SqlOption as SqlOpt;
                            for opt in options {
                                if let SqlOpt::KeyValue { key, value } = opt {
                                    let value_str = match value {
                                        sqlparser::ast::Expr::Value(v) => match &v.value {
                                            sqlparser::ast::Value::SingleQuotedString(s)
                                            | sqlparser::ast::Value::DoubleQuotedString(s) => {
                                                s.clone()
                                            }
                                            other => format!("{other}"),
                                        },
                                        other => format!("{other}"),
                                    };
                                    // The identifier's value (quotes removed), so a
                                    // quoted key names the same property as an
                                    // unquoted one.
                                    changes.push(AlterTableChange::SetTableOption {
                                        key: key.value.clone(),
                                        value: value_str,
                                    });
                                }
                            }
                        }
                        _ => {
                            return Err(anyhow!("Unsupported ALTER TABLE operation: {:?}", op));
                        }
                    }
                }

                Ok(Some(DdlStatement::AlterTable {
                    table_name,
                    changes,
                }))
            }
            Statement::CreateTable(create_table) => {
                if create_table.query.is_some()
                    || create_table.like.is_some()
                    || create_table.clone.is_some()
                {
                    return Err(anyhow!(
                        "CREATE TABLE with query/LIKE/CLONE clauses is not supported"
                    ));
                }

                let table_name = unquote_object_name(&create_table.name.to_string());
                let if_not_exists = create_table.if_not_exists;
                let mut columns = create_table
                    .columns
                    .iter()
                    .map(|col| self.convert_column_def(col))
                    .collect::<Result<Vec<_>>>()?;
                let constraints = apply_table_constraints(&mut columns, &create_table.constraints)?;
                let properties = table_options_to_properties(&create_table.table_options);

                Ok(Some(DdlStatement::CreateTable {
                    table_name,
                    columns,
                    constraints,
                    if_not_exists,
                    properties,
                }))
            }
            Statement::CreateIndex(create_index) => {
                let index_name = create_index
                    .name
                    .as_ref()
                    .map(|name| name.to_string())
                    .ok_or_else(|| anyhow!("CREATE INDEX requires an index name"))?;
                let index_name = unquote_identifier_text(&index_name);
                let table_name = unquote_object_name(&create_index.table_name.to_string());
                let columns = create_index
                    .columns
                    .iter()
                    .map(|col| unquote_identifier_text(&col.column.to_string()))
                    .collect::<Vec<_>>();
                let index_type = self.parse_index_type(create_index)?;
                let if_not_exists = create_index.if_not_exists;

                Ok(Some(DdlStatement::CreateIndex {
                    index_name,
                    table_name,
                    columns,
                    index_type,
                    if_not_exists,
                }))
            }
            Statement::Drop {
                object_type,
                if_exists,
                names,
                purge,
                table,
                ..
            } => match object_type {
                SqlObjectType::Table => {
                    let table_name = names
                        .first()
                        .ok_or_else(|| anyhow!("DROP TABLE requires a table name"))?
                        .to_string();
                    let table_name = unquote_object_name(&table_name);
                    Ok(Some(DdlStatement::DropTable {
                        table_name,
                        if_exists: *if_exists,
                        purge: *purge,
                    }))
                }
                SqlObjectType::Index => {
                    let index_name = names
                        .first()
                        .ok_or_else(|| anyhow!("DROP INDEX requires an index name"))?
                        .to_string();
                    let index_name = unquote_identifier_text(&index_name);
                    let table_name = table
                        .as_ref()
                        .map(|table_name| table_name.to_string())
                        .ok_or_else(|| anyhow!("DROP INDEX requires a table name"))?;
                    let table_name = unquote_object_name(&table_name);

                    Ok(Some(DdlStatement::DropIndex {
                        index_name,
                        table_name,
                        if_exists: *if_exists,
                    }))
                }
                _ => Err(anyhow!("Unsupported DROP object type: {:?}", object_type)),
            },
            Statement::Query(_) => Ok(None), // SELECT query, not DDL
            Statement::Insert(_) | Statement::Update { .. } | Statement::Delete(_) => Ok(None), // DML
            _ => Ok(None),
        }
    }

    fn parse_index_type(&self, create_index: &CreateIndex) -> Result<IndexType> {
        let explicit_using = create_index.using.as_ref().cloned().or_else(|| {
            create_index.index_options.iter().find_map(|opt| {
                if let IndexOption::Using(index_type) = opt {
                    Some(index_type.clone())
                } else {
                    None
                }
            })
        });

        let index_type = explicit_using.unwrap_or(sqlparser::ast::IndexType::BTree);
        let index_type = match index_type {
            sqlparser::ast::IndexType::BTree => IndexType::BTree,
            sqlparser::ast::IndexType::Hash => IndexType::Hash,
            sqlparser::ast::IndexType::GIN => IndexType::Gin,
            sqlparser::ast::IndexType::Custom(name)
                if name.value.eq_ignore_ascii_case("fulltext") =>
            {
                IndexType::FullText
            }
            sqlparser::ast::IndexType::Custom(name) if name.value.eq_ignore_ascii_case("gin") => {
                IndexType::Gin
            }
            sqlparser::ast::IndexType::Custom(name) if name.value.eq_ignore_ascii_case("hnsw") => {
                IndexType::Hnsw {
                    m: None,
                    ef_construction: None,
                }
            }
            sqlparser::ast::IndexType::Custom(name) if name.value.eq_ignore_ascii_case("ivf") => {
                IndexType::Ivf { nlist: None }
            }
            sqlparser::ast::IndexType::Custom(name) => {
                return Err(anyhow!("Unsupported CREATE INDEX USING {}", name.value));
            }
            other => return Err(anyhow!("Unsupported CREATE INDEX USING {}", other)),
        };

        Ok(index_type)
    }

    /// Convert sqlparser column definition to DDL ColumnDefinition
    fn convert_column_def(&self, col_def: &sqlparser::ast::ColumnDef) -> Result<ColumnDefinition> {
        use sqlparser::ast::ColumnOption;

        let name = col_def.name.value.clone();
        let data_type = self.convert_data_type(&col_def.data_type)?;
        let mut nullable = true;
        let mut default_value = None;
        let mut comment = None;
        let mut primary_key = false;

        for option in &col_def.options {
            match &option.option {
                ColumnOption::NotNull => {
                    nullable = false;
                }
                ColumnOption::Null => {
                    nullable = true;
                }
                ColumnOption::Default(expr) => {
                    default_value = Some(format!("{}", expr));
                }
                ColumnOption::Comment(c) => {
                    comment = Some(c.clone());
                }
                // 0.62 gave PRIMARY KEY its own variant and dropped
                // `Unique.is_primary`. Matching `Unique(_)` here would compile
                // and mark every UNIQUE column as a primary key.
                ColumnOption::PrimaryKey(_) => {
                    primary_key = true;
                    nullable = false;
                }
                _ => {}
            }
        }

        Ok(ColumnDefinition {
            name,
            data_type,
            nullable,
            default_value,
            comment,
            primary_key,
        })
    }

    /// Convert sqlparser DataType to DDL SqlDataType
    fn convert_data_type(&self, dt: &sqlparser::ast::DataType) -> Result<SqlDataType> {
        use sqlparser::ast::DataType as SqlDt;

        match dt {
            SqlDt::Boolean | SqlDt::Bool => Ok(SqlDataType::Boolean),
            SqlDt::TinyInt(_) => Ok(SqlDataType::TinyInt),
            SqlDt::SmallInt(_) => Ok(SqlDataType::SmallInt),
            SqlDt::Int(_) | SqlDt::Integer(_) => Ok(SqlDataType::Int),
            SqlDt::BigInt(_) => Ok(SqlDataType::BigInt),
            SqlDt::Real | SqlDt::Float(_) => Ok(SqlDataType::Float),
            SqlDt::Double(_) | SqlDt::DoublePrecision => Ok(SqlDataType::Double),
            SqlDt::Decimal(info) | SqlDt::Numeric(info) => {
                use sqlparser::ast::ExactNumberInfo;
                match info {
                    ExactNumberInfo::PrecisionAndScale(p, s) => Ok(SqlDataType::Decimal {
                        precision: *p as u32,
                        scale: *s as u32,
                    }),
                    ExactNumberInfo::Precision(p) => Ok(SqlDataType::Decimal {
                        precision: *p as u32,
                        scale: 0,
                    }),
                    ExactNumberInfo::None => Ok(SqlDataType::Decimal {
                        precision: 38,
                        scale: 9,
                    }),
                }
            }
            SqlDt::Varchar(info)
            | SqlDt::CharVarying(info)
            | SqlDt::Char(info)
            | SqlDt::Character(info) => {
                use sqlparser::ast::CharacterLength;
                let max_length = match info {
                    Some(CharacterLength::IntegerLength { length, .. }) => Some(*length as u32),
                    _ => None,
                };
                Ok(SqlDataType::Varchar { max_length })
            }
            SqlDt::Text => Ok(SqlDataType::Text),
            SqlDt::Binary(_) | SqlDt::Varbinary(_) => Ok(SqlDataType::Binary),
            SqlDt::Blob(_) => Ok(SqlDataType::Blob),
            SqlDt::Date => Ok(SqlDataType::Date),
            SqlDt::Time(_, _) => Ok(SqlDataType::Time),
            SqlDt::Timestamp(_, tz_info) => {
                use sqlparser::ast::TimezoneInfo;
                match tz_info {
                    TimezoneInfo::WithTimeZone | TimezoneInfo::Tz => Ok(SqlDataType::TimestampTz),
                    _ => Ok(SqlDataType::Timestamp),
                }
            }
            SqlDt::Uuid => Ok(SqlDataType::Uuid),
            SqlDt::JSON => Ok(SqlDataType::Json),
            SqlDt::JSONB => Ok(SqlDataType::Jsonb),
            SqlDt::Custom(name, modifiers) => {
                let type_name = name.to_string().to_uppercase();
                match type_name.as_str() {
                    "VECTOR" => {
                        // Parse dimension from modifiers: VECTOR(768)
                        let dimension = modifiers
                            .first()
                            .and_then(|m| m.to_string().parse::<u32>().ok())
                            .unwrap_or(0);
                        Ok(SqlDataType::Vector { dimension })
                    }
                    "SPARSE_VECTOR" => {
                        let dimension = modifiers
                            .first()
                            .and_then(|m| m.to_string().parse::<u32>().ok())
                            .unwrap_or(0);
                        Ok(SqlDataType::SparseVector { dimension })
                    }
                    "BINARY_VECTOR" => {
                        let dimension = modifiers
                            .first()
                            .and_then(|m| m.to_string().parse::<u32>().ok())
                            .unwrap_or(0);
                        Ok(SqlDataType::BinaryVector { dimension })
                    }
                    _ => Err(anyhow!("Unsupported custom type: {}", type_name)),
                }
            }
            _ => Err(anyhow!("Unsupported data type: {:?}", dt)),
        }
    }
}

/// Map sqlparser's referential action onto the catalog's, so parsed
/// `ON DELETE`/`ON UPDATE` actions survive into the table constraint (TD-110).
fn map_referential_action(
    action: sqlparser::ast::ReferentialAction,
) -> proximadb_catalog::ReferentialAction {
    use proximadb_catalog::ReferentialAction as Cat;
    use sqlparser::ast::ReferentialAction as Sql;
    match action {
        Sql::Restrict => Cat::Restrict,
        Sql::Cascade => Cat::Cascade,
        Sql::SetNull => Cat::SetNull,
        Sql::NoAction => Cat::NoAction,
        Sql::SetDefault => Cat::SetDefault,
    }
}

fn apply_table_constraints(
    columns: &mut [ColumnDefinition],
    constraints: &[sqlparser::ast::TableConstraint],
) -> Result<Vec<TableConstraint>> {
    use sqlparser::ast::TableConstraint as SqlConstraint;

    let mut table_constraints = Vec::new();

    for constraint in constraints {
        match constraint {
            // Shape-only change: `columns` is `Vec<IndexColumn>` in both 0.59
            // and 0.62. The `.to_string()` below therefore keeps its existing
            // behaviour -- including the pre-existing quirk that
            // `PRIMARY KEY (c DESC)` stringifies to "c DESC" and then fails the
            // column lookup. Preserved deliberately, not fixed here; see
            // TD-SQLPARSE-1.
            SqlConstraint::PrimaryKey(pk_c) => {
                for ident in &pk_c.columns {
                    let name = unquote_identifier_text(&ident.to_string());
                    if let Some(column) = columns.iter_mut().find(|column| column.name == name) {
                        column.primary_key = true;
                        column.nullable = false;
                    } else {
                        return Err(anyhow!("PRIMARY KEY references unknown column {}", name));
                    }
                }
            }
            SqlConstraint::Unique(u_c) => {
                let unique_columns = u_c
                    .columns
                    .iter()
                    .map(|ident| {
                        let name = unquote_identifier_text(&ident.to_string());
                        if columns.iter().any(|column| column.name == name) {
                            Ok(name)
                        } else {
                            Err(anyhow!("UNIQUE references unknown column {}", name))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                table_constraints.push(TableConstraint::Unique {
                    columns: unique_columns,
                });
            }
            SqlConstraint::Check(c_c) => {
                table_constraints.push(TableConstraint::Check {
                    expression: format!("{}", c_c.expr),
                });
            }
            SqlConstraint::ForeignKey(fk_c) => {
                let (foreign_table, referred_columns) =
                    (&fk_c.foreign_table, &fk_c.referred_columns);
                let (on_delete, on_update) = (fk_c.on_delete, fk_c.on_update);
                let fk_columns = fk_c
                    .columns
                    .iter()
                    .map(|ident| {
                        let name = unquote_identifier_text(&ident.to_string());
                        if columns.iter().any(|column| column.name == name) {
                            Ok(name)
                        } else {
                            Err(anyhow!("FOREIGN KEY references unknown column {}", name))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let references_columns = referred_columns
                    .iter()
                    .map(|ident| unquote_identifier_text(&ident.to_string()))
                    .collect::<Vec<_>>();

                table_constraints.push(TableConstraint::ForeignKey {
                    columns: fk_columns,
                    references_table: unquote_object_name(&foreign_table.to_string()),
                    references_columns,
                    on_delete: on_delete.map(map_referential_action),
                    on_update: on_update.map(map_referential_action),
                });
            }
            _ => {}
        }
    }

    Ok(table_constraints)
}

fn table_options_to_properties(options: &CreateTableOptions) -> HashMap<String, String> {
    let mut properties = HashMap::new();
    let options = match options {
        CreateTableOptions::With(options)
        | CreateTableOptions::Options(options)
        | CreateTableOptions::Plain(options)
        | CreateTableOptions::TableProperties(options) => options,
        CreateTableOptions::None => return properties,
    };

    for option in options {
        match option {
            SqlOption::KeyValue { key, value } => {
                properties.insert(
                    key.value.to_ascii_lowercase(),
                    sql_option_value_to_string(value),
                );
            }
            SqlOption::Ident(ident) => {
                properties.insert(ident.value.to_ascii_lowercase(), "true".to_string());
            }
            SqlOption::Comment(comment) => {
                properties.insert("comment".to_string(), comment.to_string());
            }
            _ => {}
        }
    }

    properties
}

fn sql_option_value_to_string(value: &SqlExpr) -> String {
    match value {
        SqlExpr::Value(value) => match &value.value {
            Value::SingleQuotedString(value) | Value::DoubleQuotedString(value) => value.clone(),
            Value::Boolean(value) => value.to_string(),
            Value::Number(value, _) => value.clone(),
            _ => value.value.to_string(),
        },
        SqlExpr::Identifier(ident) => ident.value.clone(),
        _ => value.to_string().trim_matches('\'').to_string(),
    }
}

pub fn unquote_object_name(value: &str) -> String {
    parse_qualified_identifier_parts(value, "qualified identifier")
        .map(|parts| parts.join("."))
        .unwrap_or_else(|_| {
            value
                .split('.')
                .map(unquote_identifier_text)
                .collect::<Vec<_>>()
                .join(".")
        })
}

pub fn unquote_identifier_text(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1].replace("\"\"", "\"")
    } else {
        trimmed.to_string()
    }
}

fn consume_keyword<'a>(input: &'a str, keyword: &str) -> Option<&'a str> {
    let trimmed = input.trim_start();
    if trimmed.len() < keyword.len() {
        return None;
    }

    let (candidate, rest) = trimmed.split_at(keyword.len());
    if !candidate.eq_ignore_ascii_case(keyword) {
        return None;
    }
    if rest.chars().next().is_some_and(|ch| !ch.is_whitespace()) {
        return None;
    }
    Some(rest)
}

fn parse_qualified_identifier_parts(input: &str, statement_name: &str) -> Result<Vec<String>> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut chars = input.trim().chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    current.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            '.' if !in_quotes => {
                let part = current.trim();
                if part.is_empty() {
                    return Err(anyhow!(
                        "{statement_name} contains an empty identifier part"
                    ));
                }
                parts.push(part.to_string());
                current.clear();
            }
            ch if ch.is_whitespace() && !in_quotes => {
                return Err(anyhow!(
                    "{statement_name} expects a single qualified namespace identifier"
                ));
            }
            _ => current.push(ch),
        }
    }

    if in_quotes {
        return Err(anyhow!(
            "{statement_name} has an unterminated quoted identifier"
        ));
    }

    let part = current.trim();
    if part.is_empty() {
        return Err(anyhow!("{statement_name} requires a namespace name"));
    }
    parts.push(part.to_string());
    Ok(parts)
}

fn try_parse_create_namespace(sql: &str) -> Result<Option<DdlStatement>> {
    let normalised = sql.trim().trim_end_matches(';').trim();
    let Some(rest) = consume_keyword(normalised, "CREATE") else {
        return Ok(None);
    };
    let Some(mut rest) = consume_keyword(rest, "NAMESPACE") else {
        return Ok(None);
    };

    let mut if_not_exists = false;
    if let Some(after_if) = consume_keyword(rest, "IF")
        && let Some(after_not) = consume_keyword(after_if, "NOT")
        && let Some(after_exists) = consume_keyword(after_not, "EXISTS")
    {
        if_not_exists = true;
        rest = after_exists;
    }

    let namespace = parse_qualified_identifier_parts(rest, "CREATE NAMESPACE")?;
    Ok(Some(DdlStatement::CreateNamespace {
        namespace,
        if_not_exists,
        properties: HashMap::new(),
    }))
}

fn split_sql_words_respecting_quotes(input: &str, statement_name: &str) -> Result<Vec<String>> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut chars = input.trim().chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                current.push(ch);
                if in_quotes && chars.peek() == Some(&'"') {
                    current.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ch if ch.is_whitespace() && !in_quotes => {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(ch),
        }
    }

    if in_quotes {
        return Err(anyhow!(
            "{statement_name} has an unterminated quoted identifier"
        ));
    }
    if !current.is_empty() {
        words.push(current);
    }
    Ok(words)
}

fn try_parse_drop_namespace(sql: &str) -> Result<Option<DdlStatement>> {
    let normalised = sql.trim().trim_end_matches(';').trim();
    let Some(rest) = consume_keyword(normalised, "DROP") else {
        return Ok(None);
    };
    let Some(mut rest) = consume_keyword(rest, "NAMESPACE") else {
        return Ok(None);
    };

    let mut if_exists = false;
    if let Some(after_if) = consume_keyword(rest, "IF")
        && let Some(after_exists) = consume_keyword(after_if, "EXISTS")
    {
        if_exists = true;
        rest = after_exists;
    }

    let mut words = split_sql_words_respecting_quotes(rest, "DROP NAMESPACE")?;
    if words.is_empty() {
        return Err(anyhow!("DROP NAMESPACE requires a namespace name"));
    }

    let mut cascade = false;
    if let Some(last) = words.last() {
        if last.eq_ignore_ascii_case("CASCADE") {
            cascade = true;
            words.pop();
        } else if last.eq_ignore_ascii_case("RESTRICT") {
            words.pop();
        }
    }

    if words.len() != 1 {
        return Err(anyhow!(
            "DROP NAMESPACE expects a single qualified namespace identifier"
        ));
    }

    let namespace = parse_qualified_identifier_parts(&words[0], "DROP NAMESPACE")?;
    Ok(Some(DdlStatement::DropNamespace {
        namespace,
        if_exists,
        cascade,
    }))
}

// =========================================================================
// CREATE / DROP RANK PROFILE (commit 4/5 of R-7c production wiring)
// =========================================================================

/// Match `CREATE RANK PROFILE [IF NOT EXISTS] <ident> AS '<toml-body>'`. The
/// body is a SQL string literal (single-quoted, with `''` as an escaped single
/// quote). Returns `Ok(None)` when the prefix doesn't match so the caller can
/// fall through to sqlparser-rs.
pub(crate) fn try_parse_create_rank_profile(sql: &str) -> Result<Option<DdlStatement>> {
    let normalised = sql.trim().trim_end_matches(';').trim();
    let upper = normalised.to_ascii_uppercase();
    if !upper.starts_with("CREATE RANK PROFILE") {
        return Ok(None);
    }
    let after_prefix = normalised["CREATE RANK PROFILE".len()..].trim_start();

    let (if_not_exists, after_optional) = crate::core::utils::strip_if_not_exists(after_prefix);
    let (name, after_name) = extract_identifier(after_optional)?;

    let after_name = after_name.trim_start();
    let after_as = match after_name
        .get(..2)
        .map(|s| s.eq_ignore_ascii_case("AS"))
        .unwrap_or(false)
        && after_name
            .chars()
            .nth(2)
            .map(|c| c.is_whitespace())
            .unwrap_or(false)
    {
        true => after_name[2..].trim_start(),
        false => {
            return Err(anyhow!(
                "CREATE RANK PROFILE '{}': expected 'AS' before TOML body",
                name
            ));
        }
    };

    let spec_toml = extract_single_quoted_literal(after_as).map_err(|e| {
        anyhow!(
            "CREATE RANK PROFILE '{}': expected single-quoted TOML body after AS: {}",
            name,
            e
        )
    })?;

    Ok(Some(DdlStatement::CreateRankProfile {
        name,
        spec_toml,
        if_not_exists,
    }))
}

/// Match `DROP RANK PROFILE [IF EXISTS] <ident>`. Returns `Ok(None)` when the
/// prefix doesn't match so the caller can fall through to sqlparser-rs.
pub(crate) fn try_parse_drop_rank_profile(sql: &str) -> Result<Option<DdlStatement>> {
    let normalised = sql.trim().trim_end_matches(';').trim();
    let upper = normalised.to_ascii_uppercase();
    if !upper.starts_with("DROP RANK PROFILE") {
        return Ok(None);
    }
    let after_prefix = normalised["DROP RANK PROFILE".len()..].trim_start();
    let (if_exists, after_optional) = strip_if_exists(after_prefix);
    let (name, rest) = extract_identifier(after_optional)?;

    if !rest.trim().is_empty() {
        return Err(anyhow!(
            "DROP RANK PROFILE '{}': unexpected trailing text: '{}'",
            name,
            rest.trim()
        ));
    }
    Ok(Some(DdlStatement::DropRankProfile { name, if_exists }))
}

/// Map a SQL type name (as written in a `CREATE FUNCTION` signature) to a [`ProximaType`].
/// Covers the common scalar types; `DOUBLE PRECISION` and other multi-word names arrive joined.
fn parse_function_param_type(s: &str) -> Result<ProximaType> {
    Ok(match s.trim().to_ascii_uppercase().as_str() {
        "BOOLEAN" | "BOOL" => ProximaType::Boolean,
        "TINYINT" | "INT1" => ProximaType::Int8,
        "SMALLINT" | "INT2" => ProximaType::Int16,
        "INT" | "INTEGER" | "INT4" => ProximaType::Int32,
        "BIGINT" | "INT8" => ProximaType::Int64,
        "REAL" | "FLOAT4" => ProximaType::Float32,
        "DOUBLE" | "DOUBLE PRECISION" | "FLOAT" | "FLOAT8" => ProximaType::Float64,
        "TEXT" | "VARCHAR" | "CHAR" | "STRING" => ProximaType::String,
        "JSON" | "JSONB" => ProximaType::Json,
        other => return Err(anyhow!("unsupported function type '{}'", other)),
    })
}

/// Match `CREATE [OR REPLACE] FUNCTION <name>(p1 t1, p2 t2, ...) RETURNS <ty> AS '<expr>'` (F5).
/// The body is a SQL string literal (a scalar expression over the parameters). Returns `Ok(None)`
/// when the prefix doesn't match so the caller falls through to sqlparser. Parameterized types
/// (e.g. `VARCHAR(255)`) are not supported in this first cut.
pub(crate) fn try_parse_create_function(sql: &str) -> Result<Option<DdlStatement>> {
    let normalised = sql.trim().trim_end_matches(';').trim();
    let upper = normalised.to_ascii_uppercase();
    let (or_replace, after_create) = if upper.starts_with("CREATE OR REPLACE FUNCTION") {
        (true, &normalised["CREATE OR REPLACE FUNCTION".len()..])
    } else if upper.starts_with("CREATE FUNCTION") {
        (false, &normalised["CREATE FUNCTION".len()..])
    } else {
        return Ok(None);
    };

    let after = after_create.trim_start();

    // Parameter list: name ( p1 t1, p2 t2, ... ) — simple types only (no inner parens). The
    // name is the text up to '(' (which may abut the name with no space).
    let open = after
        .find('(')
        .ok_or_else(|| anyhow!("CREATE FUNCTION: expected '(' before the parameter list"))?;
    let name = after[..open].trim().to_string();
    if name.is_empty() {
        return Err(anyhow!("CREATE FUNCTION: missing function name"));
    }
    let close_rel = after[open..]
        .find(')')
        .ok_or_else(|| anyhow!("CREATE FUNCTION '{}': expected ')' after parameters", name))?;
    let close = open + close_rel;
    let mut params: Vec<(String, ProximaType)> = Vec::new();
    for part in after[open + 1..close].split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let mut it = part.splitn(2, char::is_whitespace);
        let pname = it.next().unwrap_or("").trim().to_string();
        let ptype = it.next().ok_or_else(|| {
            anyhow!(
                "CREATE FUNCTION '{}': parameter '{}' is missing a type",
                name,
                pname
            )
        })?;
        params.push((pname, parse_function_param_type(ptype)?));
    }

    // RETURNS <ty> AS '<body>'
    let rest = after[close + 1..].trim_start();
    if !rest.to_ascii_uppercase().starts_with("RETURNS") {
        return Err(anyhow!(
            "CREATE FUNCTION '{}': expected RETURNS <type>",
            name
        ));
    }
    let after_returns = rest["RETURNS".len()..].trim_start();
    let as_pos = after_returns
        .to_ascii_uppercase()
        .find(" AS ")
        .ok_or_else(|| anyhow!("CREATE FUNCTION '{}': expected AS '<body>'", name))?;
    let return_ty = parse_function_param_type(after_returns[..as_pos].trim())?;
    let body =
        extract_single_quoted_literal(after_returns[as_pos + 4..].trim_start()).map_err(|e| {
            anyhow!(
                "CREATE FUNCTION '{}': expected single-quoted body after AS: {}",
                name,
                e
            )
        })?;

    Ok(Some(DdlStatement::CreateFunction {
        name,
        params,
        return_ty,
        body,
        or_replace,
    }))
}

fn strip_if_exists(input: &str) -> (bool, &str) {
    let upper = input.to_ascii_uppercase();
    if upper.starts_with("IF EXISTS")
        && input
            .chars()
            .nth("IF EXISTS".len())
            .map(|c| c.is_whitespace())
            .unwrap_or(false)
    {
        (true, input["IF EXISTS".len()..].trim_start())
    } else {
        (false, input)
    }
}

/// Extract a SQL identifier (`name` or `"name"`) from the head of `input` and
/// return it alongside the remainder. The unquoted identifier is returned with
/// `"` escapes unescaped (`""` → `"`).
fn extract_identifier(input: &str) -> Result<(String, &str)> {
    let input = input.trim_start();
    if input.is_empty() {
        return Err(anyhow!("expected identifier"));
    }
    if let Some(rest) = input.strip_prefix('"') {
        let bytes = rest.as_bytes();
        let mut index = 0usize;
        let mut name = String::new();
        while index < bytes.len() {
            if bytes[index] == b'"' {
                if bytes.get(index + 1) == Some(&b'"') {
                    name.push('"');
                    index += 2;
                    continue;
                }
                return Ok((name, &rest[index + 1..]));
            }
            let ch = rest[index..]
                .chars()
                .next()
                .ok_or_else(|| anyhow!("unterminated quoted identifier"))?;
            name.push(ch);
            index += ch.len_utf8();
        }
        Err(anyhow!("unterminated quoted identifier"))
    } else {
        let end = input
            .find(|c: char| c.is_whitespace())
            .unwrap_or(input.len());
        let name = input[..end].to_string();
        if name.is_empty() {
            return Err(anyhow!("expected identifier"));
        }
        Ok((name, &input[end..]))
    }
}

/// Extract a single-quoted SQL string literal from the head of `input`.
/// `''` inside the literal escapes a single quote.
fn extract_single_quoted_literal(input: &str) -> Result<String> {
    let input = input.trim_start();
    if !input.starts_with('\'') {
        return Err(anyhow!("missing opening quote"));
    }
    let bytes = input.as_bytes();
    let mut i = 1; // skip opening quote
    let mut out = String::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c == '\'' {
            // Check for escaped single quote
            if i + 1 < bytes.len() && bytes[i + 1] as char == '\'' {
                out.push('\'');
                i += 2;
                continue;
            }
            // End of literal — anything after the closing quote (besides
            // optional whitespace + trailing semicolon) is an error.
            let trailing = input[i + 1..].trim();
            if !trailing.is_empty() {
                return Err(anyhow!(
                    "unexpected text after string literal: '{}'",
                    trailing
                ));
            }
            return Ok(out);
        }
        out.push(c);
        i += 1;
    }
    Err(anyhow!("unterminated string literal"))
}

#[cfg(test)]
mod rank_profile_ddl_tests {
    use super::*;

    fn assert_create_profile(sql: &str, expected_name: &str, expected_toml: &str, ine: bool) {
        let stmt = try_parse_create_rank_profile(sql).unwrap().unwrap();
        match stmt {
            DdlStatement::CreateRankProfile {
                name,
                spec_toml,
                if_not_exists,
            } => {
                assert_eq!(name, expected_name);
                assert_eq!(spec_toml, expected_toml);
                assert_eq!(if_not_exists, ine);
            }
            other => panic!("expected CreateRankProfile, got {:?}", other),
        }
    }

    fn assert_drop_profile(sql: &str, expected_name: &str, ie: bool) {
        let stmt = try_parse_drop_rank_profile(sql).unwrap().unwrap();
        match stmt {
            DdlStatement::DropRankProfile { name, if_exists } => {
                assert_eq!(name, expected_name);
                assert_eq!(if_exists, ie);
            }
            other => panic!("expected DropRankProfile, got {:?}", other),
        }
    }

    #[test]
    fn create_rank_profile_minimal_form() {
        assert_create_profile(
            "CREATE RANK PROFILE basic AS '[first_phase]\nexpression = \"1.0\"'",
            "basic",
            "[first_phase]\nexpression = \"1.0\"",
            false,
        );
    }

    #[test]
    fn create_rank_profile_with_if_not_exists() {
        assert_create_profile(
            "CREATE RANK PROFILE IF NOT EXISTS basic AS '[first_phase]\nexpression = \"1.0\"'",
            "basic",
            "[first_phase]\nexpression = \"1.0\"",
            true,
        );
    }

    #[test]
    fn create_rank_profile_handles_trailing_semicolon() {
        assert_create_profile(
            "CREATE RANK PROFILE basic AS '[first_phase]\nexpression = \"1.0\"';",
            "basic",
            "[first_phase]\nexpression = \"1.0\"",
            false,
        );
    }

    #[test]
    fn create_rank_profile_escapes_single_quotes_in_body() {
        let sql = "CREATE RANK PROFILE x AS 'don''t'";
        let stmt = try_parse_create_rank_profile(sql).unwrap().unwrap();
        match stmt {
            DdlStatement::CreateRankProfile { spec_toml, .. } => {
                assert_eq!(spec_toml, "don't");
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn create_rank_profile_accepts_quoted_identifier() {
        assert_create_profile(
            "CREATE RANK PROFILE \"My Profile\" AS 'body'",
            "My Profile",
            "body",
            false,
        );
        assert_create_profile(
            "CREATE RANK PROFILE \"My \"\"Profile\" AS 'body'",
            "My \"Profile",
            "body",
            false,
        );
    }

    #[test]
    fn create_rank_profile_returns_none_for_unrelated_sql() {
        assert!(
            try_parse_create_rank_profile("SELECT * FROM docs")
                .unwrap()
                .is_none()
        );
        assert!(
            try_parse_create_rank_profile("CREATE TABLE t (id INT)")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn create_rank_profile_rejects_missing_as() {
        let err = try_parse_create_rank_profile("CREATE RANK PROFILE basic 'body'").unwrap_err();
        assert!(err.to_string().contains("expected 'AS'"));
    }

    #[test]
    fn create_rank_profile_rejects_unterminated_string() {
        let err = try_parse_create_rank_profile("CREATE RANK PROFILE basic AS 'no closing quote")
            .unwrap_err();
        assert!(err.to_string().contains("unterminated"));
    }

    #[test]
    fn drop_rank_profile_minimal_form() {
        assert_drop_profile("DROP RANK PROFILE basic", "basic", false);
    }

    #[test]
    fn drop_rank_profile_with_if_exists() {
        assert_drop_profile("DROP RANK PROFILE IF EXISTS basic", "basic", true);
    }

    #[test]
    fn drop_rank_profile_handles_trailing_semicolon() {
        assert_drop_profile("DROP RANK PROFILE basic;", "basic", false);
    }

    #[test]
    fn drop_rank_profile_rejects_trailing_garbage() {
        let err = try_parse_drop_rank_profile("DROP RANK PROFILE basic EXTRA").unwrap_err();
        assert!(err.to_string().contains("unexpected trailing text"));
    }

    #[test]
    fn drop_rank_profile_returns_none_for_unrelated_sql() {
        assert!(
            try_parse_drop_rank_profile("DROP TABLE t")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn parse_ddl_routes_create_rank_profile_through_pre_parser() {
        let parser = SqlFrontendParser::new();
        let stmt = parser
            .parse_ddl("CREATE RANK PROFILE basic AS '[first_phase]\nexpression = \"1.0\"'")
            .unwrap()
            .expect("parse should succeed");
        assert!(matches!(stmt, DdlStatement::CreateRankProfile { .. }));
    }

    #[test]
    fn parse_ddl_routes_drop_rank_profile_through_pre_parser() {
        let parser = SqlFrontendParser::new();
        let stmt = parser
            .parse_ddl("DROP RANK PROFILE basic")
            .unwrap()
            .expect("parse should succeed");
        assert!(matches!(stmt, DdlStatement::DropRankProfile { .. }));
    }

    #[test]
    fn parse_create_function_lowers_signature_and_body() {
        // F5 slice 4: CREATE FUNCTION text → DdlStatement::CreateFunction.
        let stmt =
            try_parse_create_function("CREATE FUNCTION double(x BIGINT) RETURNS BIGINT AS 'x * 2'")
                .unwrap()
                .unwrap();
        match stmt {
            DdlStatement::CreateFunction {
                name,
                params,
                return_ty,
                body,
                or_replace,
            } => {
                assert_eq!(name, "double");
                assert_eq!(params, vec![("x".to_string(), ProximaType::Int64)]);
                assert_eq!(return_ty, ProximaType::Int64);
                assert_eq!(body, "x * 2");
                assert!(!or_replace);
            }
            other => panic!("expected CreateFunction, got {:?}", other),
        }
    }

    #[test]
    fn parse_create_or_replace_function_multi_param() {
        let stmt = try_parse_create_function(
            "CREATE OR REPLACE FUNCTION wsum(a DOUBLE, b DOUBLE) RETURNS DOUBLE AS 'a * 2 + b'",
        )
        .unwrap()
        .unwrap();
        let DdlStatement::CreateFunction {
            params,
            or_replace,
            body,
            ..
        } = stmt
        else {
            panic!("expected CreateFunction");
        };
        assert!(or_replace);
        assert_eq!(params.len(), 2);
        assert_eq!(params[1], ("b".to_string(), ProximaType::Float64));
        assert_eq!(body, "a * 2 + b");
    }

    #[test]
    fn parse_create_function_falls_through_for_non_function() {
        assert!(try_parse_create_function("SELECT 1").unwrap().is_none());
        assert!(
            try_parse_create_function("CREATE TABLE t (id INT)")
                .unwrap()
                .is_none()
        );
    }
}

#[cfg(test)]
mod parse_explain_kind_tests {
    use super::parse_explain_kind;

    fn kind(query: &str) -> Option<(bool, &str)> {
        parse_explain_kind(query).unwrap_or_else(|error| panic!("{query}: {error}"))
    }

    #[test]
    fn parse_explain_kind_detects_bare_analyze() {
        assert_eq!(
            kind("EXPLAIN ANALYZE INSERT INTO t SELECT * FROM s;"),
            Some((true, "INSERT INTO t SELECT * FROM s;"))
        );
    }

    #[test]
    fn parse_explain_kind_detects_parenthesized_analyze() {
        assert_eq!(
            kind("EXPLAIN (ANALYZE, VERBOSE) INSERT INTO t SELECT * FROM s;"),
            Some((true, "INSERT INTO t SELECT * FROM s;"))
        );
    }

    #[test]
    fn parse_explain_kind_plain_explain_returns_false() {
        assert_eq!(
            kind("EXPLAIN INSERT INTO t SELECT * FROM s;"),
            Some((false, "INSERT INTO t SELECT * FROM s;"))
        );
    }

    #[test]
    fn parse_explain_kind_non_explain_returns_none() {
        assert_eq!(kind("SELECT * FROM t"), None);
    }

    #[test]
    fn parse_explain_kind_distinguishes_queries_from_options() {
        let query = "(SELECT 1) UNION ALL SELECT 2";
        for (prefix, analyze) in [
            ("EXPLAIN", false),
            ("EXPLAIN ANALYZE", true),
            ("EXPLAIN (FORMAT 'json', ANALYZE, SERIALIZE binary)", true),
        ] {
            assert_eq!(kind(&format!("{prefix} {query}")), Some((analyze, query)));
        }
    }

    #[test]
    fn parse_explain_kind_requires_whole_keywords() {
        for sql in [
            "EXPLAINANALYZE SELECT 1",
            "EXPLAIN ANALYZESELECT 1",
            "EXPLAIN ANALYZEINSERT INTO t VALUES (1)",
        ] {
            assert!(parse_explain_kind(sql).is_err(), "{sql}");
        }
    }

    #[test]
    fn parse_explain_kind_accepts_postgres_boolean_spellings() {
        for truthy in ["on", "TRUE", "1", "yes", "Y", "t", "'on'", "\"True\""] {
            let query = format!("EXPLAIN (ANALYZE {truthy}) DELETE FROM t");
            assert_eq!(kind(&query), Some((true, "DELETE FROM t")), "{query}");
        }
        for falsy in ["off", "FALSE", "0", "no", "N", "f", "'off'", "\"false\""] {
            let query = format!("EXPLAIN (ANALYZE {falsy}) DELETE FROM t");
            assert_eq!(kind(&query), Some((false, "DELETE FROM t")), "{query}");
        }
        // The pgwire MED-1 probe shape and last-wins.
        assert_eq!(
            kind("EXPLAIN (VERBOSE, ANALYZE off, COSTS) INSERT INTO t VALUES (1)"),
            Some((false, "INSERT INTO t VALUES (1)"))
        );
        assert_eq!(
            kind("EXPLAIN (ANALYZE, ANALYZE false) DELETE FROM t"),
            Some((false, "DELETE FROM t"))
        );
        assert_eq!(
            kind("EXPLAIN (FORMAT JSON, analyze) DELETE FROM t"),
            Some((true, "DELETE FROM t"))
        );
    }

    /// Round 3 (L1 / MED-1): malformed or unknown options are errors — never
    /// treated as "execute".
    #[test]
    fn parse_explain_kind_rejects_invalid_options() {
        for invalid in [
            "EXPLAIN (ANALYZE maybe) DELETE FROM t",
            "EXPLAIN (ANALYZE 2) DELETE FROM t",
            "EXPLAIN (VERBOSE ANALYZE) INSERT INTO t VALUES (1)",
            "EXPLAIN (x ANALYZE) DELETE FROM t",
            "EXPLAIN (ANALYZE on off) DELETE FROM t",
            "EXPLAIN (FORMAT) DELETE FROM t",
            "EXPLAIN (ANALYZE, FORMAT bogus) SELECT 1",
            "EXPLAIN (ANALYZE, SERIALIZE bogus) SELECT 1",
            "EXPLAIN (, ANALYZE) DELETE FROM t",
            "EXPLAIN (ANALYZE DELETE FROM t",
            "EXPLAIN VERBOSE DELETE FROM t",
            "EXPLAIN (ANALYZE)",
        ] {
            assert!(
                parse_explain_kind(invalid).is_err(),
                "must be rejected, never executed: {invalid}"
            );
        }
    }
}
