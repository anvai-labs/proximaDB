//! SQL → LogicalNode frontend for ProximaDB's relational query path
//! (ADR-019 L1 / S5a). Parses SQL with sqlparser, walks the AST,
//! and emits a [`LogicalNode`] from `proximadb-relational-algebra`.
//! The planner and executor crates take it from there.
//!
//! Scope (MVP):
//!
//! - `SELECT [DISTINCT] <projection> FROM <table>|<join> [WHERE …]
//!   [GROUP BY …] [HAVING …] [ORDER BY …] [LIMIT n OFFSET m]`
//! - `INNER JOIN` and `LEFT JOIN`
//! - `UNION [ALL]` set operations
//! - Top-level `VALUES`
//! - Expressions: Identifier / CompoundIdentifier (table.col),
//!   numeric / string / boolean / NULL literals, BinaryOp,
//!   UnaryOp, IsNull / IsNotNull, Between, InList, Like / ILike,
//!   Aggregate calls (COUNT/SUM/AVG/MIN/MAX), wildcard `*`.
//!
//! Out of scope for this slice — explicitly returned as
//! [`FrontendError::Unsupported`]:
//!
//! - Subqueries (need `AlgebraExpr::Sub` lowering).
//! - CTEs (parsed but rejected — Phase 3).
//! - Window functions, CASE/COALESCE/NULLIF expressions.
//! - DML (INSERT/UPDATE/DELETE) — separate write-path slice.
//! - DDL (CREATE TABLE / ALTER TABLE) — separate.
//!
//! Schema resolution: callers provide a [`CatalogLookup`] so we
//! don't depend on the runtime catalog crate from here.

use proximadb_data_model::{ProximaType, ProximaValue, TimeUnit};
use proximadb_relational_algebra::{
    AggregateExpr, JoinKind, JoinStrategy, LogicalNode, NamedAggregate, NamedExpr, SetOpKind,
    SortKey, TableId,
};
use proximadb_relational_types::{
    BinaryOp, ColumnInfo, ColumnRef, Expr, RelationalSchema, UnaryOp,
};
use sqlparser::ast::{
    BinaryOperator, DataType as SqlDataType, Distinct, Expr as SqlExpr, FunctionArg,
    FunctionArgExpr, FunctionArguments, GroupByExpr, Ident, JoinConstraint, JoinOperator,
    LimitClause, ObjectName, OrderByKind, Query as SqlQuery, Select as SqlSelect, SelectItem,
    SelectItemQualifiedWildcardKind, SetExpr, SetOperator, SetQuantifier, Statement, TableAlias,
    TableFactor, UnaryOperator, Value as SqlValue, ValueWithSpan, Visit, Visitor,
    WildcardAdditionalOptions,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use std::borrow::Cow;
use std::ops::ControlFlow;
use thiserror::Error;

// =========================================================================
// Errors
// =========================================================================

#[derive(Debug, Error, Clone, PartialEq)]
pub enum FrontendError {
    #[error("SQL parse error: {0}")]
    Parse(String),

    #[error("table not found: {0}")]
    TableNotFound(String),

    #[error("column not found: {0}")]
    ColumnNotFound(String),

    #[error("ambiguous column reference: {0}")]
    AmbiguousColumn(String),

    /// A qualifier that names no entry of the FROM clause (42P01).
    #[error("missing FROM-clause entry for table \"{0}\"")]
    MissingFromEntry(String),

    /// A qualifier that names two entries of the FROM clause (42P09).
    #[error("table reference \"{0}\" is ambiguous")]
    AmbiguousTable(String),

    #[error("unsupported SQL feature: {0}")]
    Unsupported(String),

    #[error("invalid literal: {0}")]
    InvalidLiteral(String),

    /// An untyped text beside a UUID that is none.
    #[error("invalid input syntax for type uuid: \"{0}\"")]
    InvalidUuid(String),

    #[error("expected exactly one statement, got {0}")]
    StatementCount(usize),

    #[error("type error: {0}")]
    Type(String),

    /// The operands' types have no such operator.
    #[error("operator does not exist: {0}")]
    UndefinedOperator(String),

    /// The statement's answer, whichever engine would read it: not a decline, after
    /// which another reader answers by rules of its own.
    #[error("{message}")]
    Refused {
        sqlstate: &'static str,
        message: String,
    },
}

/// Machine-readable reason a query shape could not be lowered to a native
/// `LogicalNode`. `node` is the declining construct class (a coarse label used
/// to group declines in the ADR-064 query trace); `why` is the specific,
/// human-readable limitation (the error's `Display`).
///
/// Produced by [`FrontendError::decline`]. Structuring the existing error
/// message (rather than surfacing a flat string, or dropping it entirely) lets
/// `EXPLAIN` disclose the *real* reason a query declined instead of the pgwire
/// path re-guessing it from the raw SQL text (ADR-064 Decision 3 / TD-TRACE-1).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LoweringDecline {
    /// Coarse construct class of the decline (`subquery`, `having`, `join`,
    /// `cte`, `group_by`, `distinct`, `window`, `table`, `column`, `literal`,
    /// `type`, `statement`, `parse`, or `unsupported`).
    pub node: String,
    /// The specific limitation — the error's `Display` string.
    pub why: String,
}

impl FrontendError {
    /// Structured `{node, why}` view of this error for the ADR-064 query trace /
    /// `EXPLAIN` surface. `why` is the `Display` string this error already
    /// carries; `node` is a coarse construct class (see
    /// [`classify_unsupported`] for the `Unsupported` case). Cheap: one small
    /// static label plus the already-owned message.
    pub fn decline(&self) -> LoweringDecline {
        let node = match self {
            FrontendError::Parse(_) => "parse",
            FrontendError::TableNotFound(_) => "table",
            FrontendError::ColumnNotFound(_) | FrontendError::AmbiguousColumn(_) => "column",
            FrontendError::MissingFromEntry(_) | FrontendError::AmbiguousTable(_) => "table",
            FrontendError::Unsupported(msg) => classify_unsupported(msg),
            FrontendError::InvalidLiteral(_) | FrontendError::InvalidUuid(_) => "literal",
            FrontendError::StatementCount(_) | FrontendError::Refused { .. } => "statement",
            FrontendError::Type(_) | FrontendError::UndefinedOperator(_) => "type",
        };
        LoweringDecline {
            node: node.to_string(),
            why: self.to_string(),
        }
    }
}

/// Classify an `Unsupported` feature message into a coarse construct class for
/// the query trace. Substring match over the stable message literals this crate
/// emits (e.g. `"correlated scalar subquery"`, `"HAVING with aggregate calls"`,
/// `"EXISTS / IN subquery in expression position"`). Best-effort labelling —
/// the authoritative reason is always the full `why` string, never the label.
fn classify_unsupported(msg: &str) -> &'static str {
    if msg.contains("subquery") || msg.contains("EXISTS") || msg.contains("IN subquery") {
        "subquery"
    } else if msg.contains("HAVING") {
        "having"
    } else if msg.contains("JOIN") || msg.contains("join") {
        "join"
    } else if msg.contains("CTE") || msg.contains("WITH") {
        "cte"
    } else if msg.contains("GROUP BY") {
        "group_by"
    } else if msg.contains("DISTINCT") {
        "distinct"
    } else if msg.contains("window") || msg.contains("WINDOW") {
        "window"
    } else {
        "unsupported"
    }
}

// =========================================================================
// Catalog lookup trait
// =========================================================================

/// Resolve a table name to its schema. The frontend stays pure
/// — no catalog crate dependency — by taking this trait object.
///
/// `name` is the text form of the catalog's `SqlName`: parts between dots, `"…"` around
/// one that the statement has in quotes of any style.
///
/// Returns a shared `Arc` so hot implementors (per-connection snapshot
/// catalogs) can serve lookups by refcount instead of deep-cloning the
/// schema's column list per call.
pub trait CatalogLookup {
    fn lookup_table(&self, name: &str) -> Option<std::sync::Arc<RelationalSchema>>;
}

/// Simple in-memory catalog for tests and standalone use.
#[derive(Debug, Default, Clone)]
pub struct InMemoryCatalog {
    tables: std::collections::HashMap<String, std::sync::Arc<RelationalSchema>>,
}

impl InMemoryCatalog {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn register(&mut self, name: impl Into<String>, schema: RelationalSchema) {
        self.tables.insert(name.into(), std::sync::Arc::new(schema));
    }
}

impl CatalogLookup for InMemoryCatalog {
    fn lookup_table(&self, name: &str) -> Option<std::sync::Arc<RelationalSchema>> {
        if let Some(s) = self.tables.get(name) {
            return Some(std::sync::Arc::clone(s));
        }
        // TD-OLAP-18: quoted spellings arrive as `"Name"` (ObjectName::to_string
        // keeps the quotes) — they match the declared name case-exactly only.
        let trimmed = name.trim_matches('"');
        if name != trimmed {
            return self.tables.get(trimmed).cloned();
        }
        // Unquoted spellings fold: a unique case-insensitive match resolves.
        if !ident_case_fold_enabled() {
            return None;
        }
        let mut hit: Option<&std::sync::Arc<RelationalSchema>> = None;
        for (k, v) in &self.tables {
            if k.eq_ignore_ascii_case(trimmed) {
                if hit.is_some() {
                    return None; // ambiguous across case-variants — stay strict
                }
                hit = Some(v);
            }
        }
        hit.cloned()
    }
}

// TD-OLAP-18: ANSI/PostgreSQL identifier case-folding. Unquoted identifiers
// resolve case-insensitively (an exact/declared-case match always wins first);
// quoted identifiers stay case-exact. The fold only turns previously-failing
// lookups into successes, so it defaults ON; `PROXIMADB_IDENT_CASE_FOLD=0`
// restores the legacy case-exact resolution. Consulted only on the exact-miss
// cold path, so it costs nothing on today's working queries.
proximadb_config::env_kill_switch! {
    /// TD-OLAP-18: ANSI/PostgreSQL identifier case-folding. Unquoted
    /// identifiers resolve case-insensitively (an exact/declared-case
    /// match always wins first); quoted identifiers stay case-exact.
    /// The fold only turns previously-failing resolutions into successes.
    /// Default ON; `PROXIMADB_IDENT_CASE_FOLD=0|false|off|no` restores
    /// case-exact resolution (see ENV_GATE_REGISTRY).
    ///
    /// Deliberately NOT memoized (`env_kill_switch!`, not `env_gate!`):
    /// cold-path reads where the env cost is irrelevant, and
    /// `gate_reads_live_between_toggles` (below) asserts the second read
    /// observes a mid-process change.
    pub fn ident_case_fold_enabled() { gate: "PROXIMADB_IDENT_CASE_FOLD", default: true }
}

// =========================================================================
// Entry point
// =========================================================================

/// Parse one SQL statement and lower it to a [`LogicalNode`].
/// Errors if the input has zero or multiple statements.
pub fn lower_sql(sql: &str, catalog: &dyn CatalogLookup) -> Result<LogicalNode, FrontendError> {
    let statements = Parser::parse_sql(&GenericDialect {}, sql)
        .map_err(|e| FrontendError::Parse(e.to_string()))?;
    if statements.len() != 1 {
        return Err(FrontendError::StatementCount(statements.len()));
    }
    lower_statement(&statements[0], catalog)
}

fn lower_statement(
    stmt: &Statement,
    catalog: &dyn CatalogLookup,
) -> Result<LogicalNode, FrontendError> {
    match stmt {
        Statement::Query(q) => {
            refuse_unread(q)?;
            lower_query(q, catalog)
        }
        Statement::Insert(_) | Statement::Update { .. } | Statement::Delete(_) => Err(
            FrontendError::Unsupported("DML (INSERT/UPDATE/DELETE)".into()),
        ),
        other => Err(FrontendError::Unsupported(format!(
            "statement kind {:?}",
            std::mem::discriminant(other)
        ))),
    }
}

// =========================================================================
// Query (top-level): SELECT / VALUES / UNION
// =========================================================================

fn lower_query(
    query: &SqlQuery,
    catalog: &dyn CatalogLookup,
) -> Result<LogicalNode, FrontendError> {
    if query.with.is_some() {
        return Err(FrontendError::Unsupported("WITH (CTE)".into()));
    }
    // A sort key may name a column of the FROM clause, which only a plain SELECT has.
    let (mut body, sources) = match query.body.as_ref() {
        SetExpr::Select(select) => {
            let (body, sources) = lower_select(select, catalog)?;
            (body, Some(sources))
        }
        other => (lower_set_expr(other, catalog)?, None),
    };
    // ORDER BY (only at top of the query)
    if let Some(order_by) = &query.order_by {
        body = apply_order_by(body, order_by, sources.as_ref())?;
    }
    // LIMIT / OFFSET / FETCH FIRST
    if let Some(limit_clause) = row_limit(query)? {
        body = apply_limit(body, &limit_clause)?;
    }
    Ok(body)
}

/// An error that answers the statement on every engine.
fn refused(sqlstate: &'static str, message: impl Into<String>) -> FrontendError {
    FrontendError::Refused {
        sqlstate,
        message: message.into(),
    }
}

/// A clause that no engine here reads, and the SQLSTATE of a statement with it.
type UnreadClause = (&'static str, &'static str);

/// PostgreSQL has the clause and no engine here has it.
const fn unsupported_clause(name: &'static str) -> UnreadClause {
    (name, "0A000")
}

/// PostgreSQL has no such syntax; the parser knows it from another dialect.
const fn no_syntax(name: &'static str) -> UnreadClause {
    (name, "42601")
}

const TABLESAMPLE: UnreadClause = unsupported_clause("TABLESAMPLE");

fn refuse_unread(query: &SqlQuery) -> Result<(), FrontendError> {
    match query.visit(&mut UnreadClauses) {
        ControlFlow::Break(refusal) => Err(refusal),
        ControlFlow::Continue(()) => Ok(()),
    }
}

/// Refuses a statement that an engine's own SQL planner would answer as another one. Called
/// before a text goes to that planner: this lowering declined it, or was not asked. Or, with
/// `read_whole`, it lowered it and the engine cannot run that plan: then its clauses and its
/// `count(t.*)` are checked already, and only what that planner misreads is left.
pub fn refuse_for_engine_planner(sql: &str, read_whole: bool) -> Result<(), FrontendError> {
    // What this parser does not read, the engine's planner reports.
    let Ok(statements) = Parser::parse_sql(&GenericDialect {}, sql) else {
        return Ok(());
    };
    for statement in &statements {
        if !read_whole {
            if let Statement::Query(query) = statement {
                refuse_unread(query)?;
            }
            if let ControlFlow::Break(refusal) = statement.visit(&mut OuterJoinRowCounts::default())
            {
                return Err(refusal);
            }
        }
        if let ControlFlow::Break(refusal) = statement.visit(&mut MisreadSources::default()) {
            return Err(refusal);
        }
    }
    Ok(())
}

/// Refuses every `USING` and `NATURAL` join, and a derived table without an alias inside a
/// subquery. That planner gives a merged column the left side's value and type, whichever side
/// has the row; lists it at the left side's place under `*`; joins every row where a `NATURAL
/// LEFT JOIN` has no common column; and inside a subquery lets its name, and the names within
/// an unnamed derived table, reach the wrong table.
#[derive(Default)]
struct MisreadSources {
    /// How many subqueries that see another query's columns are around the visited node.
    subqueries: usize,
}

impl Visitor for MisreadSources {
    type Break = FrontendError;

    fn pre_visit_expr(&mut self, expr: &SqlExpr) -> ControlFlow<FrontendError> {
        self.subqueries += usize::from(is_subquery(expr));
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &SqlExpr) -> ControlFlow<FrontendError> {
        self.subqueries -= usize::from(is_subquery(expr));
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &SqlSelect) -> ControlFlow<FrontendError> {
        select.from.iter().try_for_each(no_merged_column)
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<FrontendError> {
        match factor {
            TableFactor::Derived { alias: None, .. } if self.subqueries > 0 => {
                return ControlFlow::Break(refused(
                    "0A000",
                    "a subquery in FROM without an alias is not supported inside a subquery",
                ));
            }
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => no_merged_column(table_with_joins)?,
            _ => {}
        }
        self.subqueries += usize::from(is_lateral(factor));
        ControlFlow::Continue(())
    }

    fn post_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<FrontendError> {
        self.subqueries -= usize::from(is_lateral(factor));
        ControlFlow::Continue(())
    }
}

const fn is_lateral(factor: &TableFactor) -> bool {
    matches!(factor, TableFactor::Derived { lateral: true, .. })
}

fn no_merged_column(table: &sqlparser::ast::TableWithJoins) -> ControlFlow<FrontendError> {
    let merges = |operator: &JoinOperator| {
        matches!(
            operator,
            JoinOperator::Inner(c)
            | JoinOperator::Join(c)
            | JoinOperator::Left(c)
            | JoinOperator::LeftOuter(c)
            | JoinOperator::Right(c)
            | JoinOperator::RightOuter(c)
            | JoinOperator::FullOuter(c)
            | JoinOperator::CrossJoin(c)
            | JoinOperator::Semi(c)
            | JoinOperator::LeftSemi(c)
            | JoinOperator::RightSemi(c)
            | JoinOperator::Anti(c)
            | JoinOperator::LeftAnti(c)
            | JoinOperator::RightAnti(c)
                if matches!(c, JoinConstraint::Using(_) | JoinConstraint::Natural)
        )
    };
    if table.joins.iter().any(|join| merges(&join.join_operator)) {
        return ControlFlow::Break(refused(
            "0A000",
            "this statement with a USING or NATURAL join is not supported; write the condition \
             with ON",
        ));
    }
    ControlFlow::Continue(())
}

const fn is_subquery(expr: &SqlExpr) -> bool {
    matches!(
        expr,
        SqlExpr::Exists { .. } | SqlExpr::InSubquery { .. } | SqlExpr::Subquery(_)
    )
}

/// Refuses `count(t.*)` beside an outer join: that planner counts every row, and so the
/// rows too that have none of `t`. It does not ask which side `t` is on.
#[derive(Default)]
struct OuterJoinRowCounts {
    /// Whether each query and SELECT around the visited node has an outer join of its own.
    outer_joins: Vec<bool>,
}

impl Visitor for OuterJoinRowCounts {
    type Break = FrontendError;

    // The query's ORDER BY may have the call as well.
    fn pre_visit_query(&mut self, query: &SqlQuery) -> ControlFlow<FrontendError> {
        self.outer_joins
            .push(matches!(query.body.as_ref(), SetExpr::Select(select)
                if select.from.iter().any(has_outer_join)));
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _: &SqlQuery) -> ControlFlow<FrontendError> {
        self.outer_joins.pop();
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &SqlSelect) -> ControlFlow<FrontendError> {
        self.outer_joins
            .push(select.from.iter().any(has_outer_join));
        ControlFlow::Continue(())
    }

    fn post_visit_select(&mut self, _: &SqlSelect) -> ControlFlow<FrontendError> {
        self.outer_joins.pop();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &SqlExpr) -> ControlFlow<FrontendError> {
        match counted_entry(expr) {
            Some((entry, _)) if self.outer_joins.last() == Some(&true) => {
                ControlFlow::Break(count_beside_outer_join(entry))
            }
            _ => ControlFlow::Continue(()),
        }
    }
}

fn has_outer_join(table: &sqlparser::ast::TableWithJoins) -> bool {
    let nested = |factor: &TableFactor| {
        matches!(factor, TableFactor::NestedJoin { table_with_joins, .. }
            if has_outer_join(table_with_joins))
    };
    nested(&table.relation)
        || table.joins.iter().any(|join| {
            matches!(
                join.join_operator,
                JoinOperator::Left(_)
                    | JoinOperator::LeftOuter(_)
                    | JoinOperator::Right(_)
                    | JoinOperator::RightOuter(_)
                    | JoinOperator::FullOuter(_)
            ) || nested(&join.relation)
        })
}

/// The entry of `count(t.*)`, and whether the call says DISTINCT.
fn counted_entry(expr: &SqlExpr) -> Option<(&ObjectName, bool)> {
    let SqlExpr::Function(call) = expr else {
        return None;
    };
    let FunctionArguments::List(list) = &call.args else {
        return None;
    };
    let [FunctionArg::Unnamed(FunctionArgExpr::QualifiedWildcard(entry))] = list.args.as_slice()
    else {
        return None;
    };
    let distinct = matches!(
        list.duplicate_treatment,
        Some(sqlparser::ast::DuplicateTreatment::Distinct)
    );
    let name = call.name.0.last().and_then(|part| part.as_ident())?;
    name.value
        .eq_ignore_ascii_case("count")
        .then_some((entry, distinct))
}

fn count_beside_outer_join(entry: &ObjectName) -> FrontendError {
    refused(
        "0A000",
        format!("{entry}.* of an outer join is not supported in an aggregate"),
    )
}

/// Refuses a statement for a clause that no engine here reads, wherever in the statement
/// it is. Dropped, the clause would leave the answer to another statement, and an engine
/// behind this lowering drops it as well. The patterns name every field that the parser
/// has, so that a clause it learns later does not compile until it is read or listed.
struct UnreadClauses;

impl Visitor for UnreadClauses {
    type Break = FrontendError;

    fn pre_visit_query(&mut self, query: &SqlQuery) -> ControlFlow<FrontendError> {
        none_present(&unread_in_query(query))?;
        // A nested query has its own visit.
        let mut sides = vec![query.body.as_ref()];
        while let Some(side) = sides.pop() {
            if let SetExpr::SetOperation {
                left,
                right,
                set_quantifier,
                op: _,
            } = side
            {
                let by_name = matches!(
                    set_quantifier,
                    SetQuantifier::ByName
                        | SetQuantifier::AllByName
                        | SetQuantifier::DistinctByName
                );
                none_present(&[(no_syntax("BY NAME"), by_name)])?;
                sides.extend([left.as_ref(), right.as_ref()]);
            }
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &SqlSelect) -> ControlFlow<FrontendError> {
        none_present(&unread_in_select(select))?;
        select.from.iter().try_for_each(joins_are_read)
    }

    fn pre_visit_expr(&mut self, expr: &SqlExpr) -> ControlFlow<FrontendError> {
        match counted_entry(expr) {
            // Every engine here counts the rows, and not the different ones.
            Some((entry, true)) => ControlFlow::Break(refused(
                "0A000",
                format!("count(DISTINCT {entry}.*) is not supported"),
            )),
            _ => ControlFlow::Continue(()),
        }
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<FrontendError> {
        match factor {
            TableFactor::Table {
                name: _,
                alias: _,
                args,
                with_hints,
                version,
                with_ordinality,
                partitions,
                json_path,
                sample,
                index_hints,
            } => none_present(&[
                (TABLESAMPLE, sample.is_some()),
                (unsupported_clause("a table version"), version.is_some()),
                (no_syntax("table hints"), !with_hints.is_empty()),
                (
                    // PostgreSQL has it after a function.
                    if args.is_some() {
                        unsupported_clause("WITH ORDINALITY")
                    } else {
                        no_syntax("WITH ORDINALITY")
                    },
                    *with_ordinality,
                ),
                (no_syntax("PARTITION"), !partitions.is_empty()),
                (no_syntax("a path into a table"), json_path.is_some()),
                (no_syntax("index hints"), !index_hints.is_empty()),
            ]),
            TableFactor::Derived {
                lateral: _,
                subquery: _,
                alias: _,
                sample,
            } => none_present(&[(TABLESAMPLE, sample.is_some())]),
            TableFactor::NestedJoin {
                table_with_joins,
                alias: _,
            } => joins_are_read(table_with_joins),
            _ => ControlFlow::Continue(()),
        }
    }
}

/// Every join but a cross join says what it joins on.
fn joins_are_read(table: &sqlparser::ast::TableWithJoins) -> ControlFlow<FrontendError> {
    let without = table.joins.iter().any(|join| {
        matches!(
            join.join_operator,
            JoinOperator::Join(JoinConstraint::None)
                | JoinOperator::Inner(JoinConstraint::None)
                | JoinOperator::Left(JoinConstraint::None)
                | JoinOperator::LeftOuter(JoinConstraint::None)
                | JoinOperator::Right(JoinConstraint::None)
                | JoinOperator::RightOuter(JoinConstraint::None)
                | JoinOperator::FullOuter(JoinConstraint::None)
        )
    });
    none_present(&[(no_syntax("JOIN without ON or USING"), without)])
}

fn none_present(unread: &[(UnreadClause, bool)]) -> ControlFlow<FrontendError> {
    match unread.iter().find(|(_, present)| *present) {
        None => ControlFlow::Continue(()),
        Some(((name, "42601"), _)) => ControlFlow::Break(refused(
            "42601",
            format!("syntax error at or near \"{name}\""),
        )),
        Some(((name, code), _)) => {
            ControlFlow::Break(refused(code, format!("{name} is not supported")))
        }
    }
}

fn unread_in_query(query: &SqlQuery) -> [(UnreadClause, bool); 6] {
    let SqlQuery {
        with: _,
        body: _,
        order_by,
        limit_clause: _,
        fetch: _,
        locks,
        for_clause,
        settings,
        format_clause,
        pipe_operators,
    } = query;
    let filled = order_by.as_ref().is_some_and(|order_by| {
        order_by.interpolate.is_some()
            || matches!(&order_by.kind, OrderByKind::Expressions(keys)
                if keys.iter().any(|key| key.with_fill.is_some()))
    });
    [
        (
            unsupported_clause("FOR UPDATE or FOR SHARE"),
            !locks.is_empty(),
        ),
        (no_syntax("FOR"), for_clause.is_some()),
        (no_syntax("SETTINGS"), settings.is_some()),
        (no_syntax("FORMAT"), format_clause.is_some()),
        (no_syntax("|>"), !pipe_operators.is_empty()),
        (no_syntax("WITH FILL"), filled),
    ]
}

fn unread_in_select(select: &SqlSelect) -> [(UnreadClause, bool); 12] {
    let SqlSelect {
        select_token: _,
        // A hint changes no answer.
        optimizer_hints: _,
        distinct: _,
        select_modifiers,
        top,
        top_before_distinct: _,
        projection: _,
        // `lower_select` declines these two: an engine behind it reads them.
        exclude: _,
        into,
        from: _,
        lateral_views,
        prewhere,
        selection: _,
        connect_by,
        group_by,
        cluster_by,
        distribute_by,
        sort_by,
        having: _,
        named_window: _,
        qualify,
        window_before_qualify: _,
        value_table_mode,
        // The order in which SELECT and FROM are written.
        flavor: _,
    } = select;
    let modified = matches!(group_by, GroupByExpr::Expressions(_, modifiers)
        if !modifiers.is_empty());
    [
        (unsupported_clause("SELECT INTO"), into.is_some()),
        (no_syntax("TOP"), top.is_some()),
        (no_syntax("QUALIFY"), qualify.is_some()),
        (no_syntax("a SELECT modifier"), select_modifiers.is_some()),
        (no_syntax("SELECT AS"), value_table_mode.is_some()),
        (no_syntax("LATERAL VIEW"), !lateral_views.is_empty()),
        (no_syntax("PREWHERE"), prewhere.is_some()),
        (no_syntax("CONNECT BY"), !connect_by.is_empty()),
        (no_syntax("CLUSTER BY"), !cluster_by.is_empty()),
        (no_syntax("DISTRIBUTE BY"), !distribute_by.is_empty()),
        (no_syntax("SORT BY"), !sort_by.is_empty()),
        (no_syntax("a GROUP BY modifier"), modified),
    ]
}

/// `* EXCEPT (…)` and its like change what the star lists.
fn star_is_read(options: &WildcardAdditionalOptions) -> Result<(), FrontendError> {
    let changed = *options != WildcardAdditionalOptions::default();
    if changed {
        return Err(FrontendError::Unsupported("an option of *".into()));
    }
    Ok(())
}

/// The query's LIMIT, in either spelling: `FETCH FIRST n ROWS ONLY` is `LIMIT n`.
fn row_limit(query: &SqlQuery) -> Result<Option<Cow<'_, LimitClause>>, FrontendError> {
    let Some(fetch) = &query.fetch else {
        return Ok(query.limit_clause.as_ref().map(Cow::Borrowed));
    };
    if fetch.with_ties || fetch.percent {
        let what = if fetch.percent {
            "PERCENT"
        } else {
            "WITH TIES"
        };
        return Err(refused(
            "0A000",
            format!("FETCH FIRST {what} is not supported"),
        ));
    }
    let (offset, limit_by) = match &query.limit_clause {
        None => (None, Vec::new()),
        Some(LimitClause::LimitOffset {
            limit: None,
            offset,
            limit_by,
        }) => (offset.clone(), limit_by.clone()),
        Some(_) => return Err(refused("42601", "multiple LIMIT clauses not allowed")),
    };
    // `FETCH FIRST ROW ONLY` is one row.
    let one = || SqlExpr::value(SqlValue::Number("1".into(), false));
    Ok(Some(Cow::Owned(LimitClause::LimitOffset {
        limit: Some(fetch.quantity.clone().unwrap_or_else(one)),
        offset,
        limit_by,
    })))
}

fn lower_set_expr(
    set: &SetExpr,
    catalog: &dyn CatalogLookup,
) -> Result<LogicalNode, FrontendError> {
    match set {
        SetExpr::Select(s) => Ok(lower_select(s, catalog)?.0),
        SetExpr::Query(q) => lower_query(q, catalog),
        SetExpr::Values(v) => lower_values(v),
        SetExpr::SetOperation {
            op,
            set_quantifier,
            left,
            right,
        } => {
            let mut l = lower_set_expr(left, catalog)?;
            let mut r = lower_set_expr(right, catalog)?;
            unify_columns(op, &mut l, &mut r)?;
            let all = matches!(set_quantifier, SetQuantifier::All);
            match op {
                SetOperator::Union => Ok(LogicalNode::Union {
                    inputs: vec![l, r],
                    all,
                }),
                SetOperator::Intersect => Ok(LogicalNode::SetOp {
                    op: SetOpKind::Intersect,
                    left: Box::new(l),
                    right: Box::new(r),
                    all,
                }),
                SetOperator::Except => Ok(LogicalNode::SetOp {
                    op: SetOpKind::Except,
                    left: Box::new(l),
                    right: Box::new(r),
                    all,
                }),
                other => Err(FrontendError::Unsupported(format!(
                    "set operator {:?}",
                    other
                ))),
            }
        }
        other => Err(FrontendError::Unsupported(format!(
            "set-expr {:?}",
            std::mem::discriminant(other)
        ))),
    }
}

/// The projections a set operation combines, below what sorts or limits them.
fn combined_outputs<'p>(plan: &'p mut LogicalNode, found: &mut Vec<Vec<&'p mut Expr>>) {
    match plan {
        LogicalNode::Union { inputs, .. } => {
            for input in inputs {
                combined_outputs(input, found);
            }
        }
        LogicalNode::SetOp { left, right, .. } => {
            combined_outputs(left, found);
            combined_outputs(right, found);
        }
        LogicalNode::Distinct { input }
        | LogicalNode::Sort { input, .. }
        | LogicalNode::Limit { input, .. } => combined_outputs(input, found),
        LogicalNode::Project { outputs, .. } => {
            found.push(outputs.iter_mut().map(|output| &mut output.expr).collect());
        }
        _ => {}
    }
}

/// Gives the UUID columns of a set operation one type: PostgreSQL resolves them
/// as the results of a CASE.
fn unify_columns(
    op: &SetOperator,
    left: &mut LogicalNode,
    right: &mut LogicalNode,
) -> Result<(), FrontendError> {
    let mut inputs = Vec::new();
    combined_outputs(left, &mut inputs);
    combined_outputs(right, &mut inputs);
    let mut inputs: Vec<_> = inputs.into_iter().map(Vec::into_iter).collect();
    loop {
        let column: Vec<_> = inputs.iter_mut().filter_map(Iterator::next).collect();
        if column.is_empty() {
            return Ok(());
        }
        if !column
            .iter()
            .any(|expr| expr.result_type() == ProximaType::Uuid)
        {
            continue;
        }
        let operands = column
            .iter()
            .map(|expr| Operand {
                expr: Expr::clone(expr),
                // A NULL or a text constant; one an inner set operation read
                // as a UUID has its type.
                untyped: matches!(expr, Expr::Literal { ty, .. } if *ty == ProximaType::String),
                text: false,
            })
            .collect();
        let unified = unify_results(&op.to_string(), operands)?;
        for (expr, of_one_type) in column.into_iter().zip(unified) {
            *expr = of_one_type;
        }
    }
}

fn lower_values(values: &sqlparser::ast::Values) -> Result<LogicalNode, FrontendError> {
    let mut rows: Vec<Vec<Expr>> = Vec::with_capacity(values.rows.len());
    // VALUES rows live in an empty-schema scope; expressions must
    // be self-contained (literal-only at MVP).
    let empty_scope = Scope::empty();
    let mut col_types: Vec<ProximaType> = Vec::new();
    for (i, row) in values.rows.iter().enumerate() {
        let mut lowered = Vec::with_capacity(row.len());
        for (j, e) in row.iter().enumerate() {
            let expr = lower_expr_sealed(e, &empty_scope)?;
            if i == 0 {
                col_types.push(expr.result_type());
            }
            lowered.push(expr);
            let _ = j;
        }
        rows.push(lowered);
    }
    let cols: Vec<ColumnInfo> = col_types
        .into_iter()
        .enumerate()
        .map(|(i, ty)| ColumnInfo {
            name: format!("column{}", i + 1),
            ty,
            nullable: true,
        })
        .collect();
    Ok(LogicalNode::Values {
        rows,
        output_schema: RelationalSchema::new(cols),
    })
}

// =========================================================================
// SELECT
// =========================================================================

fn lower_select(
    select: &SqlSelect,
    catalog: &dyn CatalogLookup,
) -> Result<(LogicalNode, SortSources), FrontendError> {
    if select.exclude.is_some() || !select.named_window.is_empty() {
        return Err(FrontendError::Unsupported("EXCLUDE or WINDOW".into()));
    }
    // 1) FROM (single, with explicit joins, or comma-separated). Empty FROM is
    //    unsupported.
    if select.from.is_empty() {
        return Err(FrontendError::Unsupported("SELECT without FROM".into()));
    }
    let (mut plan, scope) = lower_from(&select.from, select.selection.as_ref(), catalog)?;

    // 2) WHERE — lift uncorrelated IN / EXISTS / NOT EXISTS subqueries that appear
    //    as top-level AND-conjuncts into Semi/Anti joins; the remaining conjuncts
    //    become a Filter. A subquery that can't be lifted (correlated, NOT IN,
    //    multi-column, or nested under OR/NOT) stays in the filter predicate, where
    //    `lower_expr` rejects it — so the whole query falls through to the legacy
    //    path rather than silently mis-evaluating.
    if let Some(where_expr) = &select.selection {
        let mut filter_conjuncts: Vec<&SqlExpr> = Vec::new();
        for conj in flatten_sql_and(where_expr) {
            match lower_subquery_join_parts(conj, &scope, catalog)? {
                Some((kind, on, right)) => {
                    // Semi/Anti emit the LEFT schema only, so `scope` is unchanged.
                    plan = LogicalNode::Join {
                        left: Box::new(plan),
                        right: Box::new(right),
                        kind,
                        on,
                        strategy: JoinStrategy::Auto,
                    };
                }
                None => filter_conjuncts.push(conj),
            }
        }
        if let Some((first, rest)) = filter_conjuncts.split_first() {
            // Stage 2: a scalar subquery in a WHERE comparison (`a > (SELECT …)`)
            // is hoisted into a `LEFT JOIN ON TRUE` appended BELOW the Filter, so
            // the predicate references the post-join column. `base_width` is the
            // current plan width (Semi/Anti lifts above emit left-only, so it
            // equals the base relation width).
            let base_width = plan.output_schema().columns.len();
            let mut ctx = LoweringCtx::new(catalog, base_width);
            let mut predicate = lower_expr(first, &scope, &mut ctx)?;
            for conj in rest {
                predicate = Expr::bin(
                    BinaryOp::And,
                    predicate,
                    lower_expr(conj, &scope, &mut ctx)?,
                );
            }
            plan = ctx.join_hoisted(plan);
            plan = LogicalNode::Filter {
                input: Box::new(plan),
                predicate,
            };
        }
    }

    // 3) GROUP BY + aggregates (split projection into group_by
    //    and aggregates, leaving non-aggregate columns to be
    //    treated as group keys).
    let group_keys = match &select.group_by {
        GroupByExpr::All(_) => {
            return Err(FrontendError::Unsupported("GROUP BY ALL".into()));
        }
        GroupByExpr::Expressions(exprs, _) => exprs.clone(),
    };
    let has_group_by = !group_keys.is_empty();
    let has_aggregate_in_projection = select.projection.iter().any(projection_contains_aggregate);
    let has_having = select.having.is_some();
    let needs_aggregate = has_group_by || has_aggregate_in_projection || has_having;

    let sources: Vec<Option<usize>>;
    if needs_aggregate {
        // 4a) Group-by expressions become NamedExprs (their
        //     pre-aggregate ordinals are their position in the
        //     group_by Vec; the post-aggregate scope places them
        //     first, followed by aggregate slots).
        let group_by: Vec<NamedExpr> = group_keys
            .iter()
            .map(|g| -> Result<NamedExpr, FrontendError> {
                let g = grouped_item(g, &select.projection)?;
                let expr = lower_expr_sealed(g, &scope)?;
                let name = projection_alias_for_expr(g);
                Ok(NamedExpr {
                    name: name.unwrap_or_else(|| "group_key".into()),
                    expr,
                })
            })
            .collect::<Result<_, _>>()?;
        // 4b) Project + aggregate extraction.
        let (post_agg_outputs, mut aggregates) =
            lower_projection_with_aggregates(&select.projection, &scope, &group_by)?;
        // A slot of the aggregate past the group keys is no column of the FROM clause.
        sources = post_agg_outputs
            .iter()
            .map(|output| match &output.expr {
                Expr::Column(slot) => match group_by.get(slot.ordinal).map(|key| &key.expr) {
                    Some(Expr::Column(column)) => Some(column.ordinal),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        // 4c) HAVING.
        //   - Plain HAVING over group keys keeps the cheap `Aggregate.having` path.
        //   - A HAVING that references an AGGREGATE and/or a scalar SUBQUERY
        //     (TPC-H Q11: `having sum(x) > (select sum(x)*k from …)`) is lowered as
        //     a POST-AGGREGATE Filter: its aggregates are extracted INTO the
        //     Aggregate (`lower_having`), any scalar subquery is hoisted as a
        //     `LEFT JOIN ON TRUE` above it, and the predicate — over the combined
        //     [group keys | aggregates | hoisted] schema — becomes a Filter. The
        //     Project outputs are unaffected (they index the group-key + projection
        //     aggregate slots, which keep their ordinals).
        match &select.having {
            Some(expr) if expr_contains_aggregate(expr) || expr_contains_subquery(expr) => {
                let group_count = group_by.len();
                // Reserve the HAVING aggregate slots ahead of any hoisted scalar
                // column so their ordinals never collide.
                let base_width = group_count + aggregates.len() + count_aggregates(expr);
                let mut ctx = LoweringCtx::new(catalog, base_width);
                ctx.groups = Some(group_by.clone());
                let names = post_aggregate_scope(&group_by, &aggregates, &select.projection);
                let having_expr =
                    lower_having(expr, &scope, &names, &group_by, &mut aggregates, &mut ctx)?;
                plan = LogicalNode::Aggregate {
                    input: Box::new(plan),
                    group_by,
                    aggregates,
                    having: None,
                };
                plan = ctx.join_hoisted(plan);
                plan = LogicalNode::Filter {
                    input: Box::new(plan),
                    predicate: having_expr,
                };
            }
            Some(expr) => {
                let names = post_aggregate_scope(&group_by, &aggregates, &select.projection);
                let having = Some(lower_over_groups(expr, &scope, &names, &group_by)?);
                plan = LogicalNode::Aggregate {
                    input: Box::new(plan),
                    group_by,
                    aggregates,
                    having,
                };
            }
            None => {
                plan = LogicalNode::Aggregate {
                    input: Box::new(plan),
                    group_by,
                    aggregates,
                    having: None,
                };
            }
        }
        plan = LogicalNode::Project {
            input: Box::new(plan),
            outputs: post_agg_outputs,
        };
    } else {
        // Lower the projection through a hoisting context so a scalar subquery in
        // an output expression (e.g. `SELECT name, (SELECT max(t) FROM o) FROM u`)
        // is rewritten to a `LEFT JOIN ON TRUE` over an `AssertMaxOneRow`-guarded
        // subplan. `base_width` is the current plan width (which already includes
        // any scalar columns a WHERE subquery appended), so projection-hoisted
        // columns append after all existing columns and ordinals never shift.
        let base_width = plan.output_schema().columns.len();
        let mut ctx = LoweringCtx::new(catalog, base_width);
        let projection_items = lower_projection_items(&select.projection, &scope, &mut ctx)?;
        // Append each hoisted subquery as a LEFT JOIN onto the base plan, in
        // allocation order, BEFORE the Project — the projection's column refs
        // point at the post-join ordinals.
        plan = ctx.join_hoisted(plan);
        sources = projection_items
            .iter()
            .map(|output| match &output.expr {
                Expr::Column(column) => Some(column.ordinal),
                _ => None,
            })
            .collect();
        plan = LogicalNode::Project {
            input: Box::new(plan),
            outputs: projection_items,
        };
    }

    // 5) DISTINCT
    if let Some(distinct) = select.distinct.as_ref() {
        match distinct {
            Distinct::Distinct => {
                plan = LogicalNode::Distinct {
                    input: Box::new(plan),
                };
            }
            // `SELECT ALL` is the explicit spelling of the default: sqlparser
            // documents `Distinct::All` as "keep duplicate rows", and omission
            // is `None`, not `All`. So this adds NO node -- emitting a Distinct
            // would silently dedup a query that asked not to be, and declining
            // it would reject valid ANSI SQL.
            Distinct::All => {}
            Distinct::On(_) => {
                return Err(FrontendError::Unsupported("DISTINCT ON".into()));
            }
        }
    }

    let from = SortSources {
        from: scope,
        outputs: sources,
    };
    Ok((plan, from))
}

/// Flatten a WHERE expression into its top-level `AND` conjuncts (descending through
/// parenthesised `Nested` wrappers). Disjunctions / other operators are returned whole
/// — only conjuncts at the AND-top-level are individually liftable into Semi/Anti joins.
fn flatten_sql_and(expr: &SqlExpr) -> Vec<&SqlExpr> {
    fn rec<'a>(e: &'a SqlExpr, out: &mut Vec<&'a SqlExpr>) {
        match e {
            SqlExpr::BinaryOp {
                left,
                op: BinaryOperator::And,
                right,
            } => {
                rec(left, out);
                rec(right, out);
            }
            SqlExpr::Nested(inner) => rec(inner, out),
            other => out.push(other),
        }
    }
    let mut out = Vec::new();
    rec(expr, &mut out);
    out
}

/// A column reference split into an optional table/alias qualifier and the bare
/// column name (`n1.n_nationkey` → `(Some("n1"), "n_nationkey")`).
type ColIdent = (Option<String>, String);

/// Order comma-separated FROM entries so the left-deep CROSS chain has an
/// equi-join key at every level. Greedy connectivity walk over the equi-graph
/// derived from the WHERE clause: start from the first entry and always append
/// the lowest-index remaining entry that shares an equi-key with an
/// already-placed entry — so a FROM order that is already fully connected is
/// reproduced unchanged. Returns the identity order when there are fewer than
/// three entries, no WHERE clause, or a disconnected component remains (a
/// genuine cross product). Inner joins commute and column refs resolve by name;
/// [`lower_from`] keeps the written order for what `*` lists.
fn comma_join_order(scopes: &[&Scope], where_clause: Option<&SqlExpr>) -> Vec<usize> {
    let n = scopes.len();
    if n < 3 {
        return (0..n).collect();
    }
    let Some(where_expr) = where_clause else {
        return (0..n).collect();
    };
    let mut adj = vec![vec![false; n]; n];
    for conj in flatten_sql_and(where_expr) {
        if let Some((a, b)) = equi_column_pair(conj)
            && let (Some(i), Some(j)) = (entry_of_column(&a, scopes), entry_of_column(&b, scopes))
            && i != j
        {
            adj[i][j] = true;
            adj[j][i] = true;
        }
    }
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    placed[0] = true;
    order.push(0);
    while order.len() < n {
        // Lowest-index unplaced entry connected to any placed entry; if the
        // graph is disconnected, fall back to the lowest-index unplaced entry
        // (that component genuinely cross-joins — same as before).
        let next = (0..n)
            .find(|&j| !placed[j] && (0..n).any(|i| placed[i] && adj[i][j]))
            .or_else(|| (0..n).find(|&j| !placed[j]));
        let Some(pick) = next else {
            break;
        };
        placed[pick] = true;
        order.push(pick);
    }
    order
}

/// If `expr` is `col = col` between two column identifiers, return both parts.
fn equi_column_pair(expr: &SqlExpr) -> Option<(ColIdent, ColIdent)> {
    let SqlExpr::BinaryOp {
        left,
        op: BinaryOperator::Eq,
        right,
    } = expr
    else {
        return None;
    };
    Some((column_ident(left)?, column_ident(right)?))
}

/// A bare or qualified column identifier as `(table?, column)`; `None` for any
/// non-identifier expression (literals, arithmetic, function calls).
fn column_ident(expr: &SqlExpr) -> Option<ColIdent> {
    match expr {
        SqlExpr::Identifier(id) => Some((None, id.value.clone())),
        SqlExpr::CompoundIdentifier(parts) if parts.len() >= 2 => Some((
            Some(parts[parts.len() - 2].value.clone()),
            parts[parts.len() - 1].value.clone(),
        )),
        SqlExpr::Nested(inner) => column_ident(inner),
        _ => None,
    }
}

/// Which FROM entry (index into `scopes`) owns a column identifier — qualified
/// by table/alias match, unqualified by *unique* column-name ownership. `None`
/// when the column resolves to no entry or is ambiguous across entries (the
/// connectivity edge is simply dropped — conservative, never incorrect).
fn entry_of_column(ident: &ColIdent, scopes: &[&Scope]) -> Option<usize> {
    let (table, col) = ident;
    match table {
        Some(t) => scopes.iter().position(|s| {
            s.columns
                .iter()
                .any(|c| c.entry.as_ref().is_some_and(|e| e.text() == t) && &c.column.name == col)
        }),
        None => {
            let mut found = None;
            for (i, s) in scopes.iter().enumerate() {
                if s.columns.iter().any(|c| &c.column.name == col) {
                    if found.is_some() {
                        return None; // ambiguous across entries — drop the edge
                    }
                    found = Some(i);
                }
            }
            found
        }
    }
}

/// If `conj` is a liftable subquery predicate, lower it to the parts of a Semi/Anti
/// join `(kind, on, right_plan)` to wrap the current plan. Returns `Ok(None)` when
/// `conj` is not a liftable subquery (a normal predicate, or a subquery shape we
/// don't decorrelate); the caller then leaves it in the `Filter` predicate.
///
/// Two paths:
/// - **Uncorrelated** — `lower_query` builds the subquery's scope from its OWN `FROM`
///   only, so the subquery lowers in isolation. `expr IN (SELECT …)` (single- and
///   multi-column) → Semi/AntiNullAware with an equi ON; `EXISTS` → keyless Semi;
///   `NOT EXISTS` → keyless Anti.
/// - **Correlated** — when isolation lowering fails (the subquery references an outer
///   column), [`decorrelate_subquery`] lifts the correlation/outer predicate into the
///   join ON (evaluated over the combined outer++inner row) and keeps inner-local
///   predicates as the inner Filter. Correlated `EXISTS`/`NOT EXISTS` and single-column
///   `IN`/`NOT IN` are supported; any other shape declines to legacy.
fn lower_subquery_join_parts(
    conj: &SqlExpr,
    scope: &Scope,
    catalog: &dyn CatalogLookup,
) -> Result<Option<(JoinKind, Option<Expr>, LogicalNode)>, FrontendError> {
    match conj {
        SqlExpr::InSubquery {
            expr,
            subquery,
            negated,
        } => {
            // IN → Semi; NOT IN → AntiNullAware (NULL-correct via the executor's
            // three-valued ON evaluation).
            let kind = if *negated {
                JoinKind::AntiNullAware
            } else {
                JoinKind::Semi
            };
            // Lower the subquery in isolation; correlated/unsupported → fall through
            // to the correlated path below.
            let Some(sub) = lowered_alone(subquery, scope, catalog)? else {
                return lower_correlated_in(expr, subquery, kind, scope, catalog);
            };
            let sub_schema = sub.output_schema();
            // Outer operands: a row constructor `(a, b, …) [NOT] IN (…)` is a tuple;
            // a scalar `x [NOT] IN (…)` is a single operand. Their count must match the
            // subquery's column count, else decline (→ legacy).
            let outer_exprs: Vec<&SqlExpr> = match expr.as_ref() {
                SqlExpr::Tuple(items) => items.iter().collect(),
                single => vec![single],
            };
            if outer_exprs.len() != sub_schema.columns.len() {
                return Ok(None);
            }
            // Build the equi ON = AND over `outer_i = subcol_i`. Each subquery column
            // sits at `outer_width + i` in the combined left++right row (Scope::concat
            // offsets right ordinals by the left width).
            let base = scope.columns.len();
            let mut on: Option<Expr> = None;
            for (i, oexpr) in outer_exprs.iter().enumerate() {
                let outer = lower_expr_sealed(oexpr, scope)?;
                let sub_col = &sub_schema.columns[i];
                let sub_ref = ColumnRef {
                    name: sub_col.name.clone(),
                    ordinal: base + i,
                    ty: sub_col.ty.clone(),
                    nullable: sub_col.nullable,
                };
                let eq = binary(
                    BinaryOp::Eq,
                    Operand::new(oexpr, outer),
                    Operand::typed(Expr::column(sub_ref)),
                )?;
                on = Some(match on {
                    Some(prev) => Expr::bin(BinaryOp::And, prev, eq),
                    None => eq,
                });
            }
            Ok(Some((kind, on, sub)))
        }
        SqlExpr::Exists { subquery, negated } => {
            // EXISTS → Semi; NOT EXISTS → Anti.
            let kind = if *negated {
                JoinKind::Anti
            } else {
                JoinKind::Semi
            };
            // Uncorrelated: the subquery lowers in isolation; keyless Semi/Anti
            // (any matching inner row qualifies the outer row).
            if let Some(sub) = lowered_alone(subquery, scope, catalog)? {
                return Ok(Some((kind, None, sub)));
            }
            // Correlated: decorrelate — lift the correlation/outer predicate to the
            // join ON (evaluated over the combined outer++inner row), keep inner-local
            // predicates as the inner Filter. Unsupported shape → decline to legacy.
            match decorrelate_subquery(subquery, scope, catalog)? {
                Some(d)
                    if exists_list_is_scalar(subquery, &d.inner_scope.within(scope), catalog) =>
                {
                    Ok(Some((kind, Some(d.correlation), d.inner)))
                }
                _ => Ok(None),
            }
        }
        // Everything else is a normal predicate handled by the Filter.
        _ => Ok(None),
    }
}

/// A subquery lowered from its own FROM alone; `None` where that fails, as it does for
/// a correlated one. A refusal is the whole statement's, and so is a name that two
/// entries of the subquery have: the outer query is not asked for it.
fn lowered_alone(
    subquery: &SqlQuery,
    outer: &Scope,
    catalog: &dyn CatalogLookup,
) -> Result<Option<LogicalNode>, FrontendError> {
    match lower_query(subquery, catalog) {
        Ok(plan) => Ok(Some(plan)),
        Err(refusal @ FrontendError::Refused { .. }) => Err(refusal),
        Err(_) => match wrong_inner_name(subquery, outer, catalog) {
            Some(refusal) => Err(refusal),
            None => Ok(None),
        },
    }
}

/// The refusal of a reference in the subquery's select list or WHERE that two entries
/// have, or whose qualifier is an entry here without that column: this entry hides the
/// outer ones of its name. Nothing is said of another name that is missing: a query
/// further out may have it.
fn wrong_inner_name(
    subquery: &SqlQuery,
    outer: &Scope,
    catalog: &dyn CatalogLookup,
) -> Option<FrontendError> {
    let SetExpr::Select(select) = subquery.body.as_ref() else {
        return None;
    };
    if subquery.with.is_some() {
        return None;
    }
    let (_, inner) = lower_from(&select.from, None, catalog).ok()?;
    let scope = inner.within(outer);
    let listed = select.projection.iter().filter_map(|item| match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => Some(expr),
        _ => None,
    });
    listed
        .chain(&select.selection)
        .flat_map(|expr| OwnNames::of(expr).references)
        .find_map(|reference| match lower_expr_sealed(&reference, &scope) {
            Err(FrontendError::AmbiguousColumn(name)) => Some(refused(
                "42702",
                format!("column reference \"{name}\" is ambiguous"),
            )),
            Err(table @ FrontendError::AmbiguousTable(_)) => {
                Some(refused("42P09", table.to_string()))
            }
            Err(FrontendError::ColumnNotFound(name))
                if matches!(reference, SqlExpr::CompoundIdentifier(_)) =>
            {
                Some(refused("42703", format!("column {name} does not exist")))
            }
            _ => None,
        })
}

/// A correlated subquery rewritten for a Semi/Anti join: the inner relation
/// (Scan + inner-local Filter) and the correlation predicate lifted to the join
/// `ON` (resolved over the COMBINED `outer ++ inner` row).
struct DecorrelatedSubquery {
    /// Inner relation with any inner-local WHERE predicates applied. Its rows are
    /// the subquery table's full columns (no projection — Semi/Anti emit the left
    /// side only, and `lower_correlated_in` resolves the IN column by ordinal).
    inner: LogicalNode,
    /// Inner table scope (ordinals 0..inner_width, standalone).
    inner_scope: Scope,
    /// Correlation predicate over the combined `outer ++ inner` row (outer columns
    /// at `0..outer_width`, inner columns at `outer_width..`).
    correlation: Expr,
}

/// Attempt to decorrelate a simple correlated subquery against `outer_scope`.
/// Returns `Ok(None)` when the subquery isn't a shape we can safely decorrelate
/// (the caller declines to the legacy path).
///
/// Supported shape: `SELECT … FROM <one table> WHERE <AND-conjuncts>` with NO
/// joins / GROUP BY / HAVING / DISTINCT / set-op / ORDER BY / LIMIT, where at
/// least one WHERE conjunct references an outer column (the correlation) and
/// every conjunct resolves against either the inner table alone (→ inner Filter)
/// or the combined outer+inner scope (→ join ON). Correlation under OR, or an
/// unresolvable conjunct, declines.
fn decorrelate_subquery(
    subquery: &SqlQuery,
    outer_scope: &Scope,
    catalog: &dyn CatalogLookup,
) -> Result<Option<DecorrelatedSubquery>, FrontendError> {
    // Reject query-level decoration we can't reason about under decorrelation.
    if subquery.with.is_some() || subquery.order_by.is_some() || row_limit(subquery)?.is_some() {
        return Ok(None);
    }
    let SetExpr::Select(select) = subquery.body.as_ref() else {
        return Ok(None);
    };
    // A single base table, no grouping/having/distinct, and a WHERE to split.
    if select.from.len() != 1 || !select.from[0].joins.is_empty() {
        return Ok(None);
    }
    let has_group_by = match &select.group_by {
        GroupByExpr::All(_) => true,
        GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
    };
    if has_group_by || select.having.is_some() || select.distinct.is_some() {
        return Ok(None);
    }
    let Some(where_expr) = &select.selection else {
        return Ok(None);
    };
    let (inner_plan, inner_scope) = lower_table_factor(&select.from[0].relation, catalog)?;
    let combined = inner_scope.within(outer_scope);

    // Split the WHERE conjuncts: those that resolve against the inner table alone
    // stay as the inner Filter; those that need the outer scope are correlation
    // predicates lifted to the join ON. An unresolvable conjunct declines.
    let mut inner_local: Option<Expr> = None;
    let mut correlation: Option<Expr> = None;
    for conj in flatten_sql_and(where_expr) {
        if let Ok(local) = lower_expr_sealed(conj, &inner_scope) {
            inner_local = Some(match inner_local {
                Some(prev) => Expr::bin(BinaryOp::And, prev, local),
                None => local,
            });
        } else if let Ok(corr) = lower_expr_sealed(conj, &combined) {
            correlation = Some(match correlation {
                Some(prev) => Expr::bin(BinaryOp::And, prev, corr),
                None => corr,
            });
        } else {
            // References neither resolvable inner nor combined columns (or is
            // ambiguous across them) → don't risk a wrong rewrite.
            return Ok(None);
        }
    }
    // No correlation conjunct → not actually correlated (and `lower_query` already
    // failed for some other reason) → decline.
    let Some(correlation) = correlation else {
        return Ok(None);
    };
    let inner = match inner_local {
        Some(predicate) => LogicalNode::Filter {
            input: Box::new(inner_plan),
            predicate,
        },
        None => inner_plan,
    };
    Ok(Some(DecorrelatedSubquery {
        inner,
        inner_scope,
        correlation,
    }))
}

/// Whether the select list of a correlated EXISTS, which the join leaves out, can be lowered
/// over `scope` with one value for each row. An aggregate gives the subquery one row whatever
/// it matches, which is no join; the lowering takes a function it does not know for a scalar
/// one, and an engine behind it may have an aggregate of that name.
fn exists_list_is_scalar(subquery: &SqlQuery, scope: &Scope, catalog: &dyn CatalogLookup) -> bool {
    let SetExpr::Select(select) = subquery.body.as_ref() else {
        return false;
    };
    select.projection.iter().all(|item| match item {
        // `SELECT b FROM b` names the row.
        SelectItem::UnnamedExpr(SqlExpr::Identifier(name))
            if scope.columns.iter().any(|c| c.is_of(name)) =>
        {
            true
        }
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
            let mut ctx = LoweringCtx::new(catalog, scope.columns.len());
            lower_expr(expr, scope, &mut ctx)
                .is_ok_and(|lowered| lowered.unknown_function(&is_scalar_function).is_none())
        }
        SelectItem::Wildcard(_) => true,
        SelectItem::QualifiedWildcard(SelectItemQualifiedWildcardKind::ObjectName(entry), _) => {
            scope.starred(entry).is_ok()
        }
        _ => false,
    })
}

/// What an expression names itself, a subquery in it aside.
#[derive(Default)]
struct OwnNames {
    references: Vec<SqlExpr>,
    /// How many subqueries the visit is inside of.
    depth: usize,
}

impl OwnNames {
    fn of(expr: &SqlExpr) -> Self {
        let mut names = Self::default();
        let _ = expr.visit(&mut names);
        names
    }
}

impl Visitor for OwnNames {
    type Break = ();

    fn pre_visit_query(&mut self, _: &SqlQuery) -> ControlFlow<()> {
        self.depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _: &SqlQuery) -> ControlFlow<()> {
        self.depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &SqlExpr) -> ControlFlow<()> {
        match expr {
            _ if self.depth > 0 => {}
            SqlExpr::Identifier(_) | SqlExpr::CompoundIdentifier(_) => {
                self.references.push(expr.clone());
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }
}

/// Lower a correlated `expr [NOT] IN (SELECT col FROM … WHERE <correlation>)` to a
/// Semi/AntiNullAware join. The subquery must project exactly one plain column and
/// the outer operand must be scalar (not a row constructor); otherwise decline.
fn lower_correlated_in(
    expr: &SqlExpr,
    subquery: &SqlQuery,
    kind: JoinKind,
    outer_scope: &Scope,
    catalog: &dyn CatalogLookup,
) -> Result<Option<(JoinKind, Option<Expr>, LogicalNode)>, FrontendError> {
    // Correlated multi-column IN is out of scope for MVP.
    if matches!(expr, SqlExpr::Tuple(_)) {
        return Ok(None);
    }
    let Some(d) = decorrelate_subquery(subquery, outer_scope, catalog)? else {
        return Ok(None);
    };
    // The subquery must project exactly one plain column; resolve it against the
    // inner scope, then offset into the combined row.
    let Some(in_col) = single_projected_column(subquery, &d.inner_scope)? else {
        return Ok(None);
    };
    let combined_in_col = ColumnRef {
        ordinal: outer_scope.columns.len() + in_col.ordinal,
        ..in_col
    };
    let outer = lower_expr_sealed(expr, outer_scope)?;
    let in_eq = binary(
        BinaryOp::Eq,
        Operand::new(expr, outer),
        Operand::typed(Expr::column(combined_in_col)),
    )?;
    // ON = correlation AND (outer = inner_col).
    let on = Expr::bin(BinaryOp::And, d.correlation, in_eq);
    Ok(Some((kind, Some(on), d.inner)))
}

/// If a subquery's SELECT list is exactly one plain column reference, resolve it
/// against `inner_scope` and return its `ColumnRef`. Returns `Ok(None)` for any
/// other projection shape (wildcard, expression, multiple items, aggregate).
fn single_projected_column(
    subquery: &SqlQuery,
    inner_scope: &Scope,
) -> Result<Option<ColumnRef>, FrontendError> {
    let SetExpr::Select(select) = subquery.body.as_ref() else {
        return Ok(None);
    };
    let [item] = select.projection.as_slice() else {
        return Ok(None);
    };
    let col_expr = match item {
        SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
        _ => return Ok(None),
    };
    match col_expr {
        SqlExpr::Identifier(_) | SqlExpr::CompoundIdentifier(_) => Ok(Some(
            lower_expr_sealed(col_expr, inner_scope).and_then(|e| match e {
                Expr::Column(c) => Ok(c),
                _ => Err(FrontendError::Unsupported(
                    "non-column IN projection".into(),
                )),
            })?,
        )),
        _ => Ok(None),
    }
}

fn projection_contains_aggregate(item: &SelectItem) -> bool {
    match item {
        SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
            expr_contains_aggregate(e)
        }
        _ => false,
    }
}

fn expr_contains_aggregate(e: &SqlExpr) -> bool {
    match e {
        SqlExpr::Function(f) => is_aggregate_call(f),
        SqlExpr::BinaryOp { left, right, .. } => {
            expr_contains_aggregate(left) || expr_contains_aggregate(right)
        }
        SqlExpr::UnaryOp { expr, .. } => expr_contains_aggregate(expr),
        SqlExpr::IsNull(e)
        | SqlExpr::IsNotNull(e)
        | SqlExpr::Nested(e)
        | SqlExpr::IsTrue(e)
        | SqlExpr::IsFalse(e)
        | SqlExpr::IsNotTrue(e)
        | SqlExpr::IsNotFalse(e) => expr_contains_aggregate(e),
        _ => false,
    }
}

fn is_scalar_function(name: &str) -> bool {
    proximadb_functions::builtins()
        .lookup_scalar(name)
        .is_some()
}

/// Whether the call gives one value for a group. `sum(x) OVER (…)` gives one for a row.
fn is_aggregate_call(call: &sqlparser::ast::Function) -> bool {
    call.over.is_none() && is_aggregate_function_name(&call.name)
}

fn is_aggregate_function_name(name: &ObjectName) -> bool {
    let n = name.to_string().to_uppercase();
    // Recognize the statistical aggregates so native lowering can decline them.
    // Treating one as a scalar in a grouped projection binds its argument to
    // a pre-aggregate ordinal, which can point at an unrelated result column.
    matches!(
        n.as_str(),
        "COUNT"
            | "SUM"
            | "AVG"
            | "MIN"
            | "MAX"
            | "STDDEV"
            | "STDDEV_POP"
            | "STDDEV_SAMP"
            | "VARIANCE"
            | "VAR_POP"
            | "VAR_SAMP"
    ) || proximadb_functions::builtins()
        .lookup_aggregate(&n)
        .is_some()
}

fn projection_alias_for_expr(e: &SqlExpr) -> Option<String> {
    match e {
        SqlExpr::Identifier(id) => Some(id.value.clone()),
        SqlExpr::CompoundIdentifier(parts) => parts.last().map(|i| i.value.clone()),
        _ => None,
    }
}

// =========================================================================
// FROM clause + joins
// =========================================================================

/// Lower a FROM clause (one entry, explicit joins, or comma-separated) into a
/// plan + combined scope. Comma-separated FROM is an implicit cross join:
/// `FROM a, b, c` becomes a left-deep chain of CROSS joins, with the equality
/// predicates in WHERE acting as the join conditions (the optimizer rewrites
/// Cross+Filter into hash joins). This is the classic ANSI/TPC-H join spelling.
///
/// Lower every top-level entry once, then ORDER the comma entries by equi-join
/// connectivity (`comma_join_order`, using `where_clause`) before building the
/// chain: a FROM-order accident (a pair with no direct equi-key placed adjacent —
/// e.g. `part, supplier`, joined only transitively through `lineitem` in TPC-H
/// Q9) would otherwise leave a raw cross product that the native route declines.
/// Comma/inner joins commute and column refs resolve by name against the
/// reordered scope, so this preserves semantics; it is a no-op when the FROM
/// order is already fully connected or when connectivity can't be resolved.
///
/// Shared by `lower_select` and the correlated-scalar-subquery decorrelator
/// (TD-REL-LOWER-5), so a correlated subquery may have a multi-table body.
/// `from` must be non-empty (callers check).
fn lower_from(
    from: &[sqlparser::ast::TableWithJoins],
    where_clause: Option<&SqlExpr>,
    catalog: &dyn CatalogLookup,
) -> Result<(LogicalNode, Scope), FrontendError> {
    let lowered = from
        .iter()
        .map(|twj| lower_table_with_joins(twj, catalog))
        .collect::<Result<Vec<_>, _>>()?;
    let order = comma_join_order(
        &lowered.iter().map(|(_, s)| s).collect::<Vec<_>>(),
        where_clause,
    );
    let mut lowered: Vec<Option<(LogicalNode, Scope)>> = lowered.into_iter().map(Some).collect();
    let mut order_iter = order.into_iter();
    let first = order_iter.next().ok_or_else(|| {
        FrontendError::Unsupported("SELECT requires a non-empty FROM clause".into())
    })?;
    let (mut plan, mut scope) = lowered
        .get_mut(first)
        .and_then(Option::take)
        .ok_or_else(|| {
            FrontendError::Unsupported("internal: duplicate or out-of-range FROM index".into())
        })?;
    // What `*` lists is in the order the entries are written in; the ordinals say
    // where the chain has each column.
    let mut written = vec![(first, scope.columns.len())];
    for idx in order_iter {
        let (right, right_scope) =
            lowered.get_mut(idx).and_then(Option::take).ok_or_else(|| {
                FrontendError::Unsupported("internal: duplicate or out-of-range FROM index".into())
            })?;
        scope = scope.concat(&right_scope);
        written.push((idx, right_scope.columns.len()));
        plan = LogicalNode::Join {
            left: Box::new(plan),
            right: Box::new(right),
            kind: JoinKind::Cross,
            on: None,
            strategy: JoinStrategy::Auto,
        };
    }
    let mut columns = scope.columns.into_iter();
    let mut entries: Vec<(usize, Vec<ScopeColumn>)> = written
        .into_iter()
        .map(|(idx, width)| (idx, columns.by_ref().take(width).collect()))
        .collect();
    entries.sort_by_key(|(idx, _)| *idx);
    let columns = entries.into_iter().flat_map(|(_, entry)| entry).collect();
    Ok((
        plan,
        Scope {
            columns,
            outer: None,
        },
    ))
}

fn lower_table_with_joins(
    twj: &sqlparser::ast::TableWithJoins,
    catalog: &dyn CatalogLookup,
) -> Result<(LogicalNode, Scope), FrontendError> {
    let (mut plan, mut scope) = lower_table_factor(&twj.relation, catalog)?;
    for j in &twj.joins {
        let (right, right_scope) = lower_table_factor(&j.relation, catalog)?;
        let kind = match &j.join_operator {
            // The `OUTER` keyword is optional SQL noise: sqlparser parses bare
            // `JOIN`/`LEFT JOIN`/`RIGHT JOIN` as `Join`/`Left`/`Right`, distinct
            // from the `INNER`/`LEFT OUTER`/`RIGHT OUTER` spellings — both map to
            // the same `JoinKind`. (`FULL JOIN` is folded into `FullOuter`.)
            JoinOperator::Inner(_) | JoinOperator::Join(_) => JoinKind::Inner,
            JoinOperator::LeftOuter(_) | JoinOperator::Left(_) => JoinKind::Left,
            JoinOperator::RightOuter(_) | JoinOperator::Right(_) => JoinKind::Right,
            JoinOperator::FullOuter(_) => JoinKind::Full,
            JoinOperator::CrossJoin(_) => JoinKind::Cross,
            other => {
                return Err(FrontendError::Unsupported(format!(
                    "join operator {:?}",
                    std::mem::discriminant(other)
                )));
            }
        };
        // Merge scopes: the combined relation has columns from
        // left followed by columns from right.
        let width = scope.columns.len();
        let mut combined = scope.concat(&right_scope);
        let (left_side, right_side) = combined.columns.split_at_mut(width);
        for (side, optional) in [
            (left_side, matches!(kind, JoinKind::Right | JoinKind::Full)),
            (right_side, matches!(kind, JoinKind::Left | JoinKind::Full)),
        ] {
            side.iter_mut()
                .for_each(|column| column.optional |= optional);
        }
        let mut merged = None;
        let on = match &j.join_operator {
            JoinOperator::Inner(c)
            | JoinOperator::Join(c)
            | JoinOperator::LeftOuter(c)
            | JoinOperator::Left(c)
            | JoinOperator::RightOuter(c)
            | JoinOperator::Right(c)
            | JoinOperator::FullOuter(c) => match c {
                JoinConstraint::On(expr) => Some(lower_expr_sealed(expr, &combined)?),
                JoinConstraint::Using(_) | JoinConstraint::Natural => {
                    let pairs = merged_pairs(c, &scope, &right_scope)?;
                    let on = equal_pairs(&pairs)?;
                    merged = Some(pairs);
                    on
                }
                JoinConstraint::None => None,
            },
            JoinOperator::CrossJoin(_) => None,
            _ => None,
        };
        // A NATURAL join of tables that share no name has no condition.
        let kind = match (&merged, &on) {
            (Some(_), None) if kind == JoinKind::Inner => JoinKind::Cross,
            (Some(_), None) => {
                return Err(FrontendError::Unsupported(
                    "NATURAL outer join of tables without a common column".into(),
                ));
            }
            _ => kind,
        };
        plan = LogicalNode::Join {
            left: Box::new(plan),
            right: Box::new(right),
            kind,
            on,
            strategy: JoinStrategy::Auto,
        };
        scope = combined;
        if let Some(pairs) = merged {
            (plan, scope) = merge_columns(plan, scope, kind, &pairs);
        }
    }
    Ok((plan, scope))
}

/// The columns that a `USING` or a `NATURAL` join makes one, as a pair of each side's: the
/// right one at its place in the joined row.
fn merged_pairs(
    constraint: &JoinConstraint,
    left: &Scope,
    right: &Scope,
) -> Result<Vec<(ColumnRef, ColumnRef)>, FrontendError> {
    // `K` and `k`, or two `K` of which one had quotes, may be one column to PostgreSQL or two.
    let in_doubt = |l: &&ScopeColumn| {
        let lower = l.column.name.to_lowercase();
        right.visible().any(|r| {
            let same = r.column.name == l.column.name;
            let known = l.case_known && r.case_known || l.column.name == lower;
            r.column.name.to_lowercase() == lower && !(same && known)
        })
    };
    if matches!(constraint, JoinConstraint::Natural)
        && let Some(column) = left.visible().find(in_doubt)
    {
        return Err(refused(
            "0A000",
            format!(
                "NATURAL JOIN over column \"{}\", whose case is not known on both sides, is not \
                 supported; write the condition with ON",
                column.column.name
            ),
        ));
    }
    let names: Vec<Ident> = match constraint {
        JoinConstraint::Using(names) => names
            .iter()
            .map(|name| match name.0.as_slice() {
                [part] => part.as_ident().cloned(),
                _ => None,
            })
            .collect::<Option<_>>()
            .ok_or_else(|| FrontendError::Unsupported("a qualified name in USING".into()))?,
        _ => left
            .visible()
            .filter(|l| right.visible().any(|r| r.column.name == l.column.name))
            .map(|l| Ident::with_quote('"', l.column.name.clone()))
            .collect(),
    };
    let mut pairs: Vec<(ColumnRef, ColumnRef)> = Vec::with_capacity(names.len());
    for name in names {
        let quoted = name.quote_style.is_some();
        // Each side is known whole here, so a name that it lacks is the statement's fault.
        let of = |side: &Scope, which: &str| {
            side.resolve_unqualified(&name.value, quoted)
                .map_err(|error| match error {
                    FrontendError::ColumnNotFound(name) => refused(
                        "42703",
                        format!(
                            "column \"{name}\" specified in USING clause does not exist in \
                             {which} table"
                        ),
                    ),
                    FrontendError::AmbiguousColumn(name) => refused(
                        "42702",
                        format!(
                            "common column name \"{name}\" appears more than once in {which} table"
                        ),
                    ),
                    other => other,
                })
        };
        let l = of(left, "left")?;
        let mut r = of(right, "right")?;
        r.ordinal += left.columns.len();
        if pairs.iter().any(|(other, _)| other.ordinal == l.ordinal) {
            return Err(refused(
                "42701",
                format!(
                    "column name \"{}\" appears more than once in USING clause",
                    name.value
                ),
            ));
        }
        if merged_type(&l.ty, &r.ty).is_none() {
            return Err(FrontendError::Unsupported(format!(
                "USING over column {} of two types",
                name.value
            )));
        }
        pairs.push((l, r));
    }
    Ok(pairs)
}

/// The type of a column made of an `l` and an `r`: the wider of two integers; of other types
/// that differ, none is read yet.
fn merged_type(l: &ProximaType, r: &ProximaType) -> Option<ProximaType> {
    let width = |ty: &ProximaType| match ty {
        ProximaType::Int16 => Some(2),
        ProximaType::Int32 => Some(4),
        ProximaType::Int64 => Some(8),
        _ => None,
    };
    if l == r {
        return Some(l.clone());
    }
    let wider = if width(l)? < width(r)? { r } else { l };
    Some(wider.clone())
}

/// `l = r` for every pair.
fn equal_pairs(pairs: &[(ColumnRef, ColumnRef)]) -> Result<Option<Expr>, FrontendError> {
    let mut on = None;
    for (l, r) in pairs {
        let side = |column: &ColumnRef| Operand::typed(Expr::column(column.clone()));
        let equal = binary(BinaryOp::Eq, side(l), side(r))?;
        on = Some(match on {
            None => equal,
            Some(others) => binary(BinaryOp::And, Operand::typed(others), Operand::typed(equal))?,
        });
    }
    Ok(on)
}

/// The join's row as SQL gives it: each merged column once and first, then the others of
/// the left and of the right side. A merged column has the value of the side that has a row.
/// The two it was made of come last, where only the name of their table reaches them.
fn merge_columns(
    join: LogicalNode,
    joined: Scope,
    kind: JoinKind,
    pairs: &[(ColumnRef, ColumnRef)],
) -> (LogicalNode, Scope) {
    let mut outputs = Vec::with_capacity(joined.columns.len() + pairs.len());
    let mut columns = Vec::with_capacity(outputs.capacity());
    // The ordinal of the column that each merged one is, where it is no other value.
    let mut sources = Vec::with_capacity(pairs.len());
    for (l, r) in pairs {
        let ty = merged_type(&l.ty, &r.ty).unwrap_or_else(|| l.ty.clone());
        let value = |side: &ColumnRef| cast_to(Expr::column(side.clone()), ty.clone(), None);
        let side = match kind {
            JoinKind::Full => None,
            JoinKind::Right => Some(r),
            // Either side has the value: the one that needs no cast.
            JoinKind::Inner if l.ty != ty => Some(r),
            _ => Some(l),
        };
        let (value, nullable) = match side {
            Some(side) => (value(side), side.nullable),
            None => (Expr::Coalesce(vec![value(l), value(r)]), true),
        };
        sources.push(side.filter(|side| side.ty == ty).map(|side| side.ordinal));
        columns.push(ScopeColumn {
            entry: None,
            optional: false,
            column: ColumnInfo::new(l.name.clone(), ty.clone(), nullable),
            ordinal: columns.len(),
            qualified_only: false,
            schema: None,
            case_known: joined
                .columns
                .iter()
                .filter(|column| column.ordinal == l.ordinal || column.ordinal == r.ordinal)
                .all(|column| column.case_known),
        });
        outputs.push(NamedExpr {
            name: l.name.clone(),
            expr: value,
        });
    }
    let is_merged = |column: &ScopeColumn| {
        pairs
            .iter()
            .any(|(l, r)| column.ordinal == l.ordinal || column.ordinal == r.ordinal)
    };
    let (hidden, shown): (Vec<_>, Vec<_>) = joined
        .columns
        .into_iter()
        .partition(|column| column.qualified_only || is_merged(column));
    // Each column's place in the joined row and in this one.
    let mut moved: Vec<(usize, usize)> = Vec::with_capacity(outputs.capacity());
    let shown = shown.into_iter().map(|column| (column, false));
    for (mut column, hide) in shown.chain(hidden.into_iter().map(|column| (column, true))) {
        outputs.push(NamedExpr {
            name: column.column.name.clone(),
            expr: Expr::column(column.column_ref()),
        });
        // The side that a merged column is has its place, as `GROUP BY` asks; and what an
        // earlier join made one column stays one.
        let before = column.ordinal;
        let same = sources.iter().position(|source| *source == Some(before));
        let listed = || moved.iter().find(|(from, _)| *from == before);
        column.ordinal = same
            .or_else(|| listed().map(|(_, to)| *to))
            .unwrap_or(columns.len());
        moved.push((before, column.ordinal));
        column.qualified_only = hide;
        columns.push(column);
    }
    let plan = LogicalNode::Project {
        input: Box::new(join),
        outputs,
    };
    (
        plan,
        Scope {
            columns,
            outer: None,
        },
    )
}

/// A table's name as [`CatalogLookup::lookup_table`] reads it, and without its quotes.
fn table_text(name: &ObjectName) -> Result<String, FrontendError> {
    let idents: Option<Vec<_>> = name.0.iter().map(|part| part.as_ident()).collect();
    let idents = idents.ok_or_else(|| FrontendError::Unsupported(format!("table name {name}")))?;
    let quoted = |ident: &&sqlparser::ast::Ident| match ident.quote_style {
        Some(_) => format!("\"{}\"", ident.value.replace('"', "\"\"")),
        None => ident.value.clone(),
    };
    let text: Vec<_> = idents.iter().map(quoted).collect();
    Ok(text.join("."))
}

fn lower_table_factor(
    tf: &TableFactor,
    catalog: &dyn CatalogLookup,
) -> Result<(LogicalNode, Scope), FrontendError> {
    match tf {
        // A table-valued function `FROM name(args)` (a cross-modal source such as
        // vector_search / timeseries_range / graph_traverse) is not a catalog table.
        // Decline it cleanly so the pgwire path falls back to DataFusion's SQL planner
        // (where the UDTF is registered) instead of mis-lowering it as a bare scan with
        // its args dropped.
        TableFactor::Table { args: Some(_), .. } => {
            Err(FrontendError::Unsupported("table-valued function".into()))
        }
        TableFactor::Table {
            name,
            alias,
            args: None,
            ..
        } => {
            let table_name = table_text(name)?;
            let schema = catalog
                .lookup_table(&table_name)
                .ok_or_else(|| FrontendError::TableNotFound(table_name.clone()))?;
            // Scope names carry no quote characters: qualified column references
            // compare against the bare identifier value.
            let (exposed_schema, scope_name) = exposed_name(tf)
                .ok_or_else(|| FrontendError::Unsupported(format!("table name {name}")))?;
            let plan = LogicalNode::Scan {
                table: TableId::new(table_name),
                // The plan IR owns its schema; one clone at plan-build time
                // (the trait's Arc already saved the per-lookup deep clone).
                table_schema: (*schema).clone(),
                projected_columns: None,
                predicate: None,
            };
            let (plan, scope) = exposed_as(plan, &scope_name, alias.as_ref())?;
            let renamed = alias
                .as_ref()
                .is_some_and(|alias| !alias.columns.is_empty());
            Ok((plan, scope.of_table(exposed_schema, renamed)))
        }
        TableFactor::Derived {
            lateral,
            subquery,
            alias,
            sample: _,
        } => {
            if *lateral {
                return Err(FrontendError::Unsupported("LATERAL".into()));
            }
            let inner = lower_query(subquery, catalog)?;
            let scope_name = alias
                .as_ref()
                .map_or_else(|| Ident::new("subquery"), |alias| alias.name.clone());
            exposed_as(inner, &scope_name, alias.as_ref())
        }
        other => Err(FrontendError::Unsupported(format!(
            "table factor {:?}",
            std::mem::discriminant(other)
        ))),
    }
}

/// A FROM entry under its name, with the column names that its alias gives, by
/// position: `AS x(n, id)` names the first two columns and leaves the others.
fn exposed_as(
    input: LogicalNode,
    exposed: &Ident,
    alias: Option<&TableAlias>,
) -> Result<(LogicalNode, Scope), FrontendError> {
    let name = exposed.value.as_str();
    let schema = input.output_schema();
    let given = alias.map_or(&[][..], |alias| alias.columns.as_slice());
    if alias.is_some_and(|alias| alias.at.is_some())
        || given.iter().any(|column| column.data_type.is_some())
    {
        return Err(FrontendError::Unsupported(format!("alias of {name}")));
    }
    if given.is_empty() {
        let scope = Scope::from_table(EntryName::Written(exposed.clone()), &schema);
        return Ok((input, scope));
    }
    if given.len() > schema.columns.len() {
        return Err(refused(
            "42P10",
            format!(
                "table \"{name}\" has {} columns available but {} columns specified",
                schema.columns.len(),
                given.len()
            ),
        ));
    }
    let outputs = schema
        .columns
        .iter()
        .enumerate()
        .map(|(ordinal, column)| NamedExpr {
            name: given
                .get(ordinal)
                .map_or_else(|| column.name.clone(), |given| given.name.value.clone()),
            expr: Expr::column(ColumnRef {
                name: column.name.clone(),
                ordinal,
                ty: column.ty.clone(),
                nullable: column.nullable,
            }),
        })
        .collect();
    let plan = LogicalNode::Project {
        input: Box::new(input),
        outputs,
    };
    let scope = Scope::from_table(EntryName::Written(exposed.clone()), &plan.output_schema());
    Ok((plan, scope))
}

// =========================================================================
// Projection lowering
// =========================================================================

fn lower_projection_items(
    items: &[SelectItem],
    scope: &Scope,
    ctx: &mut LoweringCtx,
) -> Result<Vec<NamedExpr>, FrontendError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            SelectItem::UnnamedExpr(e) => {
                let expr = lower_expr(e, scope, ctx)?;
                let name =
                    projection_alias_for_expr(e).unwrap_or_else(|| auto_column_name(out.len()));
                out.push(NamedExpr { name, expr });
            }
            SelectItem::ExprWithAlias { expr, alias } => {
                let e = lower_expr(expr, scope, ctx)?;
                out.push(NamedExpr {
                    name: alias.value.clone(),
                    expr: e,
                });
            }
            // `expr AS (a1, a2, ...)` -- a Spark SQL extension for
            // table-generating functions, not ANSI SQL. One expression binds
            // several output names, which this projection model (one NamedExpr
            // per item) cannot represent. Declined explicitly rather than
            // collapsed to the first alias, which would silently drop columns.
            SelectItem::ExprWithAliases { .. } => {
                return Err(FrontendError::Unsupported(
                    "multi-alias select item (`expr AS (a, b)`)".into(),
                ));
            }
            SelectItem::Wildcard(options) => {
                star_is_read(options)?;
                // SELECT * → expand to every column in the BASE scope only.
                // `scope` reflects the base relation (hoisted scalar-subquery
                // columns are appended AFTER projection lowering), so `*` never
                // exposes them.
                for col in scope.all_columns() {
                    out.push(NamedExpr {
                        name: col.name.clone(),
                        expr: Expr::column(col.clone()),
                    });
                }
            }
            SelectItem::QualifiedWildcard(_, _) => {
                return Err(FrontendError::Unsupported("qualified wildcard".into()));
            }
        }
    }
    Ok(out)
}

fn auto_column_name(idx: usize) -> String {
    format!("col{}", idx + 1)
}

// =========================================================================
// Expression lowering
// =========================================================================

/// Threaded through expression lowering to collect scalar subqueries that must
/// be hoisted into `LEFT JOIN ON TRUE` relations. The caller (e.g.
/// [`lower_projection_items`]) drains [`LoweringCtx::hoisted`] after lowering and
/// appends each as a `LEFT JOIN` onto the outer plan.
///
/// In positions where a subquery is not supported (VALUES rows, ORDER BY,
/// HAVING, JOIN ON, function arguments, the GROUP BY/aggregate projection path,
/// `CREATE FUNCTION` bodies) the position is *sealed* — `catalog` is `None` and a
/// subquery errors with [`FrontendError::Unsupported`]. Those callers use the
/// [`lower_expr_sealed`] wrapper.
struct LoweringCtx<'a> {
    /// `Some` when scalar subqueries are allowed here; `None` seals the position.
    catalog: Option<&'a dyn CatalogLookup>,
    /// Column width of the base relation, frozen BEFORE any hoist. Hoisted
    /// subquery columns are appended AFTER these, so base ordinals never shift.
    base_width: usize,
    /// The group keys, where the base relation is a grouping: a subquery reads the outer
    /// columns from them.
    groups: Option<Vec<NamedExpr>>,
    /// Whether this is an expression of an `ON CONFLICT DO UPDATE`.
    upsert: bool,
    /// Subquery relations to `LEFT JOIN` onto the base relation, in allocation
    /// order. Each is an `AssertMaxOneRow`-guarded plan (uncorrelated scalar).
    hoisted: Vec<HoistedSub>,
}

impl LoweringCtx<'_> {
    /// `plan` with each hoisted subquery `LEFT JOIN`ed onto it, in allocation order.
    fn join_hoisted(&mut self, mut plan: LogicalNode) -> LogicalNode {
        for hoisted in self.hoisted.drain(..) {
            plan = LogicalNode::Join {
                left: Box::new(plan),
                right: Box::new(hoisted.plan),
                kind: JoinKind::Left,
                on: hoisted.on,
                strategy: JoinStrategy::Auto,
            };
        }
        plan
    }
}

/// A scalar subquery hoisted out of an expression, to be `LEFT JOIN`ed onto the
/// outer plan.
struct HoistedSub {
    /// The relation to join (an `AssertMaxOneRow` for an uncorrelated scalar).
    plan: LogicalNode,
    /// Join predicate. `None` = ON TRUE (uncorrelated scalar: zero rows → NULL,
    /// one row → value).
    on: Option<Expr>,
}

impl<'a> LoweringCtx<'a> {
    fn new(catalog: &'a dyn CatalogLookup, base_width: usize) -> Self {
        Self {
            catalog: Some(catalog),
            base_width,
            groups: None,
            upsert: false,
            hoisted: Vec::new(),
        }
    }

    /// A position where subqueries are disallowed.
    fn sealed() -> Self {
        Self {
            catalog: None,
            base_width: 0,
            groups: None,
            upsert: false,
            hoisted: Vec::new(),
        }
    }

    /// An expression of the outer query's FROM row, over the base relation.
    fn over_base(&self, expr: Expr) -> Result<Expr, FrontendError> {
        match &self.groups {
            Some(group_by) => over_groups(expr, 0, group_by),
            None => Ok(expr),
        }
    }

    /// Ordinal the NEXT hoisted column will occupy in the combined row: base
    /// width plus the total width of all subqueries hoisted so far.
    fn next_ordinal(&self) -> usize {
        self.base_width
            + self
                .hoisted
                .iter()
                .map(|h| h.plan.output_schema().columns.len())
                .sum::<usize>()
    }
}

/// Lower one expression over the columns of one table, in a position where no subquery is
/// allowed: the lowering the relational path gives its WHERE and its ORDER BY keys. A reader
/// that serves a table the planner builds no scan for (a table made with `USING DOCUMENT`)
/// takes its predicates from here, so they are the executor's and not a second evaluation.
pub fn lower_table_expression(
    expr: &SqlExpr,
    table_alias: &str,
    schema: &RelationalSchema,
) -> Result<Expr, FrontendError> {
    let entry = EntryName::Resolved(table_alias.to_string());
    lower_expr_sealed(expr, &Scope::from_table(entry, schema))
}

/// Lower an expression in a position where subqueries are not allowed. Builds a
/// sealed [`LoweringCtx`]; a subquery encountered here errors `Unsupported`.
fn lower_expr_sealed(expr: &SqlExpr, scope: &Scope) -> Result<Expr, FrontendError> {
    let mut ctx = LoweringCtx::sealed();
    let lowered = lower_expr(expr, scope, &mut ctx)?;
    debug_assert!(ctx.hoisted.is_empty(), "sealed lowering must not hoist");
    lowered_no_hoist(lowered, &ctx)
}

/// Guard: a sealed context must never have accumulated a hoist (the subquery arm
/// rejects before pushing). Returns the expression unchanged.
fn lowered_no_hoist(expr: Expr, ctx: &LoweringCtx) -> Result<Expr, FrontendError> {
    if ctx.hoisted.is_empty() {
        Ok(expr)
    } else {
        Err(FrontendError::Unsupported(
            "subquery not allowed in this position".into(),
        ))
    }
}

/// Lower a scalar subquery `(SELECT col FROM …)` appearing inside an expression.
///
/// - **Uncorrelated** — lowers in isolation; hoisted into `ctx` as an
///   `AssertMaxOneRow`-guarded relation that the caller `LEFT JOIN`s ON TRUE
///   (zero rows → NULL, one row → value, two+ → error). Returns a `ColumnRef` to
///   its single output column.
/// - **Correlated** — when isolation lowering fails, [`lower_correlated_scalar_aggregate`]
///   decorrelates a single-key aggregate subquery to a `LEFT JOIN` over a `GROUP BY`.
fn lower_scalar_subquery(
    q: &SqlQuery,
    outer_scope: &Scope,
    ctx: &mut LoweringCtx,
) -> Result<Expr, FrontendError> {
    let Some(catalog) = ctx.catalog else {
        return Err(FrontendError::Unsupported(
            "subquery not allowed in this position".into(),
        ));
    };
    // Uncorrelated: lowers from its own FROM only.
    if let Some(sub_plan) = lowered_alone(q, outer_scope, catalog)? {
        let sub_schema = sub_plan.output_schema();
        if sub_schema.columns.len() != 1 {
            return Err(FrontendError::Unsupported(
                "scalar subquery must return exactly one column".into(),
            ));
        }
        let col = sub_schema.columns[0].clone();
        let ordinal = ctx.next_ordinal();
        ctx.hoisted.push(HoistedSub {
            plan: LogicalNode::AssertMaxOneRow {
                input: Box::new(sub_plan),
            },
            on: None,
        });
        return Ok(Expr::column(ColumnRef {
            name: col.name,
            ordinal,
            ty: col.ty,
            // Empty subquery → LEFT JOIN null-pads → the value is always possibly NULL.
            nullable: true,
        }));
    }
    // Correlated scalar aggregate → LEFT JOIN + GROUP BY.
    lower_correlated_scalar_aggregate(q, outer_scope, ctx, catalog)
}

/// Decorrelate a correlated scalar aggregate subquery
/// (`(SELECT max(t) FROM o WHERE o.k = u.k)`) into a `LEFT JOIN` over a `GROUP BY`:
/// `u LEFT JOIN (SELECT k, max(t) FROM o [WHERE inner-local] GROUP BY k) agg ON u.k = agg.k`.
/// A non-matching outer row gets a NULL aggregate, which is the correct SQL result
/// for `max/min/sum/avg` over an empty set. `COUNT` is declined (its empty-set result
/// is 0, not NULL — the LEFT JOIN can't express that). Any non-conforming shape
/// (multiple/zero correlation keys, non-equi or non-column correlation, non-aggregate
/// projection, joins/grouping/etc.) returns `Unsupported` → the query declines to legacy.
fn lower_correlated_scalar_aggregate(
    q: &SqlQuery,
    outer_scope: &Scope,
    ctx: &mut LoweringCtx,
    catalog: &dyn CatalogLookup,
) -> Result<Expr, FrontendError> {
    let unsupported = || FrontendError::Unsupported("correlated scalar subquery".into());
    if q.with.is_some() || q.order_by.is_some() || row_limit(q)?.is_some() {
        return Err(unsupported());
    }
    let SetExpr::Select(select) = q.body.as_ref() else {
        return Err(unsupported());
    };
    if select.from.is_empty() {
        return Err(unsupported());
    }
    // The subquery body may be MULTI-TABLE (TPC-H Q2: `min(ps_supplycost) from
    // partsupp, supplier, nation, region where …`). It lowers exactly like the
    // main FROM — a connectivity-ordered cross chain the planner equi-fies — via
    // the shared `lower_from`. The single correlation equi is still split out
    // below; inner join conditions and inner-local filters fold into the Filter.
    let has_group_by = match &select.group_by {
        GroupByExpr::All(_) => true,
        GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
    };
    if has_group_by || select.having.is_some() || select.distinct.is_some() {
        return Err(unsupported());
    }
    let Some(where_expr) = &select.selection else {
        return Err(unsupported());
    };
    // Projection must be exactly one aggregate call.
    let [item] = select.projection.as_slice() else {
        return Err(unsupported());
    };
    let (proj_sql, alias) = match item {
        SelectItem::UnnamedExpr(e) => (e, None),
        SelectItem::ExprWithAlias { expr, alias } => (expr, Some(alias.value.clone())),
        _ => return Err(unsupported()),
    };
    // The projection is a single aggregate, optionally wrapped in scalar
    // arithmetic over constants / outer columns (e.g. `0.2 * avg(x)` in TPC-H
    // Q17, `sum(x)/7.0`). Decorrelate the one aggregate as usual; the wrapper is
    // re-applied to its post-join value column at the end (`build_scalar_over_agg`).
    let f = single_aggregate_call(proj_sql).ok_or_else(unsupported)?;
    let (inner_plan, inner_scope) = lower_from(&select.from, Some(where_expr), catalog)?;
    let agg = lower_aggregate_call(f, &inner_scope)?;
    // The count-bug: COUNT over an empty correlated group must be 0, but the
    // LEFT JOIN + GROUP BY rewrite yields NULL. Decline COUNT.
    if matches!(agg, AggregateExpr::Count { .. }) {
        return Err(unsupported());
    }
    // Split WHERE: inner-local predicates → Filter; correlation equis
    // `inner_col = outer_col` → the GROUP BY keys / join keys. N keys are supported
    // (TPC-H Q20's inner scalar correlates on TWO keys: `l_partkey = ps_partkey AND
    // l_suppkey = ps_suppkey`).
    let mut inner_local: Option<Expr> = None;
    let mut group_keys: Vec<(ColumnRef, ColumnRef)> = Vec::new(); // (inner_key, outer_key)
    for conj in flatten_sql_and(where_expr) {
        if let Ok(local) = lower_expr_sealed(conj, &inner_scope) {
            inner_local = Some(match inner_local {
                Some(prev) => Expr::bin(BinaryOp::And, prev, local),
                None => local,
            });
            continue;
        }
        // Correlation conjunct — must be a column-to-column equality with one side
        // in the inner scope and the other in the outer scope.
        let SqlExpr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } = strip_nested(conj)
        else {
            return Err(unsupported());
        };
        group_keys.push(resolve_correlation_pair(
            left,
            right,
            &inner_scope,
            outer_scope,
        )?);
    }
    if group_keys.is_empty() {
        return Err(unsupported()); // not correlated → not this path
    }
    let inner = match inner_local {
        Some(predicate) => LogicalNode::Filter {
            input: Box::new(inner_plan),
            predicate,
        },
        None => inner_plan,
    };
    // GROUP BY every inner correlation key; the aggregate is the scalar value. The
    // aggregate output schema is [group_key_0 .. group_key_{n-1}, agg_value].
    let agg_name = alias.unwrap_or_else(|| f.name.to_string().to_lowercase());
    let plan = LogicalNode::Aggregate {
        input: Box::new(inner),
        group_by: group_keys
            .iter()
            .map(|(inner_key, _)| NamedExpr {
                name: inner_key.name.clone(),
                expr: Expr::column(inner_key.clone()),
            })
            .collect(),
        aggregates: vec![NamedAggregate {
            name: agg_name.clone(),
            agg: agg.clone(),
        }],
        having: None,
    };
    // In the combined row after the LEFT JOIN, the N group keys sit at `base .. base+n`
    // and the aggregate value at `base + n` (group keys precede the aggregate slot).
    // The join ON is the conjunction of every `outer_key_i = inner_key_i` pair.
    let base = ctx.next_ordinal();
    let on = group_keys
        .iter()
        .enumerate()
        .map(|(i, (inner_key, outer_key))| {
            Ok(Expr::bin(
                BinaryOp::Eq,
                ctx.over_base(Expr::column(outer_key.clone()))?,
                Expr::column(ColumnRef {
                    name: inner_key.name.clone(),
                    ordinal: base + i,
                    ty: inner_key.ty.clone(),
                    nullable: true,
                }),
            ))
        })
        .collect::<Result<Vec<_>, FrontendError>>()?
        .into_iter()
        .reduce(|acc, e| Expr::bin(BinaryOp::And, acc, e))
        .ok_or_else(unsupported)?;
    let value_ty = agg.result_type();
    ctx.hoisted.push(HoistedSub { plan, on: Some(on) });
    let agg_col = Expr::column(ColumnRef {
        name: agg_name,
        ordinal: base + group_keys.len(),
        ty: value_ty,
        nullable: true,
    });
    // Re-apply the scalar arithmetic that wrapped the aggregate (a no-op when the
    // projection was a bare aggregate), with the aggregate replaced by its
    // post-join value column. Non-aggregate leaves (literals, outer columns)
    // resolve against the outer scope — valid because the LEFT JOIN places the
    // outer columns first, so their ordinals are unchanged in the combined row.
    build_scalar_over_agg(proj_sql, &agg_col, &inner_scope, outer_scope, ctx)
}

/// The single aggregate call inside a scalar-subquery projection, which may be
/// wrapped in scalar arithmetic (`0.2 * avg(x)`, `sum(x) / 7.0`). Returns `None`
/// when the projection has zero or more than one aggregate (the correlated
/// scalar-aggregate decorrelation handles exactly one).
fn single_aggregate_call(sql: &SqlExpr) -> Option<&sqlparser::ast::Function> {
    fn collect<'a>(sql: &'a SqlExpr, out: &mut Vec<&'a sqlparser::ast::Function>) {
        match sql {
            SqlExpr::Function(f) if is_aggregate_call(f) => out.push(f),
            SqlExpr::BinaryOp { left, right, .. } => {
                collect(left, out);
                collect(right, out);
            }
            SqlExpr::UnaryOp { expr, .. } => collect(expr, out),
            SqlExpr::Nested(e) => collect(e, out),
            _ => {}
        }
    }
    let mut v = Vec::new();
    collect(sql, &mut v);
    (v.len() == 1).then(|| v[0])
}

/// Rebuild the scalar arithmetic that wrapped a correlated scalar aggregate,
/// substituting the (single) aggregate call with `agg_col` — the decorrelated
/// aggregate's post-join value column. Arithmetic-spine nodes recurse; any other
/// leaf (a literal or an outer column) lowers against `outer_scope`; a column of the
/// subquery beside its aggregate is declined. There is
/// exactly one aggregate (guaranteed by [`single_aggregate_call`]), so matching
/// any aggregate function here yields `agg_col`.
fn build_scalar_over_agg(
    sql: &SqlExpr,
    agg_col: &Expr,
    inner_scope: &Scope,
    outer_scope: &Scope,
    ctx: &LoweringCtx,
) -> Result<Expr, FrontendError> {
    let build = |sql: &SqlExpr| build_scalar_over_agg(sql, agg_col, inner_scope, outer_scope, ctx);
    match sql {
        SqlExpr::Function(f) if is_aggregate_call(f) => Ok(agg_col.clone()),
        SqlExpr::BinaryOp { left, op, right } => binary(
            lower_binary_op(op)?,
            Operand::new(left, build(left)?),
            Operand::new(right, build(right)?),
        ),
        SqlExpr::UnaryOp { op, expr } => {
            let inner = build(expr)?;
            lower_unary(op, inner)
        }
        SqlExpr::Nested(e) => build(e),
        other => {
            let bound = lower_expr_sealed(other, &inner_scope.within(outer_scope))?;
            if bound != lower_expr_sealed(other, outer_scope)? {
                return Err(FrontendError::Unsupported(
                    "a column of the subquery beside its aggregate".into(),
                ));
            }
            ctx.over_base(bound)
        }
    }
}

/// Resolve a correlation equality's two operands into `(inner_key, outer_key)`
/// column refs: one side must be a plain column of the inner scope, the other a
/// plain column of the outer scope. Errors otherwise (non-column side, or both
/// sides on the same side).
fn resolve_correlation_pair(
    a: &SqlExpr,
    b: &SqlExpr,
    inner_scope: &Scope,
    outer_scope: &Scope,
) -> Result<(ColumnRef, ColumnRef), FrontendError> {
    let unsupported = || FrontendError::Unsupported("correlated scalar subquery key".into());
    let scope = inner_scope.within(outer_scope);
    let width = outer_scope.columns.len();
    let column = |e: &SqlExpr| match lower_expr_sealed(e, &scope) {
        Ok(Expr::Column(column)) => Ok(column),
        _ => Err(unsupported()),
    };
    // The outer columns come first in the row of both.
    let (outer, mut inner) = match (column(a)?, column(b)?) {
        (a, b) if a.ordinal < width && b.ordinal >= width => (a, b),
        (a, b) if b.ordinal < width && a.ordinal >= width => (b, a),
        _ => return Err(unsupported()),
    };
    inner.ordinal -= width;
    Ok((inner, outer))
}

/// Strip parenthesised `Nested` wrappers from an expression.
fn strip_nested(expr: &SqlExpr) -> &SqlExpr {
    match expr {
        SqlExpr::Nested(inner) => strip_nested(inner),
        other => other,
    }
}

fn lower_expr(expr: &SqlExpr, scope: &Scope, ctx: &mut LoweringCtx) -> Result<Expr, FrontendError> {
    match expr {
        SqlExpr::Nested(inner) => lower_expr(inner, scope, ctx),
        SqlExpr::Identifier(id) => scope
            .resolve_unqualified(&id.value, id.quote_style.is_some())
            .map(Expr::column),
        SqlExpr::CompoundIdentifier(parts) => {
            let (schema, table, column) = match parts.as_slice() {
                [table, column] => (None, table, column),
                [schema, table, column] => (Some(schema), table, column),
                _ => {
                    return Err(FrontendError::Unsupported(format!(
                        "column reference {expr}"
                    )));
                }
            };
            scope
                .resolve_qualified(
                    schema.map(|s| (s.value.as_str(), s.quote_style.is_some())),
                    table,
                    column,
                )
                .map(Expr::column)
        }
        SqlExpr::Value(v) => Ok(Expr::literal(lower_value(&v.value)?)),
        // `DATE 'YYYY-MM-DD'` typed literal → the canonical `ProximaValue::Date`
        // (days since the Unix epoch), matching the write path's encoding so a
        // `col < DATE '…'` predicate compares correctly against a stored Date32
        // column. TPC-H/TPC-DS date filters (Q1/Q3/Q5/Q10/Q12/… ) declined here
        // before this. Other typed strings (TIME/TIMESTAMP/INTERVAL) stay
        // unsupported for now — a scoped follow-up.
        SqlExpr::TypedString(ts) if matches!(ts.data_type, SqlDataType::Date) => {
            let raw = ts.value.value.clone().into_string().ok_or_else(|| {
                FrontendError::InvalidLiteral(format!("DATE literal: {:?}", ts.value.value))
            })?;
            date_literal(&raw)
        }
        SqlExpr::TypedString(ts) => Err(FrontendError::Unsupported(format!(
            "typed string literal: {}",
            ts.data_type
        ))),
        SqlExpr::BinaryOp { left, op, right } => {
            let l = lower_expr(left, scope, ctx)?;
            let r = lower_expr(right, scope, ctx)?;
            written_binary(op, (left, l), (right, r))
        }
        SqlExpr::UnaryOp { op, expr } => {
            let inner = lower_expr(expr, scope, ctx)?;
            lower_unary(op, inner)
        }
        SqlExpr::IsNull(e) => Ok(Expr::IsNull {
            expr: Box::new(lower_expr(e, scope, ctx)?),
            not: false,
        }),
        SqlExpr::IsNotNull(e) => Ok(Expr::IsNull {
            expr: Box::new(lower_expr(e, scope, ctx)?),
            not: true,
        }),
        SqlExpr::Between {
            expr,
            low,
            high,
            negated,
        } => {
            let value = Operand::new(expr, lower_expr(expr, scope, ctx)?);
            between(
                value,
                Operand::new(low, lower_expr(low, scope, ctx)?),
                Operand::new(high, lower_expr(high, scope, ctx)?),
                *negated,
            )
        }
        SqlExpr::InList {
            expr,
            list,
            negated,
        } => {
            let value = Operand::new(expr, lower_expr(expr, scope, ctx)?);
            let items = list
                .iter()
                .map(|e| {
                    let item = Operand::new(e, lower_expr(e, scope, ctx)?);
                    Ok((names_a_column(e), item))
                })
                .collect::<Result<Vec<_>, FrontendError>>()?;
            in_list(value, items, *negated)
        }
        SqlExpr::Like {
            expr,
            pattern,
            negated,
            ..
        } => Ok(Expr::Like {
            expr: Box::new(lower_expr(expr, scope, ctx)?),
            pattern: Box::new(lower_expr(pattern, scope, ctx)?),
            not: *negated,
            case_insensitive: false,
        }),
        SqlExpr::ILike {
            expr,
            pattern,
            negated,
            ..
        } => Ok(Expr::Like {
            expr: Box::new(lower_expr(expr, scope, ctx)?),
            pattern: Box::new(lower_expr(pattern, scope, ctx)?),
            not: *negated,
            case_insensitive: true,
        }),
        SqlExpr::Function(f) => lower_scalar_function(f, scope, ctx),
        // CASE — both the searched form (`CASE WHEN cond THEN r ...`) and the simple
        // form (`CASE op WHEN v THEN r ...`, lowered to `op = v` branch conditions).
        SqlExpr::Case {
            operand,
            conditions,
            else_result,
            ..
        } => {
            let mut tests = Vec::with_capacity(conditions.len());
            let mut results = Vec::with_capacity(conditions.len() + 1);
            for cw in conditions {
                let cond = match operand {
                    Some(op) => binary(
                        BinaryOp::Eq,
                        Operand::new(op, lower_expr(op, scope, ctx)?),
                        Operand::new(&cw.condition, lower_expr(&cw.condition, scope, ctx)?),
                    )?,
                    None => lower_expr(&cw.condition, scope, ctx)?,
                };
                tests.push(cond);
                results.push(Operand::new(
                    &cw.result,
                    lower_expr(&cw.result, scope, ctx)?,
                ));
            }
            if let Some(e) = else_result {
                results.push(Operand::new(e, lower_expr(e, scope, ctx)?));
            }
            let mut results = unify_results("CASE", results)?;
            let otherwise = results.split_off(tests.len()).pop().map(Box::new);
            Ok(Expr::Case {
                branches: tests.into_iter().zip(results).collect(),
                otherwise,
            })
        }
        SqlExpr::Subquery(q) => lower_scalar_subquery(q, scope, ctx),
        SqlExpr::Exists { .. } | SqlExpr::InSubquery { .. } => Err(FrontendError::Unsupported(
            "EXISTS / IN subquery in expression position".into(),
        )),
        // CAST — the single, typed home for casts (ADR-043 Inv 2). The pgwire translator
        // no longer string-strips cast suffixes, so an explicit `x::T` reaches here. Lower
        // to one typed `Expr::Cast`, IDENTITY-FOLDED to zero-copy when the inner expression
        // already has the target type (the redundant casts the old strip list silently
        // dropped) — using the pure `Expr::result_type()` inference.
        SqlExpr::Cast {
            expr, data_type, ..
        } => {
            // `DATE 'text'` as the DML parser writes it. In a query the cast
            // stays one: a date constant is not lowered for a published table.
            if ctx.upsert
                && matches!(data_type, SqlDataType::Date)
                && let Some(text) = quoted_text(expr)
            {
                return date_literal(text);
            }
            let inner = lower_expr(expr, scope, ctx)?;
            if let Some(null) = null_of_type(&inner, data_type) {
                return Ok(null);
            }
            let target = sql_type_to_proxima(data_type)?;
            Ok(cast_to(inner, target, length_of(data_type)))
        }
        // Special-syntax ANSI functions → their registry FuncCall names, so they
        // answer on the native/Volcano route too (TD-OLAP-5 P1b; previously these
        // AST shapes were Unsupported and only ran via the DataFusion fallback).
        //
        // SUBSTRING(x FROM s [FOR n]) / SUBSTRING(x, s[, n]) → substr(x, s[, n]).
        SqlExpr::Substring {
            expr,
            substring_from,
            substring_for,
            ..
        } => {
            let mut args = vec![lower_expr(expr, scope, ctx)?];
            match substring_from {
                Some(from) => args.push(lower_expr(from, scope, ctx)?),
                // SUBSTRING(x FOR n) means from the start.
                None => args.push(Expr::Literal {
                    value: ProximaValue::Int64(1),
                    ty: ProximaType::Int64,
                }),
            }
            if let Some(len) = substring_for {
                args.push(lower_expr(len, scope, ctx)?);
            }
            Ok(registry_func_call("substr", args))
        }
        // EXTRACT(field FROM x) → date_part('field', x).
        SqlExpr::Extract { field, expr, .. } => {
            let field_name = field.to_string().to_ascii_lowercase();
            let args = vec![
                Expr::Literal {
                    value: ProximaValue::String(field_name),
                    ty: ProximaType::String,
                },
                lower_expr(expr, scope, ctx)?,
            ];
            Ok(registry_func_call("date_part", args))
        }
        // TRIM([BOTH|LEADING|TRAILING] [chars FROM] x) → trim/btrim/ltrim/rtrim.
        SqlExpr::Trim {
            expr,
            trim_where,
            trim_what,
            trim_characters,
        } => {
            use sqlparser::ast::TrimWhereField;
            let name = match trim_where {
                Some(TrimWhereField::Leading) => "ltrim",
                Some(TrimWhereField::Trailing) => "rtrim",
                Some(TrimWhereField::Both) | None => "btrim",
            };
            let mut args = vec![lower_expr(expr, scope, ctx)?];
            if let Some(what) = trim_what {
                args.push(lower_expr(what, scope, ctx)?);
            } else if let Some(chars) = trim_characters
                && let Some(first) = chars.first()
            {
                args.push(lower_expr(first, scope, ctx)?);
            }
            Ok(registry_func_call(name, args))
        }
        // POSITION(sub IN str) → strpos(str, sub) — note the argument swap.
        SqlExpr::Position { expr, r#in } => {
            let sub = lower_expr(expr, scope, ctx)?;
            let s = lower_expr(r#in, scope, ctx)?;
            Ok(registry_func_call("strpos", vec![s, sub]))
        }
        other => Err(FrontendError::Unsupported(format!(
            "expression {:?}",
            std::mem::discriminant(other)
        ))),
    }
}

/// Build a lowered [`Expr::FuncCall`] against a shared-registry function,
/// resolving the declared return type exactly like `lower_scalar_function`.
fn registry_func_call(name: &str, args: Vec<Expr>) -> Expr {
    let return_ty = proximadb_functions::builtins()
        .lookup_scalar(name)
        .map(|d| d.signature.return_ty.clone())
        .unwrap_or(ProximaType::String);
    Expr::FuncCall {
        name: name.to_string(),
        args,
        return_ty,
    }
}

/// The n of a cast to VARCHAR(n).
fn length_of(data_type: &SqlDataType) -> Option<u64> {
    use SqlDataType as D;
    use sqlparser::ast::CharacterLength::IntegerLength;
    match data_type {
        D::Varchar(Some(IntegerLength { length, .. }))
        | D::CharacterVarying(Some(IntegerLength { length, .. }))
        | D::CharVarying(Some(IntegerLength { length, .. })) => Some(*length),
        _ => None,
    }
}

/// A NULL cast to TIME or NUMERIC: the engine casts no text to either, but a
/// NULL has none to read, only its type.
fn null_of_type(inner: &Expr, data_type: &SqlDataType) -> Option<Expr> {
    use SqlDataType as D;
    use sqlparser::ast::TimezoneInfo;
    let ty = match data_type {
        D::Time(_, TimezoneInfo::None | TimezoneInfo::WithoutTimeZone) => {
            ProximaType::Time(TimeUnit::Microsecond)
        }
        D::Numeric(_) | D::Decimal(_) | D::Dec(_) => ProximaType::Decimal {
            precision: 38,
            scale: 0,
        },
        _ => return None,
    };
    matches!(
        inner,
        Expr::Literal {
            value: ProximaValue::Null,
            ..
        }
    )
    .then_some(Expr::Literal {
        value: ProximaValue::Null,
        ty,
    })
}

/// Whether the values of a type are numbers.
fn number_type(ty: &ProximaType) -> bool {
    use ProximaType::*;
    matches!(
        ty,
        Int8 | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Float16
            | Float32
            | Float64
            | Decimal { .. }
    )
}

/// Whether every value of `expr`, of an upsert, is a text for certain.
/// `result_type` does not tell: it calls a CASE whose first value is NULL a
/// text. In a query a derived table's column may be one (TD-RELCAST-1); an
/// upsert names the columns of its table only, whose types are certain.
fn certainly_text(expr: &Expr) -> bool {
    match expr {
        Expr::Coalesce(args) => all_certainly_text(args.iter()),
        Expr::Case {
            branches,
            otherwise,
        } => all_certainly_text(
            branches
                .iter()
                .map(|(_, then)| then)
                .chain(otherwise.as_deref()),
        ),
        Expr::NullIf { left, .. } => certainly_text(left),
        // An unknown function is called a text until it is run.
        Expr::FuncCall {
            name, return_ty, ..
        } => {
            *return_ty == ProximaType::String
                && proximadb_functions::builtins()
                    .lookup_scalar(name)
                    .is_some()
        }
        _ => expr.result_type() == ProximaType::String,
    }
}

/// Whether the values that are no NULL are texts, and there is one.
fn all_certainly_text<'a>(values: impl Iterator<Item = &'a Expr>) -> bool {
    let mut values = values
        .filter(|value| {
            !matches!(
                value,
                Expr::Literal {
                    value: ProximaValue::Null,
                    ..
                }
            )
        })
        .peekable();
    values.peek().is_some() && values.all(certainly_text)
}

/// The day an ISO date states.
fn date_literal(text: &str) -> Result<Expr, FrontendError> {
    proximadb_data_model::parse_iso_date_to_days(text)
        .map(|days| Expr::literal(ProximaValue::Date(days)))
        .ok_or_else(|| FrontendError::InvalidLiteral(format!("DATE '{text}'")))
}

/// The text of a quoted constant, through parentheses.
fn quoted_text(expr: &SqlExpr) -> Option<&str> {
    match strip_nested(expr) {
        SqlExpr::Value(value) => match &value.value {
            SqlValue::SingleQuotedString(text) => Some(text),
            _ => None,
        },
        _ => None,
    }
}

/// `inner` as a value of `target`; the text of a constant is cut to the length
/// the cast states. That of a column is not (TD-RELCAST-1): the engine may call
/// a value a text that is none.
fn cast_to(inner: Expr, target: ProximaType, length: Option<u64>) -> Expr {
    if inner.result_type() != target {
        return Expr::Cast {
            expr: Box::new(inner),
            ty: target,
        };
    }
    match (inner, length) {
        (
            Expr::Literal {
                value: ProximaValue::String(value),
                ty,
            },
            Some(length),
        ) => Expr::Literal {
            value: ProximaValue::String(
                value
                    .chars()
                    .take(usize::try_from(length).unwrap_or(usize::MAX))
                    .collect(),
            ),
            ty,
        },
        (inner, _) => inner,
    }
}

/// Map a SQL `CAST` target type to the canonical [`ProximaType`]. Covers the standard
/// scalar types (including every suffix the old translator strip list handled, so deleting
/// it does not regress those casts). Postgres byte-width convention: `int4`/`int` →
/// `Int32`, `int8`/`bigint` → `Int64`. Unknown targets are `Unsupported` so the query
/// declines to the existing fallback rather than guessing.
fn sql_type_to_proxima(dt: &SqlDataType) -> Result<ProximaType, FrontendError> {
    use SqlDataType as D;
    Ok(match dt {
        // Not CHAR(n): its trailing blanks count in some places and not in
        // others, and a text here has no way to say which it is.
        D::Varchar(_) | D::CharacterVarying(_) | D::CharVarying(_) | D::Text => ProximaType::String,
        D::TinyInt(_) => ProximaType::Int8,
        D::SmallInt(_) => ProximaType::Int16,
        D::Int(_) | D::Int4(_) | D::Integer(_) => ProximaType::Int32,
        D::Int8(_) | D::BigInt(_) => ProximaType::Int64,
        D::Float(_) | D::Float4 | D::Float32 | D::Real => ProximaType::Float32,
        D::Float8 | D::Float64 | D::Double(_) | D::DoublePrecision => ProximaType::Float64,
        D::Bool | D::Boolean => ProximaType::Boolean,
        D::Date => ProximaType::Date,
        D::Timestamp(_, _) => ProximaType::Timestamp(TimeUnit::Microsecond),
        D::Uuid => ProximaType::Uuid,
        D::JSON => ProximaType::Json,
        D::JSONB => ProximaType::Jsonb,
        other => {
            return Err(FrontendError::Unsupported(format!("CAST to {other}")));
        }
    })
}

fn lower_binary_op(op: &BinaryOperator) -> Result<BinaryOp, FrontendError> {
    Ok(match op {
        BinaryOperator::Plus => BinaryOp::Plus,
        BinaryOperator::Minus => BinaryOp::Minus,
        BinaryOperator::Multiply => BinaryOp::Mul,
        BinaryOperator::Divide => BinaryOp::Div,
        BinaryOperator::Modulo => BinaryOp::Mod,
        BinaryOperator::Eq => BinaryOp::Eq,
        BinaryOperator::NotEq => BinaryOp::NotEq,
        BinaryOperator::Lt => BinaryOp::Lt,
        BinaryOperator::LtEq => BinaryOp::LtEq,
        BinaryOperator::Gt => BinaryOp::Gt,
        BinaryOperator::GtEq => BinaryOp::GtEq,
        BinaryOperator::And => BinaryOp::And,
        BinaryOperator::Or => BinaryOp::Or,
        BinaryOperator::StringConcat => BinaryOp::Concat,
        other => {
            return Err(FrontendError::Unsupported(format!("binary op {:?}", other)));
        }
    })
}

/// An operand of a comparison, or of an expression that gives one of several
/// values, whose types PostgreSQL resolves together.
#[derive(Clone)]
struct Operand {
    expr: Expr,
    /// A quoted text or a NULL as written: it takes the others' type.
    untyped: bool,
    /// A cast to text as written: text whatever its value, a NULL as well.
    text: bool,
}

impl Operand {
    fn new(written: &SqlExpr, expr: Expr) -> Self {
        let untyped = match strip_nested(written) {
            SqlExpr::Value(value) => matches!(
                value.value,
                SqlValue::SingleQuotedString(_) | SqlValue::Null
            ),
            _ => false,
        };
        let text = matches!(strip_nested(written), SqlExpr::Cast { .. })
            && expr.result_type() == ProximaType::String;
        Self {
            expr,
            untyped,
            text,
        }
    }

    fn typed(expr: Expr) -> Self {
        Self {
            expr,
            untyped: false,
            text: false,
        }
    }

    /// Whether PostgreSQL has no comparison of this operand with a text.
    fn never_text(&self) -> bool {
        use ProximaType::*;
        let ty = self.expr.result_type();
        !self.untyped
            // The registry calls every GREATEST and LEAST a double, and a
            // derived table's column may be one.
            && (ty != Float64
                || matches!(
                    self.expr,
                    Expr::Cast { .. } | Expr::Literal { .. } | Expr::BinaryOp { .. }
                ))
            && (number_type(&ty)
                || matches!(ty, Boolean | Date | Time(_) | Timestamp(_) | TimestampTz(_)))
    }
}

/// The PostgreSQL name of an expression's type.
fn type_name(expr: &Expr) -> String {
    let ty = expr.result_type();
    proximadb_relational_types::pg_type_name(&ty)
        .map_or_else(|| format!("{ty:?}").to_lowercase(), str::to_string)
}

/// The operands of a comparison, of one type where one of them is a UUID: an
/// untyped text is read as one (`invalid input syntax` if it is none), and a
/// text that has its type has no comparison with a UUID, as in PostgreSQL. Nor
/// has a cast to text with a number, a boolean, a date or a time.
fn unify(operands: Vec<Operand>) -> Result<Vec<Expr>, FrontendError> {
    if operands.iter().any(|operand| operand.text)
        && let Some(other) = operands.iter().find(|operand| operand.never_text())
    {
        return Err(FrontendError::UndefinedOperator(format!(
            "{} = text",
            type_name(&other.expr)
        )));
    }
    if !operands
        .iter()
        .any(|operand| operand.expr.result_type() == ProximaType::Uuid)
    {
        return Ok(operands.into_iter().map(|operand| operand.expr).collect());
    }
    operands
        .into_iter()
        .map(|Operand { expr, untyped, .. }| {
            let value = match expr {
                Expr::Literal { value, .. } if untyped => match value {
                    ProximaValue::String(text) => proximadb_data_model::parse_uuid_text(&text)
                        .map(ProximaValue::Uuid)
                        .ok_or(FrontendError::InvalidUuid(text))?,
                    _ => ProximaValue::Null,
                },
                other if other.result_type() == ProximaType::String => {
                    return Err(FrontendError::UndefinedOperator("uuid = text".into()));
                }
                other => return Ok(other),
            };
            Ok(Expr::Literal {
                value,
                ty: ProximaType::Uuid,
            })
        })
        .collect()
}

/// The values a CASE, COALESCE, GREATEST or LEAST chooses from, of one type.
fn unify_results(construct: &str, operands: Vec<Operand>) -> Result<Vec<Expr>, FrontendError> {
    unify(operands).map_err(|error| match error {
        FrontendError::UndefinedOperator(types) => {
            FrontendError::Type(format!("{construct} types cannot be matched: {types}"))
        }
        other => other,
    })
}

/// [`binary`] of an operator and the operands as written, each with its lowering.
fn written_binary(
    op: &BinaryOperator,
    (left, l): (&SqlExpr, Expr),
    (right, r): (&SqlExpr, Expr),
) -> Result<Expr, FrontendError> {
    binary(
        lower_binary_op(op)?,
        Operand::new(left, l),
        Operand::new(right, r),
    )
}

/// A binary operator over two operands; a comparison resolves their types.
fn binary(op: BinaryOp, left: Operand, right: Operand) -> Result<Expr, FrontendError> {
    if !op.is_comparison() {
        return Ok(Expr::bin(op, left.expr, right.expr));
    }
    let written = format!(
        "{} {} {}",
        type_name(&left.expr),
        op.as_str(),
        type_name(&right.expr)
    );
    let mut operands = unify(vec![left, right])
        .map_err(|error| match error {
            FrontendError::UndefinedOperator(_) => FrontendError::UndefinedOperator(written),
            other => other,
        })?
        .into_iter();
    match (operands.next(), operands.next()) {
        (Some(left), Some(right)) => Ok(Expr::bin(op, left, right)),
        _ => Err(FrontendError::Unsupported(
            "a comparison of one operand".into(),
        )),
    }
}

/// `value BETWEEN low AND high`: two comparisons to PostgreSQL, each of which
/// resolves its own types. A quoted text beside a UUID column and another
/// quoted text is a UUID to the one and a text to the other.
fn between(value: Operand, low: Operand, high: Operand, not: bool) -> Result<Expr, FrontendError> {
    let above = binary(BinaryOp::GtEq, value.clone(), low)?;
    let below = binary(BinaryOp::LtEq, value, high)?;
    match (above, below) {
        (
            Expr::BinaryOp {
                left: expr,
                right: low,
                ..
            },
            Expr::BinaryOp {
                left: same,
                right: high,
                ..
            },
        ) if expr == same => Ok(Expr::Between {
            expr,
            low,
            high,
            not,
        }),
        (above, below) => Ok(negated(Expr::bin(BinaryOp::And, above, below), not)),
    }
}

/// `value IN (items)`, each item with whether it names a column. PostgreSQL
/// resolves the value together with the items that name none, and compares it
/// with each of the others by itself.
fn in_list(value: Operand, items: Vec<(bool, Operand)>, not: bool) -> Result<Expr, FrontendError> {
    let constants: Vec<Operand> = items
        .iter()
        .filter(|(column, _)| !column)
        .map(|(_, item)| item.clone())
        .collect();
    let mut constants =
        unify(std::iter::once(value.clone()).chain(constants).collect())?.into_iter();
    let of_constants = constants
        .next()
        .ok_or_else(|| FrontendError::Unsupported("IN without a value".into()))?;
    // The items by the value each is compared with, which is one value unless
    // it is a quoted text that some of them make a UUID.
    let mut tests: Vec<(Expr, Vec<Expr>)> = Vec::new();
    for (column, item) in items {
        let (value, item) = if column {
            match binary(BinaryOp::Eq, value.clone(), item)? {
                Expr::BinaryOp { left, right, .. } => (*left, *right),
                other => return Err(FrontendError::Type(format!("IN compares by {other:?}"))),
            }
        } else {
            let item = constants
                .next()
                .ok_or_else(|| FrontendError::Unsupported("IN without an item".into()))?;
            (of_constants.clone(), item)
        };
        match tests.iter_mut().find(|(tested, _)| *tested == value) {
            Some((_, list)) => list.push(item),
            None => tests.push((value, vec![item])),
        }
    }
    let one = tests.len() == 1;
    tests
        .into_iter()
        .map(|(value, list)| Expr::In {
            expr: Box::new(value),
            list,
            not: not && one,
        })
        .reduce(|left, right| Expr::bin(BinaryOp::Or, left, right))
        .map(|any| negated(any, not && !one))
        .ok_or_else(|| FrontendError::Unsupported("IN without an item".into()))
}

fn negated(expr: Expr, not: bool) -> Expr {
    if not {
        Expr::unary(UnaryOp::Not, expr)
    } else {
        expr
    }
}

/// Whether an expression as written reads a column.
fn names_a_column(written: &SqlExpr) -> bool {
    sqlparser::ast::visit_expressions(written, |expr: &SqlExpr| match expr {
        SqlExpr::Identifier(_) | SqlExpr::CompoundIdentifier(_) => std::ops::ControlFlow::Break(()),
        _ => std::ops::ControlFlow::Continue(()),
    })
    .is_break()
}

/// A unary operator over its lowered operand. SQL `+` is the operand itself.
fn lower_unary(op: &UnaryOperator, operand: Expr) -> Result<Expr, FrontendError> {
    match op {
        UnaryOperator::Not => Ok(Expr::unary(UnaryOp::Not, operand)),
        UnaryOperator::Minus => Ok(Expr::unary(UnaryOp::Neg, operand)),
        UnaryOperator::Plus => Ok(operand),
        other => Err(FrontendError::Unsupported(format!("unary op {other:?}"))),
    }
}

fn lower_value(v: &SqlValue) -> Result<ProximaValue, FrontendError> {
    match v {
        SqlValue::Number(s, _) => {
            // Try i64 first, then f64.
            if let Ok(i) = s.parse::<i64>() {
                return Ok(ProximaValue::Int64(i));
            }
            if let Ok(f) = s.parse::<f64>() {
                return Ok(ProximaValue::Float64(f));
            }
            Err(FrontendError::InvalidLiteral(s.clone()))
        }
        SqlValue::SingleQuotedString(s) | SqlValue::DoubleQuotedString(s) => {
            Ok(ProximaValue::String(s.clone()))
        }
        SqlValue::Boolean(b) => Ok(ProximaValue::Boolean(*b)),
        SqlValue::Null => Ok(ProximaValue::Null),
        other => Err(FrontendError::Unsupported(format!("literal {:?}", other))),
    }
}

// =========================================================================
// Projection with aggregates
// =========================================================================
//
// To avoid carrying aggregate placeholders in `Expr` (which would
// create a cycle with the algebra crate), we lower the projection
// in a single pass that recognises aggregate function calls at
// the *projection level* (i.e. as the top-level node of a
// SelectItem), produces a NamedAggregate, and substitutes the
// projection's Expr with a column reference into the aggregate
// slot. This is the SQL standard's pattern for simple aggregate
// projections (`SELECT col, COUNT(*), SUM(x) FROM …`). Complex
// nested cases (aggregates inside arithmetic) are Phase 3.
fn lower_projection_with_aggregates(
    items: &[SelectItem],
    scope: &Scope,
    group_by: &[NamedExpr],
) -> Result<(Vec<NamedExpr>, Vec<NamedAggregate>), FrontendError> {
    let group_count = group_by.len();
    let mut outputs = Vec::new();
    let mut aggregates = Vec::new();
    for item in items {
        let (sql_expr, alias) = match item {
            SelectItem::UnnamedExpr(e) => (e.clone(), None),
            SelectItem::ExprWithAlias { expr, alias } => (expr.clone(), Some(alias.value.clone())),
            SelectItem::Wildcard(options) => {
                star_is_read(options)?;
                for col in scope.all_columns() {
                    outputs.push(NamedExpr {
                        name: col.name.clone(),
                        expr: over_groups(Expr::column(col.clone()), 0, group_by)?,
                    });
                }
                continue;
            }
            SelectItem::QualifiedWildcard(_, _) => {
                return Err(FrontendError::Unsupported("qualified wildcard".into()));
            }
            // As in the projection path: Spark's `expr AS (a, b)` binds one
            // expression to several names, which this aggregate model cannot
            // express either.
            SelectItem::ExprWithAliases { .. } => {
                return Err(FrontendError::Unsupported(
                    "multi-alias select item (`expr AS (a, b)`)".into(),
                ));
            }
        };
        match &sql_expr {
            SqlExpr::Function(f) if is_aggregate_call(f) => {
                let agg = lower_aggregate_call(f, scope)?;
                let slot = group_count + aggregates.len();
                let name = alias.unwrap_or_else(|| f.name.to_string().to_lowercase());
                let result_ty = agg.result_type();
                aggregates.push(NamedAggregate {
                    name: name.clone(),
                    agg,
                });
                // ColumnRef references the post-aggregate slot.
                // Crucially, the ref's `name` matches the slot's
                // declared name so name-based projection-pushdown
                // rebinding (planner Phase 3 rule) works.
                outputs.push(NamedExpr {
                    name: name.clone(),
                    expr: Expr::column(ColumnRef {
                        name,
                        ordinal: slot,
                        ty: result_ty,
                        nullable: true,
                    }),
                });
            }
            // Aggregate(s) nested inside an arithmetic projection expression
            // (`sum(x)/sum(y)`, `100.0*sum(case…)/sum(y)` — the ratio /
            // market-share shapes, TPC-H Q8/Q14). Hoist each nested aggregate to
            // its own Aggregate slot and rebuild the surrounding expression as a
            // post-aggregate Project expression. (A *bare* top-level aggregate is
            // handled by the arm above; this is the "Phase 3" nested case.)
            _ if expr_contains_aggregate(&sql_expr) => {
                let name = alias
                    .or_else(|| projection_alias_for_expr(&sql_expr))
                    .unwrap_or_else(|| auto_column_name(outputs.len()));
                let output_expr = lower_agg_projection_expr(
                    &sql_expr,
                    scope,
                    group_by,
                    group_count,
                    &mut aggregates,
                )?;
                outputs.push(NamedExpr {
                    name,
                    expr: output_expr,
                });
            }
            _ => {
                // Aggregate-path projection: scalar subqueries here would need to
                // hoist a join under the Aggregate, which is out of scope for MVP
                // (a GROUP BY query with a scalar subquery declines to legacy).
                let expr = lower_expr_sealed(&sql_expr, scope)?;
                let name = alias
                    .or_else(|| projection_alias_for_expr(&sql_expr))
                    .unwrap_or_else(|| auto_column_name(outputs.len()));
                // A non-aggregate projected column must be a GROUP BY key. The
                // Aggregate node places group keys FIRST (ordinals
                // 0..group_count) ahead of the aggregate slots, so rebind the
                // reference to its group-key slot instead of leaving the
                // pre-aggregate ordinal — which would otherwise point into an
                // aggregate column (wrong type/value) once the grouped column
                // isn't the table's first column.
                // The reference has the slot's declared name, not the select item's alias:
                // a name-based rebind in `push_projections` looks for the former.
                let output_expr = over_groups(expr, 0, group_by)?;
                outputs.push(NamedExpr {
                    name,
                    expr: output_expr,
                });
            }
        }
    }
    Ok((outputs, aggregates))
}

/// Adds the aggregate of a call to the grouping, and names its output slot after the keys.
fn aggregate_slot(
    call: &sqlparser::ast::Function,
    scope: &Scope,
    group_count: usize,
    aggregates: &mut Vec<NamedAggregate>,
) -> Result<Expr, FrontendError> {
    let agg = lower_aggregate_call(call, scope)?;
    let ordinal = group_count + aggregates.len();
    // Internal, unique slot name so the post-aggregate scope and the
    // planner's name-based projection-pushdown rebind stay consistent
    // (`ColumnRef.name` must equal the Aggregate output slot's name).
    let name = format!("__agg_{ordinal}");
    let slot = ColumnRef {
        name: name.clone(),
        ordinal,
        ty: agg.result_type(),
        nullable: true,
    };
    aggregates.push(NamedAggregate { name, agg });
    Ok(Expr::column(slot))
}

/// Lower a projection expression that CONTAINS one or more aggregate calls nested
/// inside arithmetic (the "aggregate ratio / market-share" shapes — TPC-H Q8
/// `sum(case…)/sum(vol)`, Q14 `100.0*sum(case…)/sum(…)`). Each nested aggregate is
/// extracted into its own Aggregate slot (appended to `aggregates`) and replaced
/// by a `ColumnRef` to that slot; a sub-expression with no aggregate is lowered
/// directly (a scalar over group keys / literals) with its group-key column refs
/// remapped to the post-aggregate group slots. The result is an expression over
/// the post-aggregate schema, suitable as a `Project` output above the `Aggregate`.
///
/// Handles the arithmetic spine (`BinaryOp` / `UnaryOp` / parentheses) that carries
/// the aggregates. An aggregate nested inside a shape not covered here (CASE/CAST/
/// scalar-function at the projection top level) still declines to legacy, exactly
/// as before — no regression, just not yet newly supported.
fn lower_agg_projection_expr(
    sql: &SqlExpr,
    scope: &Scope,
    group_by: &[NamedExpr],
    group_count: usize,
    aggregates: &mut Vec<NamedAggregate>,
) -> Result<Expr, FrontendError> {
    // A subtree with no aggregate is a scalar over group keys / literals: lower it
    // as-is, then point any group-key column at its post-aggregate slot (group keys
    // occupy ordinals 0..group_count ahead of the aggregate slots).
    if !expr_contains_aggregate(sql) {
        let lowered = lower_expr_sealed(sql, scope)?;
        return over_groups(lowered, 0, group_by);
    }
    match sql {
        SqlExpr::Nested(inner) => {
            lower_agg_projection_expr(inner, scope, group_by, group_count, aggregates)
        }
        SqlExpr::Function(f) if is_aggregate_call(f) => {
            aggregate_slot(f, scope, group_count, aggregates)
        }
        SqlExpr::BinaryOp { left, op, right } => {
            let l = lower_agg_projection_expr(left, scope, group_by, group_count, aggregates)?;
            let r = lower_agg_projection_expr(right, scope, group_by, group_count, aggregates)?;
            written_binary(op, (left, l), (right, r))
        }
        SqlExpr::UnaryOp { op, expr } => {
            let inner = lower_agg_projection_expr(expr, scope, group_by, group_count, aggregates)?;
            lower_unary(op, inner)
        }
        _ => Err(FrontendError::Unsupported(
            "aggregate nested inside an unsupported projection expression".into(),
        )),
    }
}

/// Count the aggregate function calls in an expression, over the SAME shapes
/// [`lower_having`] extracts (arithmetic spine + bare aggregate; NOT descending
/// into subqueries — their inner aggregates are separate). Used to RESERVE the
/// HAVING aggregate slot space ahead of any hoisted scalar-subquery column, so a
/// subquery hoisted before a later-extracted aggregate never collides with it.
fn count_aggregates(sql: &SqlExpr) -> usize {
    match sql {
        SqlExpr::Function(f) if is_aggregate_call(f) => 1,
        SqlExpr::Nested(inner) | SqlExpr::UnaryOp { expr: inner, .. } => count_aggregates(inner),
        SqlExpr::BinaryOp { left, right, .. } => count_aggregates(left) + count_aggregates(right),
        _ => 0,
    }
}

/// True if an expression carries a subquery (scalar `(SELECT …)`, `EXISTS`, or
/// `IN (SELECT …)`) in its arithmetic/boolean spine — gates the HAVING lowering
/// onto the post-aggregate `Filter` path.
fn expr_contains_subquery(sql: &SqlExpr) -> bool {
    match sql {
        SqlExpr::Subquery(_) | SqlExpr::Exists { .. } | SqlExpr::InSubquery { .. } => true,
        SqlExpr::Nested(e) | SqlExpr::UnaryOp { expr: e, .. } => expr_contains_subquery(e),
        SqlExpr::BinaryOp { left, right, .. } => {
            expr_contains_subquery(left) || expr_contains_subquery(right)
        }
        _ => false,
    }
}

/// Lower a HAVING predicate that may reference aggregate calls and/or an
/// (uncorrelated) scalar subquery — TPC-H Q11:
/// `HAVING sum(x) > (SELECT sum(x)*k FROM …)`. Mirrors [`lower_agg_projection_expr`]'s
/// extraction over the arithmetic/boolean spine, but ALSO hoists scalar subqueries:
/// - an aggregate call is extracted into `aggregates` (post-aggregate slot,
///   `__agg_<slot>`) and replaced by a `ColumnRef` to that slot;
/// - a scalar subquery is lowered + hoisted onto `ctx` (a `LEFT JOIN ON TRUE`
///   above the Aggregate, via the shared [`lower_scalar_subquery`]) and replaced by
///   a `ColumnRef` to the hoisted column;
/// - an aggregate-free / subquery-free leaf is a scalar over group keys / literals
///   ([`lower_over_groups`]).
///
/// The result is a boolean expression over the combined
/// `[group keys | aggregates | hoisted scalars]` schema, applied as a
/// post-aggregate `Filter`. The caller RESERVES the aggregate slot space
/// (`ctx.base_width = group_count + aggregates.len() + count_aggregates(having)`)
/// so hoisted-scalar ordinals never overlap a later-extracted aggregate slot.
fn lower_having(
    sql: &SqlExpr,
    scope: &Scope,
    names: &Scope,
    group_by: &[NamedExpr],
    aggregates: &mut Vec<NamedAggregate>,
    ctx: &mut LoweringCtx,
) -> Result<Expr, FrontendError> {
    match sql {
        SqlExpr::Nested(inner) => lower_having(inner, scope, names, group_by, aggregates, ctx),
        // Uncorrelated → hoisted `LEFT JOIN ON TRUE` over `AssertMaxOneRow`;
        // correlated → decorrelated. Reuses the shared scalar-subquery helper.
        SqlExpr::Subquery(q) => lower_scalar_subquery(q, scope, ctx),
        SqlExpr::Function(f) if is_aggregate_call(f) => {
            aggregate_slot(f, scope, group_by.len(), aggregates)
        }
        SqlExpr::BinaryOp { left, op, right } => {
            let l = lower_having(left, scope, names, group_by, aggregates, ctx)?;
            let r = lower_having(right, scope, names, group_by, aggregates, ctx)?;
            written_binary(op, (left, l), (right, r))
        }
        SqlExpr::UnaryOp { op, expr } => {
            let inner = lower_having(expr, scope, names, group_by, aggregates, ctx)?;
            lower_unary(op, inner)
        }
        // A subtree with neither aggregate nor subquery: a scalar over group keys /
        // literals — lower directly, remapping group-key refs to their post-agg slot.
        _ => lower_over_groups(sql, scope, names, group_by),
    }
}

/// Lower a part of HAVING that has neither aggregate nor subquery. A name is a column of
/// the FROM clause, and only where that has none of this name an output (`names`).
fn lower_over_groups(
    sql: &SqlExpr,
    scope: &Scope,
    names: &Scope,
    group_by: &[NamedExpr],
) -> Result<Expr, FrontendError> {
    let expr = lower_expr_sealed(sql, &scope.within(names))?;
    over_groups(expr, names.columns.len(), group_by)
}

/// The expression that a GROUP BY item means: a number is a position in the select list.
fn grouped_item<'a>(
    written: &'a SqlExpr,
    projection: &'a [SelectItem],
) -> Result<&'a SqlExpr, FrontendError> {
    let SqlExpr::Value(ValueWithSpan {
        value: SqlValue::Number(position, _),
        ..
    }) = strip_nested(written)
    else {
        return Ok(written);
    };
    let unsupported = |what| FrontendError::Unsupported(format!("GROUP BY {position}{what}"));
    let index = position
        .parse::<usize>()
        .map_err(|_| unsupported(", which is no position"))?;
    // A star before the position stands for more than one column.
    let before = projection.iter().take(index);
    if before.clone().any(|item| {
        !matches!(
            item,
            SelectItem::UnnamedExpr(_) | SelectItem::ExprWithAlias { .. }
        )
    }) {
        return Err(unsupported(" beside a star"));
    }
    match index.checked_sub(1).and_then(|index| projection.get(index)) {
        Some(SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. }) => Ok(expr),
        _ => Err(refused(
            "42P10",
            format!("GROUP BY position {position} is not in select list"),
        )),
    }
}

/// An expression of the FROM clause's row as it reads above the grouping, whose row is
/// `[group keys | aggregates]`: a group key is its slot, by position and by the slot's
/// own name, and an expression over group keys is over their slots. Any other column
/// has no one value in a group, which is the statement's refusal.
/// PostgreSQL has one exception, a grouping by the table's primary key (TD-SQLGROUP-1).
///
/// The first `slots` ordinals of `expr` already are slots; the FROM row follows them.
fn over_groups(expr: Expr, slots: usize, group_by: &[NamedExpr]) -> Result<Expr, FrontendError> {
    if let Some(slot) = group_by
        .iter()
        .position(|key| moved_by(key.expr.clone(), slots) == expr)
    {
        return Ok(Expr::column(ColumnRef {
            name: group_by[slot].name.clone(),
            ordinal: slot,
            ty: expr.result_type(),
            nullable: true,
        }));
    }
    if let Expr::Column(column) = &expr {
        if column.ordinal < slots {
            return Ok(expr);
        }
        return Err(refused(
            "42803",
            format!(
                "column \"{}\" must appear in the GROUP BY clause or be used in an aggregate \
                 function (a grouping by a primary key does not cover the table's other columns \
                 yet)",
                column.name
            ),
        ));
    }
    // An engine behind this one may know the function as an aggregate, whose argument is
    // no column beside the grouping.
    if let Expr::FuncCall { name, .. } = &expr
        && !is_scalar_function(name)
    {
        return Err(FrontendError::Unsupported(format!(
            "function {name} beside a grouping"
        )));
    }
    let mut refusal = None;
    let mapped = map_expr_children(expr, &mut |child| {
        over_groups(child.clone(), slots, group_by).unwrap_or_else(|error| {
            refusal.get_or_insert(error);
            child
        })
    });
    refusal.map_or(Ok(mapped), Err)
}

/// `expr` over a row that has `by` more columns in front.
fn moved_by(expr: Expr, by: usize) -> Expr {
    match expr {
        Expr::Column(mut column) => {
            column.ordinal += by;
            Expr::Column(column)
        }
        other => map_expr_children(other, &mut |child| moved_by(child, by)),
    }
}

/// Structural map over an expression's immediate child expressions, rebuilding
/// the node with each child passed through `f`. Leaves (Column/Literal) are
/// returned unchanged. Keeps recursive rewrites (e.g. [`over_groups`])
/// from having to enumerate every operator variant at each call site.
pub fn map_expr_children(expr: Expr, f: &mut dyn FnMut(Expr) -> Expr) -> Expr {
    match expr {
        Expr::Column(_) | Expr::Literal { .. } => expr,
        Expr::Cast { expr, ty } => Expr::Cast {
            expr: Box::new(f(*expr)),
            ty,
        },
        Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
            op,
            left: Box::new(f(*left)),
            right: Box::new(f(*right)),
        },
        Expr::UnaryOp { op, expr } => Expr::UnaryOp {
            op,
            expr: Box::new(f(*expr)),
        },
        Expr::IsNull { expr, not } => Expr::IsNull {
            expr: Box::new(f(*expr)),
            not,
        },
        Expr::Between {
            expr,
            low,
            high,
            not,
        } => Expr::Between {
            expr: Box::new(f(*expr)),
            low: Box::new(f(*low)),
            high: Box::new(f(*high)),
            not,
        },
        Expr::In { expr, list, not } => Expr::In {
            expr: Box::new(f(*expr)),
            list: list.into_iter().map(&mut *f).collect(),
            not,
        },
        Expr::Like {
            expr,
            pattern,
            not,
            case_insensitive,
        } => Expr::Like {
            expr: Box::new(f(*expr)),
            pattern: Box::new(f(*pattern)),
            not,
            case_insensitive,
        },
        Expr::Case {
            branches,
            otherwise,
        } => Expr::Case {
            branches: branches.into_iter().map(|(w, t)| (f(w), f(t))).collect(),
            otherwise: otherwise.map(|e| Box::new(f(*e))),
        },
        Expr::Coalesce(items) => Expr::Coalesce(items.into_iter().map(&mut *f).collect()),
        Expr::NullIf { left, right } => Expr::NullIf {
            left: Box::new(f(*left)),
            right: Box::new(f(*right)),
        },
        Expr::FuncCall {
            name,
            args,
            return_ty,
        } => Expr::FuncCall {
            name,
            args: args.into_iter().map(&mut *f).collect(),
            return_ty,
        },
    }
}

/// Build a [`Scope`] representing the columns visible AFTER an
/// Aggregate node: group_by columns first (in declared order),
/// followed by aggregate-result slots. Used to lower HAVING
/// expressions over the post-aggregate schema.
///
/// Only an alias of `projection` names an aggregate there. Without one the slot has a
/// name of its own, which no statement can mean.
fn post_aggregate_scope(
    group_by: &[NamedExpr],
    aggregates: &[NamedAggregate],
    projection: &[SelectItem],
) -> Scope {
    let is_alias = |name: &str| {
        projection.iter().any(
            |item| matches!(item, SelectItem::ExprWithAlias { alias, .. } if alias.value == name),
        )
    };
    let mut columns = Vec::with_capacity(group_by.len() + aggregates.len());
    let mut ordinal = 0;
    for g in group_by {
        columns.push(ScopeColumn {
            entry: None,
            optional: false,
            column: ColumnInfo {
                name: g.name.clone(),
                ty: g.expr.result_type(),
                nullable: true,
            },
            ordinal,
            qualified_only: false,
            schema: None,
            case_known: false,
        });
        ordinal += 1;
    }
    for a in aggregates {
        columns.push(ScopeColumn {
            entry: None,
            optional: false,
            column: ColumnInfo {
                name: a.name.clone(),
                ty: a.agg.result_type(),
                nullable: !matches!(a.agg, AggregateExpr::Count { .. }),
            },
            ordinal,
            qualified_only: !is_alias(&a.name),
            schema: None,
            case_known: false,
        });
        ordinal += 1;
    }
    Scope {
        columns,
        outer: None,
    }
}

/// Lower a non-aggregate SQL function call `f(args)` to [`Expr::FuncCall`].
///
/// Reaching here means the function is in **scalar position** (aggregate calls are
/// handled by [`lower_aggregate_call`] in the SELECT/HAVING aggregate path), so a bare
/// aggregate name here is a misuse and is rejected. Scalar functions resolve their
/// `return_ty` from the shared builtin registry — the *same* registry the Volcano
/// executor dispatches through, so definition and lowering stay single-sourced. Unknown
/// names still lower (the DataFusion path may serve them via its own function set, and the
/// Volcano path raises a clear `UnknownFunction` at execution rather than at parse).
fn lower_scalar_function(
    f: &sqlparser::ast::Function,
    scope: &Scope,
    ctx: &mut LoweringCtx,
) -> Result<Expr, FrontendError> {
    // TD-187: a windowed call (`… OVER (…)`) is NOT a plain scalar function —
    // lowering it here would silently DROP the window spec (partition/order/
    // frame) and produce a plain `Expr::FuncCall`, which the DataFusion-side
    // fallback either mis-evaluates (for a name that happens to also be a
    // registered scalar builtin) or declines on (for LAG/LEAD/RANK/etc.,
    // which aren't registered as scalars) — decline unconditionally instead,
    // every window function needs DataFusion's real window executor, and
    // `ctx.sql()` reaches it once this frontend backs off.
    if f.over.is_some() {
        return Err(FrontendError::Unsupported(
            "window function (requires DataFusion's window executor)".into(),
        ));
    }

    let raw_name = f.name.to_string();
    // `abs(x) FILTER (WHERE p)`: PostgreSQL refuses a FILTER clause on a
    // function that is not an aggregate (42809). Lowering the call without it
    // would answer as if the clause were absent.
    if f.filter.is_some() {
        return Err(FrontendError::Unsupported(format!(
            "FILTER specified, but {} is not an aggregate function",
            raw_name.to_ascii_lowercase()
        )));
    }
    if matches!(
        raw_name.to_uppercase().as_str(),
        "COUNT" | "SUM" | "AVG" | "MIN" | "MAX"
    ) {
        return Err(FrontendError::Unsupported(
            "aggregate function in non-aggregate position".into(),
        ));
    }

    let args = match &f.args {
        FunctionArguments::List(list) => list
            .args
            .iter()
            .map(|fa| match fa {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => {
                    Ok(Operand::new(e, lower_expr(e, scope, ctx)?))
                }
                _ => Err(FrontendError::Unsupported(
                    "unsupported scalar function argument".into(),
                )),
            })
            .collect::<Result<Vec<_>, _>>()?,
        FunctionArguments::None => Vec::new(),
        FunctionArguments::Subquery(_) => {
            return Err(FrontendError::Unsupported(
                "subquery as function argument".into(),
            ));
        }
    };

    // COALESCE / NULLIF have NULL-aware semantics (short-circuit / equality-to-NULL)
    // that a generic eager `FuncCall` can't express, so lower them to their dedicated
    // `Expr` variants (the evaluator handles the three-valued logic natively).
    let function = raw_name.to_uppercase();
    let args = match function.as_str() {
        "NULLIF" => unify(args)?,
        "COALESCE" | "GREATEST" | "LEAST" => unify_results(&function, args)?,
        _ => args.into_iter().map(|operand| operand.expr).collect(),
    };
    match function.as_str() {
        "COALESCE" => return Ok(Expr::Coalesce(args)),
        // The registry declares both a double. Of UUIDs they are UUIDs. Of
        // texts they are texts in an upsert, whose assignment reads the type;
        // a query keeps the double for every one of them, so that the two
        // sides of a set operation agree (TD-RELCAST-1).
        "GREATEST" | "LEAST" => {
            let of_uuids = args
                .iter()
                .any(|arg| arg.result_type() == ProximaType::Uuid);
            if of_uuids || (ctx.upsert && all_certainly_text(args.iter())) {
                return Ok(Expr::FuncCall {
                    name: raw_name.to_ascii_lowercase(),
                    args,
                    return_ty: if of_uuids {
                        ProximaType::Uuid
                    } else {
                        ProximaType::String
                    },
                });
            }
        }
        "NULLIF" => {
            let [left, right] = <[Expr; 2]>::try_from(args).map_err(|_| {
                FrontendError::Unsupported("NULLIF requires exactly 2 arguments".into())
            })?;
            return Ok(Expr::NullIf {
                left: Box::new(left),
                right: Box::new(right),
            });
        }
        _ => {}
    }

    // Resolve the declared return type from the shared registry; unknown functions get a
    // permissive placeholder (the evaluator ignores `return_ty`, and the DataFusion path
    // re-derives types from Arrow — see `Expr::FuncCall` eval).
    let return_ty = proximadb_functions::builtins()
        .lookup_scalar(&raw_name)
        .map(|d| d.signature.return_ty.clone())
        .unwrap_or(ProximaType::String);

    Ok(Expr::FuncCall {
        name: raw_name.to_ascii_lowercase(),
        args,
        return_ty,
    })
}

fn lower_aggregate_call(
    f: &sqlparser::ast::Function,
    scope: &Scope,
) -> Result<AggregateExpr, FrontendError> {
    // TD-187: an aggregate-named function used as a WINDOW aggregate
    // (`avg(x) OVER (...)`) is not a plain GROUP BY aggregate — lowering it
    // here would drop the window spec and (best case) fail an unrelated
    // scope check, or (worst case) silently produce a whole-table aggregate
    // instead of a per-partition one. Decline unconditionally so it falls
    // through to DataFusion's real window executor, same reasoning as the
    // scalar-function guard in `lower_scalar_function`.
    if f.over.is_some() {
        return Err(FrontendError::Unsupported(
            "window aggregate (requires DataFusion's window executor)".into(),
        ));
    }
    let name = f.name.to_string().to_uppercase();
    // Detect DISTINCT and the argument(s).
    let (args, distinct) = match &f.args {
        FunctionArguments::List(list) => {
            let distinct = matches!(
                list.duplicate_treatment,
                Some(sqlparser::ast::DuplicateTreatment::Distinct)
            );
            let args = list
                .args
                .iter()
                .map(|fa| match fa {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => {
                        Ok(Some(lower_expr_sealed(e, scope)?))
                    }
                    FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => Ok(None),
                    FunctionArg::Unnamed(FunctionArgExpr::QualifiedWildcard(entry)) => {
                        scope.every_row_has(entry).map(|()| None)
                    }
                    // `HASH(* EXCLUDE(col))` -- a Snowflake extension. The
                    // options SELECT which columns the wildcard covers, so
                    // folding this into the bare-wildcard arm (`Ok(None)`)
                    // would aggregate over columns the query excluded.
                    FunctionArg::Unnamed(FunctionArgExpr::WildcardWithOptions(_)) => {
                        Err(FrontendError::Unsupported(
                            "wildcard with options in aggregate argument".into(),
                        ))
                    }
                    FunctionArg::Named { .. } | FunctionArg::ExprNamed { .. } => {
                        Err(FrontendError::Unsupported("named function arg".into()))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            (args, distinct)
        }
        FunctionArguments::None => (Vec::new(), false),
        FunctionArguments::Subquery(_) => {
            return Err(FrontendError::Unsupported("subquery in aggregate".into()));
        }
    };
    // `agg(x) FILTER (WHERE p)`: the aggregate sees only the rows where `p` is
    // TRUE. Lower it to `agg(CASE WHEN p THEN x END)` (no ELSE): a row where `p`
    // is FALSE or NULL contributes NULL, and COUNT(x)/SUM/AVG/MIN/MAX (with or
    // without DISTINCT) skip NULL inputs, so the result is exactly PostgreSQL's.
    // `count(*)` counts rows, not values, so it becomes
    // `count(CASE WHEN p THEN 1 END)`. A registry aggregate is not known to skip
    // NULLs, so a FILTER on one is declined rather than rewritten or dropped.
    let filter = match &f.filter {
        Some(predicate) => {
            if !matches!(name.as_str(), "COUNT" | "SUM" | "AVG" | "MIN" | "MAX") {
                return Err(FrontendError::Unsupported(format!(
                    "FILTER clause on aggregate {name}"
                )));
            }
            Some(lower_expr_sealed(predicate, scope)?)
        }
        None => None,
    };
    let args = match &filter {
        None => args,
        Some(predicate) => {
            let keep = |value: Expr| Expr::Case {
                branches: vec![(predicate.clone(), value)],
                otherwise: None,
            };
            let args = args
                .into_iter()
                .map(|a| match a {
                    Some(e) => Some(keep(e)),
                    // `count(*)`: count a non-NULL marker on the kept rows.
                    None => Some(keep(Expr::Literal {
                        value: ProximaValue::Int64(1),
                        ty: ProximaType::Int64,
                    })),
                })
                .collect::<Vec<_>>();
            if args.is_empty() {
                // `count()` with no argument list behaves as `count(*)`.
                vec![Some(keep(Expr::Literal {
                    value: ProximaValue::Int64(1),
                    ty: ProximaType::Int64,
                }))]
            } else {
                args
            }
        }
    };
    Ok(match name.as_str() {
        "COUNT" => match args.as_slice() {
            [None] => AggregateExpr::Count {
                arg: None,
                distinct: false,
            },
            [Some(e)] => AggregateExpr::Count {
                arg: Some(e.clone()),
                distinct,
            },
            [] => AggregateExpr::Count {
                arg: None,
                distinct: false,
            },
            _ => {
                return Err(FrontendError::Unsupported(
                    "COUNT with multiple args".into(),
                ));
            }
        },
        "SUM" => match args.as_slice() {
            [Some(e)] => AggregateExpr::Sum {
                arg: e.clone(),
                distinct,
            },
            _ => {
                return Err(FrontendError::Unsupported(
                    "SUM with wrong arg count".into(),
                ));
            }
        },
        "AVG" => match args.as_slice() {
            [Some(e)] => AggregateExpr::Avg {
                arg: e.clone(),
                distinct,
            },
            _ => {
                return Err(FrontendError::Unsupported(
                    "AVG with wrong arg count".into(),
                ));
            }
        },
        "MIN" => match args.as_slice() {
            [Some(e)] => AggregateExpr::Min { arg: e.clone() },
            _ => {
                return Err(FrontendError::Unsupported(
                    "MIN with wrong arg count".into(),
                ));
            }
        },
        "MAX" => match args.as_slice() {
            [Some(e)] => AggregateExpr::Max { arg: e.clone() },
            _ => {
                return Err(FrontendError::Unsupported(
                    "MAX with wrong arg count".into(),
                ));
            }
        },
        // A non-builtin aggregate: resolve it against the shared registry (the same one the
        // Volcano executor accumulates through, and the DataFusion AggregateUDF adapter binds).
        // Unknown names still error clearly.
        other => {
            if let Some(def) = proximadb_functions::builtins().lookup_aggregate(other) {
                let lowered = args
                    .into_iter()
                    .map(|a| {
                        a.ok_or_else(|| {
                            FrontendError::Unsupported(
                                "wildcard argument in custom aggregate".into(),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                return Ok(AggregateExpr::Custom {
                    name: other.to_ascii_lowercase(),
                    args: lowered,
                    distinct,
                    return_ty: def.signature.return_ty.clone(),
                });
            }
            return Err(FrontendError::Unsupported(format!(
                "aggregate function {}",
                other
            )));
        }
    })
}

// =========================================================================
// ORDER BY + LIMIT
// =========================================================================

/// What a sort key needs of a SELECT beside its plan: the columns its FROM clause has,
/// and for each output the one of them that it is, if it is one.
struct SortSources {
    from: Scope,
    outputs: Vec<Option<usize>>,
}

/// Refuses a sort expression in which a bare name would be read from an output that is
/// another column than the one the name means in the FROM clause.
fn names_are_their_outputs(
    expr: &SqlExpr,
    from: &Scope,
    outputs: &Scope,
    sources: &[Option<usize>],
) -> Result<(), FrontendError> {
    let mut refused = None;
    let _ = sqlparser::ast::visit_expressions(expr, |part: &SqlExpr| {
        let SqlExpr::Identifier(_) = part else {
            return std::ops::ControlFlow::Continue(());
        };
        let output = lower_expr_sealed(part, outputs);
        match (lower_expr_sealed(part, from), output) {
            (Err(error @ FrontendError::AmbiguousColumn(_)), _) => refused = Some(error),
            (Ok(Expr::Column(meant)), Ok(Expr::Column(read)))
                if sources.get(read.ordinal) != Some(&Some(meant.ordinal)) =>
            {
                refused = Some(FrontendError::Unsupported(format!(
                    "ORDER BY {expr}, which is not over the select list"
                )));
            }
            _ => return std::ops::ControlFlow::Continue(()),
        }
        std::ops::ControlFlow::Break(())
    });
    refused.map_or(Ok(()), Err)
}

fn apply_order_by(
    plan: LogicalNode,
    order_by: &sqlparser::ast::OrderBy,
    sources: Option<&SortSources>,
) -> Result<LogicalNode, FrontendError> {
    let exprs = match &order_by.kind {
        OrderByKind::Expressions(e) => e,
        OrderByKind::All(_) => {
            return Err(FrontendError::Unsupported("ORDER BY ALL".into()));
        }
    };
    let scope = Scope::from_schema(&plan.output_schema());
    let from = sources.map(|sources| &sources.from);
    let sources = sources.map_or(&[][..], |sources| &sources.outputs);
    let mut keys = Vec::with_capacity(exprs.len());
    for o in exprs {
        // A bare name means an output column, and else nothing. Anything else means
        // columns of the FROM clause, and an output stands for one only if its
        // expression is that column.
        // Parentheses do not change what a key means.
        let mut written = &o.expr;
        while let SqlExpr::Nested(inner) = written {
            written = inner;
        }
        let expr = match written {
            SqlExpr::Value(ValueWithSpan {
                value: SqlValue::Number(position, _),
                ..
            }) if position.bytes().all(|digit| digit.is_ascii_digit()) => {
                let column = position
                    .parse::<usize>()
                    .ok()
                    .and_then(|position| position.checked_sub(1))
                    .and_then(|index| scope.columns.get(index))
                    .ok_or_else(|| {
                        FrontendError::InvalidLiteral(format!(
                            "ORDER BY position {position} is outside the select list"
                        ))
                    })?;
                Expr::column(ColumnRef {
                    name: column.column.name.clone(),
                    ordinal: column.ordinal,
                    ty: column.column.ty.clone(),
                    nullable: column.column.nullable,
                })
            }
            SqlExpr::Identifier(ident) => match lower_expr_sealed(written, &scope) {
                // `SELECT id, id ... ORDER BY id` is one column twice.
                Err(FrontendError::AmbiguousColumn(name)) => {
                    let mut named = scope.columns.iter().filter(|c| {
                        part_names(&ident.value, ident.quote_style.is_some(), &c.column.name)
                    });
                    let first = named.next();
                    let source = |c: &ScopeColumn| sources.get(c.ordinal).copied().flatten();
                    match first {
                        Some(first)
                            if source(first).is_some()
                                && named.all(|other| source(other) == source(first)) =>
                        {
                            Expr::column(first.column_ref())
                        }
                        _ => return Err(FrontendError::AmbiguousColumn(name)),
                    }
                }
                other => other?,
            },
            SqlExpr::CompoundIdentifier(parts) => {
                let Some(from) = from else {
                    let qualifier = parts.iter().rev().nth(1);
                    return Err(FrontendError::MissingFromEntry(
                        qualifier.map_or_else(String::new, |part| part.value.clone()),
                    ));
                };
                let source = match lower_expr_sealed(written, from)? {
                    Expr::Column(column) => Some(column.ordinal),
                    _ => None,
                };
                let output = scope
                    .columns
                    .iter()
                    .find(|c| source.is_some() && sources.get(c.ordinal) == Some(&source));
                let Some(output) = output else {
                    return Err(FrontendError::Unsupported(format!(
                        "ORDER BY {}, which is not in the select list",
                        o.expr
                    )));
                };
                Expr::column(output.column_ref())
            }
            _ => {
                if let Some(from) = from {
                    names_are_their_outputs(written, from, &scope, sources)?;
                }
                lower_expr_sealed(written, &scope)?
            }
        };
        let descending = match &o.options.sort {
            None | Some(sqlparser::ast::OrderBySort::Asc) => false,
            Some(sqlparser::ast::OrderBySort::Desc) => true,
            Some(sqlparser::ast::OrderBySort::Using(_)) => {
                return Err(FrontendError::Unsupported("ORDER BY USING".into()));
            }
        };
        let nulls_first = match o.options.nulls_first {
            Some(b) => b,
            None => descending, // ASC → NULLS LAST, DESC → NULLS FIRST
        };
        keys.push(SortKey {
            expr,
            descending,
            nulls_first,
        });
    }
    Ok(LogicalNode::Sort {
        input: Box::new(plan),
        keys,
    })
}

fn apply_limit(plan: LogicalNode, lc: &LimitClause) -> Result<LogicalNode, FrontendError> {
    match lc {
        LimitClause::LimitOffset {
            limit,
            offset,
            limit_by,
        } => {
            if !limit_by.is_empty() {
                return Err(FrontendError::Unsupported("LIMIT BY".into()));
            }
            let limit_val = match limit {
                Some(SqlExpr::Value(ValueWithSpan {
                    value: SqlValue::Number(s, _),
                    ..
                })) => Some(
                    s.parse::<u64>()
                        .map_err(|e| FrontendError::InvalidLiteral(format!("LIMIT: {e}")))?,
                ),
                Some(_) => {
                    return Err(FrontendError::Unsupported("LIMIT with non-literal".into()));
                }
                None => None,
            };
            let offset_val = match offset {
                Some(off) => match &off.value {
                    SqlExpr::Value(ValueWithSpan {
                        value: SqlValue::Number(s, _),
                        ..
                    }) => s
                        .parse::<u64>()
                        .map_err(|e| FrontendError::InvalidLiteral(format!("OFFSET: {e}")))?,
                    _ => {
                        return Err(FrontendError::Unsupported("OFFSET with non-literal".into()));
                    }
                },
                None => 0,
            };
            Ok(LogicalNode::Limit {
                input: Box::new(plan),
                limit: limit_val,
                offset: offset_val,
            })
        }
        LimitClause::OffsetCommaLimit { offset, limit } => {
            let offset_val = parse_literal_u64(offset)?;
            let limit_val = parse_literal_u64(limit)?;
            Ok(LogicalNode::Limit {
                input: Box::new(plan),
                limit: Some(limit_val),
                offset: offset_val,
            })
        }
    }
}

fn parse_literal_u64(e: &SqlExpr) -> Result<u64, FrontendError> {
    match e {
        SqlExpr::Value(ValueWithSpan {
            value: SqlValue::Number(s, _),
            ..
        }) => s
            .parse::<u64>()
            .map_err(|err| FrontendError::InvalidLiteral(err.to_string())),
        _ => Err(FrontendError::Unsupported(
            "LIMIT/OFFSET with non-literal".into(),
        )),
    }
}

// =========================================================================
// Scope: resolves identifier references to column ordinals
// =========================================================================

/// Tracks the columns in the current relation. Builds an ordinal
/// index from `(table_alias?, column_name)` to `ColumnRef`.
#[derive(Debug, Clone)]
struct Scope {
    columns: Vec<ScopeColumn>,
    /// The scope of the query around a subquery: asked only for a name that no entry
    /// of this one has.
    outer: Option<Box<Scope>>,
}

#[derive(Debug, Clone)]
struct ScopeColumn {
    /// The entry of the FROM clause it is a column of; none for an output column.
    entry: Option<EntryName>,
    /// Whether the entry is on a side of an outer join that may have no row.
    optional: bool,
    column: ColumnInfo,
    /// Position in the combined relation (used as the `ordinal`
    /// in resulting `ColumnRef`s).
    ordinal: usize,
    /// Reachable only as `table.column`, never unqualified (TD-DML-3: the
    /// `EXCLUDED` pseudo-row of `INSERT … ON CONFLICT DO UPDATE`).
    qualified_only: bool,
    /// The schema `table` may be written with: none for an alias, a derived table
    /// or an output column.
    schema: Option<String>,
    /// Whether its name is the catalog's own spelling. An output column of a subquery, or one
    /// that an alias names, keeps the case it was written in and not whether it had quotes.
    case_known: bool,
}

/// The name of a FROM entry, by where it comes from.
#[derive(Debug, Clone)]
enum EntryName {
    /// As the statement writes it: without quotes it means its lower case.
    Written(Ident),
    /// From the catalog, or from a caller that has lost the quotes: a reference names it
    /// in any case, since which case was meant is not known.
    Resolved(String),
}

impl EntryName {
    fn text(&self) -> &str {
        match self {
            Self::Written(name) => &name.value,
            Self::Resolved(name) => name,
        }
    }

    /// Whether a reference that names this entry also leaves no doubt of its case.
    fn is_spelled(&self, written: &Ident) -> bool {
        match self {
            Self::Written(_) => self.is_named_by(written),
            Self::Resolved(name) => *name == written.value,
        }
    }

    fn is_named_by(&self, written: &Ident) -> bool {
        let quoted = written.quote_style.is_some();
        match self {
            Self::Written(name) => {
                meant(&written.value, quoted) == meant(&name.value, name.quote_style.is_some())
            }
            Self::Resolved(name) => part_names(&written.value, false, name),
        }
    }
}

impl ScopeColumn {
    /// Whether a written qualifier names this column's entry.
    fn is_of(&self, written: &Ident) -> bool {
        self.entry
            .as_ref()
            .is_some_and(|entry| entry.is_named_by(written))
    }

    fn column_ref(&self) -> ColumnRef {
        ColumnRef {
            name: self.column.name.clone(),
            ordinal: self.ordinal,
            ty: self.column.ty.clone(),
            nullable: self.column.nullable,
        }
    }
}

/// The schema of a table named without one.
const DEFAULT_SCHEMA: &str = "public";

/// The name that a written one means: without quotes its lower case.
fn meant(name: &str, quoted: bool) -> Cow<'_, str> {
    if quoted || !ident_case_fold_enabled() {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(name.to_ascii_lowercase())
    }
}

/// Whether a written schema or table part names `name`.
fn part_names(written: &str, quoted: bool, name: &str) -> bool {
    written == name || (!quoted && ident_case_fold_enabled() && written.eq_ignore_ascii_case(name))
}

/// The name a FROM entry exposes: its alias, else the last part of the table name,
/// with the schema it may then be written with.
fn exposed_name(factor: &TableFactor) -> Option<(Option<String>, Ident)> {
    match factor {
        TableFactor::Table {
            alias: Some(alias), ..
        }
        | TableFactor::Derived {
            alias: Some(alias), ..
        } => Some((None, alias.name.clone())),
        TableFactor::Table { name, .. } => {
            let mut parts = name.0.iter().rev().map(|part| part.as_ident());
            let table = parts.next().flatten()?.clone();
            let schema = match parts.next() {
                Some(schema) => schema?.value.clone(),
                None => DEFAULT_SCHEMA.to_string(),
            };
            Some((Some(schema), table))
        }
        _ => None,
    }
}

impl Scope {
    fn empty() -> Self {
        Self {
            columns: Vec::new(),
            outer: None,
        }
    }

    fn from_table(entry: EntryName, schema: &RelationalSchema) -> Self {
        Self {
            columns: schema
                .columns
                .iter()
                .enumerate()
                .map(|(i, c)| ScopeColumn {
                    entry: Some(entry.clone()),
                    optional: false,
                    column: c.clone(),
                    ordinal: i,
                    qualified_only: false,
                    schema: None,
                    case_known: false,
                })
                .collect(),
            outer: None,
        }
    }

    /// `count(b.*)` is `count(*)` where each row has one of `b`. An outer join gives rows
    /// that have none, and nothing here tells them from a row of NULLs.
    fn every_row_has(&self, entry: &ObjectName) -> Result<(), FrontendError> {
        if self.starred(entry)?.iter().any(|column| column.optional) {
            return Err(count_beside_outer_join(entry));
        }
        Ok(())
    }

    /// The scope of a table named without an alias, which may also be written
    /// with its schema.
    fn of_table(mut self, schema: Option<String>, renamed: bool) -> Self {
        for column in &mut self.columns {
            column.schema = schema.clone();
            column.case_known = !renamed;
        }
        self
    }

    fn from_schema(schema: &RelationalSchema) -> Self {
        Self {
            columns: schema
                .columns
                .iter()
                .enumerate()
                .map(|(i, c)| ScopeColumn {
                    entry: None,
                    optional: false,
                    column: c.clone(),
                    ordinal: i,
                    qualified_only: false,
                    schema: None,
                    case_known: false,
                })
                .collect(),
            outer: None,
        }
    }

    /// The scope inside a subquery of `outer`, over the row `outer ++ self`.
    fn within(&self, outer: &Scope) -> Scope {
        let mut inner = self.clone();
        for column in &mut inner.columns {
            column.ordinal += outer.columns.len();
        }
        inner.outer = Some(Box::new(outer.clone()));
        inner
    }

    fn concat(&self, other: &Scope) -> Scope {
        let mut combined = self.clone();
        let offset = combined.columns.len();
        for sc in &other.columns {
            combined.columns.push(ScopeColumn {
                entry: sc.entry.clone(),
                optional: sc.optional,
                column: sc.column.clone(),
                ordinal: sc.ordinal + offset,
                qualified_only: sc.qualified_only,
                schema: sc.schema.clone(),
                case_known: sc.case_known,
            });
        }
        combined
    }

    /// The columns that a name without its table reaches, which `*` lists.
    fn visible(&self) -> impl Iterator<Item = &ScopeColumn> {
        self.columns.iter().filter(|column| !column.qualified_only)
    }

    fn all_columns(&self) -> Vec<ColumnRef> {
        self.visible()
            .map(|sc| ColumnRef {
                name: sc.column.name.clone(),
                ordinal: sc.ordinal,
                ty: sc.column.ty.clone(),
                nullable: sc.column.nullable,
            })
            .collect()
    }

    /// Resolve an unqualified column reference. Exact (declared-case) match
    /// wins; when the reference was UNQUOTED and nothing matched exactly, a
    /// unique case-insensitive match resolves (TD-OLAP-18 ANSI folding).
    fn resolve_unqualified(&self, name: &str, quoted: bool) -> Result<ColumnRef, FrontendError> {
        let here = match self.resolve_unqualified_exact(name) {
            Err(FrontendError::ColumnNotFound(_)) if !quoted && ident_case_fold_enabled() => {
                self.resolve_unqualified_folded(name)
            }
            other => other,
        };
        match (here, &self.outer) {
            (Err(FrontendError::ColumnNotFound(_)), Some(outer)) => {
                outer.resolve_unqualified(name, quoted)
            }
            (here, _) => here,
        }
    }

    /// Case-insensitive resolution for an unquoted reference that had no exact
    /// match. Distinct case-variant column names (`Foo` AND `foo` in scope) are
    /// ambiguous — resolution stays strict rather than guessing.
    fn resolve_unqualified_folded(&self, name: &str) -> Result<ColumnRef, FrontendError> {
        let mut declared: Option<&str> = None;
        for c in self.columns.iter().filter(|c| !c.qualified_only) {
            if c.column.name.eq_ignore_ascii_case(name) {
                match declared {
                    Some(d) if d != c.column.name => {
                        return Err(FrontendError::AmbiguousColumn(name.into()));
                    }
                    _ => declared = Some(&c.column.name),
                }
            }
        }
        match declared {
            Some(d) => self.resolve_unqualified_exact(d),
            None => Err(FrontendError::ColumnNotFound(name.into())),
        }
    }

    fn resolve_unqualified_exact(&self, name: &str) -> Result<ColumnRef, FrontendError> {
        let hits: Vec<&ScopeColumn> = self
            .columns
            .iter()
            .filter(|c| !c.qualified_only && c.column.name == name)
            .collect();
        match hits.len() {
            0 => Err(FrontendError::ColumnNotFound(name.into())),
            1 => Ok(ColumnRef {
                name: hits[0].column.name.clone(),
                ordinal: hits[0].ordinal,
                ty: hits[0].column.ty.clone(),
                nullable: hits[0].column.nullable,
            }),
            _ => Err(FrontendError::AmbiguousColumn(name.into())),
        }
    }

    /// Resolve a `table.column` or `schema.table.column` reference. Exact match
    /// wins; when the COLUMN part was unquoted and nothing matched exactly, the
    /// pair resolves case-insensitively (TD-OLAP-18 ANSI folding; the entry's name
    /// by [`ScopeColumn::is_of`]). A reference two entries answer is refused.
    ///
    /// An entry of this scope hides the outer one of its name, with all its columns.
    fn resolve_qualified(
        &self,
        schema: Option<(&str, bool)>,
        table: &Ident,
        column: &Ident,
    ) -> Result<ColumnRef, FrontendError> {
        match (
            self.resolve_qualified_here(schema, table, column),
            &self.outer,
        ) {
            (Err(FrontendError::MissingFromEntry(_)), Some(outer)) => {
                outer.resolve_qualified(schema, table, column)
            }
            (here, _) => here,
        }
    }

    /// The columns of the entry that `schema.table` names; of more than one entry where the
    /// reference leaves the choice open.
    fn entry_columns(&self, schema: Option<(&str, bool)>, table: &Ident) -> Vec<&ScopeColumn> {
        let named: Vec<&ScopeColumn> = self
            .columns
            .iter()
            .filter(|c| {
                schema.is_none_or(|(written, quoted)| {
                    c.schema
                        .as_deref()
                        .is_some_and(|of_entry| part_names(written, quoted, of_entry))
                })
            })
            .collect();
        // `EXCLUDED` beside a target named "Excluded": the exact spelling wins.
        let is_spelled = |c: &ScopeColumn| c.entry.as_ref().is_some_and(|e| e.is_spelled(table));
        let spelled = named.iter().any(|c| is_spelled(c));
        let of_entry = |c: &ScopeColumn| {
            if spelled {
                is_spelled(c)
            } else {
                c.is_of(table)
            }
        };
        named.into_iter().filter(|c| of_entry(c)).collect()
    }

    /// The columns that the `t` of a `t.*` names.
    fn starred(&self, entry: &ObjectName) -> Result<Vec<&ScopeColumn>, FrontendError> {
        let mut parts = entry.0.iter().rev().map(|part| part.as_ident());
        let missing = || FrontendError::MissingFromEntry(entry.to_string());
        let table = parts.next().flatten().ok_or_else(missing)?;
        let schema = match parts.next() {
            Some(schema) => Some(schema.ok_or_else(missing)?),
            None => None,
        };
        let schema = schema.map(|s| (s.value.as_str(), s.quote_style.is_some()));
        let columns = self.entry_columns(schema, table);
        match columns.as_slice() {
            [] => match &self.outer {
                Some(outer) => outer.starred(entry),
                None => Err(missing()),
            },
            [first, rest @ ..] if rest.iter().any(|c| c.schema != first.schema) => Err(refused(
                "42P09",
                FrontendError::AmbiguousTable(table.value.clone()).to_string(),
            )),
            _ => Ok(columns),
        }
    }

    fn resolve_qualified_here(
        &self,
        schema: Option<(&str, bool)>,
        table: &Ident,
        column: &Ident,
    ) -> Result<ColumnRef, FrontendError> {
        let entry = self.entry_columns(schema, table);
        let mut hits: Vec<&ScopeColumn> = entry
            .iter()
            .copied()
            .filter(|c| c.column.name == column.value)
            .collect();
        if hits.is_empty() {
            let quoted = column.quote_style.is_some();
            hits = entry
                .iter()
                .copied()
                .filter(|c| part_names(&column.value, quoted, &c.column.name))
                .collect();
        }
        match hits.as_slice() {
            [hit] => Ok(ColumnRef {
                name: hit.column.name.clone(),
                ordinal: hit.ordinal,
                ty: hit.column.ty.clone(),
                nullable: hit.column.nullable,
            }),
            [first, rest @ ..] => Err(if rest.iter().any(|c| c.schema != first.schema) {
                FrontendError::AmbiguousTable(table.value.clone())
            } else {
                FrontendError::AmbiguousColumn(format!("{}.{}", table.value, column.value))
            }),
            [] => {
                // Above a projection no entry has a name; there the column is what is missing.
                let has_entries = self.columns.iter().any(|c| c.entry.is_some());
                // A written schema leaves no such doubt: only its entries can be meant.
                let unknown = (has_entries || schema.is_some()) && entry.is_empty();
                Err(if unknown {
                    FrontendError::MissingFromEntry(table.value.clone())
                } else {
                    FrontendError::ColumnNotFound(format!("{}.{}", table.value, column.value))
                })
            }
        }
    }
}

// =========================================================================
// INSERT … ON CONFLICT DO UPDATE lowering (TD-DML-3)
// =========================================================================

/// Lower one `INSERT … ON CONFLICT DO UPDATE` `SET` value or `WHERE` condition
/// into an engine-neutral [`Expr`] evaluated by [`Expr::eval`] — the SAME
/// `lower_expr` (and so the same scalar grammar and builtins) the SELECT path
/// uses, so DML does not grow a second expression evaluator.
///
/// The row the result evaluates against is the EXISTING row's columns
/// (ordinals `0..n`, in `schema` order) followed by the PROPOSED row's columns
/// (ordinals `n..2n`). An existing-row column resolves as `col` or
/// `target_qualifier.col`; a proposed-row column only as `EXCLUDED.col`
/// (case-insensitive, like PostgreSQL's unquoted `excluded`).
///
/// As in PostgreSQL, an unqualified name the table carries is ambiguous
/// (42702): `EXCLUDED` has every column of the table, so `SET i = i`,
/// `SET t = t || 'x'` and `WHERE i = 10` name two rows — the write names
/// the existing row as `c1.i` and the proposed one as `EXCLUDED.i`. (The
/// lowering used to read the unqualified name as the existing row and apply
/// the write; PostgreSQL refuses it.)
pub fn lower_on_conflict_expr(
    expr: &SqlExpr,
    target_qualifier: &str,
    schema: &RelationalSchema,
) -> Result<Expr, FrontendError> {
    let entry = |name: &str| EntryName::Resolved(name.to_string());
    let existing = Scope::from_table(entry(target_qualifier), schema);
    let mut excluded = Scope::from_table(entry(ON_CONFLICT_EXCLUDED), schema);
    for column in &mut excluded.columns {
        column.qualified_only = true;
    }
    let scope = existing.concat(&excluded);
    let mut expr = expr.clone();
    if let Some(name) = unqualified_table_column(&expr, schema) {
        return Err(FrontendError::AmbiguousColumn(name));
    }
    // `EXCLUDED` is a keyword-like pseudo-table: fold its unquoted spelling so
    // resolution does not depend on the identifier case-fold gate.
    let _ = sqlparser::ast::visit_expressions_mut(&mut expr, |e| {
        if let SqlExpr::CompoundIdentifier(parts) = e
            && let Some(first) = parts.first_mut()
            && first.quote_style.is_none()
            && first.value.eq_ignore_ascii_case(ON_CONFLICT_EXCLUDED)
        {
            first.value = ON_CONFLICT_EXCLUDED.to_string();
        }
        // A text column says its type, so that beside a number it is refused
        // whatever the row holds: a NULL cell compares with anything.
        if let SqlExpr::CompoundIdentifier(parts) = e
            && let Some(name) = parts.last()
            && scope
                .columns
                .iter()
                .find(|column| {
                    column.column.name == name.value
                        || (name.quote_style.is_none()
                            && ident_case_fold_enabled()
                            && column.column.name.eq_ignore_ascii_case(&name.value))
                })
                .is_some_and(|column| column.column.ty == ProximaType::String)
        {
            *e = SqlExpr::Cast {
                kind: sqlparser::ast::CastKind::DoubleColon,
                expr: Box::new(e.clone()),
                data_type: SqlDataType::Text,
                format: None,
            };
        }
        std::ops::ControlFlow::<()>::Continue(())
    });
    let mut ctx = LoweringCtx {
        upsert: true,
        ..LoweringCtx::sealed()
    };
    let lowered = lower_expr(&expr, &scope, &mut ctx)?;
    lowered_no_hoist(lowered, &ctx)
}

/// The pseudo-table naming the proposed row inside `ON CONFLICT DO UPDATE`.
const ON_CONFLICT_EXCLUDED: &str = "excluded";

/// The declared name of the first unqualified identifier in `expr` that names
/// a column of the table — exactly, or (unquoted, under the case-fold gate)
/// by a fold — as a `DO UPDATE` expression would resolve it; `None` when
/// every unqualified name is something else.
fn unqualified_table_column(expr: &SqlExpr, schema: &RelationalSchema) -> Option<String> {
    let mut found: Option<String> = None;
    let _ = sqlparser::ast::visit_expressions(expr, |candidate: &SqlExpr| {
        if let SqlExpr::Identifier(ident) = candidate
            && let Some(column) = schema.columns.iter().find(|column| {
                column.name == ident.value
                    || (ident.quote_style.is_none()
                        && ident_case_fold_enabled()
                        && column.name.eq_ignore_ascii_case(&ident.value))
            })
        {
            found = Some(column.name.clone());
            return std::ops::ControlFlow::Break(());
        }
        std::ops::ControlFlow::<()>::Continue(())
    });
    found
}

// =========================================================================
// CREATE FUNCTION body lowering (F5)
// =========================================================================

/// Lower a SQL-language function body — a scalar expression over the function's parameters —
/// into an engine-neutral [`Expr`]. Each parameter is exposed as a column (parameter `i` →
/// ordinal `i`) so the body references it by name; the resulting `Expr` feeds
/// `proximadb_functions::sql_bodied_scalar` to register a `CREATE FUNCTION` as a registry
/// function that runs on both engines (F5).
///
/// Uses the SAME `lower_expr` the SELECT path uses, so a function body supports the full scalar
/// grammar (arithmetic, builtins, CASE, …). Parse errors and references to unknown parameters
/// return a clear [`FrontendError`].
pub fn lower_function_body(
    body_sql: &str,
    params: &[(String, ProximaType)],
) -> Result<Expr, FrontendError> {
    let columns: Vec<ColumnInfo> = params
        .iter()
        .map(|(name, ty)| ColumnInfo::new(name.clone(), ty.clone(), true))
        .collect();
    let schema = RelationalSchema::new(columns);
    let scope = Scope::from_schema(&schema);

    let mut parser = Parser::new(&GenericDialect {})
        .try_with_sql(body_sql)
        .map_err(|e| FrontendError::Parse(format!("function body: {e}")))?;
    let expr = parser
        .parse_expr()
        .map_err(|e| FrontendError::Parse(format!("function body: {e}")))?;
    lower_expr_sealed(&expr, &scope)
}

// =========================================================================
// Tests
// =========================================================================

#[cfg(test)]
mod kill_switch_liveness {
    // nextest runs each test in its own process, so env mutation here
    // cannot leak into other tests.
    use super::*;

    /// TD-OLAP-18 / the env_kill_switch! design decision: the gate reads
    /// LIVE on every call. The e2e suite cannot guard this (it sets the
    /// var before server start, so a memoized gate would still pass it);
    /// this test is the negative control with teeth — a OnceLock-based
    /// implementation fails the second assert.
    #[test]
    fn gate_reads_live_between_toggles() {
        unsafe { std::env::remove_var("PROXIMADB_IDENT_CASE_FOLD") };
        assert!(ident_case_fold_enabled(), "default ON when unset");

        unsafe { std::env::set_var("PROXIMADB_IDENT_CASE_FOLD", "0") };
        assert!(
            !ident_case_fold_enabled(),
            "second read must observe the mid-process toggle — a memoized gate would still return true"
        );

        unsafe { std::env::remove_var("PROXIMADB_IDENT_CASE_FOLD") };
        assert!(ident_case_fold_enabled(), "removal restores the default");
    }
}

#[cfg(test)]
mod select_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn users_schema() -> RelationalSchema {
        RelationalSchema::new(vec![
            ColumnInfo::new("id", ProximaType::Int64, false),
            ColumnInfo::new("name", ProximaType::String, true),
            ColumnInfo::new("age", ProximaType::Int32, true),
        ])
    }

    fn orders_schema() -> RelationalSchema {
        RelationalSchema::new(vec![
            ColumnInfo::new("oid", ProximaType::Int64, false),
            ColumnInfo::new("uid", ProximaType::Int64, false),
            ColumnInfo::new("total", ProximaType::Float64, false),
        ])
    }

    fn catalog() -> InMemoryCatalog {
        let mut c = InMemoryCatalog::new();
        c.register("users", users_schema());
        c.register("orders", orders_schema());
        c
    }

    fn lower(sql: &str) -> LogicalNode {
        lower_sql(sql, &catalog()).unwrap_or_else(|e| panic!("lower failed: {e:?}"))
    }

    /// A text compared with a UUID is read as one, in every comparison, and a
    /// text compared with a text column is left as it is.
    #[test]
    fn a_text_beside_a_uuid_is_read_as_a_uuid() {
        let mut catalog = InMemoryCatalog::new();
        catalog.register(
            "t",
            RelationalSchema::new(vec![
                ColumnInfo::new("u", ProximaType::Uuid, true),
                ColumnInfo::new("s", ProximaType::String, true),
            ]),
        );
        const CAPITALS: &str = "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11";
        for (predicate, read) in [
            (format!("u = '{CAPITALS}'"), true),
            (format!("'{{{CAPITALS}}}' <> u"), true),
            (format!("u IN (NULL, '{CAPITALS}')"), true),
            (format!("u BETWEEN '{CAPITALS}' AND '{CAPITALS}'"), true),
            (format!("CASE u WHEN '{CAPITALS}' THEN 1 END = 1"), true),
            (
                format!("CASE WHEN s = 'a' THEN '{CAPITALS}' ELSE u END = u"),
                true,
            ),
            (
                format!("CASE WHEN s = 'a' THEN NULL ELSE u END = '{CAPITALS}'"),
                true,
            ),
            (format!("NULLIF(u, '{CAPITALS}') IS NULL"), true),
            (format!("COALESCE(u, '{CAPITALS}') IS NULL"), true),
            (format!("GREATEST(NULL, u) = '{CAPITALS}'"), true),
            (format!("LEAST(u, '{CAPITALS}') IS NULL"), true),
            (format!("s = '{CAPITALS}'"), false),
            (format!("GREATEST(s, 'a') = '{CAPITALS}'"), false),
        ] {
            let sql = format!("SELECT s FROM t WHERE {predicate}");
            let plan = format!("{:?}", lower_sql(&sql, &catalog).expect("a plan"));
            assert_eq!(plan.contains("Uuid(["), read, "{predicate}: {plan}");
            assert_eq!(plan.contains(CAPITALS), !read, "{predicate}: {plan}");
        }
        for predicate in [
            "u = s".to_string(),
            format!("u <> '{CAPITALS}'::text"),
            "1 = '1'::text".to_string(),
            "1 <> NULL::text".to_string(),
            "true IN ('a', NULL::text)".to_string(),
        ] {
            let error = lower_sql(&format!("SELECT s FROM t WHERE {predicate}"), &catalog);
            assert!(
                matches!(error, Err(FrontendError::UndefinedOperator(_))),
                "{predicate}: {error:?}"
            );
        }
        let mixed = "SELECT s FROM t WHERE CASE WHEN s = 'a' THEN u ELSE s END = 'a'";
        let error = lower_sql(mixed, &catalog);
        assert!(matches!(error, Err(FrontendError::Type(_))), "{error:?}");
        let error = lower_sql("SELECT s FROM t WHERE u = 'nope'", &catalog).unwrap_err();
        assert!(
            matches!(&error, FrontendError::InvalidUuid(text) if text == "nope"),
            "{error:?}"
        );
    }

    /// A text that an inner set operation read as a UUID has that type in the
    /// outer one too: read again as an untyped constant, it became a NULL.
    #[test]
    fn a_set_operation_over_a_set_operation_keeps_a_uuid() {
        let mut catalog = InMemoryCatalog::new();
        catalog.register(
            "t",
            RelationalSchema::new(vec![ColumnInfo::new("u", ProximaType::Uuid, true)]),
        );
        let sql = "SELECT 'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11' AS x FROM t \
                   UNION ALL SELECT u FROM t UNION ALL SELECT NULL FROM t";
        let plan = format!("{:?}", lower_sql(sql, &catalog).expect("a plan"));
        assert_eq!(plan.matches("Uuid([").count(), 1, "{plan}");
        assert_eq!(plan.matches("value: Null").count(), 1, "{plan}");
    }

    /// GREATEST and LEAST over texts are a text in an upsert, whose assignment
    /// to a column of another type reads it, a column of the table among them.
    #[test]
    fn greatest_of_texts_is_a_text_in_an_upsert() {
        let schema = RelationalSchema::new(vec![
            ColumnInfo::new("s", ProximaType::String, true),
            ColumnInfo::new("i", ProximaType::Int32, true),
        ]);
        for (sql, text) in [
            ("GREATEST(t.s, '4')", true),
            ("LEAST(t.s, EXCLUDED.s)", true),
            ("GREATEST(upper(t.s), NULL)", true),
            ("GREATEST('5'::text, '4'::text)", true),
            ("GREATEST(COALESCE(NULL, t.s), 'a')", true),
            ("GREATEST(t.i, 4)", false),
            (
                "GREATEST(CASE WHEN t.i > 9 THEN NULL ELSE t.i END, 4)",
                false,
            ),
        ] {
            let expr = sqlparser::parser::Parser::new(&sqlparser::dialect::GenericDialect {})
                .try_with_sql(sql)
                .and_then(|mut parser| parser.parse_expr())
                .expect("an expression");
            let lowered = lower_on_conflict_expr(&expr, "t", &schema).expect("a lowering");
            assert_eq!(lowered.result_type() == ProximaType::String, text, "{sql}");
        }
    }

    #[test]
    fn statistical_aggregate_in_grouped_ratio_declines_native_lowering() {
        let error = lower_sql(
            "SELECT uid, count(total), stddev_samp(total) / avg(total) FROM orders GROUP BY uid",
            &catalog(),
        )
        .unwrap_err();
        assert!(
            matches!(error, FrontendError::Unsupported(ref name) if name == "aggregate function STDDEV_SAMP"),
            "{error:?}"
        );
    }

    /// TD-DML-3: an ON CONFLICT expression sees the existing row
    /// (table-qualified) at ordinals 0..n and the proposed row only as
    /// `EXCLUDED.col` at n..2n. As in PostgreSQL, an unqualified name the
    /// table carries is ambiguous (42702): `EXCLUDED` has every column.
    #[test]
    fn on_conflict_expr_binds_existing_and_excluded_rows() {
        let schema = users_schema();
        let parse = |sql: &str| {
            Parser::new(&GenericDialect {})
                .try_with_sql(sql)
                .and_then(|mut p| p.parse_expr())
                .unwrap_or_else(|e| panic!("parse {sql}: {e}"))
        };
        let row: proximadb_relational_types::RelationalRow = vec![
            ProximaValue::Int64(1),
            ProximaValue::String("old".into()),
            ProximaValue::Int32(10),
            ProximaValue::Int64(1),
            ProximaValue::String("new".into()),
            ProximaValue::Int32(5),
        ];
        let eval = |sql: &str| {
            lower_on_conflict_expr(&parse(sql), "users", &schema)
                .unwrap_or_else(|e| panic!("lower {sql}: {e:?}"))
                .eval(&row, proximadb_functions::builtins())
                .unwrap_or_else(|e| panic!("eval {sql}: {e:?}"))
        };
        assert_eq!(eval("users.age + EXCLUDED.age"), ProximaValue::Int32(15));
        assert_eq!(eval("users.age + excluded.age"), ProximaValue::Int32(15));
        assert_eq!(eval("excluded.name"), ProximaValue::String("new".into()));
        assert_eq!(eval("users.name"), ProximaValue::String("old".into()));
        assert_eq!(eval("5"), ProximaValue::Int64(5));
        assert!(lower_on_conflict_expr(&parse("nobody.age"), "users", &schema).is_err());
        // Every unqualified reference to a column of the table is ambiguous,
        // in SET and in WHERE alike, exactly or (unquoted) by a fold.
        let ambiguous = |sql: &str| match lower_on_conflict_expr(&parse(sql), "users", &schema) {
            Err(FrontendError::AmbiguousColumn(name)) => name,
            other => panic!("{sql}: {other:?}"),
        };
        assert_eq!(ambiguous("age + excluded.age"), "age");
        assert_eq!(ambiguous("name"), "name");
        assert_eq!(ambiguous("name || 'x'"), "name");
        assert_eq!(ambiguous("AGE + 1"), "age");
        assert_eq!(ambiguous("users.age * AGE"), "age");
        assert_eq!(ambiguous("excluded.age + age"), "age");
        // The table-qualified name alone is not ambiguous.
        assert!(lower_on_conflict_expr(&parse("users.age + 1"), "users", &schema).is_ok());
        // A name that is no column is not: it is simply not found.
        assert!(matches!(
            lower_on_conflict_expr(&parse("nobody"), "users", &schema),
            Err(FrontendError::ColumnNotFound(_))
        ));
    }

    #[test]
    fn correlated_scalar_aggregate_allows_arithmetic_wrapper() {
        // TD-REL-LOWER-8 (TPC-H Q17): a correlated scalar aggregate wrapped in
        // scalar arithmetic (`0.5 * avg(total)`) must decorrelate — previously
        // only a BARE aggregate lowered; the `k *` wrapper declined.
        let wrapped = lower_sql(
            "SELECT id FROM users WHERE age < \
             (SELECT 0.5 * avg(total) FROM orders WHERE orders.uid = users.id)",
            &catalog(),
        );
        assert!(
            wrapped.is_ok(),
            "wrapped correlated scalar agg must lower: {wrapped:?}"
        );

        // No regression: the bare form still lowers.
        assert!(
            lower_sql(
                "SELECT id FROM users WHERE age < \
                 (SELECT avg(total) FROM orders WHERE orders.uid = users.id)",
                &catalog()
            )
            .is_ok()
        );

        // A non-aggregate scalar subquery projection is still not this path
        // (declines or takes the uncorrelated path) — the wrapper must contain
        // exactly one aggregate. `count` over an empty correlated group is still
        // declined (NULL-vs-0 bug).
        assert!(
            lower_sql(
                "SELECT id FROM users WHERE age < \
                 (SELECT count(total) FROM orders WHERE orders.uid = users.id)",
                &catalog()
            )
            .is_err(),
            "correlated COUNT still declines (empty-group NULL-vs-0)"
        );
    }

    fn parse_where(sql: &str) -> Option<SqlExpr> {
        let stmts = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
        match &stmts[0] {
            Statement::Query(q) => match &*q.body {
                SetExpr::Select(s) => s.selection.clone(),
                _ => None,
            },
            _ => None,
        }
    }

    #[test]
    fn comma_join_order_places_hub_between_disconnected_tables() {
        // TD-REL-LOWER-7 (Q9 shape): `a` and `b` share no direct equi-key; both
        // join only to the hub. FROM order [a, b, hub] would cross-join a×b, so
        // the reorder must move the hub between them → [a, hub, b], every
        // adjacency sharing an equi-key.
        let schema = |cols: &[&str]| {
            RelationalSchema::new(
                cols.iter()
                    .map(|c| ColumnInfo::new(*c, ProximaType::Int64, true))
                    .collect(),
            )
        };
        let a = Scope::from_table(
            EntryName::Resolved("a".into()),
            &schema(&["a_id", "a_href"]),
        );
        let b = Scope::from_table(
            EntryName::Resolved("b".into()),
            &schema(&["b_id", "b_href"]),
        );
        let hub = Scope::from_table(
            EntryName::Resolved("hub".into()),
            &schema(&["h_id", "h_val"]),
        );

        let scopes = [&a, &b, &hub];
        let w = parse_where(
            "SELECT 1 FROM a, b, hub WHERE a.a_href = hub.h_id AND b.b_href = hub.h_id",
        );
        assert_eq!(
            comma_join_order(&scopes, w.as_ref()),
            vec![0, 2, 1],
            "hub moves between the two otherwise-disconnected tables"
        );

        // An already fully-connected FROM order is reproduced unchanged.
        let scopes2 = [&a, &hub, &b];
        let w2 = parse_where(
            "SELECT 1 FROM a, hub, b WHERE a.a_href = hub.h_id AND b.b_href = hub.h_id",
        );
        assert_eq!(
            comma_join_order(&scopes2, w2.as_ref()),
            vec![0, 1, 2],
            "already-connected order is a no-op"
        );

        // No WHERE ⇒ identity (nothing to connect on).
        assert_eq!(comma_join_order(&scopes, None), vec![0, 1, 2]);
    }

    /// A `DATE 'YYYY-MM-DD'` typed literal lowers to the canonical
    /// `ProximaValue::Date` (days since the Unix epoch) — the same encoding the
    /// write path stores — so `col < DATE '…'` compares correctly against a
    /// Date32 column. Was `Unsupported("typed string literal")` before, which
    /// declined ~8 TPC-H native queries (Q1/Q3/Q5/Q10/Q12/…) at lowering.
    #[test]
    fn typed_date_literal_lowers_to_canonical_days() {
        let mut cat = InMemoryCatalog::new();
        cat.register(
            "events",
            RelationalSchema::new(vec![
                ColumnInfo::new("id", ProximaType::Int64, false),
                ColumnInfo::new("ts", ProximaType::Date, true),
            ]),
        );
        let plan = lower_sql("SELECT id FROM events WHERE ts < DATE '1995-03-15'", &cat)
            .expect("DATE literal must lower");
        // Reach the Filter predicate and confirm the RHS literal.
        fn find_date_literal(node: &LogicalNode) -> Option<i32> {
            fn in_expr(e: &Expr) -> Option<i32> {
                match e {
                    Expr::Literal {
                        value: ProximaValue::Date(d),
                        ..
                    } => Some(*d),
                    Expr::BinaryOp { left, right, .. } => in_expr(left).or_else(|| in_expr(right)),
                    Expr::Cast { expr, .. } | Expr::UnaryOp { expr, .. } => in_expr(expr),
                    _ => None,
                }
            }
            match node {
                LogicalNode::Filter { predicate, .. } => in_expr(predicate),
                LogicalNode::Project { input, .. } => find_date_literal(input),
                _ => None,
            }
        }
        assert_eq!(
            find_date_literal(&plan),
            Some(9204),
            "DATE '1995-03-15' must be 9204 days since epoch"
        );
        // A malformed date fails loud, not silently.
        assert!(matches!(
            lower_sql("SELECT id FROM events WHERE ts < DATE '1995-13-99'", &cat),
            Err(FrontendError::InvalidLiteral(_))
        ));
        // A non-DATE typed literal is still declined with its type named.
        assert!(matches!(
            lower_sql(
                "SELECT id FROM events WHERE ts < TIMESTAMP '1995-03-15 00:00:00'",
                &cat
            ),
            Err(FrontendError::Unsupported(_))
        ));
    }

    // --- Semi/Anti via uncorrelated IN / EXISTS / NOT EXISTS subqueries --------

    /// Strip the outer `Project` to reach the join/filter the WHERE produced.
    fn under_project(plan: LogicalNode) -> LogicalNode {
        match plan {
            LogicalNode::Project { input, .. } => *input,
            other => other,
        }
    }

    #[test]
    fn in_subquery_lowers_to_semi_join_with_equi_on() {
        // users.id(0) IN (SELECT uid FROM orders) → Semi join, ON id = orders.uid.
        // The subquery's lone column sits at ordinal 3 (users width = 3).
        let plan = under_project(lower(
            "SELECT name FROM users WHERE id IN (SELECT uid FROM orders)",
        ));
        match plan {
            LogicalNode::Join {
                kind: JoinKind::Semi,
                on: Some(Expr::BinaryOp { left, op, right }),
                ..
            } => {
                assert_eq!(op, BinaryOp::Eq);
                assert!(matches!(*left, Expr::Column(c) if c.ordinal == 0));
                assert!(matches!(*right, Expr::Column(c) if c.ordinal == 3));
            }
            other => panic!("expected Semi join with equi ON, got {other:?}"),
        }
    }

    #[test]
    fn exists_lowers_to_keyless_semi_join() {
        let plan = under_project(lower(
            "SELECT name FROM users WHERE EXISTS (SELECT oid FROM orders)",
        ));
        assert!(
            matches!(
                plan,
                LogicalNode::Join {
                    kind: JoinKind::Semi,
                    on: None,
                    ..
                }
            ),
            "EXISTS → keyless Semi join: {plan:?}"
        );
    }

    #[test]
    fn not_exists_lowers_to_keyless_anti_join() {
        let plan = under_project(lower(
            "SELECT name FROM users WHERE NOT EXISTS (SELECT oid FROM orders)",
        ));
        assert!(
            matches!(
                plan,
                LogicalNode::Join {
                    kind: JoinKind::Anti,
                    on: None,
                    ..
                }
            ),
            "NOT EXISTS → keyless Anti join: {plan:?}"
        );
    }

    #[test]
    fn where_subquery_and_plain_predicate_compose() {
        // `age > 25 AND id IN (subquery)` → Filter(age>25) over Semi join.
        let plan = under_project(lower(
            "SELECT name FROM users WHERE age > 25 AND id IN (SELECT uid FROM orders)",
        ));
        match plan {
            LogicalNode::Filter { input, predicate } => {
                assert!(matches!(
                    predicate,
                    Expr::BinaryOp {
                        op: BinaryOp::Gt,
                        ..
                    }
                ));
                assert!(matches!(
                    *input,
                    LogicalNode::Join {
                        kind: JoinKind::Semi,
                        ..
                    }
                ));
            }
            other => panic!("expected Filter over Semi join, got {other:?}"),
        }
    }

    #[test]
    fn not_in_subquery_lowers_to_null_aware_anti_join() {
        // `x NOT IN (subquery)` → AntiNullAware join with the equi ON (NULL-correct
        // via the executor's three-valued evaluation).
        let plan = under_project(lower(
            "SELECT name FROM users WHERE id NOT IN (SELECT uid FROM orders)",
        ));
        match plan {
            LogicalNode::Join {
                kind: JoinKind::AntiNullAware,
                on: Some(Expr::BinaryOp { op, .. }),
                ..
            } => assert_eq!(op, BinaryOp::Eq),
            other => panic!("expected AntiNullAware join with equi ON, got {other:?}"),
        }
    }

    #[test]
    fn correlated_in_subquery_is_decorrelated() {
        // (Was `correlated_subquery_is_declined` before Stage 3.) The subquery
        // references the outer `users.age` → can't lower in isolation → the
        // decorrelator lifts `total = users.age` and the IN-equality into the Semi
        // join ON. Correlated IN is now supported rather than declined.
        let plan = under_project(lower(
            "SELECT name FROM users WHERE id IN (SELECT uid FROM orders WHERE total = users.age)",
        ));
        assert!(
            matches!(
                plan,
                LogicalNode::Join {
                    kind: JoinKind::Semi,
                    on: Some(Expr::BinaryOp {
                        op: BinaryOp::And,
                        ..
                    }),
                    ..
                }
            ),
            "correlated IN decorrelates to a Semi join with AND ON, got {plan:?}"
        );
    }

    #[test]
    fn in_subquery_arity_mismatch_is_declined() {
        // A scalar operand against a 2-column subquery is an arity mismatch → decline
        // (falls through to legacy). Multi-column IN needs a matching tuple operand.
        assert!(
            lower_sql(
                "SELECT name FROM users WHERE id IN (SELECT oid, uid FROM orders)",
                &catalog()
            )
            .is_err()
        );
    }

    #[test]
    fn multi_column_in_lowers_to_semi_with_and_on() {
        // `(a, b) IN (SELECT x, y …)` → Semi join, ON = (a = x AND b = y).
        match under_project(lower(
            "SELECT name FROM users WHERE (id, age) IN (SELECT oid, uid FROM orders)",
        )) {
            LogicalNode::Join {
                kind: JoinKind::Semi,
                on:
                    Some(Expr::BinaryOp {
                        op: BinaryOp::And, ..
                    }),
                ..
            } => {}
            other => panic!("expected Semi join with AND ON, got {other:?}"),
        }
        // `(a, b) NOT IN (…)` → AntiNullAware with the same AND ON.
        match under_project(lower(
            "SELECT name FROM users WHERE (id, age) NOT IN (SELECT oid, uid FROM orders)",
        )) {
            LogicalNode::Join {
                kind: JoinKind::AntiNullAware,
                on:
                    Some(Expr::BinaryOp {
                        op: BinaryOp::And, ..
                    }),
                ..
            } => {}
            other => panic!("expected AntiNullAware join with AND ON, got {other:?}"),
        }
    }

    // --- Stage 1: uncorrelated scalar subquery in projection -------------------

    #[test]
    fn scalar_subquery_in_projection_lowers_to_left_join_over_assert() {
        // `SELECT name, (SELECT max(total) FROM orders) AS m FROM users`
        // → Project over `LEFT JOIN ON TRUE` whose right is an AssertMaxOneRow.
        // users width = 3, so the hoisted scalar column sits at ordinal 3.
        let plan = lower("SELECT name, (SELECT max(total) FROM orders) AS m FROM users");
        let LogicalNode::Project { input, outputs } = plan else {
            panic!("expected outer Project");
        };
        // The `m` output references the hoisted column at ordinal 3.
        let m = outputs.iter().find(|o| o.name == "m").expect("m output");
        assert!(
            matches!(&m.expr, Expr::Column(c) if c.ordinal == 3),
            "m should reference ordinal 3, got {:?}",
            m.expr
        );
        match *input {
            LogicalNode::Join {
                kind: JoinKind::Left,
                on: None,
                left,
                right,
                ..
            } => {
                assert!(
                    matches!(*left, LogicalNode::Scan { .. }),
                    "left is base Scan"
                );
                assert!(
                    matches!(*right, LogicalNode::AssertMaxOneRow { .. }),
                    "right is AssertMaxOneRow, got {right:?}"
                );
            }
            other => panic!("expected LEFT JOIN ON TRUE over AssertMaxOneRow, got {other:?}"),
        }
    }

    #[test]
    fn select_star_does_not_expose_scalar_subquery_column() {
        // `SELECT *, (SELECT …) AS m` → the `*` expands ONLY the 3 base columns
        // (ordinals 0,1,2); the hoisted column is appended after lowering and is
        // never enumerated by the wildcard. Total outputs = 3 base + 1 explicit.
        let LogicalNode::Project { outputs, .. } =
            lower("SELECT *, (SELECT max(total) FROM orders) AS m FROM users")
        else {
            panic!("expected Project");
        };
        assert_eq!(
            outputs.len(),
            4,
            "3 base columns + 1 explicit subquery column"
        );
        // The wildcard-expanded columns keep base ordinals 0,1,2.
        let base: Vec<usize> = outputs
            .iter()
            .take(3)
            .filter_map(|o| match &o.expr {
                Expr::Column(c) => Some(c.ordinal),
                _ => None,
            })
            .collect();
        assert_eq!(base, vec![0, 1, 2], "star expands base columns only");
    }

    #[test]
    fn two_scalar_subqueries_get_distinct_appended_ordinals() {
        // Two scalar subqueries in one SELECT append left-to-right at ordinals
        // 3 and 4 (after the 3 base columns). Guards the ordinal accounting.
        let LogicalNode::Project { outputs, .. } = lower(
            "SELECT (SELECT max(total) FROM orders) AS a, \
                    (SELECT min(total) FROM orders) AS b FROM users",
        ) else {
            panic!("expected Project");
        };
        let a = outputs.iter().find(|o| o.name == "a").expect("a");
        let b = outputs.iter().find(|o| o.name == "b").expect("b");
        assert!(matches!(&a.expr, Expr::Column(c) if c.ordinal == 3));
        assert!(matches!(&b.expr, Expr::Column(c) if c.ordinal == 4));
    }

    #[test]
    fn scalar_subquery_with_multiple_columns_declines() {
        // A scalar subquery must return exactly one column.
        assert!(
            lower_sql(
                "SELECT (SELECT oid, uid FROM orders) FROM users",
                &catalog()
            )
            .is_err()
        );
    }

    #[test]
    fn correlated_scalar_aggregate_lowers_to_left_join_over_group_by() {
        // `SELECT name, (SELECT max(total) FROM orders WHERE orders.uid = users.id) AS m`
        // → Project over `u LEFT JOIN (orders GROUP BY uid → [uid, max]) ON u.id = agg.uid`.
        // users width 3 → agg key at ordinal 3, agg value (m) at ordinal 4.
        let plan = lower(
            "SELECT name, (SELECT max(total) FROM orders WHERE orders.uid = users.id) AS m FROM users",
        );
        let LogicalNode::Project { input, outputs } = plan else {
            panic!("expected Project");
        };
        let m = outputs.iter().find(|o| o.name == "m").expect("m output");
        assert!(
            matches!(&m.expr, Expr::Column(c) if c.ordinal == 4),
            "m references the aggregate value at ordinal 4, got {:?}",
            m.expr
        );
        match *input {
            LogicalNode::Join {
                kind: JoinKind::Left,
                on:
                    Some(Expr::BinaryOp {
                        op: BinaryOp::Eq, ..
                    }),
                right,
                ..
            } => assert!(
                matches!(*right, LogicalNode::Aggregate { .. }),
                "right side is the GROUP BY aggregate, got {right:?}"
            ),
            other => panic!("expected LEFT JOIN with equi ON over Aggregate, got {other:?}"),
        }
    }

    #[test]
    fn two_key_correlated_scalar_aggregate_groups_and_joins_on_both_keys() {
        // TD-REL-LOWER-5 slice 3 (TPC-H Q20): a correlated scalar aggregate with TWO
        // correlation keys (`orders.uid = users.id AND orders.oid = users.age`) →
        // LEFT JOIN over `orders GROUP BY uid, oid` with the join ON = both key
        // equalities ANDed. Previously declined at the single-key MVP guard. This is
        // the root cause of Q20 (masked upstream as "IN in expression position").
        let plan = lower(
            "SELECT id FROM users WHERE age > \
             (SELECT avg(total) FROM orders WHERE orders.uid = users.id AND orders.oid = users.age)",
        );
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Filter { input, .. } = *input else {
            panic!("expected Filter over the LEFT JOIN, got {input:?}");
        };
        let LogicalNode::Join {
            kind: JoinKind::Left,
            on: Some(on),
            right,
            ..
        } = *input
        else {
            panic!("expected LEFT JOIN over the decorrelated aggregate");
        };
        // The join ON conjoins BOTH key equalities.
        assert!(
            matches!(
                on,
                Expr::BinaryOp {
                    op: BinaryOp::And,
                    ..
                }
            ),
            "2-key correlation joins on both keys ANDed, got {on:?}"
        );
        let LogicalNode::Aggregate { group_by, .. } = *right else {
            panic!("join right must be the GROUP BY aggregate");
        };
        assert_eq!(group_by.len(), 2, "GROUP BY both inner correlation keys");
    }

    #[test]
    fn multi_table_correlated_scalar_aggregate_lowers_to_left_join_over_grouped_inner_join() {
        // TD-REL-LOWER-5 slice 1 (TPC-H Q2): a correlated scalar aggregate whose
        // body is MULTI-TABLE — `min(cost) FROM ps, s WHERE ps_sk = sk AND
        // ps_pk = p.pk` — decorrelates. The inner join conditions + inner-local
        // filters fold into the inner Filter (the ONE correlation equi `ps_pk =
        // pk` becomes the group/join key), so the aggregate groups the joined
        // inner body. Previously declined at the single-table guard.
        let mut c = InMemoryCatalog::new();
        c.register(
            "p",
            RelationalSchema::new(vec![
                ColumnInfo::new("pk", ProximaType::Int64, false),
                ColumnInfo::new("budget", ProximaType::Float64, true),
            ]),
        );
        c.register(
            "ps",
            RelationalSchema::new(vec![
                ColumnInfo::new("ps_pk", ProximaType::Int64, false),
                ColumnInfo::new("ps_sk", ProximaType::Int64, false),
                ColumnInfo::new("cost", ProximaType::Float64, false),
            ]),
        );
        c.register(
            "s",
            RelationalSchema::new(vec![ColumnInfo::new("sk", ProximaType::Int64, false)]),
        );

        let plan = lower_sql(
            "SELECT pk FROM p WHERE budget = \
             (SELECT min(cost) FROM ps, s WHERE ps_sk = sk AND ps_pk = pk)",
            &c,
        )
        .expect("multi-table correlated scalar aggregate must lower");

        // Project over Filter over `p LEFT JOIN Aggregate(...) ON p.pk = grp_key`.
        let filter = under_project(plan);
        let LogicalNode::Filter { input, .. } = filter else {
            panic!("expected Filter, got {filter:?}");
        };
        let LogicalNode::Join {
            kind: JoinKind::Left,
            on: Some(Expr::BinaryOp {
                op: BinaryOp::Eq, ..
            }),
            right,
            ..
        } = *input
        else {
            panic!("expected LEFT JOIN with equi ON over the decorrelated aggregate");
        };
        // The aggregate's input is the MULTI-TABLE inner body (a Join under the
        // inner Filter) — the crux of this slice.
        let LogicalNode::Aggregate {
            input: agg_input,
            group_by,
            ..
        } = *right
        else {
            panic!("right side must be the GROUP BY aggregate");
        };
        assert_eq!(group_by.len(), 1, "single correlation group key");
        let inner_has_join = |mut node: &LogicalNode| loop {
            match node {
                LogicalNode::Filter { input, .. } => node = input,
                LogicalNode::Join { .. } => break true,
                _ => break false,
            }
        };
        assert!(
            inner_has_join(&agg_input),
            "the decorrelated aggregate must group a multi-table (joined) inner body, got {agg_input:?}"
        );

        // No regression: the single-table body still lowers.
        assert!(
            lower_sql(
                "SELECT id FROM users WHERE age < \
                 (SELECT avg(total) FROM orders WHERE orders.uid = users.id)",
                &catalog()
            )
            .is_ok()
        );
    }

    #[test]
    fn correlated_scalar_count_declines_count_bug() {
        // COUNT over an empty correlated group must be 0, but the LEFT JOIN + GROUP
        // BY rewrite yields NULL — so correlated COUNT declines to legacy.
        assert!(
            lower_sql(
                "SELECT (SELECT count(*) FROM orders WHERE orders.uid = users.id) FROM users",
                &catalog()
            )
            .is_err()
        );
    }

    #[test]
    fn correlated_scalar_non_aggregate_declines() {
        // A correlated scalar subquery that is NOT a single aggregate (a plain
        // column with LIMIT-style semantics) is out of scope → declines.
        assert!(
            lower_sql(
                "SELECT (SELECT total FROM orders WHERE orders.uid = users.id) FROM users",
                &catalog()
            )
            .is_err()
        );
    }

    // --- Stage 2: uncorrelated scalar subquery in WHERE ------------------------

    #[test]
    fn where_scalar_subquery_lowers_to_filter_over_left_join() {
        // `WHERE age > (SELECT max(total) FROM orders)` → Filter over a
        // `LEFT JOIN ON TRUE` whose right is AssertMaxOneRow. The predicate
        // references the hoisted column at ordinal 3 (users width = 3).
        let plan = under_project(lower(
            "SELECT name FROM users WHERE age > (SELECT max(total) FROM orders)",
        ));
        let LogicalNode::Filter { input, predicate } = plan else {
            panic!("expected Filter");
        };
        // The predicate's right operand is the hoisted scalar column at ordinal 3.
        match predicate {
            Expr::BinaryOp {
                op: BinaryOp::Gt,
                right,
                ..
            } => {
                assert!(matches!(*right, Expr::Column(c) if c.ordinal == 3));
            }
            other => panic!("expected `age > col(3)`, got {other:?}"),
        }
        match *input {
            LogicalNode::Join {
                kind: JoinKind::Left,
                on: None,
                right,
                ..
            } => assert!(matches!(*right, LogicalNode::AssertMaxOneRow { .. })),
            other => panic!("expected LEFT JOIN ON TRUE over AssertMaxOneRow, got {other:?}"),
        }
    }

    #[test]
    fn where_and_projection_scalar_subqueries_get_disjoint_ordinals() {
        // A scalar subquery in WHERE (appended at ordinal 3) and one in the
        // projection (appended at ordinal 4) must not collide.
        let LogicalNode::Project { outputs, input } = lower(
            "SELECT (SELECT min(total) FROM orders) AS p FROM users \
             WHERE age > (SELECT max(total) FROM orders)",
        ) else {
            panic!("expected Project");
        };
        let p = outputs.iter().find(|o| o.name == "p").expect("p");
        assert!(
            matches!(&p.expr, Expr::Column(c) if c.ordinal == 4),
            "projection scalar should be at ordinal 4 (after base 0..2 + WHERE scalar at 3), got {:?}",
            p.expr
        );
        // The WHERE scalar's join sits below the Filter, the projection scalar's
        // above it — two nested LEFT JOINs total.
        assert!(matches!(
            *input,
            LogicalNode::Join {
                kind: JoinKind::Left,
                ..
            }
        ));
    }

    // --- Stage 3: correlated subqueries via decorrelation ----------------------

    #[test]
    fn correlated_exists_lowers_to_semi_with_correlation_on() {
        // `EXISTS (SELECT 1 FROM orders WHERE orders.uid = users.id)` → Semi join
        // with the correlation lifted to ON. users width 3, so orders.uid sits at
        // combined ordinal 4 (3 + uid's inner ordinal 1) and users.id at 0.
        let plan = under_project(lower(
            "SELECT name FROM users WHERE EXISTS \
             (SELECT 1 FROM orders WHERE orders.uid = users.id)",
        ));
        match plan {
            LogicalNode::Join {
                kind: JoinKind::Semi,
                on:
                    Some(Expr::BinaryOp {
                        op: BinaryOp::Eq,
                        left,
                        right,
                    }),
                right: inner,
                ..
            } => {
                let ords = [
                    match *left {
                        Expr::Column(c) => c.ordinal,
                        _ => usize::MAX,
                    },
                    match *right {
                        Expr::Column(c) => c.ordinal,
                        _ => usize::MAX,
                    },
                ];
                assert!(
                    ords.contains(&0) && ords.contains(&4),
                    "correlation references outer users.id(0) and inner orders.uid(4): {ords:?}"
                );
                assert!(
                    matches!(*inner, LogicalNode::Scan { .. }),
                    "right is the bare inner Scan"
                );
            }
            other => panic!("expected correlated Semi join with equi ON, got {other:?}"),
        }
    }

    #[test]
    fn correlated_exists_splits_inner_local_predicate_into_filter() {
        // `total > 100` is inner-local (→ inner Filter); `orders.uid = users.id` is
        // the correlation (→ join ON).
        let plan = under_project(lower(
            "SELECT name FROM users WHERE EXISTS \
             (SELECT 1 FROM orders WHERE total > 100 AND orders.uid = users.id)",
        ));
        match plan {
            LogicalNode::Join {
                kind: JoinKind::Semi,
                on: Some(_),
                right: inner,
                ..
            } => assert!(
                matches!(*inner, LogicalNode::Filter { .. }),
                "inner-local predicate becomes a Filter, got {inner:?}"
            ),
            other => panic!("expected Semi join over inner Filter, got {other:?}"),
        }
    }

    #[test]
    fn correlated_not_exists_lowers_to_anti() {
        let plan = under_project(lower(
            "SELECT name FROM users WHERE NOT EXISTS \
             (SELECT 1 FROM orders WHERE orders.uid = users.id)",
        ));
        assert!(matches!(
            plan,
            LogicalNode::Join {
                kind: JoinKind::Anti,
                on: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn correlated_in_lowers_to_semi_with_correlation_and_in_equality() {
        // `id IN (SELECT uid FROM orders WHERE orders.total > users.age)` → Semi
        // join, ON = (orders.total > users.age) AND (users.id = orders.uid).
        let plan = under_project(lower(
            "SELECT name FROM users WHERE id IN \
             (SELECT uid FROM orders WHERE orders.total > users.age)",
        ));
        assert!(
            matches!(
                plan,
                LogicalNode::Join {
                    kind: JoinKind::Semi,
                    on: Some(Expr::BinaryOp {
                        op: BinaryOp::And,
                        ..
                    }),
                    ..
                }
            ),
            "expected Semi join with AND ON (correlation AND in-equality)"
        );
    }

    #[test]
    fn correlated_not_in_lowers_to_null_aware_anti() {
        let plan = under_project(lower(
            "SELECT name FROM users WHERE id NOT IN \
             (SELECT uid FROM orders WHERE orders.total > users.age)",
        ));
        assert!(matches!(
            plan,
            LogicalNode::Join {
                kind: JoinKind::AntiNullAware,
                on: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn correlated_subquery_with_inner_join_declines() {
        // The subquery is not a single-table shape → decorrelation declines → the
        // whole query falls through to legacy (errors here).
        assert!(
            lower_sql(
                "SELECT name FROM users WHERE EXISTS \
                 (SELECT 1 FROM orders JOIN users u2 ON orders.uid = u2.id \
                  WHERE orders.uid = users.id)",
                &catalog()
            )
            .is_err()
        );
    }

    #[test]
    fn correlated_multi_column_in_declines() {
        // Correlated multi-column IN is out of scope → decline.
        assert!(
            lower_sql(
                "SELECT name FROM users WHERE (id, age) IN \
                 (SELECT uid, oid FROM orders WHERE orders.total > users.age)",
                &catalog()
            )
            .is_err()
        );
    }

    #[test]
    fn select_all_from_table() {
        let plan = lower("SELECT * FROM users");
        // Project(Scan)
        match plan {
            LogicalNode::Project { input, outputs } => {
                assert_eq!(outputs.len(), 3);
                assert!(matches!(*input, LogicalNode::Scan { .. }));
            }
            _ => panic!("expected Project, got {plan:?}"),
        }
    }

    #[test]
    fn select_with_where() {
        let plan = lower("SELECT id FROM users WHERE age > 25");
        // Project(Filter(Scan))
        match plan {
            LogicalNode::Project { input, .. } => match *input {
                LogicalNode::Filter {
                    input: _,
                    predicate,
                } => {
                    assert!(matches!(
                        predicate,
                        Expr::BinaryOp {
                            op: BinaryOp::Gt,
                            ..
                        }
                    ));
                }
                other => panic!("expected Filter, got {other:?}"),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn select_count_star() {
        // COUNT(*) with no GROUP BY → Project(Aggregate(Scan))
        let plan = lower("SELECT COUNT(*) FROM users");
        match plan {
            LogicalNode::Project { input, outputs } => {
                assert_eq!(outputs.len(), 1);
                match *input {
                    LogicalNode::Aggregate {
                        aggregates,
                        group_by,
                        ..
                    } => {
                        assert!(group_by.is_empty());
                        assert_eq!(aggregates.len(), 1);
                        assert!(matches!(
                            aggregates[0].agg,
                            AggregateExpr::Count {
                                arg: None,
                                distinct: false
                            }
                        ));
                    }
                    other => panic!("expected Aggregate, got {other:?}"),
                }
            }
            _ => panic!(),
        }
    }

    #[test]
    fn select_sum_with_group_by() {
        let plan = lower("SELECT age, SUM(id) FROM users GROUP BY age");
        match plan {
            LogicalNode::Project { input, .. } => match *input {
                LogicalNode::Aggregate {
                    group_by,
                    aggregates,
                    ..
                } => {
                    assert_eq!(group_by.len(), 1);
                    assert_eq!(aggregates.len(), 1);
                    assert!(matches!(aggregates[0].agg, AggregateExpr::Sum { .. }));
                }
                other => panic!("expected Aggregate, got {other:?}"),
            },
            _ => panic!(),
        }
    }

    /// `agg(x) FILTER (WHERE p)` lowers to its NULL-skipping equivalent: every
    /// argument becomes `CASE WHEN p THEN x END` (no ELSE), and `count(*)`
    /// becomes `count(CASE WHEN p THEN 1 END)`. Every accumulator the engines
    /// serve skips NULL inputs, so the aggregate sees exactly the rows `p`
    /// keeps — the rows where `p` is FALSE or NULL contribute NULL and drop out.
    /// Before this, `Function::filter` was never read: `count(*) FILTER (WHERE
    /// age > 30)` lowered to a plain `count(*)` and the server answered the
    /// UNFILTERED count.
    #[test]
    fn aggregate_filter_clause_narrows_the_rows_the_aggregate_sees() {
        let plan = lower(
            "SELECT count(*) FILTER (WHERE age > 30), sum(id) FILTER (WHERE age > 30) FROM users",
        );
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Aggregate {
            aggregates,
            group_by,
            ..
        } = *input
        else {
            panic!("expected Aggregate");
        };
        assert!(group_by.is_empty());
        assert_eq!(aggregates.len(), 2);
        assert_eq!(aggregates[0].name, "count");
        assert_eq!(aggregates[1].name, "sum");
        let AggregateExpr::Count {
            arg: Some(count_arg),
            distinct: false,
        } = &aggregates[0].agg
        else {
            panic!(
                "count(*) FILTER must lower to count(<expr>), got {:?}",
                aggregates[0].agg
            );
        };
        let AggregateExpr::Sum {
            arg: sum_arg,
            distinct: false,
        } = &aggregates[1].agg
        else {
            panic!("expected Sum, got {:?}", aggregates[1].agg);
        };

        // Both arguments are `CASE WHEN age > 30 THEN <arg> END` with no ELSE.
        let mut kept_values = Vec::new();
        for (label, expr) in [("count", count_arg), ("sum", sum_arg)] {
            let Expr::Case {
                branches,
                otherwise,
            } = expr
            else {
                panic!("{label} FILTER must lower to a CASE, got {expr:?}");
            };
            assert_eq!(branches.len(), 1, "{label}: exactly one WHEN");
            assert!(
                otherwise.is_none(),
                "{label}: no ELSE — an excluded row must yield NULL"
            );
            let (when, then) = &branches[0];
            assert!(
                matches!(
                    when,
                    Expr::BinaryOp { op: BinaryOp::Gt, left, .. }
                        if matches!(**left, Expr::Column(ref c) if c.name == "age")
                ),
                "{label}: the WHEN is the FILTER predicate over `age`, got {when:?}"
            );
            kept_values.push(then);
        }
        assert!(
            matches!(
                *kept_values[0],
                Expr::Literal {
                    value: ProximaValue::Int64(1),
                    ..
                }
            ),
            "count(*) FILTER counts a non-NULL marker, got {:?}",
            kept_values[0]
        );
        assert!(
            matches!(*kept_values[1], Expr::Column(ref c) if c.name == "id"),
            "sum(id) FILTER keeps the `id` argument, got {:?}",
            kept_values[1]
        );

        // Semantics over the `users` row [id, name, age]: the lowered argument is
        // non-NULL exactly on the rows the filter keeps. A NULL predicate is not
        // TRUE, so that row is excluded too (SQL three-valued logic).
        let eval = |e: &Expr, age: ProximaValue| -> ProximaValue {
            let row: proximadb_relational_types::RelationalRow = vec![
                ProximaValue::Int64(7),
                ProximaValue::String("x".into()),
                age,
            ];
            e.eval(&row, proximadb_functions::builtins())
                .unwrap_or_else(|err| panic!("eval: {err:?}"))
        };
        assert_eq!(
            eval(count_arg, ProximaValue::Int32(40)),
            ProximaValue::Int64(1)
        );
        assert_eq!(eval(count_arg, ProximaValue::Int32(30)), ProximaValue::Null);
        assert_eq!(eval(count_arg, ProximaValue::Int32(20)), ProximaValue::Null);
        assert_eq!(eval(count_arg, ProximaValue::Null), ProximaValue::Null);
        assert_eq!(
            eval(sum_arg, ProximaValue::Int32(40)),
            ProximaValue::Int64(7)
        );
        assert_eq!(eval(sum_arg, ProximaValue::Int32(20)), ProximaValue::Null);
        assert_eq!(eval(sum_arg, ProximaValue::Null), ProximaValue::Null);
    }

    /// The FILTER clause survives every position an aggregate call is lowered
    /// from: GROUP BY projections, aggregates hoisted out of an arithmetic /
    /// CASE projection, and an aggregate extracted from HAVING.
    #[test]
    fn aggregate_filter_clause_survives_group_by_projection_and_having() {
        // GROUP BY projection.
        let plan = lower("SELECT name, count(*) FILTER (WHERE age > 30) FROM users GROUP BY name");
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Aggregate {
            aggregates,
            group_by,
            ..
        } = *input
        else {
            panic!("expected Aggregate");
        };
        assert_eq!(group_by.len(), 1);
        assert_eq!(aggregates.len(), 1);
        assert!(
            matches!(
                &aggregates[0].agg,
                AggregateExpr::Count {
                    arg: Some(Expr::Case { .. }),
                    distinct: false
                }
            ),
            "GROUP BY: filtered count keeps its CASE, got {:?}",
            aggregates[0].agg
        );

        // Aggregates nested in arithmetic are hoisted individually.
        let plan = lower(
            "SELECT count(*) FILTER (WHERE age > 30) - count(*) FILTER (WHERE age <= 30) FROM users",
        );
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Aggregate { aggregates, .. } = *input else {
            panic!("expected Aggregate");
        };
        assert_eq!(aggregates.len(), 2, "two hoisted aggregates");
        assert!(
            aggregates.iter().all(|a| matches!(
                &a.agg,
                AggregateExpr::Count {
                    arg: Some(Expr::Case { .. }),
                    distinct: false
                }
            )),
            "hoisted filtered counts keep their CASE: {:?}",
            aggregates
        );

        // HAVING: the filtered aggregate is extracted into the Aggregate node and
        // compared as a post-aggregate Filter.
        let plan =
            lower("SELECT id FROM users GROUP BY id HAVING count(*) FILTER (WHERE age > 30) > 0");
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Filter { input, .. } = *input else {
            panic!("expected the HAVING as a post-aggregate Filter");
        };
        let LogicalNode::Aggregate { aggregates, .. } = *input else {
            panic!("expected Aggregate");
        };
        assert!(
            matches!(
                &aggregates[0].agg,
                AggregateExpr::Count {
                    arg: Some(Expr::Case { .. }),
                    distinct: false
                }
            ),
            "HAVING: filtered count keeps its CASE, got {:?}",
            aggregates[0].agg
        );
    }

    /// `count(DISTINCT x) FILTER (WHERE p)` keeps DISTINCT over the filtered
    /// argument: the excluded rows contribute NULL, which COUNT(DISTINCT) skips.
    #[test]
    fn aggregate_filter_clause_keeps_distinct() {
        let plan = lower("SELECT count(DISTINCT name) FILTER (WHERE age > 30) FROM users");
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Aggregate { aggregates, .. } = *input else {
            panic!("expected Aggregate");
        };
        assert!(
            matches!(
                &aggregates[0].agg,
                AggregateExpr::Count { arg: Some(Expr::Case { branches, otherwise: None }), distinct: true }
                    if matches!(&branches[0].1, Expr::Column(c) if c.name == "name")
            ),
            "count(DISTINCT name) FILTER: {:?}",
            aggregates[0].agg
        );
    }

    /// A registry aggregate is not known to skip NULL inputs, so the CASE
    /// rewrite is not proven equivalent for it: a FILTER on one is declined
    /// (the caller answers 0A000 or falls back to an engine that applies the
    /// clause), never lowered as if the FILTER were absent.
    #[test]
    fn aggregate_filter_clause_on_a_registry_aggregate_is_declined() {
        let err = lower_sql(
            "SELECT product(age) FILTER (WHERE age > 30) FROM users",
            &catalog(),
        )
        .unwrap_err();
        assert!(
            matches!(&err, FrontendError::Unsupported(m) if m.contains("FILTER")),
            "got {err:?}"
        );
        // Negative control: the same aggregate without FILTER lowers.
        lower("SELECT product(age) FROM users");
    }

    /// A FILTER clause on a scalar function is refused in every position the
    /// frontend lowers a scalar call from — never lowered as the bare call.
    #[test]
    fn filter_clause_on_a_scalar_function_is_declined() {
        for sql in [
            "SELECT abs(age) FILTER (WHERE age > 30) FROM users",
            "SELECT count(*) FROM users WHERE abs(age) FILTER (WHERE false) > 15",
            "SELECT name, count(*) FROM users GROUP BY name \
             HAVING length(name) FILTER (WHERE false) > 0",
        ] {
            let err = lower_sql(sql, &catalog()).unwrap_err();
            assert!(
                matches!(&err, FrontendError::Unsupported(m)
                    if m.contains("FILTER specified") && m.contains("not an aggregate function")),
                "`{sql}`: got {err:?}"
            );
        }
        // Negative control: the same calls without FILTER lower.
        lower("SELECT abs(age) FROM users");
        lower("SELECT count(*) FROM users WHERE abs(age) > 15");
    }

    /// Negative control: without FILTER the aggregate sees every row — `count(*)`
    /// stays `arg: None` (which the footer-count elision relies on) and `sum(id)`
    /// takes the bare column.
    #[test]
    fn aggregate_without_filter_clause_keeps_the_plain_shape() {
        let plan = lower("SELECT count(*), sum(id) FROM users");
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Aggregate { aggregates, .. } = *input else {
            panic!("expected Aggregate");
        };
        assert_eq!(aggregates.len(), 2);
        assert!(
            matches!(
                &aggregates[0].agg,
                AggregateExpr::Count {
                    arg: None,
                    distinct: false
                }
            ),
            "unfiltered count(*) is count(*): {:?}",
            aggregates[0].agg
        );
        assert!(
            matches!(
                &aggregates[1].agg,
                AggregateExpr::Sum { arg: Expr::Column(c), distinct: false } if c.name == "id"
            ),
            "unfiltered sum(id) takes the bare column: {:?}",
            aggregates[1].agg
        );
    }

    #[test]
    fn having_with_aggregate_lowers_to_filter_over_aggregate() {
        // TD-REL-LOWER-5 slice 3 (Q11): `HAVING sum(total) > 100` — an aggregate
        // in HAVING — is extracted into the Aggregate and applied as a
        // POST-AGGREGATE Filter (was declined: "HAVING with aggregate calls").
        let plan = lower("SELECT uid, sum(total) FROM orders GROUP BY uid HAVING sum(total) > 100");
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Filter { input, predicate } = *input else {
            panic!("expected HAVING as a post-aggregate Filter, got {input:?}");
        };
        // Filter compares the extracted HAVING aggregate slot to the literal.
        assert!(
            matches!(
                predicate,
                Expr::BinaryOp {
                    op: BinaryOp::Gt,
                    ..
                }
            ),
            "HAVING predicate is `agg > lit`, got {predicate:?}"
        );
        let LogicalNode::Aggregate {
            aggregates, having, ..
        } = *input
        else {
            panic!("Filter input must be the Aggregate");
        };
        assert!(
            having.is_none(),
            "HAVING moved to the Filter, not the field"
        );
        assert_eq!(
            aggregates.len(),
            2,
            "projection sum + extracted HAVING sum (dedup is a later optimization)"
        );
    }

    #[test]
    fn having_with_scalar_subquery_hoists_left_join_over_aggregate() {
        // Q11 shape: `HAVING sum(total) > (SELECT sum(total)*k FROM orders)` — an
        // aggregate compared to an uncorrelated scalar subquery. The subquery is
        // hoisted as a LEFT JOIN ON TRUE above the Aggregate; the predicate refs
        // the extracted agg slot and the hoisted scalar column.
        let plan = lower(
            "SELECT uid, sum(total) FROM orders GROUP BY uid \
             HAVING sum(total) > (SELECT sum(total) * 2 FROM orders)",
        );
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Filter { input, .. } = *input else {
            panic!("expected post-aggregate Filter");
        };
        let LogicalNode::Join {
            kind: JoinKind::Left,
            on: None,
            left,
            right,
            ..
        } = *input
        else {
            panic!("expected LEFT JOIN ON TRUE for the hoisted scalar subquery, got {input:?}");
        };
        assert!(
            matches!(*left, LogicalNode::Aggregate { .. }),
            "join left is the Aggregate"
        );
        assert!(
            matches!(*right, LogicalNode::AssertMaxOneRow { .. }),
            "join right is the AssertMaxOneRow-guarded uncorrelated scalar"
        );
    }

    #[test]
    fn plain_having_over_group_key_keeps_aggregate_having_field() {
        // No-regression: a HAVING with neither aggregate nor subquery
        // (`HAVING age > 30`, over the group key) keeps the cheap
        // `Aggregate.having` path — no Filter, no restructure.
        let plan = lower("SELECT age, count(*) FROM users GROUP BY age HAVING age > 30");
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Aggregate { having, .. } = *input else {
            panic!("expected Aggregate directly under Project (no Filter)");
        };
        assert!(
            having.is_some(),
            "plain HAVING stays on the Aggregate.having field"
        );
    }

    #[test]
    fn select_group_by() {
        let plan = lower("SELECT age FROM users GROUP BY age");
        match plan {
            LogicalNode::Project { input, .. } => match *input {
                LogicalNode::Aggregate { group_by, .. } => {
                    assert_eq!(group_by.len(), 1);
                }
                other => panic!("expected Aggregate, got {other:?}"),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn select_group_key_projection_rebinds_to_post_aggregate_ordinal() {
        // `name` is column ordinal 1 in `users`. After GROUP BY, the Aggregate
        // node places group keys FIRST, so the projected `name` must reference
        // the post-aggregate group slot (ordinal 0) — NOT its pre-aggregate
        // ordinal 1, which now holds the COUNT result (Int64). Regression for a
        // type-mismatch that surfaced whenever the grouped column isn't the
        // table's first column.
        let plan = lower("SELECT name, COUNT(*) FROM users GROUP BY name");
        let LogicalNode::Project { outputs, .. } = plan else {
            panic!("expected Project");
        };
        assert_eq!(outputs.len(), 2);
        match &outputs[0].expr {
            Expr::Column(c) => {
                assert_eq!(c.ordinal, 0, "group key rebinds to post-agg slot 0");
                assert_eq!(c.ty, ProximaType::String);
            }
            other => panic!("expected group-key column ref, got {other:?}"),
        }
        match &outputs[1].expr {
            Expr::Column(c) => assert_eq!(c.ordinal, 1, "COUNT slot follows the group keys"),
            other => panic!("expected aggregate column ref, got {other:?}"),
        }
    }

    #[test]
    fn select_aggregate_arithmetic_hoists_nested_aggregates() {
        // TD-REL-LOWER-4: an aggregate nested inside projection arithmetic
        // (`sum(id) / sum(age)`, the ratio / market-share shape) must lower to
        // a `Project(BinaryOp(Div, __agg_0, __agg_1))` over an `Aggregate` with
        // TWO extracted aggregate slots — not decline with "aggregate function
        // in non-aggregate position". Each hoisted ColumnRef names its slot
        // (`__agg_<slot>`) at the post-aggregate ordinal so the planner's
        // name-based projection-pushdown rebind resolves it.
        let plan = lower("SELECT sum(id) / sum(age) FROM users");
        let LogicalNode::Project { outputs, input } = plan else {
            panic!("expected Project");
        };
        assert_eq!(outputs.len(), 1);
        match &outputs[0].expr {
            Expr::BinaryOp {
                op: BinaryOp::Div,
                left,
                right,
            } => {
                match (&**left, &**right) {
                    (Expr::Column(l), Expr::Column(r)) => {
                        // Global aggregate (no GROUP BY): slots are ordinals 0,1.
                        assert_eq!(l.ordinal, 0);
                        assert_eq!(r.ordinal, 1);
                        assert_eq!(l.name, "__agg_0");
                        assert_eq!(r.name, "__agg_1");
                    }
                    other => panic!("expected two aggregate column refs, got {other:?}"),
                }
            }
            other => panic!("expected BinaryOp(Div) over aggregates, got {other:?}"),
        }
        match *input {
            LogicalNode::Aggregate {
                group_by,
                aggregates,
                ..
            } => {
                assert_eq!(group_by.len(), 0, "no GROUP BY");
                assert_eq!(aggregates.len(), 2, "both sums extracted to slots");
                assert!(matches!(aggregates[0].agg, AggregateExpr::Sum { .. }));
                assert!(matches!(aggregates[1].agg, AggregateExpr::Sum { .. }));
                assert_eq!(aggregates[0].name, "__agg_0");
                assert_eq!(aggregates[1].name, "__agg_1");
            }
            other => panic!("expected Aggregate, got {other:?}"),
        }
    }

    #[test]
    fn select_with_inner_join() {
        let plan = lower("SELECT users.id FROM users INNER JOIN orders ON users.id = orders.uid");
        match plan {
            LogicalNode::Project { input, .. } => match *input {
                LogicalNode::Join { kind, .. } => {
                    assert_eq!(kind, JoinKind::Inner);
                }
                other => panic!("expected Join, got {other:?}"),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn select_unqualified_columns_across_bare_join() {
        // Bare `JOIN` (no INNER keyword) must lower as INNER JOIN, and
        // unqualified column refs resolve against the merged scope: `name` is
        // unique to users (ordinal 1), `total` unique to orders (combined
        // ordinal 3+2=5). Regression: bare `JOIN` was previously rejected as an
        // unsupported join operator, forcing a fall-through to the legacy path.
        let plan = lower("SELECT name, total FROM users JOIN orders ON users.id = orders.uid");
        let LogicalNode::Project { outputs, .. } = plan else {
            panic!("expected Project");
        };
        let ords: Vec<(String, usize)> = outputs
            .iter()
            .map(|o| match &o.expr {
                Expr::Column(c) => (o.name.clone(), c.ordinal),
                other => panic!("expected column, got {other:?}"),
            })
            .collect();
        // users = [id@0, name@1, age@2]; orders = [oid@3, uid@4, total@5].
        assert_eq!(
            ords,
            vec![("name".to_string(), 1), ("total".to_string(), 5)]
        );
    }

    #[test]
    fn bare_left_and_right_join_lower_to_outer_join_kinds() {
        // Bare `LEFT JOIN` / `RIGHT JOIN` (no `OUTER`) parse to sqlparser's
        // `Left`/`Right` variants (distinct from `LeftOuter`/`RightOuter`) and
        // must lower to the same JoinKind. Regression: the bare forms were
        // previously rejected as unsupported → PATH B fell through to legacy.
        for (sql, expected) in [
            (
                "SELECT name, total FROM users LEFT JOIN orders ON users.id = orders.uid",
                JoinKind::Left,
            ),
            (
                "SELECT name, total FROM users RIGHT JOIN orders ON users.id = orders.uid",
                JoinKind::Right,
            ),
        ] {
            let plan = lower(sql);
            let LogicalNode::Project { input, .. } = plan else {
                panic!("expected Project for `{sql}`");
            };
            match *input {
                LogicalNode::Join { kind, .. } => assert_eq!(kind, expected, "for `{sql}`"),
                other => panic!("expected Join for `{sql}`, got {other:?}"),
            }
        }
    }

    #[test]
    fn select_distinct() {
        let plan = lower("SELECT DISTINCT id FROM users");
        match plan {
            LogicalNode::Distinct { .. } => {}
            _ => panic!("expected Distinct, got {plan:?}"),
        }
    }

    #[test]
    fn select_order_by_limit_offset() {
        // NB: MVP limit — ORDER BY resolves against the
        // post-projection schema, so the sort key must appear in
        // the projection list. ORDER BY on non-projected columns
        // is a Phase 3 enhancement.
        let plan = lower("SELECT id FROM users ORDER BY id DESC LIMIT 10 OFFSET 5");
        match plan {
            LogicalNode::Limit { limit, offset, .. } => {
                assert_eq!(limit, Some(10));
                assert_eq!(offset, 5);
            }
            _ => panic!("expected Limit, got {plan:?}"),
        }
    }

    #[test]
    fn union_all_combines_selects() {
        let plan = lower("SELECT id FROM users UNION ALL SELECT oid FROM orders");
        match plan {
            LogicalNode::Union { inputs, all } => {
                assert!(all);
                assert_eq!(inputs.len(), 2);
            }
            _ => panic!("expected Union, got {plan:?}"),
        }
    }

    #[test]
    fn case_coalesce_nullif_lower_to_expr_variants() {
        fn proj0(sql: &str) -> Expr {
            match lower(sql) {
                LogicalNode::Project { outputs, .. } => outputs[0].expr.clone(),
                other => panic!("expected Project, got {other:?}"),
            }
        }
        // Searched CASE and simple CASE both lower to Expr::Case.
        assert!(matches!(
            proj0("SELECT CASE WHEN age > 30 THEN 1 ELSE 0 END FROM users"),
            Expr::Case { .. }
        ));
        assert!(matches!(
            proj0("SELECT CASE age WHEN 30 THEN 1 ELSE 0 END FROM users"),
            Expr::Case { .. }
        ));
        // COALESCE / NULLIF lower to their dedicated NULL-aware variants, not FuncCall.
        assert!(matches!(
            proj0("SELECT COALESCE(name, 'x') FROM users"),
            Expr::Coalesce(_)
        ));
        assert!(matches!(
            proj0("SELECT NULLIF(age, 0) FROM users"),
            Expr::NullIf { .. }
        ));
        // NULLIF arity is enforced.
        assert!(lower_sql("SELECT NULLIF(age) FROM users", &catalog()).is_err());
    }

    #[test]
    fn intersect_and_except_lower_to_setop() {
        // INTERSECT → SetOp{Intersect}; EXCEPT ALL → SetOp{Except, all}.
        match lower("SELECT id FROM users INTERSECT SELECT oid FROM orders") {
            LogicalNode::SetOp { op, all, .. } => {
                assert_eq!(op, SetOpKind::Intersect);
                assert!(!all);
            }
            other => panic!("expected SetOp(Intersect), got {other:?}"),
        }
        match lower("SELECT id FROM users EXCEPT ALL SELECT oid FROM orders") {
            LogicalNode::SetOp { op, all, .. } => {
                assert_eq!(op, SetOpKind::Except);
                assert!(all);
            }
            other => panic!("expected SetOp(Except, all), got {other:?}"),
        }
    }

    #[test]
    fn values_emits_values_node() {
        let plan = lower("VALUES (1, 'a'), (2, 'b')");
        match plan {
            LogicalNode::Values { rows, .. } => {
                assert_eq!(rows.len(), 2);
            }
            _ => panic!("expected Values, got {plan:?}"),
        }
    }

    #[test]
    fn unknown_table_errors() {
        let err = lower_sql("SELECT * FROM nope", &catalog()).unwrap_err();
        assert!(matches!(err, FrontendError::TableNotFound(_)));
    }

    #[test]
    fn unknown_column_errors() {
        let err = lower_sql("SELECT bogus FROM users", &catalog()).unwrap_err();
        assert!(matches!(err, FrontendError::ColumnNotFound(_)));
    }

    #[test]
    fn dml_is_rejected() {
        let err = lower_sql("INSERT INTO users VALUES (1, 'x', 30)", &catalog()).unwrap_err();
        assert!(matches!(err, FrontendError::Unsupported(_)));
    }

    #[test]
    fn subquery_under_or_is_rejected() {
        // Only TOP-LEVEL AND-conjuncts lift into Semi/Anti joins. A subquery under
        // OR isn't a standalone conjunct → not lifted → lower_expr rejects it (a
        // disjunctive membership test can't be expressed as a filtering join), so
        // the query falls through to the legacy path.
        let err = lower_sql(
            "SELECT id FROM users WHERE age > 1 OR id IN (SELECT uid FROM orders)",
            &catalog(),
        )
        .unwrap_err();
        assert!(matches!(err, FrontendError::Unsupported(_)));
    }

    #[test]
    fn decline_structures_unsupported_reason_for_trace() {
        // ADR-064 / TD-TRACE-1: a decline must carry a structured {node, why}
        // (the real reason), not be dropped so the pgwire path re-guesses it.
        // Subquery-in-expression-position (the Q18/Q20 shape) → node="subquery".
        let err = lower_sql(
            "SELECT id FROM users WHERE age > 1 OR id IN (SELECT uid FROM orders)",
            &catalog(),
        )
        .unwrap_err();
        let d = err.decline();
        assert_eq!(d.node, "subquery", "unexpected node for {err:?}");
        assert_eq!(d.why, err.to_string(), "why must be the Display reason");
        assert!(
            !d.why.contains("comma-separated"),
            "must not be a masked guess"
        );

        // Node classification covers the other declining families the arc hit.
        assert_eq!(
            FrontendError::Unsupported(
                "HAVING with aggregate calls (use a sub-select for now)".into()
            )
            .decline()
            .node,
            "having"
        );
        assert_eq!(
            FrontendError::Unsupported("correlated scalar subquery".into())
                .decline()
                .node,
            "subquery"
        );
        assert_eq!(
            FrontendError::TableNotFound("orders".into()).decline().node,
            "table"
        );
    }

    #[test]
    fn is_null_lowers_correctly() {
        let plan = lower("SELECT id FROM users WHERE name IS NULL");
        match plan {
            LogicalNode::Project { input, .. } => match *input {
                LogicalNode::Filter { predicate, .. } => {
                    assert!(matches!(predicate, Expr::IsNull { not: false, .. }));
                }
                _ => panic!(),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn between_lowers_correctly() {
        let plan = lower("SELECT id FROM users WHERE age BETWEEN 18 AND 65");
        match plan {
            LogicalNode::Project { input, .. } => match *input {
                LogicalNode::Filter { predicate, .. } => {
                    assert!(matches!(predicate, Expr::Between { not: false, .. }));
                }
                _ => panic!(),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn scalar_function_lowers_to_funccall_with_registry_return_type() {
        // F1b: a scalar function in projection position now lowers to `Expr::FuncCall`
        // (previously rejected as "aggregate function in non-aggregate position"). The
        // `return_ty` is resolved from the shared builtin registry: `upper`→String,
        // `abs`→Float64.
        let plan = lower("SELECT upper(name), abs(age) FROM users");
        let LogicalNode::Project { outputs, .. } = plan else {
            panic!("expected Project");
        };
        assert_eq!(outputs.len(), 2);
        match &outputs[0].expr {
            Expr::FuncCall {
                name,
                args,
                return_ty,
            } => {
                assert_eq!(name, "upper");
                assert_eq!(args.len(), 1);
                assert_eq!(*return_ty, ProximaType::String);
            }
            other => panic!("expected FuncCall upper, got {other:?}"),
        }
        match &outputs[1].expr {
            Expr::FuncCall {
                name, return_ty, ..
            } => {
                assert_eq!(name, "abs");
                assert_eq!(*return_ty, ProximaType::Float64);
            }
            other => panic!("expected FuncCall abs, got {other:?}"),
        }
    }

    #[test]
    fn aggregate_in_projection_arithmetic_lowers_but_unsupported_nesting_declines() {
        // TD-REL-LOWER-4: an aggregate nested in projection ARITHMETIC is valid
        // SQL (a global aggregate expression) and now lowers — previously it was
        // rejected as "aggregate function in non-aggregate position".
        let plan = lower_sql("SELECT sum(age) + 1 FROM users", &catalog());
        assert!(plan.is_ok(), "sum(age) + 1 must lower: {plan:?}");

        // But an aggregate nested inside a CASE / scalar function at the
        // projection top level is not yet supported and must still decline
        // (graceful fall-through to legacy), not silently mislower.
        let err = lower_sql(
            "SELECT case when sum(age) > 0 then 1 else 0 end FROM users",
            &catalog(),
        )
        .unwrap_err();
        assert!(matches!(err, FrontendError::Unsupported(_)));
    }

    #[test]
    fn cast_lowers_typed_and_identity_folds() {
        // ADR-043 Inv 2: a real conversion lowers to a typed `Expr::Cast`.
        // age (Int32) AS bigint → Cast { ty: Int64 }.
        let plan = lower("SELECT CAST(age AS bigint) FROM users");
        let LogicalNode::Project { outputs, .. } = plan else {
            panic!("expected Project");
        };
        match &outputs[0].expr {
            Expr::Cast { ty, .. } => assert_eq!(*ty, ProximaType::Int64),
            other => panic!("expected Cast to Int64, got {other:?}"),
        }
        // Identity-fold (zero-copy): name (String) AS varchar already has the target type,
        // so it folds to the bare column — no `Cast` node emitted.
        let plan = lower("SELECT CAST(name AS varchar) FROM users");
        let LogicalNode::Project { outputs, .. } = plan else {
            panic!("expected Project");
        };
        assert!(
            matches!(&outputs[0].expr, Expr::Column(_)),
            "identity cast should fold to the column (zero-copy), got {:?}",
            outputs[0].expr
        );
    }

    #[test]
    fn unknown_scalar_function_still_lowers() {
        // Unknown functions lower permissively (the DataFusion path may serve them; the
        // Volcano path raises UnknownFunction at execution, not at parse). Placeholder
        // return type is String.
        let plan = lower("SELECT some_udf(name) FROM users");
        let LogicalNode::Project { outputs, .. } = plan else {
            panic!("expected Project");
        };
        match &outputs[0].expr {
            Expr::FuncCall { name, .. } => assert_eq!(name, "some_udf"),
            other => panic!("expected FuncCall, got {other:?}"),
        }
    }

    #[test]
    fn window_function_declines_instead_of_dropping_the_over_clause() {
        // TD-187: lowering a windowed call here (rather than declining) would
        // silently DROP the `OVER (...)` clause and produce a plain scalar/
        // aggregate `Expr` — which either mis-evaluates (for a name that
        // happens to also be a registered scalar/aggregate builtin) or
        // declines further downstream by luck (for names like LAG that
        // aren't registered). Both `lower_scalar_function` (LAG/LEAD/RANK/…)
        // and `lower_aggregate_call` (AVG/SUM/COUNT/MIN/MAX used as a window
        // aggregate) must decline unconditionally whenever `f.over.is_some()`,
        // so the caller always falls through to DataFusion's real window
        // executor via the `ctx.sql()` fallback.
        assert!(
            lower_sql(
                "SELECT id, age - lag(age) OVER (ORDER BY id) AS delta FROM users",
                &catalog()
            )
            .is_err(),
            "a bare LAG window call must decline, not silently drop OVER"
        );
        assert!(
            lower_sql(
                "SELECT id, avg(age) OVER (PARTITION BY id ORDER BY id) AS moving_avg FROM users",
                &catalog()
            )
            .is_err(),
            "an aggregate-named function used as a window aggregate must decline too"
        );
        // No regression: the same functions used WITHOUT a window clause still lower.
        assert!(
            lower_sql("SELECT id, avg(age) FROM users GROUP BY id", &catalog()).is_ok(),
            "a genuine GROUP BY aggregate (no OVER) must keep lowering"
        );
    }

    #[test]
    fn custom_aggregate_lowers_to_aggregate_expr_custom() {
        // F3: a non-builtin aggregate registered in the shared registry (`product`) lowers to
        // AggregateExpr::Custom carrying the registry's return type, instead of being rejected.
        let plan = lower("SELECT product(age) FROM users");
        let LogicalNode::Project { input, .. } = plan else {
            panic!("expected Project");
        };
        let LogicalNode::Aggregate {
            aggregates,
            group_by,
            ..
        } = *input
        else {
            panic!("expected Aggregate");
        };
        assert!(group_by.is_empty());
        assert_eq!(aggregates.len(), 1);
        match &aggregates[0].agg {
            AggregateExpr::Custom {
                name,
                args,
                return_ty,
                ..
            } => {
                assert_eq!(name, "product");
                assert_eq!(args.len(), 1);
                assert_eq!(*return_ty, ProximaType::Float64);
            }
            other => panic!("expected Custom, got {other:?}"),
        }
    }

    #[test]
    fn ambiguous_column_errors_in_join() {
        // both tables have a column named `id`? users has id, orders has oid.
        // Construct an actual ambiguity: users.id vs another table with id.
        let mut c = catalog();
        c.register(
            "people",
            RelationalSchema::new(vec![ColumnInfo::new("id", ProximaType::Int64, false)]),
        );
        let err = lower_sql(
            "SELECT id FROM users INNER JOIN people ON users.id = people.id",
            &c,
        )
        .unwrap_err();
        assert!(matches!(err, FrontendError::AmbiguousColumn(_)));
    }

    #[test]
    fn lower_function_body_lowers_param_expression() {
        // F5: `CREATE FUNCTION double(x BIGINT) AS 'x * 2'` body → BinaryOp(Mul, Col(0), Lit).
        let body = lower_function_body("x * 2", &[("x".to_string(), ProximaType::Int64)]).unwrap();
        match body {
            Expr::BinaryOp { op, left, right } => {
                assert_eq!(op, BinaryOp::Mul);
                assert!(matches!(*left, Expr::Column(ColumnRef { ordinal: 0, .. })));
                assert!(matches!(*right, Expr::Literal { .. }));
            }
            other => panic!("expected BinaryOp, got {other:?}"),
        }
    }

    #[test]
    fn lower_function_body_supports_builtins_and_rejects_unknown_param() {
        // body may call builtins (resolved at execution against the registry) ...
        assert!(lower_function_body("abs(x)", &[("x".to_string(), ProximaType::Float64)]).is_ok());
        // ... and a reference to an undeclared parameter errors clearly.
        let err =
            lower_function_body("y + 1", &[("x".to_string(), ProximaType::Int64)]).unwrap_err();
        assert!(matches!(err, FrontendError::ColumnNotFound(_)));
    }

    // --- Special-syntax ANSI functions → registry FuncCall (TD-OLAP-5 P1b) ----

    fn first_output_expr(plan: LogicalNode) -> Expr {
        let LogicalNode::Project { outputs, .. } = plan else {
            panic!("expected Project");
        };
        outputs[0].expr.clone()
    }

    #[test]
    fn substring_from_for_lowers_to_substr() {
        let expr = first_output_expr(lower("SELECT SUBSTRING(name FROM 1 FOR 2) FROM users"));
        match expr {
            Expr::FuncCall {
                name,
                args,
                return_ty,
            } => {
                assert_eq!(name, "substr");
                assert_eq!(args.len(), 3);
                assert_eq!(return_ty, ProximaType::String);
            }
            other => panic!("expected substr FuncCall, got {other:?}"),
        }
        // SUBSTRING(x FOR n) implies FROM 1.
        let expr = first_output_expr(lower("SELECT SUBSTRING(name FOR 2) FROM users"));
        match expr {
            Expr::FuncCall { name, args, .. } => {
                assert_eq!(name, "substr");
                assert!(matches!(
                    args[1],
                    Expr::Literal {
                        value: ProximaValue::Int64(1),
                        ..
                    }
                ));
            }
            other => panic!("expected substr FuncCall, got {other:?}"),
        }
    }

    #[test]
    fn extract_lowers_to_date_part() {
        let expr = first_output_expr(lower("SELECT EXTRACT(YEAR FROM name) FROM users"));
        match expr {
            Expr::FuncCall {
                name,
                args,
                return_ty,
            } => {
                assert_eq!(name, "date_part");
                assert_eq!(return_ty, ProximaType::Float64);
                assert!(matches!(
                    &args[0],
                    Expr::Literal {
                        value: ProximaValue::String(field),
                        ..
                    } if field == "year"
                ));
            }
            other => panic!("expected date_part FuncCall, got {other:?}"),
        }
    }

    #[test]
    fn trim_variants_lower_to_trim_family() {
        for (sql, want) in [
            ("SELECT TRIM(name) FROM users", "btrim"),
            ("SELECT TRIM(LEADING 'x' FROM name) FROM users", "ltrim"),
            ("SELECT TRIM(TRAILING 'x' FROM name) FROM users", "rtrim"),
            ("SELECT TRIM(BOTH 'x' FROM name) FROM users", "btrim"),
        ] {
            let expr = first_output_expr(lower(sql));
            match expr {
                Expr::FuncCall { name, .. } => assert_eq!(name, want, "for {sql}"),
                other => panic!("expected {want} FuncCall for {sql}, got {other:?}"),
            }
        }
    }

    #[test]
    fn position_lowers_to_strpos_with_swapped_args() {
        let expr = first_output_expr(lower("SELECT POSITION('a' IN name) FROM users"));
        match expr {
            Expr::FuncCall { name, args, .. } => {
                assert_eq!(name, "strpos");
                // strpos(string, substring): the IN operand comes first.
                assert!(matches!(args[0], Expr::Column(_)), "haystack first");
                assert!(
                    matches!(&args[1], Expr::Literal { value: ProximaValue::String(sub), .. } if sub == "a")
                );
            }
            other => panic!("expected strpos FuncCall, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod td_rel_lower_order_by {
    use super::*;
    fn catalog() -> InMemoryCatalog {
        let mut c = InMemoryCatalog::new();
        c.register(
            "users",
            RelationalSchema::new(vec![
                ColumnInfo::new("id", ProximaType::Int64, false),
                ColumnInfo::new("name", ProximaType::String, true),
            ]),
        );
        c.register(
            "orders",
            RelationalSchema::new(vec![
                ColumnInfo::new("oid", ProximaType::Int64, false),
                ColumnInfo::new("uid", ProximaType::Int64, false),
                ColumnInfo::new("total", ProximaType::Float64, false),
            ]),
        );
        c
    }

    /// TD-REL-LOWER-1 root cause: a qualified ORDER BY key over an aliased
    /// join declined (`ColumnNotFound("u.name")`) because the post-projection
    /// scope carries no table qualifiers — sending the whole query down the
    /// legacy single-table fallthrough. It must lower.
    #[test]
    fn order_by_qualified_key_over_aliased_join_lowers() {
        for sql in [
            "SELECT u.name, sum(o.total) FROM users u JOIN orders o ON u.id = o.uid GROUP BY u.name ORDER BY u.name",
            "SELECT u.name, sum(o.total) FROM users u, orders o WHERE u.id = o.uid GROUP BY u.name ORDER BY u.name",
            "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.uid ORDER BY u.name",
            "SELECT users.name FROM users ORDER BY users.name",
        ] {
            let plan = lower_sql(sql, &catalog())
                .unwrap_or_else(|e| panic!("must lower, declined: {e:?}\n  {sql}"));
            assert!(
                matches!(plan, LogicalNode::Sort { .. }),
                "outermost Sort for {sql}"
            );
        }
    }

    /// The fallback resolves by the BARE column name — a qualified key whose
    /// column does not exist in the output still errors (never silently binds).
    #[test]
    fn order_by_qualified_key_missing_column_still_errors() {
        let err = lower_sql(
            "SELECT u.name FROM users u ORDER BY u.no_such_column",
            &catalog(),
        )
        .expect_err("unknown sort column must decline");
        assert!(
            matches!(err, FrontendError::ColumnNotFound(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn order_by_position_uses_the_projected_column_and_null_order() {
        let LogicalNode::Sort { keys, .. } = lower_sql(
            "SELECT id, name AS label FROM users ORDER BY 2 DESC NULLS LAST",
            &catalog(),
        )
        .expect("lower ORDER BY position") else {
            panic!("expected Sort");
        };
        let Expr::Column(column) = &keys[0].expr else {
            panic!("expected projected column");
        };
        assert_eq!(column.name, "label");
        assert_eq!(column.ordinal, 1);
        assert!(keys[0].descending);
        assert!(!keys[0].nulls_first);
        for position in [0, 3] {
            assert!(matches!(
                lower_sql(
                    &format!("SELECT id, name FROM users ORDER BY {position}"),
                    &catalog()
                ),
                Err(FrontendError::InvalidLiteral(_)),
            ));
        }
    }

    /// PostgreSQL answers rows for two outputs of one name (`SELECT a.id, b.id`), and
    /// refuses that name above them (42702). The plan keeps both outputs; a position names
    /// one; a qualified sort key means its column of the FROM clause.
    #[test]
    fn two_outputs_of_one_name_lower_and_that_name_is_ambiguous_above() {
        let sql = "SELECT a.id, b.name AS id FROM users a JOIN users b ON a.id = b.id";
        let LogicalNode::Project { outputs, .. } =
            lower_sql(sql, &catalog()).expect("two outputs of one name lower")
        else {
            panic!("expected a projection");
        };
        let names: Vec<_> = outputs.iter().map(|out| out.name.as_str()).collect();
        assert_eq!(names, ["id", "id"]);
        assert_ne!(outputs[0].expr, outputs[1].expr, "two different columns");
        let LogicalNode::Sort { keys, .. } = lower_sql(&format!("{sql} ORDER BY 1"), &catalog())
            .expect("a position names the first output")
        else {
            panic!("expected a sort");
        };
        // A key above the projection reads its output, which the plan types as nullable.
        let Expr::Column(key) = &keys[0].expr else {
            panic!("a position names an output column");
        };
        assert_eq!((key.ordinal, key.name.as_str()), (0, "id"));
        let LogicalNode::Sort { keys, .. } = lower_sql(&format!("{sql} ORDER BY a.id"), &catalog())
            .expect("a qualified key names its column")
        else {
            panic!("expected a sort");
        };
        assert!(matches!(&keys[0].expr, Expr::Column(key) if key.ordinal == 0));
        for reference in ["ORDER BY id", "ORDER BY \"id\""] {
            let lowered = lower_sql(&format!("{sql} {reference}"), &catalog());
            assert!(
                matches!(lowered, Err(FrontendError::AmbiguousColumn(_))),
                "{reference}"
            );
        }
    }

    /// VARCHAR(n) cuts a text; CHAR(n) is not read.
    #[test]
    fn a_character_cast_keeps_its_length() {
        use sqlparser::ast::CharacterLength::IntegerLength;
        let length = |length| Some(IntegerLength { length, unit: None });
        for (text, data_type, expected) in [
            ("abc", SqlDataType::Varchar(length(2)), "ab"),
            ("a  ", SqlDataType::CharacterVarying(length(2)), "a "),
            ("\u{e9}bc", SqlDataType::CharVarying(length(2)), "\u{e9}b"),
            ("a  ", SqlDataType::Varchar(None), "a  "),
            ("abc ", SqlDataType::Text, "abc "),
        ] {
            let cast = cast_to(
                Expr::literal(ProximaValue::String(text.into())),
                ProximaType::String,
                length_of(&data_type),
            );
            assert_eq!(
                cast,
                Expr::literal(ProximaValue::String(expected.into())),
                "{text:?}::{data_type}"
            );
        }
        for data_type in [SqlDataType::Char(length(3)), SqlDataType::Character(None)] {
            assert!(sql_type_to_proxima(&data_type).is_err(), "{data_type}");
        }
    }
}

/// A column reference binds by all of its parts, as PostgreSQL does: none is dropped.
#[cfg(test)]
mod column_reference_parts {
    use super::*;

    fn catalog() -> InMemoryCatalog {
        let mut c = InMemoryCatalog::new();
        for name in ["t", "public.t", "a.t", "b.t", "b.u"] {
            c.register(
                name,
                RelationalSchema::new(vec![ColumnInfo::new("id", ProximaType::Int64, false)]),
            );
        }
        c
    }

    /// `Ok` or the variant's name, beside the statement that got it.
    fn lowered(sql: &str) -> (&str, String) {
        let outcome = match lower_sql(sql, &catalog()) {
            Ok(_) => "Ok".to_string(),
            Err(error) => {
                let debug = format!("{error:?}");
                debug.split('(').next().unwrap_or_default().to_string()
            }
        };
        (sql, outcome)
    }

    fn check(expected: &str, statements: &[&str]) {
        let got: Vec<_> = statements.iter().map(|sql| lowered(sql)).collect();
        let want: Vec<_> = statements
            .iter()
            .map(|sql| (*sql, expected.to_string()))
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn the_exposed_name_of_a_table_is_its_last_part() {
        check(
            "Ok",
            &[
                "SELECT t.id FROM public.t",
                "SELECT public.t.id FROM public.t",
                "SELECT public.t.id FROM t",
                "SELECT PUBLIC.T.ID FROM Public.t",
                "SELECT a.t.id FROM a.t",
                "SELECT x.id FROM public.t AS x",
                "SELECT t.id FROM a.t",
                "SELECT a.t.id, b.t.id FROM a.t, b.t",
                "SELECT public.t.id FROM public.t ORDER BY public.t.id",
                "SELECT t.id FROM public.t ORDER BY t.id",
            ],
        );
    }

    #[test]
    fn a_reference_that_names_no_from_entry_is_refused() {
        check(
            "MissingFromEntry",
            &[
                // Two parts were read and the third dropped: `id` answered as `nosuch`.
                "SELECT t.id.nosuch FROM t",
                "SELECT nosuch.id FROM t",
                "SELECT b.t.id FROM a.t",
                // The schema has an entry and so has the table, but not the two together.
                "SELECT a.u.id FROM a.t, b.u",
                "SELECT public.x.id FROM public.t AS x",
                "SELECT t.id FROM public.t AS x",
                "SELECT id FROM t ORDER BY nosuch.id",
                "SELECT id FROM a.t ORDER BY b.t.id",
                "SELECT id FROM t ORDER BY t.id.id",
            ],
        );
    }

    #[test]
    fn two_entries_of_one_exposed_name_make_it_ambiguous() {
        check("AmbiguousTable", &["SELECT t.id FROM a.t, b.t"]);
        check("AmbiguousColumn", &["SELECT id FROM a.t, b.t"]);
        check(
            "ColumnNotFound",
            &[
                "SELECT t.nosuch FROM public.t",
                "SELECT public.t.nosuch FROM public.t",
            ],
        );
    }
}
