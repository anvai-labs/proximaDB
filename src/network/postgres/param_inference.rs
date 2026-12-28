//! Parameter type inference for a Parse message that leaves a `$N` parameter's
//! type open (PostgreSQL 14, `src/backend/parser/parse_param.c`).
//!
//! A driver that sends a query with no parameter OIDs (asyncpg, pgx) encodes
//! each value by the OID the server reports in ParameterDescription. Reporting
//! `text` for every open parameter made asyncpg refuse an integer argument
//! client-side and pgx fail to find an encode plan. This module deduces the
//! type the way the PostgreSQL analyzer does, so the reported OID is the one a
//! driver needs:
//!
//! * Each parameter has one slot: unseen, seen-but-unknown, or typed. A client
//!   that declared an OID fixed its slot; the others are open.
//! * A reference to `$N` takes the slot's type when it is already typed, else
//!   it is unknown. Coercing an unknown reference to a type types the slot — or
//!   fails with 42P08 `inconsistent types deduced for parameter $N` when an
//!   earlier determination disagrees.
//! * Expressions are transformed in the analyzer's order (a SELECT: FROM,
//!   target list, WHERE, HAVING, ORDER BY, GROUP BY, LIMIT; an UPDATE: WHERE
//!   before SET), so the first determination wins and later references inherit
//!   it (`SELECT $1::int4, $1::int8` reports int4).
//! * A cast names its type; a binary operator takes the known operand's type;
//!   with both operands unknown, comparisons, `||` and the pattern matches
//!   resolve to text and arithmetic fails with 42725 `operator is not unique`;
//!   `IN`, `BETWEEN`, `CASE`, `VALUES`, a set operation and `COALESCE` take
//!   the common type of their operands (text when none is known); WHERE,
//!   HAVING and the boolean contexts coerce to boolean; LIMIT and OFFSET
//!   coerce to bigint; an INSERT cell or an UPDATE assignment takes its
//!   column's type; a comparison with a column takes the column's type.
//! * When everything else is done, an unknown parameter that is a target-list
//!   entry on its own becomes text (`SELECT $1` is text). Any other parameter
//!   still unknown — and any slot the statement never referenced — is
//!   42P18 `could not determine data type of parameter $N`.
//!
//! Column types come from the catalog, so inference runs in two steps:
//! [`plan`] parses the statement and names the tables it reads, the caller
//! resolves those tables into a [`ColumnTypes`], and [`resolve`] walks the
//! statement. A statement the parser does not accept has no plan, and the
//! caller keeps its previous behavior: the engine reports the syntax error.

use std::collections::HashMap;
use std::ops::ControlFlow;

use sqlparser::ast::{
    AccessExpr, Array, Assignment, BinaryOperator, DataType, Expr, Function, FunctionArg,
    FunctionArgExpr, FunctionArgumentClause, FunctionArguments, GroupByExpr, Ident, LimitClause,
    NamedWindowExpr, ObjectName, ObjectNamePart, OrderByKind, Query, Select, SelectItem, SetExpr,
    Statement, Subscript, TableFactor, TableWithJoins, UnaryOperator, Value, Values, Visit,
    Visitor, WindowFrameBound, WindowFrameUnits, WindowSpec, WindowType,
};
use sqlparser::ast::{visit_expressions, visit_relations};
use sqlparser::dialect::{GenericDialect, PostgreSqlDialect};
use sqlparser::parser::Parser;

/// PostgreSQL type OIDs, as ParameterDescription reports them.
pub(crate) mod oid {
    pub const BOOL: i32 = 16;
    pub const BYTEA: i32 = 17;
    pub const INT8: i32 = 20;
    pub const INT2: i32 = 21;
    pub const INT4: i32 = 23;
    pub const TEXT: i32 = 25;
    pub const JSON: i32 = 114;
    pub const BPCHAR: i32 = 1042;
    pub const VARCHAR: i32 = 1043;
    pub const FLOAT4: i32 = 700;
    pub const FLOAT8: i32 = 701;
    pub const DATE: i32 = 1082;
    pub const TIME: i32 = 1083;
    pub const TIMETZ: i32 = 1266;
    pub const TIMESTAMP: i32 = 1114;
    pub const TIMESTAMPTZ: i32 = 1184;
    pub const INTERVAL: i32 = 1186;
    pub const NUMERIC: i32 = 1700;
    pub const UUID: i32 = 2950;
    pub const JSONB: i32 = 3802;
    pub const NAME: i32 = 19;
    pub const MONEY: i32 = 790;
    pub const INET: i32 = 869;
    pub const CIDR: i32 = 650;
    pub const MACADDR: i32 = 829;
    pub const MACADDR8: i32 = 774;
    pub const XID: i32 = 28;
    pub const TEXT_ARRAY: i32 = 1009;
    pub const ANY: i32 = -1;
}

/// A statement and the tables whose columns it may compare a parameter with.
pub(crate) struct ParameterPlan {
    statement: Statement,
    /// The highest `$N` the statement names, as a token of its own: every slot
    /// up to it exists, whether or not the walk reached it.
    highest: usize,
    /// Every relation the statement names, in order of first appearance, as
    /// written (`schema.table` for a qualified name).
    pub tables: Vec<String>,
}

/// The statements of a text as the generic SQL dialect reads them, or as
/// the PostgreSQL dialect does when the generic one cannot: the latter reads
/// the pgvector distance operators (`<->`, `<#>`, `<~>`, `<%>`).
fn parse_statements(query: &str) -> Option<Vec<Statement>> {
    Parser::parse_sql(&GenericDialect {}, query)
        .or_else(|_| Parser::parse_sql(&PostgreSqlDialect {}, query))
        .ok()
}

/// Parse a statement for inference. `None` when the text is not one statement
/// this parser accepts: nothing is inferred and nothing is refused.
pub(crate) fn plan(query: &str) -> Option<ParameterPlan> {
    let mut statements = parse_statements(query)?;
    if statements.len() != 1 {
        return None;
    }
    let statement = statements.pop()?;
    let mut tables = Vec::new();
    let _ = visit_relations(&statement, |name: &ObjectName| {
        let written = relation_name(name);
        if !written.is_empty() && !tables.contains(&written) {
            tables.push(written);
        }
        ControlFlow::<()>::Continue(())
    });
    let highest = crate::network::postgres::pgvector_params::highest_parameter_index(query)
        .unwrap_or(0)
        .min(crate::network::postgres::pgvector_params::MAX_PARAMETERS);
    Some(ParameterPlan {
        statement,
        tables,
        highest,
    })
}

/// One use of a parameter as a statement's row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowCountUse {
    /// The parameter's number, from 1.
    pub(crate) parameter: usize,
    /// Where its placeholder token starts in the statement's text.
    pub(crate) location: sqlparser::tokenizer::Location,
    /// `OFFSET` (PostgreSQL's message names it) rather than `LIMIT` / `FETCH`.
    pub(crate) offset: bool,
}

/// Collects the parameters a statement's `LIMIT`, `OFFSET` and `FETCH FIRST`
/// clauses use as their row count.
#[derive(Default)]
struct RowCounts {
    parameters: Vec<usize>,
    locations: Vec<sqlparser::tokenizer::Location>,
    offsets: Vec<bool>,
}
impl Visitor for RowCounts {
    type Break = ();
    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        let mut counts: Vec<(&Expr, bool)> = Vec::new();
        if let Some(fetch) = &query.fetch
            && let Some(quantity) = &fetch.quantity
        {
            counts.push((quantity, false));
        }
        match &query.limit_clause {
            Some(LimitClause::LimitOffset { limit, offset, .. }) => {
                counts.extend(limit.as_ref().map(|limit| (limit, false)));
                counts.extend(offset.as_ref().map(|offset| (&offset.value, true)));
            }
            Some(LimitClause::OffsetCommaLimit { offset, limit }) => {
                counts.push((offset, true));
                counts.push((limit, false));
            }
            None => {}
        }
        for (mut count, offset) in counts {
            while let Expr::Nested(inner)
            | Expr::UnaryOp {
                op: UnaryOperator::Plus,
                expr: inner,
            } = count
            {
                count = inner;
            }
            if let Expr::Value(value) = count
                && let Some(parameter) = parameter_number(&value.value.to_string())
            {
                self.parameters.push(parameter);
                self.locations.push(value.span.start);
                self.offsets.push(offset);
            }
        }
        ControlFlow::Continue(())
    }
}

/// The parameters a statement uses only as a row count (`LIMIT $n`,
/// `OFFSET +$n`, `FETCH FIRST $n ROWS`). PostgreSQL coerces a row count to
/// bigint, so a double precision value there is rounded half to even
/// (`rint`) before the statement runs, unlike a numeric literal (half away
/// from zero): the caller rounds such a value at Bind.
pub(crate) fn row_count_parameters(query: &str) -> Vec<usize> {
    let Some(statements) = parse_statements(query) else {
        return Vec::new();
    };
    let [statement] = statements.as_slice() else {
        return Vec::new();
    };
    let row_counts = RowCounts::collect(statement);
    let mut everywhere = Vec::new();
    let _ = visit_expressions(statement, |expr: &Expr| {
        if let Expr::Value(value) = expr
            && let Some(parameter) = parameter_number(&value.value.to_string())
        {
            everywhere.push(parameter);
        }
        ControlFlow::<()>::Continue(())
    });
    let mut only = row_counts.parameters.clone();
    only.sort_unstable();
    only.dedup();
    only.retain(|parameter| {
        let as_count = row_counts
            .parameters
            .iter()
            .filter(|p| *p == parameter)
            .count();
        everywhere.iter().filter(|p| *p == parameter).count() == as_count
    });
    only
}

/// Every use of a parameter as a statement's row count — `LIMIT $n`,
/// `OFFSET $n`, `FETCH FIRST $n ROWS` — wherever else the parameter may
/// appear, once per use with where its token is: Bind writes each of these
/// occurrences as the bare number the reader takes, whatever the parameter's
/// declared type.
pub(crate) fn row_count_uses(query: &str) -> Vec<RowCountUse> {
    let Some(statements) = parse_statements(query) else {
        return vec![];
    };
    let [statement] = statements.as_slice() else {
        return vec![];
    };
    let counts = RowCounts::collect(statement);
    counts
        .parameters
        .into_iter()
        .zip(counts.locations)
        .zip(counts.offsets)
        .map(|((parameter, location), offset)| RowCountUse {
            parameter,
            location,
            offset,
        })
        .collect()
}

impl RowCounts {
    fn collect(statement: &Statement) -> Self {
        let mut counts = Self::default();
        let _ = statement.visit(&mut counts);
        counts
    }
}

/// The parameters a statement uses where their declared type decides the
/// answer: as the operand of a unary `+` / `-` / `~`, of an arithmetic operator
/// (`+`, `-`, `*`, `/`, `%`, the bitwise operators, `^`) — through
/// parentheses — or of a cast. An int2 or int8 parameter there cannot be
/// written as a bare token, which reads as int4: `$1 + 1` with $1 = 2147483647
/// bigint is 2147483648 where the bare text overflows int4, `$1 + $1` with
/// $1 = 32767 smallint is out of range where the bare text is 65534, and
/// `$1::bigint + 1` with $1 = the bigint minimum is not the negation of
/// `9223372036854775808::bigint`. Bind keeps such a parameter inside the
/// `CAST` of its declared type; every other use stays a bare literal.
pub(crate) fn width_sensitive_locations(query: &str) -> Vec<sqlparser::tokenizer::Location> {
    let Some(statements) = parse_statements(query) else {
        return Vec::new();
    };
    let [statement] = statements.as_slice() else {
        return Vec::new();
    };
    let mut sensitive = WidthSensitive {
        depth: 0,
        parameters: Vec::new(),
    };
    let _ = statement.visit(&mut sensitive);
    let mut counts = RowCounts::collect(statement);
    counts.locations.sort_unstable();
    sensitive
        .parameters
        .retain(|loc| counts.locations.binary_search(loc).is_err());
    sensitive.parameters.sort_unstable();
    sensitive.parameters
}

fn conflict_update(insert: &sqlparser::ast::Insert) -> Option<&sqlparser::ast::DoUpdate> {
    use sqlparser::ast::{OnConflictAction, OnInsert};
    match insert.on.as_ref()? {
        OnInsert::OnConflict(conflict) => match &conflict.action {
            OnConflictAction::DoUpdate(update) => Some(update),
            OnConflictAction::DoNothing => None,
        },
        _ => None,
    }
}

/// Whether a statement is an `INSERT … ON CONFLICT DO UPDATE`, whose
/// expressions the relational engine lowers.
pub(crate) fn updates_on_conflict(query: &str) -> bool {
    query.to_ascii_lowercase().contains("conflict")
        && parse_statements(query).is_some_and(|statements| {
            matches!(statements.as_slice(),
                [sqlparser::ast::Statement::Insert(insert)] if conflict_update(insert).is_some())
        })
}

/// The $n tokens that are themselves a value an `INSERT … ON CONFLICT DO
/// UPDATE` assigns — the whole of it, an argument of its `COALESCE` or a result
/// of its `CASE` — and those an `IS [NOT] NULL` tests, whose text is not read.
/// The operand of a comparison is neither.
pub(crate) fn conflict_assignment_locations(query: &str) -> Vec<sqlparser::tokenizer::Location> {
    let mut locations = Vec::new();
    if let Some(statements) = parse_statements(query)
        && let [sqlparser::ast::Statement::Insert(insert)] = statements.as_slice()
        && let Some(update) = conflict_update(insert)
    {
        for set in &update.assignments {
            assigned_parameters(&set.value, &mut locations);
        }
        let _ = sqlparser::ast::visit_expressions(update, |expr: &Expr| {
            if let Expr::IsNull(tested) | Expr::IsNotNull(tested) = expr {
                parameter_location(tested, &mut locations);
            }
            ControlFlow::<()>::Continue(())
        });
    }
    locations
}

/// Adds the location of a bare $n, in parentheses or not.
fn parameter_location(expr: &Expr, locations: &mut Vec<sqlparser::tokenizer::Location>) {
    match expr {
        Expr::Nested(inner) => parameter_location(inner, locations),
        Expr::Value(value) if parameter_number(&value.value.to_string()).is_some() => {
            locations.push(value.span.start);
        }
        _ => {}
    }
}

fn assigned_parameters(value: &Expr, locations: &mut Vec<sqlparser::tokenizer::Location>) {
    match value {
        Expr::Value(_) => parameter_location(value, locations),
        Expr::Nested(inner) => assigned_parameters(inner, locations),
        Expr::Function(function) if function.name.to_string().eq_ignore_ascii_case("coalesce") => {
            if let FunctionArguments::List(list) = &function.args {
                for argument in &list.args {
                    if let FunctionArg::Unnamed(FunctionArgExpr::Expr(argument)) = argument {
                        assigned_parameters(argument, locations);
                    }
                }
            }
        }
        Expr::Case {
            conditions,
            else_result,
            ..
        } => {
            for when in conditions {
                assigned_parameters(&when.result, locations);
            }
            if let Some(value) = else_result {
                assigned_parameters(value, locations);
            }
        }
        _ => {}
    }
}

/// The $n tokens a statement's WHERE clauses use as predicate operands —
/// compared, listed in an `IN`, bounded in a `BETWEEN`, matched by a `LIKE`
/// pattern, combined in arithmetic or, with `in_casts`, read by a cast the
/// client wrote. Bind writes a parameter there as a value of its declared type
/// (`CAST('x' AS TEXT)`), where an untyped literal would be read as the
/// column's type or as the cast's. The array of an `= ANY($1)` is no operand.
/// A SELECT's (every set operand and `WITH` body), an UPDATE's and a DELETE's
/// WHERE, and the WHERE and SET values of an `ON CONFLICT DO UPDATE`.
pub(crate) fn predicate_operand_locations(
    query: &str,
    in_casts: bool,
) -> Vec<sqlparser::tokenizer::Location> {
    use sqlparser::ast::Statement;
    let Some(statements) = parse_statements(query) else {
        return Vec::new();
    };
    let [statement] = statements.as_slice() else {
        return Vec::new();
    };
    let mut operands = PredicateOperands {
        in_casts,
        ..Default::default()
    };
    let mut selections: Vec<&Expr> = Vec::new();
    fn body_selections<'a>(body: &'a SetExpr, selections: &mut Vec<&'a Expr>) {
        match body {
            SetExpr::Select(select) => selections.extend(select.selection.as_ref()),
            SetExpr::Query(query) => query_selections(query, selections),
            SetExpr::SetOperation { left, right, .. } => {
                body_selections(left, selections);
                body_selections(right, selections);
            }
            _ => {}
        }
    }
    fn query_selections<'a>(query: &'a Query, selections: &mut Vec<&'a Expr>) {
        if let Some(with) = &query.with {
            for cte in &with.cte_tables {
                query_selections(&cte.query, selections);
            }
        }
        body_selections(&query.body, selections);
    }
    match statement {
        Statement::Query(query) => query_selections(query, &mut selections),
        Statement::Update(update) => selections.extend(update.selection.as_ref()),
        Statement::Delete(delete) => selections.extend(delete.selection.as_ref()),
        Statement::Insert(insert) => {
            if let Some(update) = conflict_update(insert) {
                selections.extend(update.assignments.iter().map(|set| &set.value));
                selections.extend(update.selection.as_ref());
            }
        }
        _ => {}
    }
    for selection in selections {
        let _ = selection.visit(&mut operands);
    }
    operands.sorted()
}

/// The $n tokens of a query, wherever an expression stands: not under a cast
/// the client wrote, nor the array of an `= ANY($1)`. A parameter declared a
/// UUID is one in each of them; as a quoted text, `COALESCE($1, $2) = b.u` in
/// a JOIN's ON or a HAVING compares a text with a UUID.
pub(crate) fn query_parameter_locations(query: &str) -> Vec<sqlparser::tokenizer::Location> {
    let Some(statements) = parse_statements(query) else {
        return Vec::new();
    };
    let [statement @ sqlparser::ast::Statement::Query(_)] = statements.as_slice() else {
        return Vec::new();
    };
    let mut operands = PredicateOperands::default();
    let _ = statement.visit(&mut operands);
    operands.sorted()
}

/// Collects the placeholders under a WHERE.
#[derive(Default)]
struct PredicateOperands {
    /// Whether one under a cast the client wrote counts.
    in_casts: bool,
    casts: usize,
    /// Those that are the array of an ANY or ALL.
    arrays: Vec<sqlparser::tokenizer::Location>,
    locations: Vec<sqlparser::tokenizer::Location>,
}

impl PredicateOperands {
    fn sorted(mut self) -> Vec<sqlparser::tokenizer::Location> {
        self.locations
            .retain(|location| !self.arrays.contains(location));
        self.locations.sort_unstable();
        self.locations.dedup();
        self.locations
    }
}

impl Visitor for PredicateOperands {
    type Break = ();
    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        match expr {
            Expr::Cast { .. } | Expr::TypedString { .. } => self.casts += 1,
            Expr::AnyOp { right, .. } | Expr::AllOp { right, .. } => {
                let mut array = right.as_ref();
                while let Expr::Nested(inner) | Expr::Cast { expr: inner, .. } = array {
                    array = inner;
                }
                if let Expr::Value(value) = array {
                    self.arrays.push(value.span.start);
                }
            }
            Expr::Value(value)
                if (self.in_casts || self.casts == 0)
                    && parameter_number(&value.value.to_string()).is_some() =>
            {
                self.locations.push(value.span.start);
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }
    fn post_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if matches!(expr, Expr::Cast { .. } | Expr::TypedString { .. }) {
            self.casts -= 1;
        }
        ControlFlow::Continue(())
    }
}

/// Collects the parameters under a width-deciding node.
struct WidthSensitive {
    depth: usize,
    parameters: Vec<sqlparser::tokenizer::Location>,
}

impl Visitor for WidthSensitive {
    type Break = ();
    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if width_decides(expr) {
            self.depth += 1;
        } else if self.depth > 0
            && let Expr::Value(value) = expr
            && parameter_number(&value.value.to_string()).is_some()
        {
            self.parameters.push(value.span.start);
        }
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if width_decides(expr) {
            self.depth -= 1;
        }
        ControlFlow::Continue(())
    }
}

/// Whether an expression's operands are used as their declared type: a unary
/// sign or bitwise not, an arithmetic operator (comparisons and the boolean
/// operators excluded — a bare token compares as the value it is), or a cast.
fn width_decides(expr: &Expr) -> bool {
    match expr {
        Expr::UnaryOp {
            op: UnaryOperator::Minus | UnaryOperator::Plus | UnaryOperator::BitwiseNot,
            ..
        }
        | Expr::Cast { .. } => true,
        Expr::BinaryOp { op, .. } => matches!(
            op,
            BinaryOperator::Plus
                | BinaryOperator::Minus
                | BinaryOperator::Multiply
                | BinaryOperator::Divide
                | BinaryOperator::Modulo
                | BinaryOperator::PGExp
                | BinaryOperator::BitwiseAnd
                | BinaryOperator::BitwiseOr
                | BinaryOperator::BitwiseXor
                | BinaryOperator::PGBitwiseXor
                | BinaryOperator::PGBitwiseShiftLeft
                | BinaryOperator::PGBitwiseShiftRight
        ),
        _ => false,
    }
}

/// The ParameterDescription of a statement the inference does not walk: the
/// declared OIDs when the client declared every slot; else a refusal, since
/// nothing deduces an open slot and a guessed type is a wrong OID a driver
/// would encode by — 42601 with the parser's reason when no dialect reads the
/// text (PostgreSQL refuses what it cannot parse so), 42P18 on the first open
/// slot otherwise.
pub(crate) fn without_plan(query: &str, declared: &[i32]) -> Result<Vec<i32>, InferenceError> {
    let highest = crate::network::postgres::pgvector_params::highest_parameter_index(query)
        .unwrap_or(0)
        .min(crate::network::postgres::pgvector_params::MAX_PARAMETERS);
    let types: Vec<i32> = (0..highest.max(declared.len()))
        .map(|index| declared.get(index).copied().unwrap_or(0))
        .collect();
    let Some(open) = types.iter().position(|oid| *oid == 0) else {
        return Ok(types);
    };
    // A text neither dialect reads is a syntax error to PostgreSQL too (or a
    // shape the server cannot serve): refused as one, with the reason.
    if let Err(error) = Parser::parse_sql(&PostgreSqlDialect {}, query) {
        return Err(InferenceError::Syntax {
            reason: error
                .to_string()
                .trim_start_matches("sql parser error: ")
                .to_string(),
        });
    }
    Err(InferenceError::Indeterminate {
        parameter: open + 1,
    })
}

/// Whether a statement answers rows, for Describe: `Some(false)` for a
/// statement PostgreSQL describes with NoData (a setting, DDL, a transaction
/// command, an INSERT/UPDATE/DELETE without RETURNING, the empty statement),
/// `Some(true)` for a query, and `None` for a statement this parser does not
/// accept, where nothing changes.
pub(crate) fn returns_rows(query: &str) -> Option<bool> {
    let statements = Parser::parse_sql(&GenericDialect {}, query).ok()?;
    let [statement] = statements.as_slice() else {
        // No statement at all (empty text, a lone semicolon, a comment) has
        // no result; several statements are refused by Parse before Describe.
        return Some(!statements.is_empty());
    };
    let returning = |returning: &Option<Vec<SelectItem>>| {
        returning.as_ref().is_some_and(|items| !items.is_empty())
    };
    Some(match statement {
        Statement::Query(_) => true,
        Statement::Insert(insert) => returning(&insert.returning),
        Statement::Update(update) => returning(&update.returning),
        Statement::Delete(delete) => returning(&delete.returning),
        Statement::ShowVariable { .. }
        | Statement::ShowVariables { .. }
        | Statement::ShowTables { .. }
        | Statement::ShowColumns { .. }
        | Statement::ShowFunctions { .. }
        | Statement::ShowCreate { .. }
        | Statement::Explain { .. } => true,
        // A statement whose result this server does not define keeps the
        // description it had.
        Statement::Copy { .. }
        | Statement::Call(_)
        | Statement::Execute { .. }
        | Statement::Fetch { .. } => return None,
        _ => false,
    })
}

/// The catalog types of the tables a plan names, each column list in the
/// catalog's order: table → (column, type OID).
#[derive(Default)]
pub(crate) struct ColumnTypes {
    tables: HashMap<String, Vec<(String, i32)>>,
}

impl ColumnTypes {
    /// Record a table's columns as the catalog lists them (names in the case
    /// the catalog stores), keyed by the table name as a reference folds it.
    /// A table the catalog does not know keeps no entry, so its columns type
    /// nothing.
    pub(crate) fn add_table(
        &mut self,
        table: &str,
        columns: impl IntoIterator<Item = (String, i32)>,
    ) {
        self.tables
            .insert(table.to_string(), columns.into_iter().collect());
    }

    fn column_named(&self, table: &str, column: &Ident) -> Option<i32> {
        find_column(self.tables.get(table)?, column).copied()
    }
}

/// The column a reference names, as the server resolves it against the names
/// the catalog stores (which keep the case they were created with): a quoted
/// name matches exactly; an unquoted one matches its lowercase spelling, or
/// else the one column that equals it ignoring case. Two such columns name
/// none, so the reference types nothing.
fn find_column<'a, T>(columns: &'a [(String, T)], column: &Ident) -> Option<&'a T> {
    let folded = fold(column);
    if let Some((_, found)) = columns.iter().find(|(name, _)| *name == folded) {
        return Some(found);
    }
    if column.quote_style.is_some() {
        return None;
    }
    let mut matching = columns
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case(&folded));
    let (_, found) = matching.next()?;
    matching.next().is_none().then_some(found)
}

/// A refusal PostgreSQL's analyzer raises while deducing a parameter's type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InferenceError {
    /// 42P18: a referenced parameter nothing typed, or a slot the statement
    /// never referenced.
    Indeterminate { parameter: usize },
    /// 42P08: two determinations of one parameter disagree. The message is
    /// PostgreSQL's (`parse_param.c` names the parameter, not the types).
    Inconsistent {
        parameter: usize,
        first: i32,
        second: i32,
    },
    /// 42725: an operator with no operand of a known type.
    OperatorNotUnique { operator: String },
    /// 42725: a function whose candidates an unknown argument cannot choose
    /// between (`function sum(unknown) is not unique`).
    FunctionNotUnique { signature: String },
    /// 42601: a statement with an open parameter that neither SQL dialect
    /// reads, so nothing can type the parameter; PostgreSQL refuses a
    /// statement it cannot parse with this code at Parse.
    Syntax { reason: String },
}

impl InferenceError {
    pub(crate) fn sqlstate(&self) -> &'static str {
        match self {
            InferenceError::Indeterminate { .. } => "42P18",
            InferenceError::Inconsistent { .. } => "42P08",
            InferenceError::OperatorNotUnique { .. } => "42725",
            InferenceError::FunctionNotUnique { .. } => "42725",
            InferenceError::Syntax { .. } => "42601",
        }
    }

    /// The DETAIL PostgreSQL sends with the refusal: the two types of a
    /// 42P08 (`%s versus %s`).
    pub(crate) fn detail(&self) -> Option<String> {
        match self {
            InferenceError::Inconsistent { first, second, .. } => Some(format!(
                "{} versus {}",
                type_name(*first),
                type_name(*second)
            )),
            InferenceError::OperatorNotUnique { .. } => {
                Some("Could not choose a best candidate operator.".into())
            }
            InferenceError::FunctionNotUnique { .. } => {
                Some("Could not choose a best candidate function.".into())
            }
            InferenceError::Indeterminate { .. } | InferenceError::Syntax { .. } => None,
        }
    }

    /// The HINT PostgreSQL sends with the refusal.
    pub(crate) fn hint(&self) -> Option<&'static str> {
        match self {
            InferenceError::OperatorNotUnique { .. } | InferenceError::FunctionNotUnique { .. } => {
                Some("You might need to add explicit type casts.")
            }
            _ => None,
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            InferenceError::Indeterminate { parameter } => {
                format!("could not determine data type of parameter ${parameter}")
            }
            InferenceError::Inconsistent { parameter, .. } => {
                format!("inconsistent types deduced for parameter ${parameter}")
            }
            InferenceError::OperatorNotUnique { operator } => {
                format!("operator is not unique: {operator}")
            }
            InferenceError::FunctionNotUnique { signature } => {
                format!("function {signature} is not unique")
            }
            InferenceError::Syntax { reason } => format!("syntax error: {reason}"),
        }
    }
}

/// A Parse that leaves a slot open (OID 0) although its statement names no
/// parameter: PostgreSQL refuses it as it refuses any slot nothing typed
/// (42P18) instead of reporting OID 0. `None` when every declared slot has a
/// type.
pub(crate) fn unreferenced_open_slot(declared: &[i32]) -> Option<InferenceError> {
    declared
        .iter()
        .position(|oid| *oid == 0)
        .map(|index| InferenceError::Indeterminate {
            parameter: index + 1,
        })
}

/// The ParameterDescription OIDs of a plan's parameters: the client's declared
/// OID where it gave one (non-zero), else the deduced type, in `$N` order up
/// to the highest parameter the statement names or the client declared. A
/// parameter the walk does not reach is 42P18, never a missing OID.
pub(crate) fn resolve(
    plan: &ParameterPlan,
    declared: &[i32],
    columns: &ColumnTypes,
) -> Result<Vec<i32>, InferenceError> {
    let mut resolver = Resolver::new(declared, columns);
    resolver.statement(&plan.statement)?;
    resolver.finish(plan.highest)
}

/// `schema.table` folded as a reference (`public.` dropped, as the default
/// schema names the same table); empty when a part is not a name.
fn relation_name(name: &ObjectName) -> String {
    let mut parts: Vec<String> = name
        .0
        .iter()
        .map(|part| match part {
            ObjectNamePart::Identifier(ident) => fold(ident),
            ObjectNamePart::Function(_) => String::new(),
        })
        .collect();
    if parts.is_empty() || parts.iter().any(String::is_empty) {
        return String::new();
    }
    if parts.len() == 2 && parts[0] == "public" {
        parts.remove(0);
    }
    parts.join(".")
}

/// The last identifier of an object name.
fn last_ident(name: &ObjectName) -> Option<&Ident> {
    match name.0.last()? {
        ObjectNamePart::Identifier(ident) => Some(ident),
        ObjectNamePart::Function(_) => None,
    }
}

/// The last identifier of an object name, folded as a reference.
fn last_part(name: &ObjectName) -> Option<String> {
    last_ident(name).map(fold)
}

/// A column reference as the analyzer folds it: an unquoted identifier is
/// lowercased, a quoted one keeps its case.
fn fold(ident: &Ident) -> String {
    if ident.quote_style.is_some() {
        ident.value.clone()
    } else {
        ident.value.to_ascii_lowercase()
    }
}

/// The type of an expression while the statement is walked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    Known(i32),
    /// No type yet: an open parameter, a string literal, `NULL`. The context
    /// types it, as PostgreSQL's `unknown` is typed by its context.
    Unknown,
    /// A type PostgreSQL knows and this walk does not (a column of a table
    /// the catalog does not describe, a function outside the table, a
    /// composite): an open parameter it would type is refused instead.
    Opaque,
}

impl Ty {
    fn known(self) -> Option<i32> {
        match self {
            Ty::Known(oid) => Some(oid),
            Ty::Unknown | Ty::Opaque => None,
        }
    }
}

/// One parameter's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// Declared open and not referenced yet. PostgreSQL reports OID 0 only
    /// for a slot a fixed-type Parse declared; an open one is 42P18.
    Unseen,
    /// Referenced, its type not yet deduced.
    Unknown,
    Typed(i32),
    /// Its first determination is one this walk cannot make the way
    /// PostgreSQL makes it: refused with 42P18 rather than guessed, since a
    /// wrong OID makes a driver encode the value wrong.
    Refused,
}

/// A relation one query level makes visible to a column reference.
#[derive(Clone, Debug)]
enum Relation {
    /// A table, by the name the catalog knows it under.
    Table(String),
    /// A derived table or a CTE: its columns as its query types them.
    Columns(Vec<(String, Ty)>),
    /// A relation whose columns are not known (a table function, a nested
    /// join's alias): a column it may own types nothing.
    Opaque,
}

/// The FROM items one query level makes visible to a column reference:
/// `alias` (an explicit alias, else the relation's own name) → relation.
struct Scope {
    relations: Vec<(String, Relation)>,
}

/// One column of a set-operation arm: its type, and the open parameter that
/// is the whole entry (typed by the operation's common type).
type ArmColumn = (Ty, Option<usize>);

struct Resolver<'a> {
    slots: Vec<Slot>,
    columns: &'a ColumnTypes,
    scopes: Vec<Scope>,
    /// Per query level, the parameters that are a whole target-list, ORDER BY
    /// or window entry and still unknown: resolved to text when the level is
    /// done (`resolveTargetListUnknowns`).
    deferred: Vec<Vec<usize>>,
    /// The `WITH` queries in scope, innermost level last, by CTE name.
    ctes: Vec<Vec<(String, Relation)>>,
}

type Inferred<T> = Result<T, InferenceError>;

impl<'a> Resolver<'a> {
    fn new(declared: &[i32], columns: &'a ColumnTypes) -> Self {
        let slots = declared
            .iter()
            .map(|oid| {
                if *oid == 0 {
                    Slot::Unseen
                } else {
                    Slot::Typed(*oid)
                }
            })
            .collect();
        Self {
            slots,
            columns,
            scopes: Vec::new(),
            ctes: Vec::new(),
            deferred: Vec::new(),
        }
    }

    /// Enter a query level: its deferred entries resolve when it is left.
    fn push_deferred(&mut self) {
        self.deferred.push(Vec::new());
    }

    /// The slot of `$n`, extending the table for a parameter first seen here
    /// and marking an open slot as referenced.
    fn slot(&mut self, parameter: usize) -> Slot {
        while self.slots.len() < parameter {
            self.slots.push(Slot::Unseen);
        }
        if self.slots[parameter - 1] == Slot::Unseen {
            self.slots[parameter - 1] = Slot::Unknown;
        }
        self.slots[parameter - 1]
    }

    /// Type an open parameter the way `variable_coerce_param_hook` does.
    fn coerce(&mut self, parameter: usize, oid: i32) -> Inferred<()> {
        match self.slot(parameter) {
            Slot::Unknown | Slot::Unseen => {
                self.slots[parameter - 1] = Slot::Typed(oid);
                Ok(())
            }
            Slot::Typed(current) if current == oid => Ok(()),
            Slot::Typed(current) => Err(InferenceError::Inconsistent {
                parameter,
                first: current,
                second: oid,
            }),
            Slot::Refused => Ok(()),
        }
    }

    /// An open parameter whose first determination this walk cannot make:
    /// refused at the end (42P18). A typed one keeps its type.
    fn refuse(&mut self, expr: &Expr) {
        if let Some(parameter) = direct_parameter(expr) {
            self.refuse_parameter(parameter);
        }
    }

    /// Every slot must be typed when the statement is done, up to the
    /// highest parameter the statement names: one the walk never reached is
    /// as untyped as one nothing typed (PostgreSQL's `check_variable_parameters`).
    fn finish(&self, highest: usize) -> Inferred<Vec<i32>> {
        (0..self.slots.len().max(highest))
            .map(|index| match self.slots.get(index) {
                Some(Slot::Typed(oid)) => Ok(*oid),
                _ => Err(InferenceError::Indeterminate {
                    parameter: index + 1,
                }),
            })
            .collect()
    }

    /// The columns of a relation by name: a CTE in scope, else the catalog's
    /// table. `None` when neither knows the relation.
    fn relation_columns(&self, relation: &Relation) -> Option<Vec<(String, Ty)>> {
        match relation {
            Relation::Columns(columns) => Some(columns.clone()),
            Relation::Opaque => None,
            Relation::Table(name) => self
                .ctes
                .iter()
                .rev()
                .find_map(|level| {
                    level
                        .iter()
                        .find(|(cte, _)| cte == name)
                        .and_then(|(_, relation)| match relation {
                            Relation::Columns(columns) => Some(columns.clone()),
                            _ => None,
                        })
                })
                .or_else(|| {
                    self.columns.tables.get(name).map(|columns| {
                        columns
                            .iter()
                            .map(|(column, oid)| (column.clone(), Ty::Known(*oid)))
                            .collect()
                    })
                }),
        }
    }

    /// A column reference: the innermost scope that has it decides; an outer
    /// one is read through (a correlated subquery). A scope with a relation
    /// whose columns are not known may own any unqualified name, so the
    /// column types nothing there.
    fn column_type(&self, parts: &[Ident]) -> Ty {
        for scope in self.scopes.iter().rev() {
            match parts {
                [column] => {
                    let mut unknown_relation = false;
                    for (_, relation) in &scope.relations {
                        match self.relation_columns(relation) {
                            Some(columns) => {
                                if let Some(ty) = find_column(&columns, column) {
                                    return *ty;
                                }
                            }
                            None => unknown_relation = true,
                        }
                    }
                    if unknown_relation {
                        return Ty::Opaque;
                    }
                }
                [.., qualifier, column] => {
                    let qualifier = fold(qualifier);
                    if let Some((_, relation)) = scope
                        .relations
                        .iter()
                        .find(|(alias, _)| *alias == qualifier)
                    {
                        return self
                            .relation_columns(relation)
                            .and_then(|columns| find_column(&columns, column).copied())
                            .unwrap_or(Ty::Opaque);
                    }
                }
                [] => return Ty::Opaque,
            }
        }
        Ty::Opaque
    }

    /// The type of a column named in the current scope.
    fn name_type(&self, name: &ObjectName) -> Ty {
        let idents: Vec<Ident> = name
            .0
            .iter()
            .filter_map(|part| match part {
                ObjectNamePart::Identifier(ident) => Some(ident.clone()),
                ObjectNamePart::Function(_) => None,
            })
            .collect();
        self.column_type(&idents)
    }

    fn statement(&mut self, statement: &Statement) -> Inferred<()> {
        match statement {
            Statement::Query(query) => self.query(query),
            Statement::Insert(insert) => self.insert(insert),
            Statement::Update(update) => self.update(
                &update.table,
                &update.assignments,
                update.from.as_ref(),
                update.selection.as_ref(),
                update.returning.as_deref(),
            ),
            Statement::Delete(delete) => self.delete(
                &delete.tables,
                &delete.from,
                delete.using.as_deref(),
                delete.selection.as_ref(),
                delete.returning.as_deref(),
            ),
            // `EXPLAIN` analyzes the statement it explains, parameters first.
            Statement::Explain { statement, .. } => self.statement(statement),
            other => {
                // A statement this walk does not model: any parameter in it
                // is refused, never typed by guess.
                for parameter in parameters_in(other) {
                    self.refuse_parameter(parameter);
                }
                Ok(())
            }
        }
    }

    fn refuse_parameter(&mut self, parameter: usize) {
        if matches!(self.slot(parameter), Slot::Unknown | Slot::Unseen) {
            self.slots[parameter - 1] = Slot::Refused;
        }
    }

    fn query(&mut self, query: &Query) -> Inferred<()> {
        self.ctes.push(Vec::new());
        let result = self.query_body(query);
        self.ctes.pop();
        result
    }

    /// The `WITH` list of a query: each CTE is analyzed and then visible to
    /// the ones after it and to the query.
    fn with_clause(&mut self, query: &Query) -> Inferred<()> {
        if let Some(with) = &query.with {
            for cte in &with.cte_tables {
                self.query(&cte.query)?;
                let name = fold(&cte.alias.name);
                let mut columns = self.query_columns(&cte.query)?.unwrap_or_default();
                let renamed: Vec<String> =
                    cte.alias.columns.iter().map(|c| fold(&c.name)).collect();
                let relation = if renamed.is_empty() {
                    Relation::Columns(columns)
                } else if renamed.len() <= columns.len() {
                    for (column, name) in columns.iter_mut().zip(renamed) {
                        column.0 = name;
                    }
                    Relation::Columns(columns)
                } else {
                    Relation::Opaque
                };
                if let Some(level) = self.ctes.last_mut() {
                    level.push((name, relation));
                }
            }
        }
        Ok(())
    }

    fn query_body(&mut self, query: &Query) -> Inferred<()> {
        self.with_clause(query)?;
        self.push_deferred();
        match &*query.body {
            // A SELECT resolves its own entries: its ORDER BY and LIMIT come
            // after WHERE and before that resolution.
            SetExpr::Select(select) => {
                self.deferred.pop();
                return self.select(select, query);
            }
            // The arms of a set operation keep their unknowns until the
            // operation's column types type them.
            SetExpr::SetOperation { .. } => {
                self.set_operand(&query.body)?;
            }
            SetExpr::Values(values) => self.values(values)?,
            SetExpr::Query(inner) => self.query(inner)?,
            SetExpr::Insert(statement)
            | SetExpr::Update(statement)
            | SetExpr::Delete(statement) => {
                self.deferred.pop();
                return self.statement(statement);
            }
            SetExpr::Table(_) | SetExpr::Merge(_) => {}
        }
        self.order_by_and_limit(query)?;
        self.resolve_deferred()?;
        self.deferred.pop();
        Ok(())
    }

    /// The output columns of an analyzed query, by name and type: `None`
    /// when they cannot be told (a `*` over a relation this walk does not
    /// know, a set operation's width). Typing the projection again is
    /// harmless: a coercion already made is repeated as the same type.
    fn query_columns(&mut self, query: &Query) -> Inferred<Option<Vec<(String, Ty)>>> {
        match &*query.body {
            SetExpr::Select(select) => {
                self.ctes.push(Vec::new());
                let result = self.select_columns(select, query);
                self.ctes.pop();
                result
            }
            SetExpr::Query(inner) => self.query_columns(inner),
            SetExpr::Values(values) => {
                let width = values.rows.first().map_or(0, |row| row.content.len());
                let mut columns = Vec::with_capacity(width);
                for column in 0..width {
                    let cells: Vec<&Expr> = values
                        .rows
                        .iter()
                        .filter_map(|row| row.content.get(column))
                        .collect();
                    let ty = self.common(&cells)?;
                    columns.push((format!("column{}", column + 1), ty));
                }
                Ok(Some(columns))
            }
            SetExpr::SetOperation { .. } => {
                self.ctes.push(Vec::new());
                let with = self.with_clause(query);
                let arms = with.and_then(|()| self.arm_types(&query.body));
                self.ctes.pop();
                Ok(arms?.map(|columns| {
                    columns
                        .into_iter()
                        .map(|(ty, _)| (String::new(), ty))
                        .collect()
                }))
            }
            _ => Ok(None),
        }
    }

    fn select_columns(
        &mut self,
        select: &Select,
        query: &Query,
    ) -> Inferred<Option<Vec<(String, Ty)>>> {
        self.with_clause(query)?;
        let relations = self.relations_of(&select.from)?;
        self.push_scope(relations);
        let mut columns = Vec::new();
        let mut complete = true;
        for item in &select.projection {
            match item {
                SelectItem::UnnamedExpr(expr) => {
                    let ty = self.expr(expr)?;
                    columns.push((output_name(expr), ty));
                }
                SelectItem::ExprWithAlias { expr, alias } => {
                    let ty = self.expr(expr)?;
                    columns.push((fold(alias), ty));
                }
                SelectItem::Wildcard(_) => {
                    let scope = self.scopes.last().map(|scope| scope.relations.clone());
                    for (_, relation) in scope.unwrap_or_default() {
                        match self.relation_columns(&relation) {
                            Some(found) => columns.extend(found),
                            None => complete = false,
                        }
                    }
                }
                _ => complete = false,
            }
        }
        self.pop_scope();
        Ok(complete.then_some(columns))
    }

    /// The type of a scalar subquery: its one column, when it has one.
    fn scalar_query(&mut self, query: &Query) -> Inferred<Ty> {
        self.query(query)?;
        Ok(match self.query_columns(query)?.as_deref() {
            Some([(_, ty)]) => *ty,
            _ => Ty::Opaque,
        })
    }

    /// A SELECT in the analyzer's order: FROM, target list, WHERE, HAVING,
    /// ORDER BY, GROUP BY, DISTINCT ON, LIMIT and OFFSET; then the target-list
    /// entries still unknown become text.
    fn select(&mut self, select: &Select, query: &Query) -> Inferred<()> {
        self.push_deferred();
        let result = self.select_body(select, query);
        self.deferred.pop();
        result
    }

    fn select_body(&mut self, select: &Select, query: &Query) -> Inferred<()> {
        let relations = self.relations_of(&select.from)?;
        self.push_scope(relations);
        for item in &select.projection {
            self.select_item(item)?;
        }
        self.select_clauses(select)?;
        self.order_by_and_limit(query)?;
        self.group_by(select)?;
        self.resolve_deferred()?;
        self.pop_scope();
        Ok(())
    }

    /// WHERE, HAVING, QUALIFY and the named windows of a SELECT.
    fn select_clauses(&mut self, select: &Select) -> Inferred<()> {
        if let Some(selection) = &select.selection {
            self.boolean(selection)?;
        }
        if let Some(having) = &select.having {
            self.boolean(having)?;
        }
        if let Some(qualify) = &select.qualify {
            self.boolean(qualify)?;
        }
        for named in &select.named_window {
            if let NamedWindowExpr::WindowSpec(spec) = &named.1 {
                self.window_spec(spec)?;
            }
        }
        Ok(())
    }

    fn group_by(&mut self, select: &Select) -> Inferred<()> {
        if let GroupByExpr::Expressions(exprs, _) = &select.group_by {
            for expr in exprs {
                self.target(expr)?;
            }
        }
        if let Some(sqlparser::ast::Distinct::On(exprs)) = &select.distinct {
            for expr in exprs {
                self.target(expr)?;
            }
        }
        Ok(())
    }

    /// A window definition (`OVER (…)`, inline or named): its partition and
    /// order entries are target-list entries resolved at the end; a `ROWS`
    /// or `GROUPS` frame offset is bigint. A `RANGE` offset's type depends
    /// on the order key's in-range support, which this walk does not model.
    fn window(&mut self, window: &WindowType) -> Inferred<()> {
        match window {
            WindowType::WindowSpec(spec) => self.window_spec(spec),
            WindowType::NamedWindow(_) => Ok(()),
        }
    }

    fn window_spec(&mut self, spec: &WindowSpec) -> Inferred<()> {
        for expr in &spec.partition_by {
            self.target(expr)?;
        }
        for ordered in &spec.order_by {
            self.target(&ordered.expr)?;
        }
        if let Some(frame) = &spec.window_frame {
            // A RANGE offset is the order key's type for a number, an
            // interval for a date or timestamp (the `in_range` functions).
            let range_offset = match (&frame.units, spec.order_by.as_slice()) {
                (WindowFrameUnits::Range, [key]) => match self.expr(&key.expr)? {
                    Ty::Known(
                        ty @ (oid::INT2
                        | oid::INT4
                        | oid::INT8
                        | oid::NUMERIC
                        | oid::FLOAT4
                        | oid::FLOAT8),
                    ) => Ty::Known(ty),
                    Ty::Known(oid::DATE | oid::TIMESTAMP | oid::TIMESTAMPTZ) => {
                        Ty::Known(oid::INTERVAL)
                    }
                    _ => Ty::Opaque,
                },
                (WindowFrameUnits::Range, _) => Ty::Opaque,
                _ => Ty::Known(oid::INT8),
            };
            for bound in std::iter::once(&frame.start_bound).chain(frame.end_bound.as_ref()) {
                if let WindowFrameBound::Preceding(Some(expr))
                | WindowFrameBound::Following(Some(expr)) = bound
                {
                    let ty = self.expr(expr)?;
                    self.meet(expr, ty, range_offset, false)?;
                }
            }
        }
        Ok(())
    }

    fn select_item(&mut self, item: &SelectItem) -> Inferred<()> {
        match item {
            // PostgreSQL reads `x ISNULL` / `x NOTNULL` as the postfix
            // operators; the parser reads the word as the column's alias.
            SelectItem::ExprWithAlias { expr, alias }
                if alias.quote_style.is_none()
                    && (alias.value.eq_ignore_ascii_case("isnull")
                        || alias.value.eq_ignore_ascii_case("notnull")) =>
            {
                self.expr(expr).map(|_| ())
            }
            SelectItem::UnnamedExpr(expr)
            | SelectItem::ExprWithAlias { expr, .. }
            | SelectItem::ExprWithAliases { expr, .. } => self.target(expr),
            SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(..) => Ok(()),
        }
    }

    /// ORDER BY expressions are target-list entries the analyzer resolves at
    /// the end; LIMIT, OFFSET and FETCH FIRST are coerced to bigint.
    fn order_by_and_limit(&mut self, query: &Query) -> Inferred<()> {
        if let Some(order_by) = &query.order_by
            && let OrderByKind::Expressions(exprs) = &order_by.kind
        {
            for ordered in exprs {
                self.target(&ordered.expr)?;
            }
        }
        if let Some(fetch) = &query.fetch
            && let Some(quantity) = &fetch.quantity
        {
            self.coerce_to(quantity, oid::INT8)?;
        }
        match &query.limit_clause {
            Some(LimitClause::LimitOffset {
                limit,
                offset,
                limit_by,
            }) => {
                if let Some(limit) = limit {
                    self.coerce_to(limit, oid::INT8)?;
                }
                if let Some(offset) = offset {
                    self.coerce_to(&offset.value, oid::INT8)?;
                }
                for expr in limit_by {
                    self.expr(expr)?;
                    self.refuse(expr);
                }
            }
            Some(LimitClause::OffsetCommaLimit { offset, limit }) => {
                self.coerce_to(offset, oid::INT8)?;
                self.coerce_to(limit, oid::INT8)?;
            }
            None => {}
        }
        Ok(())
    }

    /// The relations a FROM list makes visible, with the CTEs in scope.
    fn relations_of(&mut self, from: &[TableWithJoins]) -> Inferred<Vec<(String, Relation)>> {
        let mut relations = Vec::new();
        for table in from {
            self.table_factor(&table.relation, &mut relations)?;
            for join in &table.joins {
                self.table_factor(&join.relation, &mut relations)?;
            }
        }
        // A join's ON condition sees every relation joined so far.
        for table in from {
            for join in &table.joins {
                if let Some(constraint) = join_constraint(&join.join_operator) {
                    self.push_scope(relations.clone());
                    let result = self.boolean(constraint);
                    self.pop_scope();
                    result?;
                }
            }
        }
        Ok(relations)
    }

    fn table_factor(
        &mut self,
        factor: &TableFactor,
        relations: &mut Vec<(String, Relation)>,
    ) -> Inferred<()> {
        match factor {
            TableFactor::Table {
                name,
                alias,
                args,
                sample,
                ..
            } if args.is_none() => {
                if let Some(sample) = sample {
                    self.table_sample(sample)?;
                }
                let relation = relation_name(name);
                let own = relation.rsplit('.').next().unwrap_or("").to_string();
                let alias_name = alias.as_ref().map_or(own, |alias| fold(&alias.name));
                let renamed: Vec<String> = alias
                    .as_ref()
                    .map(|alias| alias.columns.iter().map(|c| fold(&c.name)).collect())
                    .unwrap_or_default();
                let relation = if renamed.is_empty() {
                    Relation::Table(relation)
                } else {
                    Relation::Opaque
                };
                relations.push((alias_name, relation));
            }
            TableFactor::Derived {
                subquery, alias, ..
            } => {
                self.query(subquery)?;
                let columns = self.query_columns(subquery)?;
                if let Some(alias) = alias {
                    let renamed: Vec<String> =
                        alias.columns.iter().map(|c| fold(&c.name)).collect();
                    let relation = match columns {
                        Some(mut columns) if renamed.len() <= columns.len() => {
                            for (column, name) in columns.iter_mut().zip(renamed) {
                                column.0 = name;
                            }
                            Relation::Columns(columns)
                        }
                        _ => Relation::Opaque,
                    };
                    relations.push((fold(&alias.name), relation));
                }
            }
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                let inner = self.relations_of(std::slice::from_ref(table_with_joins))?;
                match alias {
                    Some(alias) => relations.push((fold(&alias.name), Relation::Opaque)),
                    None => relations.extend(inner),
                }
            }
            other => {
                // A table function, UNNEST, … : its parameters are refused
                // and its columns are not known.
                let parameters = parameters_in(other);
                for query in collect_subqueries(other) {
                    self.query(&query)?;
                }
                for parameter in parameters {
                    self.refuse_parameter(parameter);
                }
                relations.push((String::new(), Relation::Opaque));
            }
        }
        Ok(())
    }

    /// `VALUES` rows: each column takes the common type of its rows, then an
    /// unknown parameter on its own becomes text.
    fn values(&mut self, values: &Values) -> Inferred<()> {
        let width = values
            .rows
            .iter()
            .map(|row| row.content.len())
            .max()
            .unwrap_or(0);
        for column in 0..width {
            let cells: Vec<&Expr> = values
                .rows
                .iter()
                .filter_map(|row| row.content.get(column))
                .collect();
            self.common(&cells)?;
        }
        for row in &values.rows {
            for cell in &row.content {
                self.target(cell)?;
            }
        }
        Ok(())
    }

    /// A set operation or one of its arms: the arms' columns, typed without
    /// the final text resolution, then each column's common type coerced
    /// into the open parameters that are an entry on their own. `None` when
    /// an arm's width cannot be told: its open entries are refused.
    fn set_operand(&mut self, operand: &SetExpr) -> Inferred<()> {
        self.arm_types(operand).map(|_| ())
    }

    fn arm_types(&mut self, operand: &SetExpr) -> Inferred<Option<Vec<ArmColumn>>> {
        match operand {
            SetExpr::Select(select) => {
                let relations = self.relations_of(&select.from)?;
                self.push_scope(relations);
                self.push_deferred();
                let mut columns = Vec::new();
                let mut complete = true;
                for item in &select.projection {
                    match item {
                        SelectItem::UnnamedExpr(expr)
                        | SelectItem::ExprWithAlias { expr, .. }
                        | SelectItem::ExprWithAliases { expr, .. } => {
                            let ty = self.expr(expr)?;
                            let open = (ty == Ty::Unknown)
                                .then(|| direct_parameter(expr))
                                .flatten();
                            columns.push((ty, open));
                        }
                        SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(..) => {
                            complete = false;
                        }
                    }
                }
                self.select_clauses(select)?;
                self.group_by(select)?;
                // Deferred entries of the arm (ORDER BY …) are text now.
                self.resolve_deferred()?;
                self.deferred.pop();
                self.pop_scope();
                if !complete {
                    for (_, open) in &columns {
                        if let Some(parameter) = open {
                            self.refuse_parameter(*parameter);
                        }
                    }
                    return Ok(None);
                }
                Ok(Some(columns))
            }
            SetExpr::Query(inner)
                if inner.with.is_none()
                    && inner.order_by.is_none()
                    && inner.limit_clause.is_none()
                    && inner.fetch.is_none() =>
            {
                self.arm_types(&inner.body)
            }
            SetExpr::Query(inner) => {
                self.query(inner)?;
                Ok(self
                    .query_columns(inner)?
                    .map(|columns| columns.into_iter().map(|(_, ty)| (ty, None)).collect()))
            }
            SetExpr::SetOperation { left, right, .. } => {
                let left = self.arm_types(left)?;
                let right = self.arm_types(right)?;
                let (Some(left), Some(right)) = (left, right) else {
                    return Ok(None);
                };
                if left.len() != right.len() {
                    for (_, open) in left.iter().chain(&right) {
                        if let Some(parameter) = open {
                            self.refuse_parameter(*parameter);
                        }
                    }
                    return Ok(None);
                }
                let mut combined = Vec::with_capacity(left.len());
                for (l, r) in left.into_iter().zip(right) {
                    let ty = self.common_of(&[l, r])?;
                    combined.push((ty, None));
                }
                Ok(Some(combined))
            }
            SetExpr::Values(values) => {
                self.push_deferred();
                self.values(values)?;
                self.resolve_deferred()?;
                self.deferred.pop();
                Ok(None)
            }
            SetExpr::Insert(statement)
            | SetExpr::Update(statement)
            | SetExpr::Delete(statement) => self.statement(statement).map(|_| None),
            SetExpr::Table(_) | SetExpr::Merge(_) => Ok(None),
        }
    }

    /// The source SELECT of an INSERT: typed, its unknowns kept for the target
    /// columns.
    fn insert_source_select(&mut self, select: &Select, source: &Query) -> Inferred<Vec<Expr>> {
        self.push_deferred();
        let mut cells = Vec::new();
        let relations = self.relations_of(&select.from)?;
        self.push_scope(relations);
        for item in &select.projection {
            if let SelectItem::UnnamedExpr(expr)
            | SelectItem::ExprWithAlias { expr, .. }
            | SelectItem::ExprWithAliases { expr, .. } = item
            {
                self.expr(expr)?;
                cells.push(expr.clone());
            }
        }
        self.select_clauses(select)?;
        self.order_by_and_limit(source)?;
        self.group_by(select)?;
        self.deferred.pop();
        self.pop_scope();
        Ok(cells)
    }

    /// An INSERT in the analyzer's order: the source (each VALUES cell, or
    /// the SELECT's columns, coerced to its target column's type), then
    /// ON CONFLICT, then RETURNING.
    fn insert(&mut self, insert: &sqlparser::ast::Insert) -> Inferred<()> {
        use sqlparser::ast::{Insert, OnConflictAction, OnInsert, TableObject};
        let Insert {
            table,
            table_alias,
            columns,
            source,
            on,
            returning,
            ..
        } = insert;
        let TableObject::TableName(name) = table else {
            return Ok(());
        };
        let table = relation_name(name);
        let alias = table_alias
            .as_ref()
            .map_or_else(|| table.clone(), |alias| fold(&alias.alias));
        // The column list in the statement's order, or the table's; a column
        // the catalog does not type leaves its cell to the refusal rule.
        let listed: Vec<Ty> = columns
            .iter()
            .map(|name| {
                last_ident(name)
                    .and_then(|column| self.columns.column_named(&table, column))
                    .map_or(Ty::Opaque, Ty::Known)
            })
            .collect();
        let names: Vec<Ty> = if listed.is_empty() {
            self.columns
                .tables
                .get(&table)
                .map(|columns| columns.iter().map(|(_, oid)| Ty::Known(*oid)).collect())
                .unwrap_or_default()
        } else {
            listed
        };
        let column = |index: usize| names.get(index).copied().unwrap_or(Ty::Opaque);

        if let Some(source) = source {
            match &*source.body {
                SetExpr::Values(values) => {
                    self.push_scope(Vec::new());
                    for row in &values.rows {
                        let pairs: Vec<(Ty, &Expr)> = row
                            .content
                            .iter()
                            .enumerate()
                            .map(|(index, cell)| (column(index), cell))
                            .collect();
                        self.assign_together(&pairs)?;
                    }
                    self.pop_scope();
                }
                SetExpr::Select(select) => {
                    self.ctes.push(Vec::new());
                    let cells = self
                        .with_clause(source)
                        .and_then(|()| self.insert_source_select(select, source));
                    self.ctes.pop();
                    for (index, cell) in cells?.iter().enumerate() {
                        self.push_scope(Vec::new());
                        let result = self.assign(cell, column(index));
                        self.pop_scope();
                        result?;
                    }
                }
                _ => self.query(source)?,
            }
        }

        self.push_scope(vec![
            (alias, Relation::Table(table.clone())),
            // `EXCLUDED` names the row proposed for insertion: its columns
            // are the table's.
            ("excluded".to_string(), Relation::Table(table.clone())),
        ]);
        self.push_deferred();
        if let Some(OnInsert::OnConflict(on_conflict)) = on
            && let OnConflictAction::DoUpdate(update) = &on_conflict.action
        {
            self.assignments(&update.assignments)?;
            if let Some(selection) = &update.selection {
                self.boolean(selection)?;
            }
        }
        for item in returning.as_deref().unwrap_or(&[]) {
            self.select_item(item)?;
        }
        self.resolve_deferred()?;
        self.deferred.pop();
        self.pop_scope();
        Ok(())
    }

    /// An UPDATE in the analyzer's order: WHERE and RETURNING, then the SET
    /// assignments against their columns.
    fn update(
        &mut self,
        table: &TableWithJoins,
        assignments: &[Assignment],
        from: Option<&sqlparser::ast::UpdateTableFromKind>,
        selection: Option<&Expr>,
        returning: Option<&[SelectItem]>,
    ) -> Inferred<()> {
        let mut relations = self.relations_of(std::slice::from_ref(table))?;
        if let Some(from) = from {
            let tables = match from {
                sqlparser::ast::UpdateTableFromKind::BeforeSet(tables)
                | sqlparser::ast::UpdateTableFromKind::AfterSet(tables) => tables,
            };
            relations.extend(self.relations_of(tables)?);
        }
        self.write_body(relations, selection, returning, assignments)
    }

    /// The WHERE, RETURNING and SET of an UPDATE or DELETE, in PostgreSQL's
    /// order, with the target relations in scope.
    fn write_body(
        &mut self,
        relations: Vec<(String, Relation)>,
        selection: Option<&Expr>,
        returning: Option<&[SelectItem]>,
        assignments: &[Assignment],
    ) -> Inferred<()> {
        self.push_scope(relations);
        self.push_deferred();
        if let Some(selection) = selection {
            self.boolean(selection)?;
        }
        for item in returning.unwrap_or(&[]) {
            self.select_item(item)?;
        }
        self.assignments(assignments)?;
        self.resolve_deferred()?;
        self.deferred.pop();
        self.pop_scope();
        Ok(())
    }

    /// `SET a = e, (b, c) = (f, g)`: every value is read before any is
    /// coerced to its column (`transformUpdateTargetList`), so a parameter
    /// two columns of different types type is inconsistent (42P08).
    fn assignments(&mut self, assignments: &[Assignment]) -> Inferred<()> {
        let mut pairs: Vec<(Ty, &Expr)> = Vec::new();
        for assignment in assignments {
            match &assignment.target {
                sqlparser::ast::AssignmentTarget::ColumnName(name) => {
                    pairs.push((self.name_type(name), &assignment.value));
                }
                // `SET (a, b) = ($1, $2)`: each value takes its column's type.
                sqlparser::ast::AssignmentTarget::Tuple(names) => {
                    match row_items(&assignment.value) {
                        Some(values) if values.len() == names.len() => {
                            for (name, value) in names.iter().zip(values) {
                                pairs.push((self.name_type(name), value));
                            }
                        }
                        _ => {
                            self.expr(&assignment.value)?;
                            self.refuse_all(&assignment.value);
                        }
                    }
                }
            }
        }
        self.assign_together(&pairs)
    }

    /// Read every value, then coerce each to its target, as PostgreSQL
    /// transforms a row (or a SET list) before it coerces it.
    fn assign_together(&mut self, pairs: &[(Ty, &Expr)]) -> Inferred<()> {
        let mut types = Vec::with_capacity(pairs.len());
        for (_, value) in pairs {
            types.push(self.expr(value)?);
        }
        for ((target, value), ty) in pairs.iter().zip(types) {
            self.meet(value, ty, *target, false)?;
        }
        Ok(())
    }

    fn delete(
        &mut self,
        tables: &[ObjectName],
        from: &sqlparser::ast::FromTable,
        using: Option<&[TableWithJoins]>,
        selection: Option<&Expr>,
        returning: Option<&[SelectItem]>,
    ) -> Inferred<()> {
        let mut relations = match from {
            sqlparser::ast::FromTable::WithFromKeyword(tables)
            | sqlparser::ast::FromTable::WithoutKeyword(tables) => self.relations_of(tables)?,
        };
        for table in tables {
            let written = relation_name(table);
            let own = written.rsplit('.').next().unwrap_or("").to_string();
            relations.push((own, Relation::Table(written)));
        }
        if let Some(using) = using {
            relations.extend(self.relations_of(using)?);
        }
        self.write_body(relations, selection, returning, &[])
    }

    /// `TABLESAMPLE SYSTEM (p) REPEATABLE (seed)`: the built-in methods take
    /// a real percentage and the seed is double precision
    /// (`transformRangeTableSample`); any other sampling form refuses its
    /// open parameters.
    fn table_sample(&mut self, sample: &sqlparser::ast::TableSampleKind) -> Inferred<()> {
        use sqlparser::ast::{TableSampleKind, TableSampleMethod};
        let (TableSampleKind::BeforeTableAlias(sample) | TableSampleKind::AfterTableAlias(sample)) =
            sample;
        let builtin = matches!(
            sample.name,
            Some(TableSampleMethod::System | TableSampleMethod::Bernoulli)
        ) && sample.bucket.is_none()
            && sample.offset.is_none()
            && sample
                .quantity
                .as_ref()
                .is_some_and(|quantity| quantity.unit.is_none());
        let seed = sample
            .seed
            .as_ref()
            .map(|seed| Expr::Value(seed.value.clone()));
        let quantity = sample.quantity.as_ref().map(|quantity| &quantity.value);
        for (expr, oid) in [(quantity, oid::FLOAT4), (seed.as_ref(), oid::FLOAT8)] {
            let Some(expr) = expr else { continue };
            if builtin {
                self.assign(expr, Ty::Known(oid))?;
            } else {
                self.expr(expr)?;
                self.refuse(expr);
            }
        }
        Ok(())
    }

    /// Make a level's relations visible: the CTEs in scope come first, as a
    /// table name may be one.
    fn push_scope(&mut self, relations: Vec<(String, Relation)>) {
        self.scopes.push(Scope { relations });
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// A target-list entry: its inner coercions happen now; a parameter that
    /// is the whole entry and still unknown is resolved when the query is done.
    fn target(&mut self, expr: &Expr) -> Inferred<()> {
        let ty = self.expr(expr)?;
        if ty == Ty::Unknown
            && let Some(parameter) = direct_parameter(expr)
            && let Some(level) = self.deferred.last_mut()
        {
            level.push(parameter);
        }
        Ok(())
    }

    /// `resolveTargetListUnknowns`: each entry deferred on the current level
    /// becomes text.
    fn resolve_deferred(&mut self) -> Inferred<()> {
        let level = self.deferred.last().cloned().unwrap_or_default();
        for parameter in level {
            self.coerce(parameter, oid::TEXT)?;
        }
        Ok(())
    }

    /// An expression that must be boolean (`WHERE`, `HAVING`, an `AND` operand).
    fn boolean(&mut self, expr: &Expr) -> Inferred<()> {
        self.coerce_to(expr, oid::BOOL)
    }

    /// An expression coerced to one type: an open parameter that is the whole
    /// expression takes it.
    fn coerce_to(&mut self, expr: &Expr, oid: i32) -> Inferred<()> {
        let ty = self.expr(expr)?;
        if ty == Ty::Unknown
            && let Some(parameter) = direct_parameter(expr)
        {
            self.coerce(parameter, oid)?;
        }
        Ok(())
    }

    /// An INSERT cell or an UPDATE assignment: an open parameter takes the
    /// column's type. A column this walk cannot type refuses it.
    fn assign(&mut self, expr: &Expr, column: Ty) -> Inferred<()> {
        let ty = self.expr(expr)?;
        self.meet(expr, ty, column, false)
    }

    /// An operand of type `ty` meeting a type it is compared with or
    /// assigned to: an open parameter takes `other` (a comparison with
    /// `varchar` is the `text` operator); against a type this walk does not
    /// know it is refused. Two unknowns resolve to text.
    fn meet(&mut self, expr: &Expr, ty: Ty, other: Ty, comparison: bool) -> Inferred<()> {
        if ty != Ty::Unknown {
            return Ok(());
        }
        let Some(parameter) = direct_parameter(expr) else {
            return Ok(());
        };
        match other {
            Ty::Known(oid) => {
                let oid = if comparison && oid == oid::VARCHAR {
                    oid::TEXT
                } else {
                    oid
                };
                self.coerce(parameter, oid)
            }
            Ty::Unknown => self.coerce(parameter, oid::TEXT),
            Ty::Opaque => {
                self.refuse_parameter(parameter);
                Ok(())
            }
        }
    }

    /// Every open parameter inside an expression this walk cannot type is
    /// refused.
    fn refuse_all(&mut self, expr: &Expr) {
        let mut parameters = Vec::new();
        collect_parameters(expr, &mut parameters);
        for parameter in parameters {
            self.refuse_parameter(parameter);
        }
    }

    /// The common type of expressions an `IN` list, a `CASE` result list, a
    /// `VALUES` column or `COALESCE` share (`select_common_type`): the
    /// widest known type of one category, else text. Open parameters are
    /// coerced to it.
    fn common(&mut self, exprs: &[&Expr]) -> Inferred<Ty> {
        let mut entries = Vec::with_capacity(exprs.len());
        for expr in exprs {
            let ty = self.expr(expr)?;
            let open = (ty == Ty::Unknown)
                .then(|| direct_parameter(expr))
                .flatten();
            entries.push((ty, open));
        }
        self.common_of(&entries)
    }

    fn common_of(&mut self, entries: &[ArmColumn]) -> Inferred<Ty> {
        let opaque = entries.iter().any(|(ty, _)| *ty == Ty::Opaque);
        let known: Vec<i32> = entries.iter().filter_map(|(ty, _)| ty.known()).collect();
        let target = if opaque {
            None
        } else if known.is_empty() {
            Some(oid::TEXT)
        } else {
            common_type(&known)
        };
        match target {
            Some(target) => {
                for (_, open) in entries {
                    if let Some(parameter) = open {
                        self.coerce(*parameter, target)?;
                    }
                }
                Ok(Ty::Known(target))
            }
            None => {
                for (_, open) in entries {
                    if let Some(parameter) = open {
                        self.refuse_parameter(*parameter);
                    }
                }
                Ok(Ty::Opaque)
            }
        }
    }

    /// Type an expression, coercing the open parameters it contains where the
    /// expression's context names their type.
    fn expr(&mut self, expr: &Expr) -> Inferred<Ty> {
        match expr {
            Expr::Value(value) => self.value(&value.value),
            Expr::Identifier(ident) => Ok(self.column_type(std::slice::from_ref(ident))),
            Expr::CompoundIdentifier(parts) => Ok(self.column_type(parts)),
            Expr::Nested(inner) => self.expr(inner),
            Expr::UnaryOp { op, expr } => self.unary(*op, expr),
            Expr::BinaryOp { left, op, right } => self.binary(left, op, right),
            Expr::Cast {
                expr, data_type, ..
            } => self.typed_cast(expr, data_type),
            Expr::TypedString(typed) => {
                Ok(data_type_oid(&typed.data_type).map_or(Ty::Opaque, Ty::Known))
            }
            Expr::Interval(interval) => {
                self.expr(&interval.value).map(|_| Ty::Known(oid::INTERVAL))
            }
            Expr::IsNull(inner) | Expr::IsNotNull(inner) => {
                self.expr(inner).map(|_| Ty::Known(oid::BOOL))
            }
            Expr::IsTrue(inner)
            | Expr::IsNotTrue(inner)
            | Expr::IsFalse(inner)
            | Expr::IsNotFalse(inner)
            | Expr::IsUnknown(inner)
            | Expr::IsNotUnknown(inner) => self
                .coerce_to(inner, oid::BOOL)
                .map(|_| Ty::Known(oid::BOOL)),
            Expr::IsDistinctFrom(left, right) | Expr::IsNotDistinctFrom(left, right) => {
                self.comparison(left, right).map(|_| Ty::Known(oid::BOOL))
            }
            Expr::InList { expr, list, .. } => self.in_list(expr, list),
            // `x BETWEEN a AND b` is `x >= a AND x <= b`: each bound is typed
            // from `x` on its own, not from the widest of the three.
            Expr::Between {
                expr, low, high, ..
            } => {
                self.comparison(expr, low)?;
                self.comparison(expr, high)?;
                Ok(Ty::Known(oid::BOOL))
            }
            Expr::InSubquery { expr, subquery, .. } => {
                let ty = self.expr(expr)?;
                let column = if row_items(expr).is_some() {
                    self.query(subquery)?;
                    Ty::Opaque
                } else {
                    self.scalar_query(subquery)?
                };
                self.meet(expr, ty, column, true)?;
                if row_items(expr).is_some() {
                    self.refuse_all(expr);
                }
                Ok(Ty::Known(oid::BOOL))
            }
            Expr::Like {
                expr,
                pattern,
                escape_char,
                ..
            }
            | Expr::ILike {
                expr,
                pattern,
                escape_char,
                ..
            }
            | Expr::SimilarTo {
                expr,
                pattern,
                escape_char,
                ..
            } => self.pattern(expr, pattern, escape_char.as_deref()),
            Expr::Function(function) => self.function(function),
            Expr::Case {
                operand,
                conditions,
                else_result,
                ..
            } => self.case(operand, conditions, else_result),
            Expr::Subquery(query) => self.scalar_query(query),
            Expr::Exists { subquery, .. } => self.query(subquery).map(|_| Ty::Known(oid::BOOL)),
            Expr::Array(array) => self.array(array),
            Expr::Tuple(exprs) => {
                for expr in exprs {
                    self.expr(expr)?;
                    self.refuse(expr);
                }
                Ok(Ty::Opaque)
            }
            Expr::Extract { expr, .. } => {
                let ty = self.expr(expr)?;
                if ty == Ty::Unknown && direct_parameter(expr).is_some() {
                    return Err(InferenceError::FunctionNotUnique {
                        signature: "pg_catalog.extract(unknown, unknown)".into(),
                    });
                }
                self.refuse(expr);
                Ok(match ty {
                    Ty::Known(_) => Ty::Known(oid::NUMERIC),
                    _ => Ty::Opaque,
                })
            }
            Expr::Ceil { expr, .. } => self.call("ceil", &[expr.as_ref()]),
            Expr::Floor { expr, .. } => self.call("floor", &[expr.as_ref()]),
            // `position(a IN b)` is `position(b, a)`.
            Expr::Position { expr, r#in } => self.call("position", &[r#in.as_ref(), expr.as_ref()]),
            Expr::Substring {
                expr,
                substring_from,
                substring_for,
                shorthand,
                ..
            } if *shorthand => {
                let mut args = vec![expr.as_ref()];
                args.extend(substring_from.as_deref());
                args.extend(substring_for.as_deref());
                self.call("substr", &args)
            }
            Expr::Substring {
                expr,
                substring_from,
                substring_for,
                ..
            } => match (substring_from, substring_for) {
                (Some(from), Some(count)) => {
                    self.call("substring", &[expr.as_ref(), from.as_ref(), count.as_ref()])
                }
                (Some(from), None) => self.call("substring", &[expr.as_ref(), from.as_ref()]),
                _ => self.unknown_function(
                    &[expr.as_ref()]
                        .into_iter()
                        .chain(substring_for.as_deref())
                        .collect::<Vec<_>>(),
                ),
            },
            Expr::Trim {
                expr,
                trim_what,
                trim_characters,
                ..
            } => {
                let mut args = vec![expr.as_ref()];
                args.extend(trim_what.as_deref());
                args.extend(trim_characters.iter().flatten());
                self.call("btrim", &args)
            }
            Expr::Overlay {
                expr,
                overlay_what,
                overlay_from,
                overlay_for,
            } => {
                let mut args = vec![expr.as_ref(), overlay_what.as_ref(), overlay_from.as_ref()];
                args.extend(overlay_for.as_deref());
                self.call("overlay", &args)
            }
            Expr::Collate { expr, .. } => self.expr(expr),
            // An array subscript is int4 (`(ARRAY[1,2])[$1]`), as are the
            // bounds of a slice; the element type is the array's.
            Expr::CompoundFieldAccess { root, access_chain } => {
                let mut ty = self.expr(root)?;
                for access in access_chain {
                    match access {
                        AccessExpr::Subscript(Subscript::Index { index }) => {
                            self.coerce_to(index, oid::INT4)?;
                            ty = ty
                                .known()
                                .and_then(element_of)
                                .map_or(Ty::Opaque, Ty::Known);
                        }
                        AccessExpr::Subscript(Subscript::Slice {
                            lower_bound,
                            upper_bound,
                            stride,
                        }) => {
                            for bound in [lower_bound, upper_bound, stride].into_iter().flatten() {
                                self.coerce_to(bound, oid::INT4)?;
                            }
                            if ty.known().and_then(element_of).is_none() {
                                ty = Ty::Opaque;
                            }
                        }
                        AccessExpr::Dot(inner) => {
                            self.expr(inner)?;
                            self.refuse_all(inner);
                            ty = Ty::Opaque;
                        }
                    }
                }
                Ok(ty)
            }
            // An open parameter before AT TIME ZONE is a timestamptz and the
            // zone is text, as PostgreSQL types them.
            Expr::AtTimeZone {
                timestamp,
                time_zone,
            } => {
                let ty = self.expr(timestamp)?;
                self.meet(timestamp, ty, Ty::Known(oid::TIMESTAMPTZ), false)?;
                self.coerce_to(time_zone, oid::TEXT)?;
                Ok(match self.expr(timestamp)? {
                    Ty::Known(oid::TIMESTAMPTZ) => Ty::Known(oid::TIMESTAMP),
                    Ty::Known(oid::TIMESTAMP) => Ty::Known(oid::TIMESTAMPTZ),
                    Ty::Known(oid::TIMETZ | oid::TIME) => Ty::Known(oid::TIMETZ),
                    _ => Ty::Opaque,
                })
            }
            Expr::AnyOp { left, right, .. } | Expr::AllOp { left, right, .. } => {
                self.any_all(left, right)
            }
            other => self.generic(other),
        }
    }

    /// `x = ANY (array)`, `x = ALL (subquery)`: `x` meets the element type;
    /// an open array parameter is the array of `x`'s type.
    fn any_all(&mut self, left: &Expr, right: &Expr) -> Inferred<Ty> {
        let left_ty = self.expr(left)?;
        if let Expr::Subquery(query) = right {
            let column = self.scalar_query(query)?;
            self.meet(left, left_ty, column, true)?;
            return Ok(Ty::Known(oid::BOOL));
        }
        let right_ty = self.expr(right)?;
        match (left_ty, right_ty) {
            (_, Ty::Known(array)) => match element_of(array) {
                Some(element) => self.meet(left, left_ty, Ty::Known(element), true)?,
                None => self.refuse(left),
            },
            (Ty::Known(element), Ty::Unknown) => {
                let element = if element == oid::VARCHAR {
                    oid::TEXT
                } else {
                    element
                };
                match (direct_parameter(right), array_oid(element)) {
                    (Some(parameter), Some(array)) => self.coerce(parameter, array)?,
                    _ => self.refuse(right),
                }
            }
            (Ty::Unknown, Ty::Unknown) => {
                if let Some(parameter) = direct_parameter(left) {
                    self.coerce(parameter, oid::TEXT)?;
                }
                if let Some(parameter) = direct_parameter(right) {
                    self.coerce(parameter, oid::TEXT_ARRAY)?;
                }
            }
            _ => {
                self.refuse(left);
                self.refuse(right);
            }
        }
        Ok(Ty::Known(oid::BOOL))
    }

    /// `x IN (a, b, …)`: the common type of all of them; a row on the left
    /// compares column by column with rows in the list.
    fn in_list(&mut self, expr: &Expr, list: &[Expr]) -> Inferred<Ty> {
        if let Some(left) = row_items(expr) {
            let rows: Option<Vec<Vec<&Expr>>> = list.iter().map(row_items).collect();
            match rows {
                Some(rows) if rows.iter().all(|row| row.len() == left.len()) => {
                    for (column, item) in left.iter().enumerate() {
                        let mut cells = vec![*item];
                        cells.extend(rows.iter().map(|row| row[column]));
                        self.common(&cells)?;
                    }
                }
                _ => {
                    self.expr(expr)?;
                    for item in list {
                        self.expr(item)?;
                        self.refuse_all(item);
                    }
                    self.refuse_all(expr);
                }
            }
            return Ok(Ty::Known(oid::BOOL));
        }
        let mut all: Vec<&Expr> = vec![expr];
        all.extend(list.iter());
        self.common(&all).map(|_| Ty::Known(oid::BOOL))
    }

    /// A pattern match (`LIKE`, `~`): text operands.
    fn pattern(&mut self, expr: &Expr, pattern: &Expr, escape_char: Option<&Expr>) -> Inferred<Ty> {
        for operand in [expr, pattern].into_iter().chain(escape_char) {
            let ty = self.expr(operand)?;
            match ty {
                Ty::Unknown => self.meet(operand, ty, Ty::Known(oid::TEXT), false)?,
                Ty::Known(oid) if category(oid) == Category::String => {}
                _ => {}
            }
        }
        Ok(Ty::Known(oid::BOOL))
    }

    fn value(&mut self, value: &Value) -> Inferred<Ty> {
        // A `$N` reference is read as the value writes it, never by its
        // variant's name (the word the facade ratchet counts).
        if let Some(parameter) = parameter_number(&value.to_string()) {
            return Ok(match self.slot(parameter) {
                Slot::Typed(oid) => Ty::Known(oid),
                Slot::Unknown | Slot::Unseen => Ty::Unknown,
                Slot::Refused => Ty::Opaque,
            });
        }
        Ok(match value {
            Value::Number(number, _) => Ty::Known(number_type(number)),
            Value::Boolean(_) => Ty::Known(oid::BOOL),
            // A string literal or NULL is unknown until a context types it.
            Value::SingleQuotedString(_)
            | Value::DollarQuotedString(_)
            | Value::EscapedStringLiteral(_)
            | Value::Null => Ty::Unknown,
            _ => Ty::Opaque,
        })
    }

    fn unary(&mut self, op: UnaryOperator, expr: &Expr) -> Inferred<Ty> {
        match op {
            UnaryOperator::Not | UnaryOperator::BangNot => {
                self.boolean(expr)?;
                Ok(Ty::Known(oid::BOOL))
            }
            UnaryOperator::Minus => {
                // The grammar folds a minus into a number literal, so
                // `-2147483648` is int4 (`doNegate`).
                if let Expr::Value(value) = expr
                    && let Value::Number(number, _) = &value.value
                {
                    return Ok(Ty::Known(number_type(&format!("-{number}"))));
                }
                let ty = self.expr(expr)?;
                match ty {
                    Ty::Unknown if direct_parameter(expr).is_some() => {
                        Err(InferenceError::OperatorNotUnique {
                            operator: "- unknown".into(),
                        })
                    }
                    Ty::Known(oid)
                        if category(oid) == Category::Numeric || oid == oid::INTERVAL =>
                    {
                        Ok(ty)
                    }
                    _ => Ok(Ty::Opaque),
                }
            }
            // PostgreSQL resolves `+` on an unknown operand as an operator and
            // picks the numeric category's preferred type: `+$1` is double
            // precision; a typed operand keeps its type.
            UnaryOperator::Plus => {
                let ty = self.expr(expr)?;
                match ty {
                    Ty::Unknown => {
                        self.meet(expr, ty, Ty::Known(oid::FLOAT8), false)?;
                        Ok(Ty::Known(oid::FLOAT8))
                    }
                    Ty::Known(oid) if category(oid) == Category::Numeric => Ok(ty),
                    _ => Ok(Ty::Opaque),
                }
            }
            // `|/`, `||/` take double precision; `@` is `abs`.
            UnaryOperator::PGSquareRoot | UnaryOperator::PGCubeRoot => {
                let ty = self.expr(expr)?;
                match ty {
                    Ty::Unknown | Ty::Known(_) => {
                        self.meet(expr, ty, Ty::Known(oid::FLOAT8), false)?;
                        Ok(Ty::Known(oid::FLOAT8))
                    }
                    Ty::Opaque => Ok(Ty::Opaque),
                }
            }
            UnaryOperator::PGAbs => self.call("abs", &[expr]),
            UnaryOperator::BitwiseNot => {
                let ty = self.expr(expr)?;
                match ty {
                    Ty::Unknown if direct_parameter(expr).is_some() => {
                        Err(InferenceError::OperatorNotUnique {
                            operator: "~ unknown".into(),
                        })
                    }
                    Ty::Known(oid::INT2 | oid::INT4 | oid::INT8) => Ok(ty),
                    _ => Ok(Ty::Opaque),
                }
            }
            _ => {
                self.expr(expr)?;
                self.refuse(expr);
                Ok(Ty::Opaque)
            }
        }
    }

    /// A binary operator: the boolean connectives, `||`, the pattern
    /// matches, the comparisons, arithmetic and the JSON operators, each as
    /// PostgreSQL resolves it with an open operand. Any other operator
    /// refuses an open operand.
    fn binary(&mut self, left: &Expr, op: &BinaryOperator, right: &Expr) -> Inferred<Ty> {
        use BinaryOperator as B;
        match op {
            B::And | B::Or | B::Xor => {
                self.boolean(left)?;
                self.boolean(right)?;
                Ok(Ty::Known(oid::BOOL))
            }
            B::StringConcat => self.concat(left, right),
            B::PGRegexMatch
            | B::PGRegexIMatch
            | B::PGRegexNotMatch
            | B::PGRegexNotIMatch
            | B::PGLikeMatch
            | B::PGILikeMatch
            | B::PGNotLikeMatch
            | B::PGNotILikeMatch => self.pattern(left, right, None),
            _ if is_comparison(op) => self.comparison(left, right).map(|_| Ty::Known(oid::BOOL)),
            // PostgreSQL's `^` is exponentiation, whatever the parser calls it.
            B::BitwiseXor => self.arithmetic(&B::PGExp, left, right),
            B::Plus
            | B::Minus
            | B::Multiply
            | B::Divide
            | B::Modulo
            | B::PGExp
            | B::BitwiseAnd
            | B::BitwiseOr
            | B::PGBitwiseXor
            | B::PGBitwiseShiftLeft
            | B::PGBitwiseShiftRight => self.arithmetic(op, left, right),
            B::Arrow | B::LongArrow | B::HashArrow | B::HashLongArrow => {
                self.json_access(op, left, right)
            }
            B::AtArrow | B::ArrowAt | B::Question => self.jsonb_test(op, left, right),
            _ if is_vector_distance(op) => self.distance(left, right),
            _ => {
                self.expr(left)?;
                self.expr(right)?;
                self.refuse(left);
                self.refuse(right);
                Ok(Ty::Opaque)
            }
        }
    }

    /// A pgvector distance (`<->`, `<=>`, `<#>`, `<~>`, `<%>`): double
    /// precision, as pgvector defines every one of them. An open operand
    /// beside a known one takes its type (the server has no vector type: a
    /// vector column is described, and bound, as text); two open operands
    /// name no operator and are refused.
    fn distance(&mut self, left: &Expr, right: &Expr) -> Inferred<Ty> {
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        match (left_ty, right_ty) {
            (Ty::Unknown, Ty::Known(_)) => self.meet(left, left_ty, right_ty, false)?,
            (Ty::Known(_), Ty::Unknown) => self.meet(right, right_ty, left_ty, false)?,
            (Ty::Known(_), Ty::Known(_)) => {}
            _ => {
                self.refuse(left);
                self.refuse(right);
            }
        }
        Ok(Ty::Known(oid::FLOAT8))
    }

    /// A comparison: rows compare column by column; otherwise the known
    /// operand types an open parameter on the other side, and two open
    /// operands are text.
    fn comparison(&mut self, left: &Expr, right: &Expr) -> Inferred<()> {
        if let (Some(lefts), Some(rights)) = (row_items(left), row_items(right)) {
            if lefts.len() == rights.len() {
                for (l, r) in lefts.into_iter().zip(rights) {
                    self.comparison(l, r)?;
                }
            } else {
                self.refuse_all(left);
                self.refuse_all(right);
            }
            return Ok(());
        }
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        self.meet(left, left_ty, right_ty, true)?;
        self.meet(right, right_ty, left_ty, true)?;
        Ok(())
    }

    /// `+ - * / % ^` as PostgreSQL resolves them: two known operands give
    /// the operator's result type; an open operand beside a known one takes
    /// the type the operator chosen for it names; two open operands have no
    /// unique operator.
    fn arithmetic(&mut self, op: &BinaryOperator, left: &Expr, right: &Expr) -> Inferred<Ty> {
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        match (left_ty, right_ty) {
            (Ty::Known(a), Ty::Known(b)) => {
                Ok(arithmetic_result(op, a, b).map_or(Ty::Opaque, Ty::Known))
            }
            (Ty::Known(a), Ty::Unknown) => self.arithmetic_open(op, a, Side::Right, right),
            (Ty::Unknown, Ty::Known(b)) => self.arithmetic_open(op, b, Side::Left, left),
            (Ty::Unknown, Ty::Unknown) => {
                if direct_parameter(left).is_some() || direct_parameter(right).is_some() {
                    Err(InferenceError::OperatorNotUnique {
                        operator: format!("unknown {} unknown", operator_symbol(op)),
                    })
                } else {
                    Ok(Ty::Opaque)
                }
            }
            _ => {
                self.refuse(left);
                self.refuse(right);
                Ok(Ty::Opaque)
            }
        }
    }

    fn arithmetic_open(
        &mut self,
        op: &BinaryOperator,
        known: i32,
        open_side: Side,
        open: &Expr,
    ) -> Inferred<Ty> {
        match arithmetic_operand(op, known, open_side) {
            Some(oid) => {
                if let Some(parameter) = direct_parameter(open) {
                    self.coerce(parameter, oid)?;
                }
                let (a, b) = match open_side {
                    Side::Right => (known, oid),
                    Side::Left => (oid, known),
                };
                Ok(arithmetic_result(op, a, b).map_or(Ty::Opaque, Ty::Known))
            }
            // `date + unknown` has candidates PostgreSQL cannot choose
            // between (integer, interval, time).
            None if known == oid::DATE
                && matches!(op, BinaryOperator::Plus)
                && direct_parameter(open).is_some() =>
            {
                Err(InferenceError::OperatorNotUnique {
                    operator: match open_side {
                        Side::Right => "date + unknown".into(),
                        Side::Left => "unknown + date".into(),
                    },
                })
            }
            None => {
                self.refuse(open);
                Ok(Ty::Opaque)
            }
        }
    }

    /// `||`: text with text; `jsonb || jsonb`; `bytea || bytea`; any other
    /// known type with an open operand is `anynonarray || text`.
    fn concat(&mut self, left: &Expr, right: &Expr) -> Inferred<Ty> {
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        let open_type = |known: i32| match known {
            oid::JSONB => Some(oid::JSONB),
            oid::BYTEA => Some(oid::BYTEA),
            _ if element_of(known).is_some() => None,
            _ => Some(oid::TEXT),
        };
        match (left_ty, right_ty) {
            (Ty::Unknown, Ty::Unknown) => {
                self.meet(left, left_ty, Ty::Known(oid::TEXT), false)?;
                self.meet(right, right_ty, Ty::Known(oid::TEXT), false)?;
                Ok(Ty::Known(oid::TEXT))
            }
            (Ty::Known(known), Ty::Unknown) | (Ty::Unknown, Ty::Known(known)) => {
                let open = if left_ty == Ty::Unknown { left } else { right };
                match open_type(known) {
                    Some(oid) => {
                        self.meet(open, Ty::Unknown, Ty::Known(oid), false)?;
                        Ok(Ty::Known(if oid == oid::TEXT { oid::TEXT } else { oid }))
                    }
                    None => {
                        self.refuse(open);
                        Ok(Ty::Opaque)
                    }
                }
            }
            (Ty::Known(a), Ty::Known(b)) => Ok(match (a, b) {
                (oid::JSONB, oid::JSONB) => Ty::Known(oid::JSONB),
                (oid::BYTEA, oid::BYTEA) => Ty::Known(oid::BYTEA),
                _ if element_of(a).is_some() || element_of(b).is_some() => Ty::Opaque,
                _ if matches!(a, oid::JSONB | oid::BYTEA)
                    || matches!(b, oid::JSONB | oid::BYTEA) =>
                {
                    Ty::Opaque
                }
                _ if category(a) == Category::String || category(b) == Category::String => {
                    Ty::Known(oid::TEXT)
                }
                _ => Ty::Opaque,
            }),
            _ => {
                self.refuse(left);
                self.refuse(right);
                Ok(Ty::Opaque)
            }
        }
    }

    /// `->`, `->>`, `#>`, `#>>` on json/jsonb: an open key is text (`#>`
    /// paths are text arrays).
    fn json_access(&mut self, op: &BinaryOperator, left: &Expr, right: &Expr) -> Inferred<Ty> {
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        let Ty::Known(json @ (oid::JSON | oid::JSONB)) = left_ty else {
            self.refuse(left);
            self.refuse(right);
            return Ok(Ty::Opaque);
        };
        let path = matches!(
            op,
            BinaryOperator::HashArrow | BinaryOperator::HashLongArrow
        );
        let key = if path { oid::TEXT_ARRAY } else { oid::TEXT };
        match right_ty {
            Ty::Unknown => self.meet(right, right_ty, Ty::Known(key), false)?,
            Ty::Opaque => self.refuse(right),
            Ty::Known(_) => {}
        }
        Ok(Ty::Known(match op {
            BinaryOperator::Arrow | BinaryOperator::HashArrow => json,
            _ => oid::TEXT,
        }))
    }

    /// `jsonb @> jsonb`, `jsonb <@ jsonb`, `jsonb ? text`: boolean tests on a
    /// known jsonb operand; anything else refuses its open operand.
    fn jsonb_test(&mut self, op: &BinaryOperator, left: &Expr, right: &Expr) -> Inferred<Ty> {
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        match (op, left_ty, right_ty) {
            (
                BinaryOperator::AtArrow | BinaryOperator::ArrowAt,
                Ty::Known(oid::JSONB),
                Ty::Unknown,
            ) => {
                self.meet(right, right_ty, Ty::Known(oid::JSONB), false)?;
            }
            (
                BinaryOperator::AtArrow | BinaryOperator::ArrowAt,
                Ty::Unknown,
                Ty::Known(oid::JSONB),
            ) => {
                self.meet(left, left_ty, Ty::Known(oid::JSONB), false)?;
            }
            (BinaryOperator::Question, Ty::Known(oid::JSONB), Ty::Unknown) => {
                self.meet(right, right_ty, Ty::Known(oid::TEXT), false)?;
            }
            (_, Ty::Known(_), Ty::Known(_)) => {}
            _ => {
                self.refuse(left);
                self.refuse(right);
                return Ok(Ty::Opaque);
            }
        }
        Ok(Ty::Known(oid::BOOL))
    }

    /// A cast names its type; an open parameter cast to it takes it, and an
    /// `ARRAY[…]` cast to an array type types its open elements.
    fn typed_cast(&mut self, expr: &Expr, data_type: &DataType) -> Inferred<Ty> {
        let target = data_type_oid(data_type);
        if let (Expr::Array(array), Some(target)) = (expr, target)
            && let Some(element) = element_of(target)
        {
            for item in &array.elem {
                let ty = self.expr(item)?;
                self.meet(item, ty, Ty::Known(element), false)?;
            }
            return Ok(Ty::Known(target));
        }
        let inner = self.expr(expr)?;
        match target {
            Some(oid) => {
                self.meet(expr, inner, Ty::Known(oid), false)?;
                Ok(Ty::Known(oid))
            }
            None => {
                self.refuse(expr);
                Ok(Ty::Opaque)
            }
        }
    }

    fn function(&mut self, function: &Function) -> Inferred<Ty> {
        let args: Vec<&Expr> = match &function.args {
            FunctionArguments::None => Vec::new(),
            FunctionArguments::Subquery(query) => {
                self.query(query)?;
                return Ok(Ty::Opaque);
            }
            FunctionArguments::List(list) => {
                let mut args = Vec::new();
                for arg in &list.args {
                    match arg {
                        FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => args.push(expr),
                        FunctionArg::Unnamed(_) => {}
                        // A named argument is matched by name, which the
                        // table does not model.
                        FunctionArg::Named { arg, .. } | FunctionArg::ExprNamed { arg, .. } => {
                            if let FunctionArgExpr::Expr(expr) = arg {
                                self.expr(expr)?;
                                self.refuse_all(expr);
                            }
                            return Ok(Ty::Opaque);
                        }
                    }
                }
                args
            }
        };
        let name = last_part(&function.name).unwrap_or_default();
        if function.name.0.len() > 1 && !function_name_is_catalog(&function.name) {
            return self.unknown_function(&args);
        }
        // `now()`, `current_date` and their kin name their type.
        if args.is_empty()
            && let Some((_, oid)) = DATETIME_FUNCTIONS.iter().find(|(known, _)| *known == name)
        {
            return Ok(Ty::Known(*oid));
        }
        if name == "row" {
            for expr in &args {
                self.expr(expr)?;
                self.refuse(expr);
            }
            return Ok(Ty::Opaque);
        }
        // The clauses around the arguments: WITHIN GROUP entries and the
        // window's entries are target-list entries, FILTER is a WHERE.
        for ordered in &function.within_group {
            self.target(&ordered.expr)?;
        }
        if let Some(filter) = &function.filter {
            self.boolean(filter)?;
        }
        if let Some(over) = &function.over {
            self.window(over)?;
        }
        if matches!(name.as_str(), "coalesce" | "greatest" | "least") {
            return self.common(&args);
        }
        if name == "nullif" && args.len() == 2 {
            self.comparison(args[0], args[1])?;
            return self.expr(args[0]);
        }
        if !function.within_group.is_empty() {
            return self.unknown_function(&args);
        }
        if AGGREGATES.contains(&name.as_str()) {
            let ty = self.aggregate(&name, &args, function)?;
            // `array_agg(x ORDER BY e)`: the ordering entries are target-list
            // entries, sorted after the arguments (`transformAggregateCall`).
            if let FunctionArguments::List(list) = &function.args {
                for clause in &list.clauses {
                    match clause {
                        FunctionArgumentClause::OrderBy(entries) => {
                            for entry in entries {
                                self.target(&entry.expr)?;
                            }
                        }
                        // Not PostgreSQL syntax: nothing it names is typed.
                        other => {
                            for parameter in parameters_in(other) {
                                self.refuse_parameter(parameter);
                            }
                        }
                    }
                }
            }
            return Ok(ty);
        }
        if let FunctionArguments::List(list) = &function.args
            && (list.duplicate_treatment.is_some() || !list.clauses.is_empty())
        {
            return self.unknown_function(&args);
        }
        self.call(&name, &args)
    }

    /// A function call by its PostgreSQL signatures (`func_select_candidate`):
    /// the candidates of the right arity that the known arguments coerce to
    /// implicitly, the exact matches preferred; then, at each open position,
    /// the string category when a candidate takes it, else the one category
    /// all take, its preferred type preferred. One candidate left decides the
    /// open arguments; several are refused as PostgreSQL refuses them. A
    /// function outside the table refuses its open arguments.
    fn call(&mut self, name: &str, args: &[&Expr]) -> Inferred<Ty> {
        let Some(signatures) = SIGNATURES
            .iter()
            .find(|(known, ..)| *known == name)
            .map(|(_, signatures)| *signatures)
        else {
            return self.unknown_function(args);
        };
        let mut types = Vec::with_capacity(args.len());
        for expr in args {
            types.push(self.expr(expr)?);
        }
        if types.contains(&Ty::Opaque) {
            for expr in args {
                self.refuse(expr);
            }
            return Ok(Ty::Opaque);
        }
        let arity = |sig: &&Signature| sig.args.len() == args.len();
        let mut candidates: Vec<&Signature> = signatures.iter().filter(arity).collect();
        // A known argument keeps the candidates it coerces to implicitly.
        candidates.retain(|sig| {
            types.iter().zip(sig.args).all(|(ty, want)| match ty {
                Ty::Known(ty) => implicitly_coercible(*ty, *want),
                _ => true,
            })
        });
        let exact = |sig: &Signature| {
            types
                .iter()
                .zip(sig.args)
                .filter(|(ty, want)| ty.known() == Some(**want))
                .count()
        };
        let best = candidates.iter().map(|sig| exact(sig)).max().unwrap_or(0);
        candidates.retain(|sig| exact(sig) == best);
        // Where a known argument needs a conversion, the candidates taking
        // the preferred type of its category there (`round(1)` is
        // `round(double precision)`).
        let preferring = |sig: &Signature| {
            types
                .iter()
                .zip(sig.args)
                .filter(|(ty, want)| match ty {
                    Ty::Known(ty) => *ty != **want && preferred(category(*ty)) == Some(**want),
                    _ => false,
                })
                .count()
        };
        let best = candidates
            .iter()
            .map(|sig| preferring(sig))
            .max()
            .unwrap_or(0);
        candidates.retain(|sig| preferring(sig) == best);
        let not_unique = || InferenceError::FunctionNotUnique {
            signature: signature(name, &types),
        };
        if candidates.is_empty() {
            for expr in args {
                self.refuse(expr);
            }
            return Ok(Ty::Opaque);
        }
        // The open positions, by category.
        for (position, ty) in types.iter().enumerate() {
            if candidates.len() == 1 || *ty != Ty::Unknown {
                continue;
            }
            let wanted: Vec<i32> = candidates.iter().map(|sig| sig.args[position]).collect();
            let chosen = if wanted.iter().any(|oid| category(*oid) == Category::String) {
                Category::String
            } else {
                let first = category(wanted[0]);
                if first == Category::Other || wanted.iter().any(|oid| category(*oid) != first) {
                    return Err(not_unique());
                }
                first
            };
            candidates.retain(|sig| category(sig.args[position]) == chosen);
            if let Some(preferred) = preferred(chosen)
                && candidates.iter().any(|sig| sig.args[position] == preferred)
            {
                candidates.retain(|sig| sig.args[position] == preferred);
            }
        }
        if candidates.len() > 1 {
            // The known arguments all of one type: the open ones are assumed
            // that type, when one candidate takes it there.
            let known: Vec<i32> = types.iter().filter_map(|ty| ty.known()).collect();
            if let Some(first) = known.first()
                && known.iter().all(|ty| ty == first)
            {
                let fits: Vec<&Signature> = candidates
                    .iter()
                    .copied()
                    .filter(|sig| {
                        types.iter().zip(sig.args).all(|(ty, want)| {
                            *ty != Ty::Unknown || implicitly_coercible(*first, *want)
                        })
                    })
                    .collect();
                if fits.len() == 1 {
                    candidates = fits;
                }
            }
        }
        let [chosen] = candidates.as_slice() else {
            return Err(not_unique());
        };
        for (expr, (ty, want)) in args.iter().zip(types.iter().zip(chosen.args)) {
            if *ty == Ty::Unknown {
                self.meet(expr, *ty, Ty::Known(*want), false)?;
            }
        }
        Ok(Ty::Known(chosen.result))
    }

    /// A function outside the table: its open arguments are refused, never
    /// typed by guess.
    fn unknown_function(&mut self, args: &[&Expr]) -> Inferred<Ty> {
        for expr in args {
            self.expr(expr)?;
            self.refuse(expr);
        }
        Ok(Ty::Opaque)
    }

    /// An aggregate's arguments and result type (PostgreSQL 19.0, `pg_aggregate`).
    fn aggregate(&mut self, name: &str, args: &[&Expr], function: &Function) -> Inferred<Ty> {
        let distinct = matches!(
            &function.args,
            FunctionArguments::List(list) if list.duplicate_treatment.is_some()
        );
        let mut types = Vec::with_capacity(args.len());
        for expr in args {
            types.push(self.expr(expr)?);
        }
        let open = |index: usize| types.get(index) == Some(&Ty::Unknown);
        match (name, args) {
            // `count("any")`: an open argument stays untyped (42P18) unless
            // DISTINCT sorts by it, which makes it text.
            ("count", []) => Ok(Ty::Known(oid::INT8)),
            ("count", [arg]) => {
                if open(0) && distinct {
                    self.meet(arg, Ty::Unknown, Ty::Known(oid::TEXT), false)?;
                }
                Ok(Ty::Known(oid::INT8))
            }
            // `string_agg(text, text)` and `string_agg(bytea, bytea)`.
            ("string_agg", [value, delimiter]) => {
                let (value_ty, delimiter_ty) = (types[0], types[1]);
                let target = match (value_ty, delimiter_ty) {
                    (Ty::Known(oid::BYTEA), _) | (_, Ty::Known(oid::BYTEA)) => oid::BYTEA,
                    (Ty::Opaque, _) | (_, Ty::Opaque) => {
                        self.refuse(value);
                        self.refuse(delimiter);
                        return Ok(Ty::Opaque);
                    }
                    _ => oid::TEXT,
                };
                self.meet(value, value_ty, Ty::Known(target), false)?;
                self.meet(delimiter, delimiter_ty, Ty::Known(target), false)?;
                Ok(Ty::Known(target))
            }
            (_, [arg]) => {
                let ty = types[0];
                if ty == Ty::Opaque {
                    return Ok(Ty::Opaque);
                }
                if ty == Ty::Unknown {
                    // `max`/`min` of an open argument: the string category
                    // is preferred (text); the others are not unique.
                    if matches!(name, "max" | "min") {
                        self.meet(arg, ty, Ty::Known(oid::TEXT), false)?;
                        return Ok(Ty::Known(oid::TEXT));
                    }
                    if matches!(name, "bool_and" | "bool_or" | "every") {
                        self.meet(arg, ty, Ty::Known(oid::BOOL), false)?;
                        return Ok(Ty::Known(oid::BOOL));
                    }
                    // The statistics take only numeric types: the preferred
                    // one, double precision.
                    if matches!(
                        name,
                        "stddev"
                            | "stddev_pop"
                            | "stddev_samp"
                            | "variance"
                            | "var_pop"
                            | "var_samp"
                    ) {
                        self.meet(arg, ty, Ty::Known(oid::FLOAT8), false)?;
                        return Ok(Ty::Known(oid::FLOAT8));
                    }
                    // `sum` and `avg` span the numeric and timespan
                    // categories, `array_agg` is polymorphic.
                    if direct_parameter(arg).is_some() {
                        return Err(InferenceError::FunctionNotUnique {
                            signature: format!("{name}(unknown)"),
                        });
                    }
                    self.refuse(arg);
                    return Ok(Ty::Opaque);
                }
                Ok(ty
                    .known()
                    .and_then(|ty| aggregate_result(name, ty))
                    .map_or(Ty::Opaque, Ty::Known))
            }
            _ => self.unknown_function(args),
        }
    }

    fn case(
        &mut self,
        operand: &Option<Box<Expr>>,
        conditions: &[sqlparser::ast::CaseWhen],
        else_result: &Option<Box<Expr>>,
    ) -> Inferred<Ty> {
        if let Some(operand) = operand {
            // `CASE x WHEN a …`: an open `x` is text first, then compared
            // with each WHEN value (`transformCaseExpr`).
            let ty = self.expr(operand)?;
            self.meet(operand, ty, Ty::Known(oid::TEXT), false)?;
            for when in conditions {
                self.comparison(operand, &when.condition)?;
            }
        } else {
            for when in conditions {
                self.boolean(&when.condition)?;
            }
        }
        let results: Vec<&Expr> = conditions
            .iter()
            .map(|when| &when.result)
            .chain(else_result.as_deref())
            .collect();
        if results.is_empty() {
            return Ok(Ty::Opaque);
        }
        self.common(&results)
    }

    /// `ARRAY[…]`: the array of its elements' common type.
    fn array(&mut self, array: &Array) -> Inferred<Ty> {
        let elements: Vec<&Expr> = array.elem.iter().collect();
        if elements.is_empty() {
            return Ok(Ty::Opaque);
        }
        Ok(match self.common(&elements)? {
            Ty::Known(element) => array_oid(element).map_or(Ty::Opaque, Ty::Known),
            _ => Ty::Opaque,
        })
    }

    /// An expression of a kind this walk does not type: its open parameters
    /// are refused and its subqueries walked.
    fn generic(&mut self, expr: &Expr) -> Inferred<Ty> {
        self.refuse_all(expr);
        for query in collect_subqueries(expr) {
            self.query(&query)?;
        }
        Ok(Ty::Opaque)
    }
}

/// Which operand of a binary operator is open.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// The type an open operand of an arithmetic operator takes beside a known
/// one (PostgreSQL 19.0, `oper_select_candidate`, recorded on the oracle).
/// `None` where PostgreSQL finds no unique operator or this table does not
/// say: the parameter is refused.
fn arithmetic_operand(op: &BinaryOperator, known: i32, open: Side) -> Option<i32> {
    use BinaryOperator as B;
    use oid::*;
    let integer = matches!(known, INT2 | INT4 | INT8);
    // money is in the numeric category but has its own operators: money
    // with money for + - / (an unknown operand is first assumed to be the
    // other operand's type), and only numbers for *, where the category rule
    // picks double precision.
    if known == MONEY {
        return match op {
            B::Plus | B::Minus | B::Divide => Some(MONEY),
            B::Multiply => Some(FLOAT8),
            _ => None,
        };
    }
    if category(known) == Category::Numeric {
        return match op {
            B::Plus | B::Minus | B::Multiply | B::Divide => Some(known),
            B::Modulo => (!matches!(known, FLOAT4 | FLOAT8)).then_some(known),
            B::PGExp => Some(if known == NUMERIC { NUMERIC } else { FLOAT8 }),
            B::BitwiseAnd | B::BitwiseOr | B::PGBitwiseXor => integer.then_some(known),
            // A shift count is int4; an open value shifted by an int4 is int4.
            B::PGBitwiseShiftLeft | B::PGBitwiseShiftRight => match open {
                Side::Right => integer.then_some(INT4),
                Side::Left => (known == INT4).then_some(INT4),
            },
            _ => None,
        };
    }
    match (known, op, open) {
        (DATE, B::Minus, _) => Some(DATE),
        (TIME, B::Plus, _) | (TIMESTAMP | TIMESTAMPTZ, B::Plus, _) => Some(INTERVAL),
        (TIME | TIMESTAMP | TIMESTAMPTZ, B::Minus, _) => Some(known),
        (TIME | INTERVAL, B::Multiply, _) => Some(FLOAT8),
        (TIME | INTERVAL, B::Divide, Side::Right) => Some(FLOAT8),
        (INTERVAL, B::Plus | B::Minus, _) => Some(INTERVAL),
        (JSONB, B::Minus, Side::Right) => Some(TEXT),
        _ => None,
    }
}

/// The result type of an arithmetic operator on two known types (PostgreSQL
/// 19.0's operators); `None` for a pair this table does not list.
fn arithmetic_result(op: &BinaryOperator, a: i32, b: i32) -> Option<i32> {
    use BinaryOperator as B;
    use oid::*;
    let float = |t: i32| matches!(t, FLOAT4 | FLOAT8);
    let integer = |t: i32| matches!(t, INT2 | INT4 | INT8);
    if a == MONEY || b == MONEY {
        return None;
    }
    if category(a) == Category::Numeric && category(b) == Category::Numeric {
        return match op {
            B::BitwiseAnd | B::BitwiseOr | B::PGBitwiseXor => {
                (integer(a) && integer(b)).then(|| a.max_by_rank(b))
            }
            B::PGBitwiseShiftLeft | B::PGBitwiseShiftRight => {
                (integer(a) && matches!(b, INT2 | INT4)).then_some(a)
            }
            B::PGExp => Some(if float(a) || float(b) {
                FLOAT8
            } else if a == NUMERIC || b == NUMERIC {
                NUMERIC
            } else {
                FLOAT8
            }),
            B::Modulo if float(a) || float(b) => None,
            B::Plus | B::Minus | B::Multiply | B::Divide | B::Modulo => Some(if a == b {
                a
            } else if float(a) || float(b) {
                FLOAT8
            } else {
                a.max_by_rank(b)
            }),
            _ => None,
        };
    }
    let plus_minus = matches!(op, B::Plus | B::Minus);
    Some(match (a, op, b) {
        (DATE, B::Minus, DATE) => INT4,
        (DATE, B::Minus, TIMESTAMP | TIMESTAMPTZ) => INTERVAL,
        (DATE, _, INTERVAL | TIME) if plus_minus => TIMESTAMP,
        (DATE, _, INT2 | INT4) if plus_minus => DATE,
        (INT2 | INT4, B::Plus, DATE) => DATE,
        (TIMESTAMP | TIMESTAMPTZ, B::Minus, DATE | TIMESTAMP | TIMESTAMPTZ) => INTERVAL,
        (TIMESTAMP | TIMESTAMPTZ, _, INTERVAL | TIME) if plus_minus => a,
        (INTERVAL, B::Plus, DATE | TIMESTAMP) => TIMESTAMP,
        (INTERVAL, B::Plus, TIMESTAMPTZ) => TIMESTAMPTZ,
        (INTERVAL, _, INTERVAL) if plus_minus => INTERVAL,
        (INTERVAL, B::Plus, TIME) => TIME,
        (INTERVAL, B::Minus, TIME) => INTERVAL,
        (TIME, B::Plus, DATE | TIMESTAMP) => TIMESTAMP,
        (TIME, B::Plus, TIMESTAMPTZ) => TIMESTAMPTZ,
        (TIME, _, INTERVAL) if plus_minus => TIME,
        (TIME, B::Minus, TIME) => INTERVAL,
        (INTERVAL, B::Multiply | B::Divide, _) if category(b) == Category::Numeric => INTERVAL,
        (_, B::Multiply, INTERVAL) if category(a) == Category::Numeric => INTERVAL,
        (JSONB, B::Minus, TEXT | INT4) => JSONB,
        _ => return None,
    })
}

/// The wider of two numeric types (`int2 < int4 < int8 < numeric`).
trait NumericRank {
    fn max_by_rank(self, other: i32) -> i32;
}

impl NumericRank for i32 {
    fn max_by_rank(self, other: i32) -> i32 {
        if category_rank(other) > category_rank(self) {
            other
        } else {
            self
        }
    }
}

/// `select_common_type` for known types: one category, its widest type
/// (`int4, int8` → int8; `date, timestamp` → timestamp; `varchar, text` →
/// text); `None` where PostgreSQL refuses or this table does not say.
fn common_type(known: &[i32]) -> Option<i32> {
    let first = *known.first()?;
    if known.iter().all(|ty| *ty == first) {
        return Some(first);
    }
    let group = category(first);
    if known.iter().any(|ty| category(*ty) != group) {
        return None;
    }
    match group {
        Category::Numeric => known.iter().copied().reduce(|a, b| a.max_by_rank(b)),
        Category::String => known.contains(&oid::TEXT).then_some(oid::TEXT),
        Category::Datetime => {
            if known
                .iter()
                .any(|ty| matches!(*ty, oid::TIME | oid::TIMETZ))
            {
                None
            } else {
                known.iter().copied().reduce(|a, b| a.max_by_rank(b))
            }
        }
        _ => None,
    }
}

/// The name PostgreSQL gives an output column that is a plain expression.
fn output_name(expr: &Expr) -> String {
    match expr {
        Expr::Identifier(ident) => fold(ident),
        Expr::CompoundIdentifier(parts) => parts.last().map(fold).unwrap_or_default(),
        Expr::Function(function) => last_part(&function.name).unwrap_or_default(),
        Expr::Cast { expr, .. } => output_name(expr),
        _ => String::new(),
    }
}

/// The items of a row constructor: `(a, b)` or `ROW(a, b)`.
fn row_items(expr: &Expr) -> Option<Vec<&Expr>> {
    match expr {
        Expr::Tuple(items) => Some(items.iter().collect()),
        Expr::Nested(inner) => row_items(inner),
        Expr::Function(function) if last_part(&function.name).as_deref() == Some("row") => {
            match &function.args {
                FunctionArguments::List(list) => list
                    .args
                    .iter()
                    .map(|arg| match arg {
                        FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => Some(expr),
                        _ => None,
                    })
                    .collect(),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The ON condition of a join, if it has one.
fn join_constraint(operator: &sqlparser::ast::JoinOperator) -> Option<&Expr> {
    use sqlparser::ast::{JoinConstraint, JoinOperator as J};
    let constraint = match operator {
        J::Join(c)
        | J::Inner(c)
        | J::Left(c)
        | J::LeftOuter(c)
        | J::Right(c)
        | J::RightOuter(c)
        | J::FullOuter(c) => c,
        _ => return None,
    };
    match constraint {
        JoinConstraint::On(expr) => Some(expr),
        _ => None,
    }
}

/// A schema-qualified function name the table may still describe:
/// `pg_catalog.f`.
fn function_name_is_catalog(name: &ObjectName) -> bool {
    matches!(
        name.0.first(),
        Some(ObjectNamePart::Identifier(ident)) if fold(ident) == "pg_catalog"
    ) && name.0.len() == 2
}

/// A function's signature as PostgreSQL's message writes it.
fn signature(name: &str, types: &[Ty]) -> String {
    let shown: Vec<String> = types
        .iter()
        .map(|ty| ty.known().map_or("unknown".to_string(), type_name))
        .collect();
    format!("{name}({})", shown.join(", "))
}

/// A PostgreSQL function signature: argument OIDs and the result OID.
/// [`oid::ANY`] is a polymorphic position (`anyelement`): any type is
/// accepted there, and an open argument has no category to resolve it by.
struct Signature {
    args: &'static [i32],
    result: i32,
}

/// `gcd` and `lcm`: a pair of one integer type or numeric, that type.
const INTEGER_PAIRS: &[Signature] = &[
    sig(&[INT2, INT2], INT2),
    sig(&[INT4, INT4], INT4),
    sig(&[INT8, INT8], INT8),
    sig(&[NUMERIC, NUMERIC], NUMERIC),
];

const fn sig(args: &'static [i32], result: i32) -> Signature {
    Signature { args, result }
}

/// The scalar functions the inference resolves, with the signatures
/// PostgreSQL 19.0's catalog lists (`pg_proc`, read on the oracle): a call
/// with an open parameter is resolved as PostgreSQL's `func_select_candidate`
/// does. A function outside the table types nothing.
const SIGNATURES: &[(&str, &[Signature])] = &[
    // the session; `name[]` is 1003
    ("set_config", &[sig(&[TEXT, TEXT, BOOL], TEXT)]),
    ("current_schemas", &[sig(&[BOOL], 1003)]),
    // text -> text
    ("lower", &[sig(&[TEXT], TEXT)]),
    ("upper", &[sig(&[TEXT], TEXT)]),
    ("initcap", &[sig(&[TEXT], TEXT)]),
    ("reverse", &[sig(&[TEXT], TEXT)]),
    ("md5", &[sig(&[TEXT], TEXT), sig(&[BYTEA], TEXT)]),
    ("trim", &[sig(&[TEXT], TEXT)]),
    (
        "ltrim",
        &[
            sig(&[TEXT], TEXT),
            sig(&[TEXT, TEXT], TEXT),
            sig(&[BYTEA, BYTEA], BYTEA),
        ],
    ),
    (
        "rtrim",
        &[
            sig(&[TEXT], TEXT),
            sig(&[TEXT, TEXT], TEXT),
            sig(&[BYTEA, BYTEA], BYTEA),
        ],
    ),
    (
        "btrim",
        &[
            sig(&[TEXT], TEXT),
            sig(&[TEXT, TEXT], TEXT),
            sig(&[BYTEA, BYTEA], BYTEA),
        ],
    ),
    ("quote_ident", &[sig(&[TEXT], TEXT)]),
    ("quote_literal", &[sig(&[TEXT], TEXT), sig(&[ANY], TEXT)]),
    ("quote_nullable", &[sig(&[TEXT], TEXT), sig(&[ANY], TEXT)]),
    (
        "translate",
        &[
            sig(&[TEXT, TEXT, TEXT], TEXT),
            sig(&[BYTEA, BYTEA, BYTEA], BYTEA),
        ],
    ),
    ("replace", &[sig(&[TEXT, TEXT, TEXT], TEXT)]),
    ("starts_with", &[sig(&[TEXT, TEXT], BOOL)]),
    // text -> integer
    (
        "length",
        &[
            sig(&[TEXT], INT4),
            sig(&[BPCHAR], INT4),
            sig(&[BYTEA], INT4),
            sig(&[BYTEA, NAME], INT4),
        ],
    ),
    ("char_length", &[sig(&[TEXT], INT4), sig(&[BPCHAR], INT4)]),
    (
        "character_length",
        &[sig(&[TEXT], INT4), sig(&[BPCHAR], INT4)],
    ),
    ("bit_length", &[sig(&[TEXT], INT4), sig(&[BYTEA], INT4)]),
    ("octet_length", &[sig(&[TEXT], INT4), sig(&[BYTEA], INT4)]),
    ("ascii", &[sig(&[TEXT], INT4)]),
    (
        "position",
        &[sig(&[TEXT, TEXT], INT4), sig(&[BYTEA, BYTEA], INT4)],
    ),
    ("strpos", &[sig(&[TEXT, TEXT], INT4)]),
    // text with integer positions
    ("left", &[sig(&[TEXT, INT4], TEXT)]),
    ("right", &[sig(&[TEXT, INT4], TEXT)]),
    (
        "lpad",
        &[sig(&[TEXT, INT4], TEXT), sig(&[TEXT, INT4, TEXT], TEXT)],
    ),
    (
        "rpad",
        &[sig(&[TEXT, INT4], TEXT), sig(&[TEXT, INT4, TEXT], TEXT)],
    ),
    ("repeat", &[sig(&[TEXT, INT4], TEXT)]),
    ("chr", &[sig(&[INT4], TEXT)]),
    (
        "substr",
        &[
            sig(&[TEXT, INT4], TEXT),
            sig(&[TEXT, INT4, INT4], TEXT),
            sig(&[BYTEA, INT4], BYTEA),
            sig(&[BYTEA, INT4, INT4], BYTEA),
        ],
    ),
    (
        "substring",
        &[
            sig(&[TEXT, INT4], TEXT),
            sig(&[TEXT, INT4, INT4], TEXT),
            sig(&[TEXT, TEXT], TEXT),
            sig(&[TEXT, TEXT, TEXT], TEXT),
            sig(&[BYTEA, INT4], BYTEA),
            sig(&[BYTEA, INT4, INT4], BYTEA),
        ],
    ),
    ("split_part", &[sig(&[TEXT, TEXT, INT4], TEXT)]),
    (
        "overlay",
        &[
            sig(&[TEXT, TEXT, INT4], TEXT),
            sig(&[TEXT, TEXT, INT4, INT4], TEXT),
            sig(&[BYTEA, BYTEA, INT4], BYTEA),
            sig(&[BYTEA, BYTEA, INT4, INT4], BYTEA),
        ],
    ),
    // formatting and conversions
    (
        "to_char",
        &[
            sig(&[TIMESTAMPTZ, TEXT], TEXT),
            sig(&[TIMESTAMP, TEXT], TEXT),
            sig(&[INTERVAL, TEXT], TEXT),
            sig(&[DATE, TEXT], TEXT),
            sig(&[NUMERIC, TEXT], TEXT),
            sig(&[INT4, TEXT], TEXT),
            sig(&[INT8, TEXT], TEXT),
            sig(&[FLOAT4, TEXT], TEXT),
            sig(&[FLOAT8, TEXT], TEXT),
        ],
    ),
    ("to_date", &[sig(&[TEXT, TEXT], DATE)]),
    (
        "to_timestamp",
        &[sig(&[TEXT, TEXT], TIMESTAMPTZ), sig(&[FLOAT8], TIMESTAMPTZ)],
    ),
    ("to_number", &[sig(&[TEXT, TEXT], NUMERIC)]),
    (
        "date_trunc",
        &[
            sig(&[TEXT, TIMESTAMP], TIMESTAMP),
            sig(&[TEXT, TIMESTAMPTZ], TIMESTAMPTZ),
            sig(&[TEXT, INTERVAL], INTERVAL),
            sig(&[TEXT, TIMESTAMPTZ, TEXT], TIMESTAMPTZ),
        ],
    ),
    (
        "date_part",
        &[
            sig(&[TEXT, TIMESTAMP], FLOAT8),
            sig(&[TEXT, TIMESTAMPTZ], FLOAT8),
            sig(&[TEXT, INTERVAL], FLOAT8),
            sig(&[TEXT, DATE], FLOAT8),
            sig(&[TEXT, TIME], FLOAT8),
            sig(&[TEXT, TIMETZ], FLOAT8),
        ],
    ),
    (
        "extract",
        &[
            sig(&[TEXT, TIMESTAMP], NUMERIC),
            sig(&[TEXT, TIMESTAMPTZ], NUMERIC),
            sig(&[TEXT, INTERVAL], NUMERIC),
            sig(&[TEXT, DATE], NUMERIC),
            sig(&[TEXT, TIME], NUMERIC),
            sig(&[TEXT, TIMETZ], NUMERIC),
        ],
    ),
    (
        "age",
        &[
            sig(&[TIMESTAMP], INTERVAL),
            sig(&[TIMESTAMPTZ], INTERVAL),
            sig(&[XID], INT4),
            sig(&[TIMESTAMP, TIMESTAMP], INTERVAL),
            sig(&[TIMESTAMPTZ, TIMESTAMPTZ], INTERVAL),
        ],
    ),
    ("justify_days", &[sig(&[INTERVAL], INTERVAL)]),
    ("justify_hours", &[sig(&[INTERVAL], INTERVAL)]),
    ("justify_interval", &[sig(&[INTERVAL], INTERVAL)]),
    // numeric
    (
        "abs",
        &[
            sig(&[FLOAT8], FLOAT8),
            sig(&[FLOAT4], FLOAT4),
            sig(&[NUMERIC], NUMERIC),
            sig(&[INT4], INT4),
            sig(&[INT8], INT8),
            sig(&[INT2], INT2),
        ],
    ),
    (
        "round",
        &[
            sig(&[FLOAT8], FLOAT8),
            sig(&[NUMERIC], NUMERIC),
            sig(&[NUMERIC, INT4], NUMERIC),
        ],
    ),
    (
        "trunc",
        &[
            sig(&[FLOAT8], FLOAT8),
            sig(&[NUMERIC], NUMERIC),
            sig(&[NUMERIC, INT4], NUMERIC),
            sig(&[MACADDR], MACADDR),
            sig(&[MACADDR8], MACADDR8),
        ],
    ),
    ("ceil", &[sig(&[FLOAT8], FLOAT8), sig(&[NUMERIC], NUMERIC)]),
    (
        "ceiling",
        &[sig(&[FLOAT8], FLOAT8), sig(&[NUMERIC], NUMERIC)],
    ),
    ("floor", &[sig(&[FLOAT8], FLOAT8), sig(&[NUMERIC], NUMERIC)]),
    ("sqrt", &[sig(&[FLOAT8], FLOAT8), sig(&[NUMERIC], NUMERIC)]),
    ("cbrt", &[sig(&[FLOAT8], FLOAT8)]),
    ("exp", &[sig(&[FLOAT8], FLOAT8), sig(&[NUMERIC], NUMERIC)]),
    ("ln", &[sig(&[FLOAT8], FLOAT8), sig(&[NUMERIC], NUMERIC)]),
    ("degrees", &[sig(&[FLOAT8], FLOAT8)]),
    ("radians", &[sig(&[FLOAT8], FLOAT8)]),
    (
        "log",
        &[
            sig(&[FLOAT8], FLOAT8),
            sig(&[NUMERIC], NUMERIC),
            sig(&[NUMERIC, NUMERIC], NUMERIC),
        ],
    ),
    (
        "power",
        &[
            sig(&[FLOAT8, FLOAT8], FLOAT8),
            sig(&[NUMERIC, NUMERIC], NUMERIC),
        ],
    ),
    ("atan2", &[sig(&[FLOAT8, FLOAT8], FLOAT8)]),
    (
        "mod",
        &[
            sig(&[INT2, INT2], INT2),
            sig(&[INT4, INT4], INT4),
            sig(&[INT8, INT8], INT8),
            sig(&[NUMERIC, NUMERIC], NUMERIC),
            sig(&[FLOAT8, FLOAT8], FLOAT8),
        ],
    ),
    ("div", &[sig(&[NUMERIC, NUMERIC], NUMERIC)]),
    ("sign", &[sig(&[FLOAT8], FLOAT8), sig(&[NUMERIC], NUMERIC)]),
    (
        "width_bucket",
        &[
            sig(&[FLOAT8, FLOAT8, FLOAT8, INT4], INT4),
            sig(&[NUMERIC, NUMERIC, NUMERIC, INT4], INT4),
        ],
    ),
    ("scale", &[sig(&[NUMERIC], INT4)]),
    ("gcd", INTEGER_PAIRS),
    ("lcm", INTEGER_PAIRS),
    ("factorial", &[sig(&[INT8], NUMERIC)]),
];

use oid::{
    ANY, BOOL, BPCHAR, BYTEA, DATE, FLOAT4, FLOAT8, INT2, INT4, INT8, INTERVAL, MACADDR, MACADDR8,
    NAME, NUMERIC, TEXT, TIME, TIMESTAMP, TIMESTAMPTZ, TIMETZ, XID,
};

/// The aggregates whose result type the inference knows.
const AGGREGATES: &[&str] = &[
    "count",
    "sum",
    "avg",
    "max",
    "min",
    "bool_and",
    "bool_or",
    "every",
    "string_agg",
    "array_agg",
    "stddev",
    "stddev_pop",
    "stddev_samp",
    "variance",
    "var_pop",
    "var_samp",
];

/// An aggregate's result for a known argument type (PostgreSQL 19.0,
/// `pg_aggregate`); `None` where PostgreSQL has no such aggregate or this
/// table does not say.
fn aggregate_result(name: &str, arg: i32) -> Option<i32> {
    use oid::*;
    Some(match (name, arg) {
        ("sum", INT2 | INT4) => INT8,
        ("sum", INT8 | NUMERIC) => NUMERIC,
        ("sum", FLOAT4 | FLOAT8 | INTERVAL) => arg,
        ("avg", INT2 | INT4 | INT8 | NUMERIC) => NUMERIC,
        ("avg", FLOAT4 | FLOAT8) => FLOAT8,
        ("avg", INTERVAL) => INTERVAL,
        ("max" | "min", INT2 | INT4 | INT8 | NUMERIC | FLOAT4 | FLOAT8 | TEXT | BPCHAR) => arg,
        ("max" | "min", DATE | TIME | TIMETZ | TIMESTAMP | TIMESTAMPTZ | INTERVAL) => arg,
        ("max" | "min", VARCHAR | NAME) => TEXT,
        ("bool_and" | "bool_or" | "every", BOOL) => BOOL,
        ("array_agg", _) => return array_oid(arg),
        (
            "stddev" | "stddev_pop" | "stddev_samp" | "variance" | "var_pop" | "var_samp",
            FLOAT4 | FLOAT8,
        ) => FLOAT8,
        (
            "stddev" | "stddev_pop" | "stddev_samp" | "variance" | "var_pop" | "var_samp",
            INT2 | INT4 | INT8 | NUMERIC,
        ) => NUMERIC,
        _ => return None,
    })
}

/// A type category, as PostgreSQL groups types for function and operator
/// resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Category {
    String,
    Numeric,
    Datetime,
    Timespan,
    Boolean,
    Network,
    Other,
}

fn category(oid: i32) -> Category {
    use oid::*;
    match oid {
        TEXT | VARCHAR | BPCHAR | NAME => Category::String,
        INT2 | INT4 | INT8 | NUMERIC | FLOAT4 | FLOAT8 | MONEY => Category::Numeric,
        DATE | TIME | TIMETZ | TIMESTAMP | TIMESTAMPTZ => Category::Datetime,
        INTERVAL => Category::Timespan,
        BOOL => Category::Boolean,
        INET | CIDR => Category::Network,
        _ => Category::Other,
    }
}

/// The preferred type of a category (PostgreSQL's `preferred type`); a
/// category without one cannot resolve an unknown argument.
fn preferred(category: Category) -> Option<i32> {
    match category {
        Category::String => Some(oid::TEXT),
        Category::Numeric => Some(oid::FLOAT8),
        Category::Datetime => Some(oid::TIMESTAMPTZ),
        Category::Timespan => Some(oid::INTERVAL),
        Category::Boolean => Some(oid::BOOL),
        Category::Network => Some(oid::INET),
        Category::Other => None,
    }
}

/// Whether PostgreSQL casts `from` to `to` implicitly (`pg_cast`
/// context `i`, or binary-coercible): the same type, a narrower numeric to a
/// wider one, a string to a string, a date to a timestamp, a timestamp to a
/// timestamptz, a time to a timetz or an interval; anything to a
/// polymorphic position.
fn implicitly_coercible(from: i32, to: i32) -> bool {
    use oid::*;
    if from == to || to == ANY {
        return true;
    }
    match (category(from), category(to)) {
        (Category::Numeric, Category::Numeric) => category_rank(from) <= category_rank(to),
        (Category::String, Category::String) => true,
        _ => matches!(
            (from, to),
            (DATE, TIMESTAMP | TIMESTAMPTZ) | (TIMESTAMP, TIMESTAMPTZ) | (TIME, TIMETZ | INTERVAL)
        ),
    }
}

/// Element type → array type, for the types this module names.
const ARRAYS: &[(i32, i32)] = &[
    (oid::BOOL, 1000),
    (oid::BYTEA, 1001),
    (oid::INT2, 1005),
    (oid::INT4, 1007),
    (oid::TEXT, oid::TEXT_ARRAY),
    (oid::BPCHAR, 1014),
    (oid::VARCHAR, 1015),
    (oid::INT8, 1016),
    (oid::FLOAT4, 1021),
    (oid::FLOAT8, 1022),
    (oid::TIMESTAMP, 1115),
    (oid::DATE, 1182),
    (oid::TIME, 1183),
    (oid::TIMESTAMPTZ, 1185),
    (oid::INTERVAL, 1187),
    (oid::NUMERIC, 1231),
    (oid::TIMETZ, 1270),
    (oid::UUID, 2951),
    (oid::JSON, 199),
    (oid::JSONB, 3807),
    (oid::NAME, 1003),
];

/// The array type of an element type; `None` for a type this module does
/// not name an array of.
fn array_oid(element: i32) -> Option<i32> {
    ARRAYS
        .iter()
        .find_map(|&(e, array)| (e == element).then_some(array))
}

/// The element type of an array type; `None` for a type that is not one.
fn element_of(array: i32) -> Option<i32> {
    ARRAYS.iter().find_map(|&(e, a)| (a == array).then_some(e))
}

/// A PostgreSQL type name for a message, as `format_type_be` writes it.
fn type_name(oid: i32) -> String {
    match oid {
        oid::BOOL => "boolean".into(),
        oid::BYTEA => "bytea".into(),
        oid::INT8 => "bigint".into(),
        oid::INT2 => "smallint".into(),
        oid::INT4 => "integer".into(),
        oid::TEXT => "text".into(),
        oid::JSON => "json".into(),
        oid::BPCHAR => "character".into(),
        oid::VARCHAR => "character varying".into(),
        oid::FLOAT4 => "real".into(),
        oid::FLOAT8 => "double precision".into(),
        oid::DATE => "date".into(),
        oid::TIME => "time without time zone".into(),
        oid::TIMETZ => "time with time zone".into(),
        oid::TIMESTAMP => "timestamp without time zone".into(),
        oid::TIMESTAMPTZ => "timestamp with time zone".into(),
        oid::INTERVAL => "interval".into(),
        oid::NUMERIC => "numeric".into(),
        oid::UUID => "uuid".into(),
        oid::JSONB => "jsonb".into(),
        oid::NAME => "name".into(),
        oid::XID => "xid".into(),
        oid::MACADDR => "macaddr".into(),
        oid::MACADDR8 => "macaddr8".into(),
        oid::MONEY => "money".into(),
        oid::INET => "inet".into(),
        oid::CIDR => "cidr".into(),
        other => format!("type {other}"),
    }
}

/// The functions without an argument that are one datetime type, as PostgreSQL
/// types them (`CURRENT_DATE` parses as a function with no argument).
const DATETIME_FUNCTIONS: &[(&str, i32)] = &[
    ("now", oid::TIMESTAMPTZ),
    ("current_timestamp", oid::TIMESTAMPTZ),
    ("transaction_timestamp", oid::TIMESTAMPTZ),
    ("statement_timestamp", oid::TIMESTAMPTZ),
    ("clock_timestamp", oid::TIMESTAMPTZ),
    ("current_date", oid::DATE),
    ("current_time", oid::TIMETZ),
    ("localtime", oid::TIME),
    ("localtimestamp", oid::TIMESTAMP),
];

/// The type of a number literal as PostgreSQL's `make_const` gives it: a
/// fraction or an exponent is numeric; an integer is int4 when it fits, int8
/// when it fits that, numeric otherwise.
fn number_type(number: &str) -> i32 {
    if number.contains(['.', 'e', 'E']) {
        oid::NUMERIC
    } else if number.parse::<i32>().is_ok() {
        oid::INT4
    } else if number.parse::<i64>().is_ok() {
        oid::INT8
    } else {
        oid::NUMERIC
    }
}

/// The parameter number a `$N` value names.
fn parameter_number(written: &str) -> Option<usize> {
    let digits = written.strip_prefix('$')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok().filter(|n| *n >= 1)
}

/// The parameter that is the whole expression, through any parentheses.
fn direct_parameter(expr: &Expr) -> Option<usize> {
    match expr {
        Expr::Value(value) => parameter_number(&value.value.to_string()),
        Expr::Nested(inner) => direct_parameter(inner),
        _ => None,
    }
}

/// Every `$N` in an expression, in order, without coercing anything.
fn collect_parameters(expr: &Expr, parameters: &mut Vec<usize>) {
    let _ = visit_expressions(expr, |inner: &Expr| {
        if let Some(parameter) = direct_parameter(inner) {
            parameters.push(parameter);
        }
        ControlFlow::<()>::Continue(())
    });
}

/// Every subquery inside a node, to walk each with its own scope.
fn collect_subqueries(node: &impl Visit) -> Vec<Query> {
    struct Subqueries(Vec<Query>);
    impl Visitor for Subqueries {
        type Break = ();
        fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
            self.0.push(query.clone());
            ControlFlow::Continue(())
        }
    }
    let mut visitor = Subqueries(Vec::new());
    let _ = node.visit(&mut visitor);
    visitor.0
}

fn is_comparison(op: &BinaryOperator) -> bool {
    matches!(
        op,
        BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq
    )
}

/// Every parameter a node names directly, in visiting order.
fn parameters_in<T: sqlparser::ast::Visit>(node: &T) -> Vec<usize> {
    let mut parameters = Vec::new();
    let _ = visit_expressions(node, |inner: &Expr| {
        if let Some(parameter) = direct_parameter(inner) {
            parameters.push(parameter);
        }
        ControlFlow::<()>::Continue(())
    });
    parameters
}

/// The pgvector distance operators, as either dialect reads them.
fn is_vector_distance(op: &BinaryOperator) -> bool {
    match op {
        BinaryOperator::LtDashGt | BinaryOperator::Spaceship => true,
        BinaryOperator::Custom(symbol) => {
            matches!(symbol.as_str(), "<->" | "<=>" | "<#>" | "<~>" | "<%>")
        }
        _ => false,
    }
}

/// The operator as the `operator is not unique` message writes it.
fn operator_symbol(op: &BinaryOperator) -> &'static str {
    match op {
        BinaryOperator::Plus => "+",
        BinaryOperator::Minus => "-",
        BinaryOperator::Multiply => "*",
        BinaryOperator::Divide => "/",
        BinaryOperator::Modulo => "%",
        BinaryOperator::PGExp => "^",
        BinaryOperator::BitwiseAnd => "&",
        BinaryOperator::PGBitwiseShiftLeft => "<<",
        BinaryOperator::BitwiseOr => "|",
        BinaryOperator::BitwiseXor | BinaryOperator::PGBitwiseXor => "#",
        BinaryOperator::PGBitwiseShiftRight => ">>",
        _ => "op",
    }
}

/// Rank within a category; the widest known type of the leading category is
/// the common type. A type outside every category ranks by its OID, so two
/// foreign types do not silently combine.
fn category_rank(oid: i32) -> (i32, i32) {
    match oid {
        oid::INT2 => (1, 1),
        oid::INT4 => (1, 2),
        oid::INT8 => (1, 3),
        oid::NUMERIC => (1, 4),
        oid::FLOAT4 => (1, 5),
        oid::FLOAT8 => (1, 6),
        oid::BPCHAR | oid::VARCHAR => (2, 1),
        oid::TEXT => (2, 2),
        oid::DATE => (3, 1),
        oid::TIME => (3, 2),
        oid::TIMESTAMP => (3, 3),
        oid::TIMESTAMPTZ => (3, 4),
        oid::JSON => (4, 1),
        oid::JSONB => (4, 2),
        other => (5, other),
    }
}

/// The OID a cast names, for the types ParameterDescription can report.
/// A type name outside this table (a custom type, `inet`, …) names no OID the
/// server can report, and the parameter stays open.
fn data_type_oid(data_type: &DataType) -> Option<i32> {
    use sqlparser::ast::TimezoneInfo;
    Some(match data_type {
        DataType::Bool | DataType::Boolean => oid::BOOL,
        DataType::TinyInt(_)
        | DataType::UTinyInt
        | DataType::SmallInt(_)
        | DataType::USmallInt
        | DataType::Int2(_) => oid::INT2,
        DataType::Int(_)
        | DataType::Integer(_)
        | DataType::Int4(_)
        | DataType::MediumInt(_)
        | DataType::UInt8
        | DataType::UInt16 => oid::INT4,
        DataType::BigInt(_)
        | DataType::UBigInt
        | DataType::Int8(_)
        | DataType::Int16
        | DataType::Int32 => oid::INT8,
        DataType::Real | DataType::Float4 => oid::FLOAT4,
        DataType::Double(_) | DataType::DoublePrecision | DataType::Float8 | DataType::Float64 => {
            oid::FLOAT8
        }
        // `float(p)` is real up to 24 bits of precision, double above.
        DataType::Float(info) => match info {
            sqlparser::ast::ExactNumberInfo::Precision(bits) if *bits <= 24 => oid::FLOAT4,
            _ => oid::FLOAT8,
        },
        DataType::Array(
            sqlparser::ast::ArrayElemTypeDef::SquareBracket(element, _)
            | sqlparser::ast::ArrayElemTypeDef::Qualified(element, _),
        ) => return data_type_oid(element).and_then(array_oid),
        DataType::Numeric(_)
        | DataType::Decimal(_)
        | DataType::Dec(_)
        | DataType::BigDecimal(_) => oid::NUMERIC,
        DataType::Char(_) | DataType::Character(_) => oid::BPCHAR,
        DataType::CharacterVarying(_)
        | DataType::CharVarying(_)
        | DataType::Varchar(_)
        | DataType::Nvarchar(_) => oid::VARCHAR,
        DataType::Text | DataType::String(_) => oid::TEXT,
        DataType::Uuid => oid::UUID,
        DataType::Bytea
        | DataType::Bytes(_)
        | DataType::Binary(_)
        | DataType::Varbinary(_)
        | DataType::Blob(_) => oid::BYTEA,
        DataType::Date | DataType::Date32 => oid::DATE,
        DataType::Time(_, timezone) => match timezone {
            TimezoneInfo::Tz | TimezoneInfo::WithTimeZone => oid::TIMETZ,
            TimezoneInfo::None | TimezoneInfo::WithoutTimeZone => oid::TIME,
        },
        DataType::Timestamp(_, timezone) => match timezone {
            TimezoneInfo::Tz | TimezoneInfo::WithTimeZone => oid::TIMESTAMPTZ,
            TimezoneInfo::None | TimezoneInfo::WithoutTimeZone => oid::TIMESTAMP,
        },
        DataType::Datetime(_) => oid::TIMESTAMP,
        DataType::Interval { .. } => oid::INTERVAL,
        DataType::JSON => oid::JSON,
        DataType::JSONB => oid::JSONB,
        // A name the parser keeps as a custom type (`bpchar`, PostgreSQL's
        // internal name for `char`): the type it names in PostgreSQL.
        DataType::Custom(name, _) => {
            return last_part(name).and_then(|name| named_type(&name));
        }
        _ => return None,
    })
}

/// The PostgreSQL type a type name the parser does not classify names.
fn named_type(name: &str) -> Option<i32> {
    Some(match name {
        "bpchar" | "char" | "character" => oid::BPCHAR,
        "varchar" | "character varying" | "char varying" => oid::VARCHAR,
        "int2" | "smallint" => oid::INT2,
        "int4" | "int" | "integer" => oid::INT4,
        "int8" | "bigint" => oid::INT8,
        "bool" | "boolean" => oid::BOOL,
        "text" => oid::TEXT,
        "float4" | "real" => oid::FLOAT4,
        "float8" | "double precision" => oid::FLOAT8,
        "numeric" | "decimal" | "dec" => oid::NUMERIC,
        "timestamptz" => oid::TIMESTAMPTZ,
        "timetz" => oid::TIMETZ,
        "date" => oid::DATE,
        "uuid" => oid::UUID,
        "bytea" => oid::BYTEA,
        "json" => oid::JSON,
        "jsonb" => oid::JSONB,
        "interval" => oid::INTERVAL,
        "name" => oid::NAME,
        "money" => oid::MONEY,
        "inet" => oid::INET,
        "cidr" => oid::CIDR,
        "macaddr" => oid::MACADDR,
        "macaddr8" => oid::MACADDR8,
        _ => return None,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_lines)]
mod tests {
    use super::*;

    const T: &str = "probe_types";

    fn probe_columns() -> ColumnTypes {
        let mut columns = ColumnTypes::default();
        // `CREATE TABLE "Users" (id BIGINT, "userName" TEXT, "createdAt"
        // TIMESTAMP)`: the catalog keeps the names' case.
        columns.add_table(
            "Users",
            [
                ("id".to_string(), oid::INT8),
                ("userName".to_string(), oid::TEXT),
                ("createdAt".to_string(), oid::TIMESTAMP),
            ],
        );
        columns.add_table(
            T,
            [
                ("id", oid::INT4),
                ("big", oid::INT8),
                ("fl", oid::FLOAT8),
                ("flag", oid::BOOL),
                ("name", oid::TEXT),
                ("ts", oid::TIMESTAMP),
                ("u", oid::UUID),
                ("data", oid::BYTEA),
            ]
            .into_iter()
            .map(|(name, oid)| (name.to_string(), oid)),
        );
        columns
    }

    /// The OIDs PostgreSQL 19.0 reports for a statement with no declared
    /// types (recorded with `scripts/pgwire_drivers/pgwire_probe.py`), or
    /// the SQLSTATE of its refusal.
    fn infer(sql: &str) -> Result<Vec<i32>, String> {
        let plan = plan(sql).unwrap_or_else(|| panic!("`{sql}` does not parse"));
        resolve(&plan, &[], &probe_columns()).map_err(|error| error.message())
    }

    fn oids(sql: &str) -> Vec<i32> {
        infer(sql).unwrap_or_else(|message| panic!("`{sql}` was refused: {message}"))
    }

    fn refused(sql: &str) -> String {
        match infer(sql) {
            Ok(oids) => panic!("`{sql}` inferred {oids:?}"),
            Err(message) => message,
        }
    }

    fn check(cases: &[(&str, &[i32])]) {
        for (sql, expected) in cases {
            assert_eq!(&oids(sql), expected, "{sql}");
        }
    }

    /// An integer literal is int4 when it fits, int8 when it fits that, and
    /// numeric otherwise; a negative literal is typed by its negated value
    /// (PostgreSQL 19.0, `make_const` and the grammar's `doNegate`).
    #[test]
    fn an_integer_literal_is_as_wide_as_its_value() {
        check(&[
            ("SELECT $1 + 2147483647", &[23]),
            ("SELECT $1 + 2147483648", &[20]),
            ("SELECT $1 + 5000000000", &[20]),
            ("SELECT $1 + 99999999999999999999", &[1700]),
            ("SELECT $1 = -2147483648", &[23]),
            ("SELECT $1 + -5000000000", &[20]),
            ("SELECT $1 IN (1, 5000000000)", &[20]),
        ]);
    }

    #[test]
    fn a_cast_and_a_bare_target_entry() {
        check(&[
            ("SELECT $1", &[25]),
            ("SELECT $1, $2", &[25, 25]),
            ("SELECT $1, $1", &[25]),
            ("SELECT $1::int4", &[23]),
            ("SELECT $1::int", &[23]),
            ("SELECT $1::integer", &[23]),
            ("SELECT $1::int2", &[21]),
            ("SELECT $1::smallint", &[21]),
            ("SELECT $1::bigint", &[20]),
            ("SELECT $1::float4", &[700]),
            ("SELECT $1::real", &[700]),
            ("SELECT $1::float8", &[701]),
            ("SELECT $1::double precision", &[701]),
            ("SELECT $1::numeric", &[1700]),
            ("SELECT $1::decimal", &[1700]),
            ("SELECT $1::boolean", &[16]),
            ("SELECT $1::text", &[25]),
            ("SELECT $1::varchar", &[1043]),
            ("SELECT $1::varchar(10)", &[1043]),
            ("SELECT $1::char", &[1042]),
            ("SELECT $1::timestamp", &[1114]),
            ("SELECT $1::timestamptz", &[1184]),
            ("SELECT $1::date", &[1082]),
            ("SELECT $1::time", &[1083]),
            ("SELECT $1::uuid", &[2950]),
            ("SELECT $1::bytea", &[17]),
            ("SELECT $1::json", &[114]),
            ("SELECT $1::jsonb", &[3802]),
            ("SELECT CAST($1 AS integer)", &[23]),
            ("SELECT CAST($1 AS varchar(5))", &[1043]),
            ("SELECT ($1)", &[25]),
            ("SELECT (($1))", &[25]),
            ("SELECT $1::int4::text", &[23]),
            ("SELECT CAST($1 AS text)::int4", &[25]),
            ("SELECT -$1::int4", &[23]),
        ]);
    }

    #[test]
    fn the_first_determination_wins_and_later_references_inherit_it() {
        check(&[
            ("SELECT $1::int4, $1::integer", &[23]),
            ("SELECT $1::int4, $1::text", &[23]),
            ("SELECT $1::int4, $1::int8", &[23]),
            ("SELECT $1::int4, $1", &[23]),
            ("SELECT $1 + 1, $1", &[23]),
            ("SELECT $1::int4, $1 + 1", &[23]),
            ("SELECT $1, $2::int4, $1", &[25, 23]),
        ]);
        for sql in [
            "SELECT $1, $1::int4",
            "SELECT $1, $1 + 1",
            "SELECT ($1), $1::int4",
            "SELECT $1::int4, $2, $2::int8",
        ] {
            assert!(
                refused(sql).starts_with("inconsistent types deduced for parameter $"),
                "{sql}"
            );
        }
        // PostgreSQL 19.0 names the parameter in the message and the two
        // types, the first determination first, in the DETAIL.
        assert_eq!(
            refused("SELECT $1, $1::int4"),
            "inconsistent types deduced for parameter $1"
        );
        let error = |sql: &str| resolve(&plan(sql).unwrap(), &[], &probe_columns()).expect_err(sql);
        assert_eq!(
            error("SELECT $1, $1::int4").detail().as_deref(),
            Some("integer versus text")
        );
        assert_eq!(
            error("SELECT $1 WHERE $1").detail().as_deref(),
            Some("boolean versus text")
        );
        // The 42725 refusals carry PostgreSQL's DETAIL and HINT.
        let not_unique = error("SELECT $1 + $2");
        assert_eq!(
            not_unique.detail().as_deref(),
            Some("Could not choose a best candidate operator.")
        );
        assert_eq!(
            not_unique.hint(),
            Some("You might need to add explicit type casts.")
        );
        assert_eq!(
            error("SELECT sum($1)").detail().as_deref(),
            Some("Could not choose a best candidate function.")
        );
        assert_eq!(error("SELECT $1 IS NULL").detail(), None);
    }

    /// The ParameterDescription is never shorter than the highest `$N` the
    /// text names: a slot the walk never reaches (a construct it does not
    /// model) is refused (42P18), never left out of the description.
    #[test]
    fn a_slot_the_walk_never_reaches_is_refused() {
        let mut plan = plan("SELECT $1::int4").expect("parses");
        plan.highest = 3;
        assert_eq!(
            resolve(&plan, &[], &probe_columns()),
            Err(InferenceError::Indeterminate { parameter: 2 })
        );
    }

    /// A name resolves as the server resolves it against the names the
    /// catalog stores in the case they were created with: quoted exactly,
    /// unquoted by its lowercase spelling or else the one column equal to it
    /// ignoring case. `public.` names the same table.
    #[test]
    fn a_column_is_found_by_the_case_the_catalog_stores() {
        // `"Users"` as `probe_columns` records it, and a table created
        // unquoted, whose names the catalog keeps as written.
        let mut columns = probe_columns();
        columns.add_table(
            "mixt",
            [
                ("Id".to_string(), oid::INT4),
                ("Ab".to_string(), oid::TEXT),
                ("AB".to_string(), oid::INT8),
            ],
        );
        let infer = |sql: &str| {
            let plan = plan(sql).unwrap_or_else(|| panic!("`{sql}` parses"));
            resolve(&plan, &[], &columns).map_err(|error| error.sqlstate())
        };
        for (sql, expected) in [
            (
                r#"INSERT INTO "Users" (id, "userName") VALUES ($1, $2)"#,
                vec![oid::INT8, oid::TEXT],
            ),
            (
                r#"SELECT id FROM "Users" WHERE "userName" = $1"#,
                vec![oid::TEXT],
            ),
            (
                r#"UPDATE "Users" SET "userName" = $1 WHERE id = $2"#,
                vec![oid::TEXT, oid::INT8],
            ),
            (
                r#"SELECT u.id FROM "Users" u WHERE u."createdAt" < $1"#,
                vec![oid::TIMESTAMP],
            ),
            (
                r#"SELECT "Users".id FROM public."Users" WHERE "Users".id = $1"#,
                vec![oid::INT8],
            ),
            ("SELECT 1 FROM MixT WHERE id = $1", vec![oid::INT4]),
            ("SELECT 1 FROM public.mixt WHERE ID = $1", vec![oid::INT4]),
            (r#"SELECT 1 FROM mixt WHERE "Ab" = $1"#, vec![oid::TEXT]),
        ] {
            assert_eq!(infer(sql), Ok(expected), "{sql}");
        }
        for sql in [
            // PostgreSQL folds `username` to a name no column has.
            r#"SELECT id FROM "Users" WHERE "username" = $1"#,
            r#"SELECT 1 FROM mixt WHERE "id" = $1"#,
            // Two columns equal `ab` ignoring case: neither is chosen.
            "SELECT 1 FROM mixt WHERE ab = $1",
        ] {
            assert_eq!(infer(sql), Err("42P18"), "{sql}");
        }
    }

    /// A pgvector distance is read (the generic dialect cannot, the
    /// PostgreSQL one can) and is double precision; its open operand takes the
    /// type of the vector column, which the server describes and binds as
    /// text. Two open operands name no operator.
    #[test]
    fn a_pgvector_distance_types_its_operands_and_is_double_precision() {
        let mut columns = ColumnTypes::default();
        columns.add_table(
            "vecs",
            [
                ("id".to_string(), oid::TEXT),
                ("embedding".to_string(), oid::TEXT),
                ("score".to_string(), oid::INT4),
            ],
        );
        let infer = |sql: &str| {
            let plan = plan(sql).unwrap_or_else(|| panic!("`{sql}` parses"));
            resolve(&plan, &[], &columns)
        };
        for (sql, expected) in [
            (
                "SELECT id FROM vecs ORDER BY embedding <-> $1 LIMIT $2",
                vec![oid::TEXT, oid::INT8],
            ),
            (
                "SELECT id FROM vecs ORDER BY embedding <=> $1 LIMIT $2",
                vec![oid::TEXT, oid::INT8],
            ),
            (
                "SELECT id FROM vecs ORDER BY $1 <#> embedding",
                vec![oid::TEXT],
            ),
            (
                "SELECT id FROM vecs WHERE embedding <-> $1 < $2",
                vec![oid::TEXT, oid::FLOAT8],
            ),
            (
                "SELECT id FROM vecs WHERE score = $2 ORDER BY embedding <-> $1",
                vec![oid::TEXT, oid::INT4],
            ),
            ("SELECT embedding <~> $1 FROM vecs", vec![oid::TEXT]),
        ] {
            assert_eq!(infer(sql), Ok(expected), "{sql}");
        }
        assert!(infer("SELECT $1 <-> $2").is_err());
        assert_eq!(
            row_count_parameters("SELECT id FROM vecs ORDER BY embedding <-> $1 LIMIT $2"),
            [2]
        );
    }

    /// A statement with an open parameter that no dialect reads is refused
    /// as PostgreSQL refuses a statement it cannot parse (42601), never typed;
    /// one whose every slot the client declared keeps the declared OIDs.
    #[test]
    fn an_unreadable_statement_with_an_open_parameter_is_a_syntax_error() {
        let sql = "INSERT INTO t (id, label) VALUES ($1";
        assert!(plan(sql).is_none());
        let error = without_plan(sql, &[]).expect_err(sql);
        assert_eq!(error.sqlstate(), "42601");
        assert!(
            error.message().starts_with("syntax error: "),
            "{}",
            error.message()
        );
        assert_eq!(without_plan(sql, &[oid::INT8]), Ok(vec![oid::INT8]));
        assert_eq!(
            without_plan(sql, &[0]).map_err(|e| e.sqlstate()),
            Err("42601")
        );
    }

    /// A parameter used only as a row count (LIMIT, OFFSET, FETCH FIRST,
    /// through a unary plus or parentheses) is one whose double precision
    /// value Bind rounds; one used anywhere else is not.
    #[test]
    fn row_count_parameters_are_the_ones_used_only_as_a_row_count() {
        assert_eq!(row_count_parameters("SELECT 1 LIMIT +$1"), [1]);
        assert_eq!(
            row_count_parameters("SELECT 1 LIMIT $1 OFFSET ($2)"),
            [1, 2]
        );
        assert_eq!(
            row_count_parameters("SELECT 1 FETCH FIRST $1 ROWS ONLY"),
            [1]
        );
        assert_eq!(
            row_count_parameters("SELECT * FROM (SELECT 1 LIMIT $2) s WHERE $1"),
            [2]
        );
        assert!(row_count_parameters("SELECT $1 LIMIT $1").is_empty());
        assert!(row_count_parameters("SELECT 1 LIMIT $1 + 1").is_empty());
        assert!(row_count_parameters("SELECT 1 LIMIT").is_empty());
    }

    /// Every use of a parameter as a row count is one entry: its number, the
    /// token of that use (two uses of one parameter are two entries) and the
    /// clause it is in (`OFFSET`, or a `LIMIT` / `FETCH FIRST`).
    #[test]
    fn row_count_uses_name_each_use_and_its_clause() {
        fn uses(query: &str) -> Vec<(usize, String, bool)> {
            let tokens: Vec<_> = sqlparser::tokenizer::Tokenizer::new(&GenericDialect {}, query)
                .tokenize_with_location()
                .unwrap()
                .into_iter()
                .collect();
            super::row_count_uses(query)
                .into_iter()
                .map(|used| {
                    let at = tokens
                        .iter()
                        .position(|tok| tok.span.start == used.location)
                        .unwrap_or_else(|| panic!("{query}: {used:?}"));
                    let before = tokens[..at]
                        .iter()
                        .rev()
                        .find(|tok| {
                            !matches!(tok.token, sqlparser::tokenizer::Token::Whitespace(_))
                        })
                        .map(|tok| tok.token.to_string())
                        .unwrap_or_default();
                    (used.parameter, before, used.offset)
                })
                .collect()
        }
        assert_eq!(uses("SELECT 1 LIMIT $1"), [(1, "LIMIT".into(), false)]);
        assert_eq!(uses("SELECT 1 LIMIT +$1"), [(1, "+".into(), false)]);
        assert_eq!(uses("SELECT 1 LIMIT ($1)"), [(1, "(".into(), false)]);
        assert_eq!(uses("SELECT 1 OFFSET $1"), [(1, "OFFSET".into(), true)]);
        assert_eq!(
            uses("SELECT 1 LIMIT $1 OFFSET ($2)"),
            [(1, "LIMIT".into(), false), (2, "(".into(), true)]
        );
        assert_eq!(
            uses("SELECT 1 FETCH FIRST $1 ROWS ONLY"),
            [(1, "FIRST".into(), false)]
        );
        // The same parameter as both counts: two uses, and the one in the
        // WHERE is none.
        assert_eq!(
            uses("SELECT 1 WHERE $1 > 0 LIMIT $1 OFFSET $1"),
            [(1, "LIMIT".into(), false), (1, "OFFSET".into(), true)]
        );
        assert!(uses("SELECT $1").is_empty());
        assert!(uses("SELECT 1 LIMIT $1 + 1").is_empty());
    }

    /// The parameters whose placeholder tokens start at one of `sites`, in
    /// text order.
    fn parameters_at(query: &str, sites: &[sqlparser::tokenizer::Location]) -> Vec<usize> {
        let mut params = Vec::new();
        for tok in sqlparser::tokenizer::Tokenizer::new(&GenericDialect {}, query)
            .tokenize_with_location()
            .unwrap()
        {
            if sites.contains(&tok.span.start) {
                params.push(super::parameter_number(&tok.token.to_string()).unwrap());
            }
        }
        params
    }

    /// A text-typed parameter's predicate-operand sites: every placeholder
    /// under a SELECT's, an UPDATE's or a DELETE's WHERE — compared, listed,
    /// bounded, a LIKE pattern, under arithmetic, and on request under a cast
    /// the client wrote — and under the SET and WHERE of an `ON CONFLICT DO
    /// UPDATE`; but no array of an ANY, and none in a projection, an UPDATE's
    /// assignment or an INSERT's values.
    #[test]
    fn predicate_operands_are_the_where_placeholders_outside_a_written_cast() {
        let operands =
            |query: &str| parameters_at(query, &super::predicate_operand_locations(query, false));
        let in_casts =
            |query: &str| parameters_at(query, &super::predicate_operand_locations(query, true));
        assert_eq!(
            in_casts("SELECT 1 WHERE t = $1::text AND i = -$2::int"),
            [1, 2]
        );
        assert_eq!(
            in_casts("SELECT $1::int FROM t WHERE i = ANY($2) OR i = ANY($3::int[])"),
            Vec::<usize>::new()
        );
        assert_eq!(operands("SELECT 1 WHERE i = $1"), [1]);
        assert_eq!(operands("SELECT 1 WHERE i = $1 AND t LIKE $2"), [1, 2]);
        assert_eq!(
            operands("SELECT 1 WHERE i IN ($1, $2) OR t BETWEEN $3 AND $4"),
            [1, 2, 3, 4]
        );
        assert_eq!(operands("SELECT 1 WHERE i = $1 + 1"), [1]);
        assert_eq!(operands("SELECT 1 WHERE t = $1::text"), Vec::<usize>::new());
        assert_eq!(
            operands("SELECT 1 WHERE t = CAST($1 AS text)"),
            Vec::<usize>::new()
        );
        assert_eq!(operands("SELECT $1 FROM t WHERE i = $2"), [2]);
        assert_eq!(operands("SELECT $1 FROM t"), Vec::<usize>::new());
        assert_eq!(operands("UPDATE t SET t = $1 WHERE id = $2"), [2]);
        assert_eq!(operands("UPDATE t SET t = $1"), Vec::<usize>::new());
        assert_eq!(operands("DELETE FROM t WHERE id = $1"), [1]);
        assert_eq!(operands("DELETE FROM t"), Vec::<usize>::new());
        assert_eq!(
            operands(
                "INSERT INTO t (id, t) VALUES ($1, $2) ON CONFLICT (id) DO UPDATE SET t = $3 WHERE t = $4"
            ),
            [3, 4]
        );
        assert!(super::updates_on_conflict(
            "INSERT INTO t (id) VALUES ($1) ON CONFLICT (id) DO UPDATE SET t = $2"
        ));
        for query in [
            "INSERT INTO t (id) VALUES ($1) ON CONFLICT (id) DO NOTHING",
            "INSERT INTO conflicts (id) VALUES ($1)",
            "SELECT 1 FROM conflicts WHERE id = $1",
        ] {
            assert!(!super::updates_on_conflict(query), "{query}");
        }
        assert_eq!(
            operands("SELECT 1 FROM a UNION ALL SELECT 2 FROM b WHERE b.i = $1"),
            [1]
        );
        assert_eq!(
            operands("WITH c AS (SELECT 1 FROM b WHERE b.i = $1) SELECT 2 FROM c WHERE c.i = $2"),
            [1, 2]
        );
    }

    /// A parameter under a unary sign, an arithmetic operator or a cast —
    /// through parentheses, in a SELECT, an UPDATE, a DELETE or an INSERT — is
    /// one whose declared width decides the answer; a comparison operand, a
    /// function argument, a row count, an inserted cell and a `CASE` branch's
    /// bare value are not.
    #[test]
    fn width_sensitive_parameters_are_under_an_operator_or_a_cast() {
        fn width_sensitive_parameters(query: &str) -> Vec<usize> {
            let mut params = parameters_at(query, &super::width_sensitive_locations(query));
            params.sort_unstable();
            params.dedup();
            params
        }
        assert_eq!(
            super::width_sensitive_locations("SELECT $1 + $1 LIMIT +$1").len(),
            2
        );
        assert_eq!(width_sensitive_parameters("SELECT 1 WHERE i = $1 + 1"), [1]);
        assert_eq!(width_sensitive_parameters("SELECT 1 WHERE i = - $1"), [1]);
        assert_eq!(
            width_sensitive_parameters("SELECT 1 WHERE i = $1::bigint + 1"),
            [1]
        );
        assert_eq!(
            width_sensitive_parameters("SELECT 1 WHERE i = CAST($1 AS smallint)"),
            [1]
        );
        assert_eq!(
            width_sensitive_parameters("UPDATE t SET a = 1 WHERE i = ($1 + 1) - 1"),
            [1]
        );
        assert_eq!(
            width_sensitive_parameters("DELETE FROM t WHERE i BETWEEN $1 - 1 AND $1 + 1"),
            [1]
        );
        assert_eq!(
            width_sensitive_parameters("SELECT 1 WHERE a = $1 * $2 AND b = 2"),
            [1, 2]
        );
        assert_eq!(
            width_sensitive_parameters("INSERT INTO t (a) VALUES ($1 << 2)"),
            [1]
        );
        for sql in [
            "SELECT 1 WHERE i = $1",
            "SELECT 1 WHERE i = $1 AND j = $2",
            "SELECT 1 WHERE i IN ($1, $2)",
            "SELECT 1 LIMIT $1 OFFSET $2",
            "SELECT abs($1), coalesce($1, 0)",
            "SELECT CASE WHEN i = 1 THEN $1 ELSE 0 END",
            "INSERT INTO t (a, b) VALUES ($1, $2), (3, $3)",
            "UPDATE t SET a = $1 WHERE i = 2",
            "SELECT 1",
            "not sql",
        ] {
            assert!(width_sensitive_parameters(sql).is_empty(), "{sql}");
        }
    }

    #[test]
    fn operators_take_the_known_operand() {
        check(&[
            ("SELECT 1 + $1", &[23]),
            ("SELECT $1 + 1", &[23]),
            ("SELECT $1 - 1", &[23]),
            ("SELECT $1 * 2", &[23]),
            ("SELECT $1 / 2", &[23]),
            ("SELECT $1 % 2", &[23]),
            ("SELECT $1 + 1.5", &[1700]),
            ("SELECT $1 + 1.0", &[1700]),
            ("SELECT $1 + 1e0", &[1700]),
            ("SELECT $1 + 1::bigint", &[20]),
            ("SELECT $1 + 1::int2", &[21]),
            ("SELECT $1 = 1", &[23]),
            ("SELECT $1 = 'x'", &[25]),
            ("SELECT $1 = true", &[16]),
            ("SELECT $1 = 1.5", &[1700]),
            ("SELECT $1 = 1::bigint", &[20]),
            ("SELECT 1 = $1", &[23]),
            ("SELECT $1 = $2", &[25, 25]),
            ("SELECT $1 < $2", &[25, 25]),
            ("SELECT $1 <= $2", &[25, 25]),
            ("SELECT $1 <> $2", &[25, 25]),
            ("SELECT $1 <> 2", &[23]),
            ("SELECT $1 != 2", &[23]),
            ("SELECT $1 < 5", &[23]),
            ("SELECT $1 > 'a'", &[25]),
            ("SELECT $1 = now()", &[1184]),
            ("SELECT $1 = current_date", &[1082]),
            ("SELECT $1 + interval '1 day'", &[1186]),
            ("SELECT $1 = '1'::interval", &[1186]),
            ("SELECT $1 = 'x'::varchar", &[25]),
            ("SELECT $1 = 'x'::bpchar", &[1042]),
            ("SELECT $1 = '1'::jsonb", &[3802]),
            ("SELECT $1 = '1'::bytea", &[17]),
            ("SELECT $1 + $2::int4", &[23, 23]),
            ("SELECT $1::int4 + $2", &[23, 23]),
            ("SELECT $1::int4 + $2::int4", &[23, 23]),
            ("SELECT $1 = $2::int4", &[23, 23]),
            ("SELECT $1::int4 = $2", &[23, 23]),
            ("SELECT $1 AND true", &[16]),
            ("SELECT $1 OR false", &[16]),
            ("SELECT NOT $1", &[16]),
            ("SELECT $1 IS TRUE", &[16]),
            ("SELECT $1 IS DISTINCT FROM 1", &[23]),
            ("SELECT $1 IS NOT DISTINCT FROM 1", &[23]),
            ("SELECT $1 LIKE 'a%'", &[25]),
            ("SELECT $1 ILIKE $2", &[25, 25]),
            ("SELECT $1 NOT LIKE 'a%'", &[25]),
            ("SELECT $1 SIMILAR TO 'a%'", &[25]),
            ("SELECT $1 IN (1, 2)", &[23]),
            ("SELECT $1 IN (1, 2.5)", &[1700]),
            ("SELECT $1 IN (1, 2.5, 3::float8)", &[701]),
            ("SELECT $1 IN (1, 2::int8)", &[20]),
            ("SELECT $1 IN ($2)", &[25, 25]),
            ("SELECT $1 IN ('a', 'b')", &[25]),
            ("SELECT $1 NOT IN (1, 2)", &[23]),
            ("SELECT $1 BETWEEN 1 AND 10", &[23]),
            ("SELECT $1 BETWEEN 'a' AND 'b'", &[25]),
            ("SELECT $1 NOT BETWEEN 1 AND 10", &[23]),
            ("SELECT $1 || 'x'", &[25]),
            ("SELECT $1 || 1", &[25]),
            ("SELECT $1 || $2", &[25, 25]),
            ("SELECT abs($1) + 1", &[701]),
            ("SELECT round($1)", &[701]),
            ("SELECT floor($1)", &[701]),
            ("SELECT lower($1)", &[25]),
            ("SELECT upper($1)", &[25]),
            ("SELECT trim($1)", &[25]),
            ("SELECT length($1)", &[25]),
            ("SELECT char_length($1)", &[25]),
            ("SELECT substring($1, 1, 2)", &[25]),
            ("SELECT coalesce($1, 1)", &[23]),
            ("SELECT coalesce($1, $2)", &[25, 25]),
            ("SELECT coalesce($1, 'x')", &[25]),
            ("SELECT coalesce($1, 'x'::varchar)", &[1043]),
            ("SELECT coalesce($1, 2::int8)", &[20]),
            ("SELECT coalesce($1, 1, 2.5)", &[1700]),
            ("SELECT greatest($1, 2)", &[23]),
            ("SELECT $1::date + 1", &[1082]),
            ("SELECT $1 = ANY (ARRAY[1, 2])", &[23]),
            ("SELECT ARRAY[$1]", &[25]),
            ("SELECT $1::bytea || $2::bytea", &[17, 17]),
        ]);
    }

    /// PostgreSQL resolves a unary `+` on an unknown operand as an operator
    /// and picks the numeric category's preferred type (PostgreSQL 19.0:
    /// `SELECT +$1` is 701); a typed operand keeps its type.
    #[test]
    fn a_unary_plus_types_an_open_operand_as_double_precision() {
        check(&[
            ("SELECT +$1", &[701]),
            ("SELECT 1 LIMIT +$1", &[701]),
            ("SELECT 1 OFFSET +$1", &[701]),
            ("SELECT +$1 + 1", &[701]),
            ("SELECT 1 ORDER BY +$1", &[701]),
            ("SELECT +$1::int4", &[23]),
            ("SELECT -(+$1::int4)", &[23]),
            ("SELECT +(+($1::int4))", &[23]),
            ("SELECT +(-$1::int4)", &[23]),
            ("SELECT 1 LIMIT - $1::int4", &[23]),
            ("SELECT $1::int4, +$1", &[23]),
            ("SELECT id FROM probe_types WHERE id = +$1", &[701]),
        ]);
        assert_eq!(
            refused("SELECT 1 LIMIT -$1"),
            "operator is not unique: - unknown"
        );
    }

    #[test]
    fn two_unknown_arithmetic_operands_have_no_unique_operator() {
        for (sql, operator) in [
            ("SELECT $1 + $2", "unknown + unknown"),
            ("SELECT $1 - $2", "unknown - unknown"),
            ("SELECT $1 + '1'", "unknown + unknown"),
            ("SELECT $1 + $2, $1::int4", "unknown + unknown"),
            ("SELECT - $1", "- unknown"),
            ("SELECT $1 & $2", "unknown & unknown"),
        ] {
            assert_eq!(
                refused(sql),
                format!("operator is not unique: {operator}"),
                "{sql}"
            );
        }
    }

    #[test]
    fn clauses_that_name_a_type() {
        check(&[
            ("SELECT 1 WHERE $1", &[16]),
            ("SELECT 1 WHERE $1 = 1", &[23]),
            ("SELECT 1 WHERE $1 IS TRUE", &[16]),
            ("SELECT 1 WHERE $1::int = 1", &[23]),
            ("SELECT 1 ORDER BY $1", &[25]),
            ("SELECT 1 LIMIT $1", &[20]),
            ("SELECT 1 OFFSET $1", &[20]),
            ("SELECT 1 LIMIT $1::int", &[23]),
            ("SELECT 1 LIMIT $1 OFFSET $1", &[20]),
            ("VALUES ($1)", &[25]),
            ("VALUES (1), ($1)", &[23]),
            ("VALUES ('a'), ($1)", &[25]),
            ("VALUES ($1, $2)", &[25, 25]),
            ("SELECT CASE WHEN $1 THEN 1 ELSE 2 END", &[16]),
            ("SELECT CASE WHEN true THEN $1 ELSE 2 END", &[23]),
            ("SELECT CASE WHEN true THEN $1 ELSE 'x' END", &[25]),
            ("SELECT CASE WHEN true THEN 2 ELSE $1 END", &[23]),
            ("SELECT CASE WHEN true THEN $1 ELSE 2.5 END", &[1700]),
            ("SELECT $1 UNION SELECT 1", &[23]),
            ("SELECT 1 UNION SELECT $1", &[23]),
            ("SELECT $1 UNION SELECT $2", &[25, 25]),
            ("SELECT $1 UNION ALL SELECT $2", &[25, 25]),
            ("SELECT $1 AT TIME ZONE 'UTC'", &[1184]),
            ("SELECT 1 FROM probe_types WHERE $1", &[16]),
            ("SELECT 1 FROM probe_types HAVING $1", &[16]),
        ]);
    }

    /// `EXPLAIN` analyzes the statement it explains: its parameters are typed
    /// as in that statement (PostgreSQL 19.0).
    #[test]
    fn a_statement_inside_explain_types_its_parameters() {
        check(&[
            ("EXPLAIN SELECT $1::int4", &[23]),
            ("EXPLAIN SELECT id FROM probe_types WHERE id = $1", &[23]),
            ("EXPLAIN SELECT 1", &[]),
            (
                "EXPLAIN ANALYZE UPDATE probe_types SET big = $1 WHERE id = $2",
                &[20, 23],
            ),
        ]);
        assert_eq!(
            refused("EXPLAIN SELECT $1 + $2"),
            "operator is not unique: unknown + unknown"
        );
    }

    #[test]
    fn a_parameter_nothing_types_is_refused_as_postgresql_refuses_it() {
        for sql in ["SELECT $1 IS NULL", "SELECT $1 IS NOT NULL"] {
            assert_eq!(
                refused(sql),
                "could not determine data type of parameter $1",
                "{sql}"
            );
        }
        // A slot the statement never referenced is refused the same way.
        assert_eq!(
            refused("SELECT $2"),
            "could not determine data type of parameter $1"
        );
        assert_eq!(
            refused("SELECT $1, $3"),
            "could not determine data type of parameter $2"
        );
    }

    #[test]
    fn columns_type_the_parameters_they_are_compared_with() {
        let cases: Vec<(String, Vec<i32>)> = [
            ("SELECT id FROM {T} WHERE id = $1", vec![23]),
            ("SELECT id FROM {T} WHERE id = $1::int4", vec![23]),
            ("SELECT id FROM {T} WHERE id = $1::bigint", vec![20]),
            ("SELECT id FROM {T} WHERE big = $1", vec![20]),
            ("SELECT id FROM {T} WHERE fl = $1", vec![701]),
            ("SELECT id FROM {T} WHERE flag = $1", vec![16]),
            ("SELECT id FROM {T} WHERE name = $1", vec![25]),
            ("SELECT id FROM {T} WHERE ts = $1", vec![1114]),
            ("SELECT id FROM {T} WHERE u = $1", vec![2950]),
            ("SELECT id FROM {T} WHERE data = $1", vec![17]),
            ("SELECT id FROM {T} WHERE ID = $1", vec![23]),
            ("SELECT id FROM {T} WHERE id > $1 ORDER BY id", vec![23]),
            ("SELECT id FROM {T} WHERE id > $1::bigint ORDER BY id", vec![20]),
            ("SELECT id FROM {T} WHERE $1 = id", vec![23]),
            ("SELECT id FROM {T} WHERE id + 1 = $1", vec![23]),
            ("SELECT id FROM {T} WHERE id = $1 + 1", vec![23]),
            ("SELECT id FROM {T} WHERE id = $1 AND big = $2", vec![23, 20]),
            ("SELECT id FROM {T} WHERE name = $1 AND id > $2", vec![25, 23]),
            ("SELECT id FROM {T} WHERE id IN ($1, $2)", vec![23, 23]),
            ("SELECT id FROM {T} WHERE id BETWEEN $1 AND $2", vec![23, 23]),
            ("SELECT id FROM {T} WHERE name LIKE $1", vec![25]),
            ("SELECT id FROM {T} WHERE ts < $1", vec![1114]),
            ("SELECT a.id FROM {T} a WHERE a.id = $1", vec![23]),
            (
                "SELECT a.id FROM {T} a JOIN {T} b ON a.id = b.id WHERE a.id = $1 AND b.big = $2",
                vec![23, 20],
            ),
            ("SELECT id FROM {T} WHERE id = $1 LIMIT $2", vec![23, 20]),
            ("SELECT id FROM {T} WHERE id = $1 LIMIT $1 OFFSET $1", vec![23]),
            ("SELECT id FROM {T} WHERE big = $1 + 1", vec![23]),
            ("SELECT id FROM {T} WHERE big = $1 + 1::bigint", vec![20]),
            ("SELECT id FROM {T} WHERE id = $1 AND $1::bigint = 1", vec![23]),
            ("SELECT $1 + 1 FROM {T} WHERE id = $1", vec![23]),
            ("SELECT 1 FROM {T} WHERE id = $1 ORDER BY $1", vec![23]),
            ("SELECT 1 FROM {T} WHERE id = $1 GROUP BY $1", vec![23]),
            ("SELECT DISTINCT $1 FROM {T}", vec![25]),
            ("SELECT count(*) FROM {T} GROUP BY $1", vec![25]),
            ("SELECT id FROM {T} GROUP BY id HAVING $1", vec![16]),
            ("SELECT $1 FROM {T} WHERE name = $1", vec![25]),
            ("SELECT CASE id WHEN $1 THEN 1 ELSE 2 END FROM {T}", vec![23]),
            ("SELECT EXISTS (SELECT 1 FROM {T} WHERE ts > $1)", vec![1114]),
            ("SELECT (SELECT big FROM {T} WHERE id = $1)", vec![23]),
            (
                "SELECT 1 FROM {T} WHERE id = $1 AND id IN (SELECT id FROM {T} WHERE big = $2)",
                vec![23, 20],
            ),
            (
                "WITH x AS (SELECT id FROM {T} WHERE id = $1) SELECT * FROM x WHERE x.id = $2",
                vec![23, 23],
            ),
            ("WITH x AS (SELECT $1) SELECT * FROM x", vec![25]),
            ("UPDATE {T} SET big = $1 WHERE big = $2", vec![20, 20]),
            ("UPDATE {T} SET name = $1, big = $2 WHERE id = $3", vec![25, 20, 23]),
            ("UPDATE {T} SET name = $1 WHERE id = $2 RETURNING id", vec![25, 23]),
            ("UPDATE {T} SET big = $1 WHERE id = $1", vec![23]),
            ("DELETE FROM {T} WHERE id = $1", vec![23]),
            ("DELETE FROM {T} WHERE big = $1 AND ts < $2", vec![20, 1114]),
            ("DELETE FROM {T} WHERE id = $1 RETURNING id", vec![23]),
            ("INSERT INTO {T} (id, name) VALUES ($1, $2)", vec![23, 25]),
            ("INSERT INTO {T} (big, id) VALUES ($1, $2)", vec![20, 23]),
            ("INSERT INTO {T} (id, name) VALUES ($1::int4, $2)", vec![23, 25]),
            ("INSERT INTO {T} (id) VALUES ($1::bigint)", vec![20]),
            ("INSERT INTO {T} (name) VALUES ($1) RETURNING id", vec![25]),
            ("INSERT INTO {T} (id, name) VALUES ($1, $2) RETURNING id, name", vec![23, 25]),
            (
                "INSERT INTO {T} (id, name) VALUES ($1, $2) ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name",
                vec![23, 25],
            ),
            (
                "INSERT INTO {T} (id, name) VALUES ($1, $2) ON CONFLICT (id) DO UPDATE SET big = $3 WHERE $4 = 1",
                vec![23, 25, 20, 23],
            ),
            ("INSERT INTO {T} (id, name) SELECT $1, $2", vec![23, 25]),
            (
                "INSERT INTO {T} SELECT $1, $2, $3, $4, $5, $6, $7, $8",
                vec![23, 20, 701, 16, 25, 1114, 2950, 17],
            ),
            (
                "INSERT INTO {T} VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                vec![23, 20, 701, 16, 25, 1114, 2950, 17],
            ),
        ]
        .into_iter()
        .map(|(sql, expected)| (sql.replace("{T}", T), expected))
        .collect();
        check(
            &cases
                .iter()
                .map(|(sql, expected)| (sql.as_str(), expected.as_slice()))
                .collect::<Vec<_>>(),
        );
        // The target list is transformed before WHERE.
        assert_eq!(
            refused(&format!("SELECT $1 FROM {T} WHERE id = $1")),
            "inconsistent types deduced for parameter $1"
        );
        assert_eq!(
            refused(&format!("SELECT $1, id FROM {T} WHERE id = $1")),
            "inconsistent types deduced for parameter $1"
        );
    }

    /// A slot left open for a statement that names no parameter is refused
    /// as PostgreSQL refuses it (42P18 on the first open slot), never
    /// reported as OID 0; a typed slot, or none, is left alone.
    #[test]
    fn an_open_slot_no_statement_references_is_refused() {
        use super::unreferenced_open_slot;
        assert_eq!(unreferenced_open_slot(&[]), None);
        assert_eq!(unreferenced_open_slot(&[23]), None);
        assert_eq!(unreferenced_open_slot(&[23, 20]), None);
        assert_eq!(
            unreferenced_open_slot(&[0]),
            Some(InferenceError::Indeterminate { parameter: 1 })
        );
        assert_eq!(
            unreferenced_open_slot(&[23, 0]),
            Some(InferenceError::Indeterminate { parameter: 2 })
        );
        assert_eq!(
            unreferenced_open_slot(&[23, 0]).map(|error| error.message()),
            Some("could not determine data type of parameter $2".to_string())
        );
    }

    /// A column of a table the catalog does not describe has a type in
    /// PostgreSQL that this walk cannot tell: a parameter compared with it
    /// is refused (42P18), never guessed as text. One typed by something
    /// else is still deduced.
    #[test]
    fn a_table_the_catalog_does_not_know_types_nothing() {
        let columns = ColumnTypes::default();
        let analyzed = plan("SELECT id FROM nowhere WHERE id = $1").unwrap();
        assert_eq!(
            resolve(&analyzed, &[], &columns),
            Err(InferenceError::Indeterminate { parameter: 1 })
        );
        assert_eq!(analyzed.tables, ["nowhere"]);
        let analyzed = plan("SELECT id FROM nowhere WHERE id = $1 + 1").unwrap();
        assert_eq!(resolve(&analyzed, &[], &columns), Ok(vec![oid::INT4]));
        let analyzed = plan("SELECT id FROM nowhere WHERE id = $1::int8").unwrap();
        assert_eq!(resolve(&analyzed, &[], &columns), Ok(vec![oid::INT8]));
        // A table function's columns are unknown too.
        let analyzed = plan("SELECT x FROM generate_series(1, 3) AS g(x) WHERE x = $1").unwrap();
        assert_eq!(
            resolve(&analyzed, &[], &probe_columns()),
            Err(InferenceError::Indeterminate { parameter: 1 })
        );
    }

    #[test]
    fn a_declared_type_is_kept_and_the_open_ones_are_deduced() {
        let columns = probe_columns();
        let declared =
            |sql: &str, declared: &[i32]| resolve(&plan(sql).unwrap(), declared, &columns).unwrap();
        assert_eq!(declared("SELECT $1", &[23]), [23]);
        assert_eq!(declared("SELECT $1 + 1", &[20]), [20]);
        assert_eq!(declared("SELECT $1 + 1", &[21]), [21]);
        assert_eq!(
            declared(&format!("SELECT id FROM {T} WHERE id = $1"), &[25]),
            [25]
        );
        assert_eq!(declared("SELECT $1 + $2", &[0, 23]), [23, 23]);
        assert_eq!(declared("SELECT $1 + $2", &[23, 0]), [23, 23]);
        assert_eq!(declared("SELECT $1::int4", &[20]), [20]);
        assert_eq!(declared("SELECT $1::text", &[23]), [23]);
        // Fewer declared OIDs than references: the tail is deduced.
        assert_eq!(
            declared(
                &format!("SELECT id FROM {T} WHERE id = $1 AND big = $2"),
                &[23]
            ),
            [23, 20]
        );
        // A declared type wins even where a cast would have deduced another,
        // and a bare reference of a declared parameter is no inconsistency.
        assert_eq!(declared("SELECT $1::text, $1::int4", &[23]), [23]);
        assert_eq!(declared("SELECT $1, $1::int4", &[23]), [23]);
        // A foreign declared OID is reported as declared, never re-deduced.
        assert_eq!(declared("SELECT $1 + 1", &[1186]), [1186]);
    }

    #[test]
    fn literals_strings_comments_and_quoted_names_do_not_name_a_parameter() {
        for sql in [
            "SELECT '$1'",
            "SELECT 1 -- $1",
            "SELECT /* $1 */ 1",
            "SELECT $$cost $1$$",
            "SELECT E'it\\'s $1'",
            "SELECT 1 AS \"$1\"",
        ] {
            let plan = plan(sql).unwrap_or_else(|| panic!("`{sql}` does not parse"));
            assert!(
                resolve(&plan, &[], &ColumnTypes::default()).is_ok(),
                "{sql}"
            );
        }
        assert_eq!(
            plan("INSERT INTO t VALUES ($1, '$2')").unwrap().tables,
            ["t"]
        );
        assert_eq!(
            plan("SELECT a.id FROM schema.t a WHERE a.id = $1")
                .unwrap()
                .tables,
            ["schema.t"]
        );
    }

    #[test]
    fn a_statement_the_parser_does_not_accept_has_no_plan() {
        assert!(plan("SELECT").is_none());
        assert!(plan("SELECT 1; SELECT 2").is_none());
    }

    /// The answer the server gives a Parse with no declared types, written as
    /// the corpus writes PostgreSQL's: the OIDs comma-separated (`-` for
    /// none), or `E:<SQLSTATE>` for a refusal.
    fn corpus_answer(sql: &str) -> String {
        let result = match plan(sql) {
            Some(plan) => resolve(&plan, &[], &probe_columns()),
            None => without_plan(sql, &[]),
        };
        match result {
            Ok(oids) if oids.is_empty() => "-".to_string(),
            Ok(oids) => oids
                .iter()
                .map(i32::to_string)
                .collect::<Vec<_>>()
                .join(","),
            Err(error) => format!("E:{}", error.sqlstate()),
        }
    }

    /// The corpus files, each with its case count and its known-limit count:
    /// both are pinned, so a dropped case, a new limit or a promoted one fails
    /// until the counts (and the files' headers) are updated on purpose. The
    /// limit count only falls: a case that starts to match is promoted to
    /// `match` in its file and the count is lowered with it.
    const CORPORA: &[(&str, &str, usize, usize)] = &[
        (
            "param_inference_pg19_corpus.tsv",
            include_str!("testdata/param_inference_pg19_corpus.tsv"),
            416,
            45,
        ),
        (
            "param_inference_pg19_grid.tsv",
            include_str!("testdata/param_inference_pg19_grid.tsv"),
            1468,
            226,
        ),
    ];

    #[test]
    fn the_corpus_answers_as_postgresql_19_does_or_is_a_known_limit() {
        let mut failures = Vec::new();
        let mut regenerated = Vec::new();
        for (file, corpus, expected_cases, expected_limits) in CORPORA {
            let mut limits = 0;
            let mut cases = 0;
            for line in corpus.lines() {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let fields: Vec<&str> = line.split('\t').collect();
                let [postgres, status, sql, reason @ ..] = fields.as_slice() else {
                    panic!("{file}: malformed corpus line: {line}");
                };
                cases += 1;
                let ours = corpus_answer(sql);
                let wrong_oid =
                    !postgres.starts_with("E:") && !ours.starts_with("E:") && ours != *postgres;
                let now = if ours == *postgres { "match" } else { "limit" };
                regenerated.push(format!("{file}\t{postgres}\t{now}\t{sql}\t{ours}"));
                if wrong_oid {
                    failures.push(format!(
                        "{file}: WRONG OID `{sql}`: PostgreSQL {postgres}, server {ours}"
                    ));
                } else if *status != now {
                    failures.push(format!(
                        "{file}: {status} -> {now} `{sql}`: PostgreSQL {postgres}, server {ours}"
                    ));
                } else if now == "limit" {
                    limits += 1;
                    if reason.first().is_none_or(|reason| reason.trim().is_empty()) {
                        failures.push(format!("{file}: known limit without a reason: `{sql}`"));
                    }
                }
            }
            if (cases, limits) != (*expected_cases, *expected_limits) {
                failures.push(format!(
                    "{file}: {cases} cases and {limits} known limits, pinned at \
                     {expected_cases} and {expected_limits}"
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "{} corpus cases fail:\n{}\n\nregenerated (file, pg, status, sql, server):\n{}",
            failures.len(),
            failures.join("\n"),
            regenerated.join("\n")
        );
    }
}
