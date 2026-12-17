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
    Array, Assignment, BinaryOperator, DataType, Expr, Function, FunctionArg, FunctionArgExpr,
    FunctionArguments, GroupByExpr, Ident, LimitClause, ObjectName, ObjectNamePart, OrderByKind,
    Query, Select, SelectItem, SetExpr, Statement, TableFactor, TableWithJoins, UnaryOperator,
    Value, Values, Visit, Visitor,
};
use sqlparser::ast::{visit_expressions, visit_relations};
use sqlparser::dialect::GenericDialect;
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
}

/// A statement and the tables whose columns it may compare a parameter with.
pub(crate) struct ParameterPlan {
    statement: Statement,
    /// Every relation the statement names, in order of first appearance, as
    /// written (`schema.table` for a qualified name).
    pub tables: Vec<String>,
}

/// Parse a statement for inference. `None` when the text is not one statement
/// this parser accepts: nothing is inferred and nothing is refused.
pub(crate) fn plan(query: &str) -> Option<ParameterPlan> {
    let mut statements = Parser::parse_sql(&GenericDialect {}, query).ok()?;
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
    Some(ParameterPlan { statement, tables })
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
    /// Record a table's columns as the catalog lists them, keyed by the name
    /// an unquoted reference folds to. A table the catalog does not know keeps
    /// no entry, so its columns type nothing.
    pub(crate) fn add_table(
        &mut self,
        table: &str,
        columns: impl IntoIterator<Item = (String, i32)>,
    ) {
        self.tables
            .insert(table.to_string(), columns.into_iter().collect());
    }

    fn column(&self, table: &str, column: &Ident) -> Option<i32> {
        let folded = fold(column);
        self.tables
            .get(table)?
            .iter()
            .find(|(name, _)| *name == folded)
            .map(|(_, oid)| *oid)
    }

    fn column_named(&self, table: &str, column: &str) -> Option<i32> {
        self.tables
            .get(table)?
            .iter()
            .find(|(name, _)| name.as_str() == column)
            .map(|(_, oid)| *oid)
    }
}

/// A refusal PostgreSQL's analyzer raises while deducing a parameter's type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InferenceError {
    /// 42P18: a referenced parameter nothing typed, or a slot the statement
    /// never referenced.
    Indeterminate { parameter: usize },
    /// 42P08: two determinations of one parameter disagree. The message is
    /// PostgreSQL's (`parse_param.c` names the parameter, not the types).
    Inconsistent { parameter: usize },
    /// 42725: an operator with no operand of a known type.
    OperatorNotUnique { operator: String },
}

impl InferenceError {
    pub(crate) fn sqlstate(&self) -> &'static str {
        match self {
            InferenceError::Indeterminate { .. } => "42P18",
            InferenceError::Inconsistent { .. } => "42P08",
            InferenceError::OperatorNotUnique { .. } => "42725",
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            InferenceError::Indeterminate { parameter } => {
                format!("could not determine data type of parameter ${parameter}")
            }
            InferenceError::Inconsistent { parameter } => {
                format!("inconsistent types deduced for parameter ${parameter}")
            }
            InferenceError::OperatorNotUnique { operator } => {
                format!("operator is not unique: {operator}")
            }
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
/// to the highest parameter the statement names or the client declared.
pub(crate) fn resolve(
    plan: &ParameterPlan,
    declared: &[i32],
    columns: &ColumnTypes,
) -> Result<Vec<i32>, InferenceError> {
    let mut resolver = Resolver::new(declared, columns);
    resolver.statement(&plan.statement)?;
    resolver.finish()
}

/// `schema.table` as written, without quotes; empty when a part is not a name.
fn relation_name(name: &ObjectName) -> String {
    let parts: Vec<&str> = name
        .0
        .iter()
        .map(|part| match part {
            ObjectNamePart::Identifier(ident) => ident.value.as_str(),
            ObjectNamePart::Function(_) => "",
        })
        .collect();
    if parts.is_empty() || parts.iter().any(|part| part.is_empty()) {
        return String::new();
    }
    parts.join(".")
}

/// The last identifier of an object name, folded as a reference.
fn last_part(name: &ObjectName) -> Option<String> {
    match name.0.last()? {
        ObjectNamePart::Identifier(ident) => Some(fold(ident)),
        ObjectNamePart::Function(_) => None,
    }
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
    Unknown,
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
}

/// The FROM items one query level makes visible to a column reference:
/// `alias` (an explicit alias, else the relation's own name) → relation.
struct Scope {
    relations: Vec<(String, String)>,
}

struct Resolver<'a> {
    slots: Vec<Slot>,
    columns: &'a ColumnTypes,
    scopes: Vec<Scope>,
    /// The output columns of each `WITH` query, by CTE name: a reference
    /// to a CTE column types a parameter as the catalog would a table's.
    ctes: Vec<Vec<(String, Vec<(String, i32)>)>>,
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
        }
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
            Slot::Typed(_) => Err(InferenceError::Inconsistent { parameter }),
        }
    }

    /// Every slot must be typed when the statement is done.
    fn finish(&self) -> Inferred<Vec<i32>> {
        self.slots
            .iter()
            .enumerate()
            .map(|(index, slot)| match slot {
                Slot::Typed(oid) => Ok(*oid),
                Slot::Unknown | Slot::Unseen => Err(InferenceError::Indeterminate {
                    parameter: index + 1,
                }),
            })
            .collect()
    }

    fn column_type(&self, parts: &[Ident]) -> Ty {
        let Some(scope) = self.scopes.last() else {
            return Ty::Unknown;
        };
        let lookup = |relation: &str, column: &Ident| {
            let folded = fold(column);
            self.ctes
                .iter()
                .rev()
                .find_map(|level| {
                    level
                        .iter()
                        .find(|(name, _)| name == relation)
                        .and_then(|(_, columns)| {
                            columns
                                .iter()
                                .find(|(name, _)| *name == folded)
                                .map(|(_, oid)| *oid)
                        })
                })
                .or_else(|| self.columns.column(relation, column))
        };
        let found = match parts {
            [column] => scope
                .relations
                .iter()
                .find_map(|(_, relation)| lookup(relation, column)),
            [qualifier, column] => scope
                .relations
                .iter()
                .find(|(alias, _)| *alias == fold(qualifier))
                .and_then(|(_, relation)| lookup(relation, column)),
            _ => None,
        };
        found.map_or(Ty::Unknown, Ty::Known)
    }

    /// The type of a column named in the current scope.
    fn name_type(&self, name: &ObjectName) -> Option<i32> {
        let idents: Vec<Ident> = name
            .0
            .iter()
            .filter_map(|part| match part {
                ObjectNamePart::Identifier(ident) => Some(ident.clone()),
                ObjectNamePart::Function(_) => None,
            })
            .collect();
        match self.column_type(&idents) {
            Ty::Known(oid) => Some(oid),
            Ty::Unknown => None,
        }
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
            _ => Ok(()),
        }
    }

    fn query(&mut self, query: &Query) -> Inferred<()> {
        self.ctes.push(Vec::new());
        let result = self.query_body(query);
        self.ctes.pop();
        result
    }

    fn query_body(&mut self, query: &Query) -> Inferred<()> {
        if let Some(with) = &query.with {
            // A CTE sees the CTEs declared before it: each joins the current
            // level as it is declared.
            for cte in &with.cte_tables {
                self.query(&cte.query)?;
                let name = fold(&cte.alias.name);
                let columns = self.output_columns(&cte.query)?;
                if let Some(level) = self.ctes.last_mut() {
                    level.push((name, columns));
                }
            }
        }
        let mut deferred = Vec::new();
        match &*query.body {
            // A SELECT resolves its own entries: its ORDER BY and LIMIT come
            // after WHERE and before that resolution.
            SetExpr::Select(select) => return self.select(select, query),
            // The arms of a set operation keep their unknowns until the
            // columns type them.
            SetExpr::SetOperation { left, right, .. } => {
                let left_columns = self.set_operand(left)?;
                let right_columns = self.set_operand(right)?;
                let width = left_columns.len().max(right_columns.len());
                for column in 0..width {
                    let pair: Vec<&Expr> = [left_columns.get(column), right_columns.get(column)]
                        .into_iter()
                        .flatten()
                        .collect();
                    self.common(&pair)?;
                }
            }
            SetExpr::Values(values) => self.values(values, &mut deferred)?,
            SetExpr::Query(inner) => self.query(inner)?,
            SetExpr::Insert(statement) => return self.statement(statement),
            SetExpr::Update(statement) => return self.statement(statement),
            SetExpr::Delete(statement) => return self.statement(statement),
            SetExpr::Table(_) | SetExpr::Merge(_) => {}
        }
        self.order_by_and_limit(query, &mut deferred)?;
        self.resolve_deferred(&deferred)?;
        Ok(())
    }

    /// The output columns of a query whose body is a SELECT: a plain column
    /// reference keeps its name and catalog type, an alias names its
    /// expression's type. Typing the projection again is harmless: a coercion
    /// already made is repeated as the same type.
    fn output_columns(&mut self, query: &Query) -> Inferred<Vec<(String, i32)>> {
        let SetExpr::Select(select) = &*query.body else {
            return Ok(Vec::new());
        };
        let mut relations = self.cte_relations();
        relations.extend(self.relations_of(&select.from)?);
        self.push_scope(relations);
        let mut columns = Vec::new();
        for item in &select.projection {
            let outcome = match item {
                SelectItem::UnnamedExpr(expr) => match self.expr(expr) {
                    Ok(Ty::Known(oid)) => match expr {
                        Expr::Identifier(ident) => Some((fold(ident), oid)),
                        _ => None,
                    },
                    _ => None,
                },
                SelectItem::ExprWithAlias { expr, alias } => match self.expr(expr) {
                    Ok(Ty::Known(oid)) => Some((fold(alias), oid)),
                    _ => None,
                },
                _ => None,
            };
            columns.extend(outcome);
        }
        self.pop_scope();
        Ok(columns)
    }

    /// A SELECT in the analyzer's order: FROM, target list, WHERE, HAVING,
    /// ORDER BY, GROUP BY, DISTINCT ON, LIMIT and OFFSET; then the target-list
    /// entries still unknown become text.
    fn select(&mut self, select: &Select, query: &Query) -> Inferred<()> {
        let mut deferred = Vec::new();
        let mut relations = self.cte_relations();
        relations.extend(self.relations_of(&select.from)?);
        self.push_scope(relations);
        for item in &select.projection {
            self.select_item(item, &mut deferred)?;
        }
        if let Some(selection) = &select.selection {
            self.boolean(selection)?;
        }
        if let Some(having) = &select.having {
            self.boolean(having)?;
        }
        if let Some(qualify) = &select.qualify {
            self.boolean(qualify)?;
        }
        self.order_by_and_limit(query, &mut deferred)?;
        match &select.group_by {
            GroupByExpr::Expressions(exprs, _) => {
                for expr in exprs {
                    self.target(expr, &mut deferred)?;
                }
            }
            GroupByExpr::All(_) => {}
        }
        if let Some(sqlparser::ast::Distinct::On(exprs)) = &select.distinct {
            for expr in exprs {
                self.target(expr, &mut deferred)?;
            }
        }
        self.resolve_deferred(&deferred)?;
        self.pop_scope();
        Ok(())
    }

    /// The CTEs every enclosing `WITH` declares, innermost last.
    fn cte_relations(&self) -> Vec<(String, String)> {
        self.ctes
            .iter()
            .flatten()
            .map(|(name, _)| (name.clone(), name.clone()))
            .collect()
    }

    fn select_item(&mut self, item: &SelectItem, deferred: &mut Vec<usize>) -> Inferred<()> {
        match item {
            SelectItem::UnnamedExpr(expr)
            | SelectItem::ExprWithAlias { expr, .. }
            | SelectItem::ExprWithAliases { expr, .. } => self.target(expr, deferred),
            SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(..) => Ok(()),
        }
    }

    /// ORDER BY expressions are target-list entries the analyzer resolves at
    /// the end; LIMIT and OFFSET are coerced to bigint.
    fn order_by_and_limit(&mut self, query: &Query, deferred: &mut Vec<usize>) -> Inferred<()> {
        if let Some(order_by) = &query.order_by
            && let OrderByKind::Expressions(exprs) = &order_by.kind
        {
            for ordered in exprs {
                self.target(&ordered.expr, deferred)?;
            }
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

    fn relations_of(&mut self, from: &[TableWithJoins]) -> Inferred<Vec<(String, String)>> {
        let mut relations = Vec::new();
        for table in from {
            self.table_factor(&table.relation, &mut relations)?;
            for join in &table.joins {
                self.table_factor(&join.relation, &mut relations)?;
            }
        }
        Ok(relations)
    }

    fn table_factor(
        &mut self,
        factor: &TableFactor,
        relations: &mut Vec<(String, String)>,
    ) -> Inferred<()> {
        match factor {
            TableFactor::Table {
                name, alias, args, ..
            } if args.is_none() => {
                let relation = relation_name(name);
                let own = relation.rsplit('.').next().unwrap_or("").to_string();
                let alias = alias.as_ref().map_or(own, |alias| fold(&alias.name));
                relations.push((alias, relation));
            }
            TableFactor::Table { .. } | TableFactor::TableFunction { .. } => {
                for query in collect_subqueries(factor) {
                    self.query(&query)?;
                }
            }
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                relations.extend(self.relations_of(std::slice::from_ref(table_with_joins))?);
                if let Some(alias) = alias {
                    relations.push((fold(&alias.name), String::new()));
                }
            }
            TableFactor::Derived {
                subquery, alias, ..
            } => {
                self.query(subquery)?;
                if let Some(alias) = alias {
                    relations.push((fold(&alias.name), String::new()));
                }
            }
            TableFactor::UNNEST {
                alias, array_exprs, ..
            } => {
                for expr in array_exprs {
                    self.expr(expr)?;
                }
                if let Some(alias) = alias {
                    relations.push((fold(&alias.name), String::new()));
                }
            }
            other => {
                for query in collect_subqueries(other) {
                    self.query(&query)?;
                }
            }
        }
        Ok(())
    }

    /// `VALUES` rows: each column takes the common type of its rows, then an
    /// unknown parameter on its own becomes text.
    fn values(&mut self, values: &Values, deferred: &mut Vec<usize>) -> Inferred<()> {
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
                self.target(cell, deferred)?;
            }
        }
        Ok(())
    }

    /// The projection of a set-operation arm, typed without its final text
    /// resolution: the operation's common type comes first.
    fn set_operand(&mut self, operand: &SetExpr) -> Inferred<Vec<Expr>> {
        match operand {
            SetExpr::Select(select) => {
                let mut columns = Vec::new();
                let mut relations = self.cte_relations();
                relations.extend(self.relations_of(&select.from)?);
                self.push_scope(relations);
                for item in &select.projection {
                    if let SelectItem::UnnamedExpr(expr)
                    | SelectItem::ExprWithAlias { expr, .. }
                    | SelectItem::ExprWithAliases { expr, .. } = item
                    {
                        self.expr(expr)?;
                        columns.push(expr.clone());
                    }
                }
                if let Some(selection) = &select.selection {
                    self.boolean(selection)?;
                }
                if let Some(having) = &select.having {
                    self.boolean(having)?;
                }
                self.pop_scope();
                Ok(columns)
            }
            SetExpr::Query(inner) => self.query(inner).map(|_| Vec::new()),
            SetExpr::SetOperation { .. } => {
                self.query(&bare_query(operand.clone())).map(|_| Vec::new())
            }
            SetExpr::Values(values) => {
                let mut deferred = Vec::new();
                self.values(values, &mut deferred)?;
                self.resolve_deferred(&deferred)?;
                Ok(Vec::new())
            }
            SetExpr::Insert(statement) => self.statement(statement).map(|_| Vec::new()),
            SetExpr::Table(_) | SetExpr::Merge(_) | SetExpr::Update(_) | SetExpr::Delete(_) => {
                Ok(Vec::new())
            }
        }
    }

    /// The source SELECT of an INSERT: typed, its unknowns kept for the target
    /// columns.
    fn insert_source_select(&mut self, select: &Select, source: &Query) -> Inferred<Vec<Expr>> {
        let mut deferred = Vec::new();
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
        if let Some(selection) = &select.selection {
            self.boolean(selection)?;
        }
        if let Some(having) = &select.having {
            self.boolean(having)?;
        }
        self.order_by_and_limit(source, &mut deferred)?;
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
        self.push_scope(vec![(alias, table.clone())]);
        let mut deferred = Vec::new();
        // The column list in the statement's order, or the table's own.
        let listed: Vec<Option<i32>> = columns
            .iter()
            .map(|name| {
                last_part(name).and_then(|column| self.columns.column_named(&table, &column))
            })
            .collect();
        let names: Vec<Option<i32>> = if listed.is_empty() {
            self.columns
                .tables
                .get(&table)
                .map(|columns| columns.iter().map(|(_, oid)| Some(*oid)).collect())
                .unwrap_or_default()
        } else {
            listed
        };

        if let Some(source) = source {
            match &*source.body {
                SetExpr::Values(values) => {
                    for row in &values.rows {
                        for (index, cell) in row.content.iter().enumerate() {
                            self.assign(cell, names.get(index).copied().flatten())?;
                        }
                    }
                }
                SetExpr::Select(select) => {
                    let cells = self.insert_source_select(select, source)?;
                    for (index, cell) in cells.iter().enumerate() {
                        self.assign(cell, names.get(index).copied().flatten())?;
                    }
                }
                _ => self.query(source)?,
            }
        }

        if let Some(OnInsert::OnConflict(on_conflict)) = on
            && let OnConflictAction::DoUpdate(update) = &on_conflict.action
        {
            for assignment in &update.assignments {
                self.assignment(assignment)?;
            }
            if let Some(selection) = &update.selection {
                self.boolean(selection)?;
            }
        }
        for item in returning.as_deref().unwrap_or(&[]) {
            self.select_item(item, &mut deferred)?;
        }
        self.resolve_deferred(&deferred)?;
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
        let mut relations = self.cte_relations();
        relations.extend(self.relations_of(std::slice::from_ref(table))?);
        if let Some(from) = from {
            let tables = match from {
                sqlparser::ast::UpdateTableFromKind::BeforeSet(tables)
                | sqlparser::ast::UpdateTableFromKind::AfterSet(tables) => tables,
            };
            relations.extend(self.relations_of(tables)?);
        }
        self.push_scope(relations);
        let mut deferred = Vec::new();
        if let Some(selection) = selection {
            self.boolean(selection)?;
        }
        for item in returning.unwrap_or(&[]) {
            self.select_item(item, &mut deferred)?;
        }
        for assignment in assignments {
            self.assignment(assignment)?;
        }
        self.resolve_deferred(&deferred)?;
        self.pop_scope();
        Ok(())
    }

    fn assignment(&mut self, assignment: &Assignment) -> Inferred<()> {
        match &assignment.target {
            sqlparser::ast::AssignmentTarget::ColumnName(name) => {
                let ty = self.name_type(name);
                self.assign(&assignment.value, ty)
            }
            _ => self.expr(&assignment.value).map(|_| ()),
        }
    }

    fn delete(
        &mut self,
        tables: &[ObjectName],
        from: &sqlparser::ast::FromTable,
        using: Option<&[TableWithJoins]>,
        selection: Option<&Expr>,
        returning: Option<&[SelectItem]>,
    ) -> Inferred<()> {
        let mut relations = self.cte_relations();
        relations.extend(match from {
            sqlparser::ast::FromTable::WithFromKeyword(tables)
            | sqlparser::ast::FromTable::WithoutKeyword(tables) => self.relations_of(tables)?,
        });
        for table in tables {
            let written = relation_name(table);
            let own = written.rsplit('.').next().unwrap_or("").to_string();
            relations.push((own, written));
        }
        if let Some(using) = using {
            relations.extend(self.relations_of(using)?);
        }
        self.push_scope(relations);
        let mut deferred = Vec::new();
        if let Some(selection) = selection {
            self.boolean(selection)?;
        }
        for item in returning.unwrap_or(&[]) {
            self.select_item(item, &mut deferred)?;
        }
        self.resolve_deferred(&deferred)?;
        self.pop_scope();
        Ok(())
    }

    fn push_scope(&mut self, relations: Vec<(String, String)>) {
        self.scopes.push(Scope { relations });
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// A target-list entry: its inner coercions happen now; a parameter that
    /// is the whole entry and still unknown is resolved when the query is done.
    fn target(&mut self, expr: &Expr, deferred: &mut Vec<usize>) -> Inferred<()> {
        let ty = self.expr(expr)?;
        if ty == Ty::Unknown
            && let Some(parameter) = direct_parameter(expr)
        {
            deferred.push(parameter);
        }
        Ok(())
    }

    /// `resolveTargetListUnknowns`: each deferred entry becomes text.
    fn resolve_deferred(&mut self, deferred: &[usize]) -> Inferred<()> {
        for parameter in deferred {
            self.coerce(*parameter, oid::TEXT)?;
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
    /// column's type. A column the catalog does not type leaves it open.
    fn assign(&mut self, expr: &Expr, column: Option<i32>) -> Inferred<()> {
        match column {
            Some(oid) => self.coerce_to(expr, oid),
            None => self.expr(expr).map(|_| ()),
        }
    }

    /// The common type of expressions an `IN` list, a `BETWEEN`, a `CASE`
    /// result list, a `VALUES` column or a set operation share: the widest
    /// known type, else text. Open parameters are coerced to it.
    fn common(&mut self, exprs: &[&Expr]) -> Inferred<Ty> {
        let mut known: Vec<i32> = Vec::new();
        let mut open: Vec<usize> = Vec::new();
        for expr in exprs {
            match self.expr(expr)? {
                Ty::Known(ty) => known.push(ty),
                Ty::Unknown => {
                    if let Some(parameter) = direct_parameter(expr) {
                        open.push(parameter);
                    }
                }
            }
        }
        let target = known
            .iter()
            .copied()
            .max_by_key(|oid| category_rank(*oid))
            .unwrap_or(oid::TEXT);
        for parameter in open {
            self.coerce(parameter, target)?;
        }
        Ok(Ty::Known(target))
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
                Ok(data_type_oid(&typed.data_type).map_or(Ty::Unknown, Ty::Known))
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
                self.compare(left, right).map(|_| Ty::Known(oid::BOOL))
            }
            Expr::InList { expr, list, .. } => {
                let mut all: Vec<&Expr> = vec![expr.as_ref()];
                all.extend(list.iter());
                self.common(&all).map(|_| Ty::Known(oid::BOOL))
            }
            Expr::Between {
                expr, low, high, ..
            } => self
                .common(&[expr, low, high])
                .map(|_| Ty::Known(oid::BOOL)),
            Expr::InSubquery { expr, subquery, .. } => {
                self.expr(expr)?;
                self.query(subquery)?;
                Ok(Ty::Known(oid::BOOL))
            }
            Expr::InUnnest {
                expr, array_expr, ..
            } => {
                self.expr(expr)?;
                self.expr(array_expr)?;
                Ok(Ty::Known(oid::BOOL))
            }
            Expr::Like {
                expr,
                pattern,
                escape_char,
                ..
            } => self.pattern(expr, pattern, escape_char.as_deref()),
            Expr::ILike {
                expr,
                pattern,
                escape_char,
                ..
            } => self.pattern(expr, pattern, escape_char.as_deref()),
            Expr::SimilarTo {
                expr,
                pattern,
                escape_char,
                ..
            } => self.pattern(expr, pattern, escape_char.as_deref()),
            Expr::RLike { expr, pattern, .. } => self.pattern(expr, pattern, None),
            Expr::Function(function) => self.function(function),
            Expr::Case {
                operand,
                conditions,
                else_result,
                ..
            } => self.case(operand, conditions, else_result),
            Expr::Subquery(query) => self.query(query).map(|_| Ty::Unknown),
            Expr::Exists { subquery, .. } => self.query(subquery).map(|_| Ty::Known(oid::BOOL)),
            Expr::Array(array) => self.array(array),
            Expr::Tuple(exprs) => {
                let mut deferred = Vec::new();
                for expr in exprs {
                    self.target(expr, &mut deferred)?;
                }
                self.resolve_deferred(&deferred)?;
                Ok(Ty::Unknown)
            }
            Expr::Extract { expr, .. } => self.expr(expr).map(|_| Ty::Known(oid::NUMERIC)),
            Expr::Ceil { expr, .. } | Expr::Floor { expr, .. } => self
                .coerce_to(expr, oid::FLOAT8)
                .map(|_| Ty::Known(oid::FLOAT8)),
            Expr::Position { expr, r#in } => self.pattern(expr, r#in, None),
            Expr::Substring {
                expr,
                substring_from,
                substring_for,
                ..
            } => {
                self.coerce_to(expr, oid::TEXT)?;
                for part in [substring_from.as_deref(), substring_for.as_deref()]
                    .into_iter()
                    .flatten()
                {
                    self.coerce_to(part, oid::INT4)?;
                }
                Ok(Ty::Known(oid::TEXT))
            }
            Expr::Trim {
                expr,
                trim_what,
                trim_characters,
                ..
            } => {
                self.coerce_to(expr, oid::TEXT)?;
                for part in trim_what
                    .as_deref()
                    .into_iter()
                    .chain(trim_characters.iter().flatten())
                {
                    self.coerce_to(part, oid::TEXT)?;
                }
                Ok(Ty::Known(oid::TEXT))
            }
            Expr::Overlay {
                expr,
                overlay_what,
                overlay_from,
                overlay_for,
                ..
            } => {
                self.coerce_to(expr, oid::TEXT)?;
                self.coerce_to(overlay_what, oid::TEXT)?;
                self.coerce_to(overlay_from, oid::INT4)?;
                if let Some(overlay_for) = overlay_for {
                    self.coerce_to(overlay_for, oid::INT4)?;
                }
                Ok(Ty::Known(oid::TEXT))
            }
            Expr::Collate { expr, .. } => self.expr(expr),
            // An open parameter before AT TIME ZONE is a timestamptz, as
            // PostgreSQL types it; the result is a timestamp without one.
            Expr::AtTimeZone {
                timestamp,
                time_zone,
            } => {
                self.coerce_to(timestamp, oid::TIMESTAMPTZ)?;
                self.expr(time_zone)?;
                Ok(Ty::Known(oid::TIMESTAMP))
            }
            // `x = ANY (ARRAY[...])`: the array's element type types `x`.
            Expr::AnyOp { left, right, .. } | Expr::AllOp { left, right, .. } => {
                let left_ty = self.expr(left)?;
                let right_ty = match right.as_ref() {
                    Expr::Array(array) if !array.elem.is_empty() => {
                        let elements: Vec<&Expr> = array.elem.iter().collect();
                        self.common(&elements)?
                    }
                    _ => self.expr(right)?,
                };
                self.unify(left, left_ty, right, right_ty, oid::TEXT)?;
                Ok(Ty::Known(oid::BOOL))
            }
            Expr::Convert { expr, .. } | Expr::Prefixed { value: expr, .. } => self.expr(expr),
            Expr::Named { expr, .. } | Expr::JsonAccess { value: expr, .. } => self.expr(expr),
            Expr::CompoundFieldAccess { root, .. } => self.expr(root),
            other => self.generic(other),
        }
    }

    /// A pattern match (`LIKE`, `~`, `position(... in ...)`): text operands.
    fn pattern(&mut self, expr: &Expr, pattern: &Expr, escape_char: Option<&Expr>) -> Inferred<Ty> {
        self.coerce_to(expr, oid::TEXT)?;
        self.coerce_to(pattern, oid::TEXT)?;
        if let Some(escape) = escape_char {
            self.coerce_to(escape, oid::TEXT)?;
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
            });
        }
        Ok(match value {
            Value::Number(number, _) => Ty::Known(number_type(number)),
            Value::Boolean(_) => Ty::Known(oid::BOOL),
            // A string literal is unknown until a context types it.
            _ => Ty::Unknown,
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
                if ty == Ty::Unknown && direct_parameter(expr).is_some() {
                    return Err(InferenceError::OperatorNotUnique {
                        operator: "- unknown".into(),
                    });
                }
                Ok(ty)
            }
            UnaryOperator::PGSquareRoot | UnaryOperator::PGCubeRoot => {
                self.coerce_to(expr, oid::FLOAT8)?;
                Ok(Ty::Known(oid::FLOAT8))
            }
            // PostgreSQL resolves `+` on an unknown operand as an operator and
            // picks the numeric category's preferred type: `+$1` is double
            // precision; a typed operand keeps its type.
            UnaryOperator::Plus => {
                let ty = self.expr(expr)?;
                if ty == Ty::Unknown {
                    self.coerce_to(expr, oid::FLOAT8)?;
                    return Ok(Ty::Known(oid::FLOAT8));
                }
                Ok(ty)
            }
            _ => self.expr(expr),
        }
    }

    /// A comparison, an arithmetic operation, `||`, `AND`/`OR` or a pattern
    /// match: an open parameter takes the other operand's type; with both
    /// operands open, the comparisons and the text operations resolve to text
    /// and arithmetic has no unique operator.
    fn binary(&mut self, left: &Expr, op: &BinaryOperator, right: &Expr) -> Inferred<Ty> {
        use BinaryOperator as B;
        match op {
            B::And | B::Or | B::Xor => {
                self.boolean(left)?;
                self.boolean(right)?;
                return Ok(Ty::Known(oid::BOOL));
            }
            B::StringConcat => {
                self.coerce_to(left, oid::TEXT)?;
                self.coerce_to(right, oid::TEXT)?;
                return Ok(Ty::Known(oid::TEXT));
            }
            B::PGStartsWith
            | B::PGRegexMatch
            | B::PGRegexIMatch
            | B::PGRegexNotMatch
            | B::PGRegexNotIMatch
            | B::PGLikeMatch
            | B::PGILikeMatch
            | B::PGNotLikeMatch
            | B::PGNotILikeMatch
            | B::Regexp
            | B::Glob => return self.pattern(left, right, None),
            _ => {}
        }
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        if is_comparison(op) {
            self.unify(left, left_ty, right, right_ty, oid::TEXT)?;
            return Ok(Ty::Known(oid::BOOL));
        }
        let operator = operator_symbol(op);
        match (left_ty, right_ty) {
            (Ty::Known(ty), Ty::Unknown) => {
                if let Some(parameter) = direct_parameter(right) {
                    self.coerce(parameter, ty)?;
                }
                Ok(Ty::Known(ty))
            }
            (Ty::Unknown, Ty::Known(ty)) => {
                if let Some(parameter) = direct_parameter(left) {
                    self.coerce(parameter, ty)?;
                }
                Ok(Ty::Known(ty))
            }
            (Ty::Known(left_oid), Ty::Known(_)) => Ok(Ty::Known(left_oid)),
            (Ty::Unknown, Ty::Unknown) => {
                if direct_parameter(left).is_some() || direct_parameter(right).is_some() {
                    Err(InferenceError::OperatorNotUnique {
                        operator: format!("unknown {operator} unknown"),
                    })
                } else {
                    Ok(Ty::Unknown)
                }
            }
        }
    }

    fn compare(&mut self, left: &Expr, right: &Expr) -> Inferred<()> {
        self.binary(left, &BinaryOperator::Eq, right).map(|_| ())
    }

    /// Two operands of a comparison: the known one types the open parameter
    /// on the other side; two open parameters take `both_unknown`.
    fn unify(
        &mut self,
        left: &Expr,
        left_ty: Ty,
        right: &Expr,
        right_ty: Ty,
        both_unknown: i32,
    ) -> Inferred<()> {
        // A comparison with a `varchar` operand is `text = text`: PostgreSQL
        // has no comparison operator for character varying, so the open
        // parameter takes the text type the operator names (`bpchar` keeps its own).
        let operand = |ty: i32| if ty == oid::VARCHAR { oid::TEXT } else { ty };
        match (left_ty, right_ty) {
            (Ty::Known(ty), Ty::Unknown) => {
                if let Some(parameter) = direct_parameter(right) {
                    self.coerce(parameter, operand(ty))?;
                }
            }
            (Ty::Unknown, Ty::Known(ty)) => {
                if let Some(parameter) = direct_parameter(left) {
                    self.coerce(parameter, operand(ty))?;
                }
            }
            (Ty::Unknown, Ty::Unknown) => {
                for parameter in [direct_parameter(left), direct_parameter(right)]
                    .into_iter()
                    .flatten()
                {
                    self.coerce(parameter, both_unknown)?;
                }
            }
            (Ty::Known(_), Ty::Known(_)) => {}
        }
        Ok(())
    }

    /// A cast names its type; an open parameter cast to it takes it.
    fn typed_cast(&mut self, expr: &Expr, data_type: &DataType) -> Inferred<Ty> {
        let inner = self.expr(expr)?;
        let Some(oid) = data_type_oid(data_type) else {
            return Ok(Ty::Unknown);
        };
        if inner == Ty::Unknown
            && let Some(parameter) = direct_parameter(expr)
        {
            self.coerce(parameter, oid)?;
        }
        Ok(Ty::Known(oid))
    }

    fn function(&mut self, function: &Function) -> Inferred<Ty> {
        let args: Vec<&Expr> = match &function.args {
            FunctionArguments::None => Vec::new(),
            FunctionArguments::Subquery(query) => {
                self.query(query)?;
                return Ok(Ty::Unknown);
            }
            FunctionArguments::List(list) => list
                .args
                .iter()
                .filter_map(|arg| match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(expr))
                    | FunctionArg::Named {
                        arg: FunctionArgExpr::Expr(expr),
                        ..
                    } => Some(expr),
                    _ => None,
                })
                .collect(),
        };
        let name = last_part(&function.name).unwrap_or_default();
        // `now()`, `current_date` and their kin name their type.
        if args.is_empty()
            && let Some((_, oid)) = DATETIME_FUNCTIONS.iter().find(|(known, _)| *known == name)
        {
            return Ok(Ty::Known(*oid));
        }
        if matches!(name.as_str(), "coalesce" | "greatest" | "least") {
            return self.common(&args);
        }
        let target = if STRING_FUNCTIONS.contains(&name.as_str()) {
            Some(oid::TEXT)
        } else if FLOAT_FUNCTIONS.contains(&name.as_str()) {
            Some(oid::FLOAT8)
        } else {
            None
        };
        for expr in &args {
            match target {
                Some(oid) => self.coerce_to(expr, oid)?,
                None => {
                    self.expr(expr)?;
                }
            }
        }
        Ok(target.map_or(Ty::Unknown, Ty::Known))
    }

    fn case(
        &mut self,
        operand: &Option<Box<Expr>>,
        conditions: &[sqlparser::ast::CaseWhen],
        else_result: &Option<Box<Expr>>,
    ) -> Inferred<Ty> {
        if let Some(operand) = operand {
            let operands: Vec<&Expr> = std::iter::once(operand.as_ref())
                .chain(conditions.iter().map(|when| &when.condition))
                .collect();
            self.common(&operands)?;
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
            return Ok(Ty::Unknown);
        }
        self.common(&results)
    }

    fn array(&mut self, array: &Array) -> Inferred<Ty> {
        let elements: Vec<&Expr> = array.elem.iter().collect();
        if elements.is_empty() {
            return Ok(Ty::Unknown);
        }
        self.common(&elements)?;
        Ok(Ty::Unknown)
    }

    /// An expression of a kind this walk does not type: its parameters are
    /// referenced (counted) and its subqueries walked, and nothing is coerced.
    fn generic(&mut self, expr: &Expr) -> Inferred<Ty> {
        let mut parameters = Vec::new();
        collect_parameters(expr, &mut parameters);
        for parameter in parameters {
            self.slot(parameter);
        }
        for query in collect_subqueries(expr) {
            self.query(&query)?;
        }
        Ok(Ty::Unknown)
    }
}

/// A query with no clauses around its body, to walk a nested set operation.
fn bare_query(body: SetExpr) -> Query {
    Query {
        with: None,
        body: Box::new(body),
        order_by: None,
        limit_clause: None,
        fetch: None,
        locks: Vec::new(),
        for_clause: None,
        settings: None,
        format_clause: None,
        pipe_operators: Vec::new(),
    }
}

/// Functions whose text argument an open parameter takes (`lower($1)` is text).
const STRING_FUNCTIONS: &[&str] = &[
    "lower",
    "upper",
    "trim",
    "ltrim",
    "rtrim",
    "btrim",
    "length",
    "char_length",
    "character_length",
    "substring",
    "replace",
    "initcap",
    "ascii",
    "chr",
    "repeat",
    "reverse",
    "lpad",
    "rpad",
    "left",
    "right",
    "position",
    "strpos",
    "split_part",
    "starts_with",
    "concat",
    "concat_ws",
    "md5",
    "quote_ident",
    "quote_literal",
    "quote_nullable",
];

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

/// Functions PostgreSQL resolves to `double precision` for an unknown argument.
const FLOAT_FUNCTIONS: &[&str] = &[
    "abs", "round", "floor", "ceil", "ceiling", "sqrt", "exp", "ln", "cbrt", "degrees", "radians",
    "trunc",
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
            | BinaryOperator::Spaceship
    )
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
        DataType::Double(_)
        | DataType::DoublePrecision
        | DataType::Float8
        | DataType::Float64
        | DataType::Float(_) => oid::FLOAT8,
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

    /// The OIDs PostgreSQL 14.25 reports for a statement with no declared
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
    /// (PostgreSQL 14.25, `make_const` and the grammar's `doNegate`).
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
        // PostgreSQL 14.25 names the parameter alone (no types in the message).
        assert_eq!(
            refused("SELECT $1, $1::int4"),
            "inconsistent types deduced for parameter $1"
        );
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
    /// and picks the numeric category's preferred type (PostgreSQL 14.25:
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
    /// as in that statement (PostgreSQL 14.25).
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

    #[test]
    fn a_table_the_catalog_does_not_know_types_nothing() {
        // The column cannot be typed, so the comparison falls to its
        // both-unknown rule (text); the engine reports the missing table.
        let columns = ColumnTypes::default();
        let analyzed = plan("SELECT id FROM nowhere WHERE id = $1").unwrap();
        assert_eq!(resolve(&analyzed, &[], &columns), Ok(vec![oid::TEXT]));
        assert_eq!(analyzed.tables, ["nowhere"]);
        let analyzed = plan("SELECT id FROM nowhere WHERE id = $1 + 1").unwrap();
        assert_eq!(resolve(&analyzed, &[], &columns), Ok(vec![oid::INT4]));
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
}
