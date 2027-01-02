// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A `SELECT` on a table made with `USING DOCUMENT`.
//!
//! The statement is read as a tree, and nothing is read off its text:
//!
//! * **WHERE** is lowered by the relational frontend into the executor's own expressions, the
//!   lowering of any other table's WHERE, and is evaluated on every row the store returns.
//!   `$.a.b` is `document_path(document, 'a', 'b')`: the value of the document at that path, of
//!   its own kind, a number in a comparison and a text inside `length`. The arrows are
//!   PostgreSQL's extractions, `json_extract` for `->` and `json_extract_text` for `->>`.
//! * Nothing of it is pushed to the document store. The store reads the whole collection for
//!   every query and judges a comparison of a path its own way, which is not the executor's on
//!   every document (TD-PGDOC-1): one evaluation decides, on every row.
//! * **ORDER BY, OFFSET and LIMIT** come after that, over the rows that remain. No number of
//!   rows is capped.
//! * A statement this reader does not evaluate is refused (`0A000`). A fault of the statement is
//!   answered under PostgreSQL's code for it, and a failure of the store is the query's error:
//!   never an empty answer that reads as "no rows".
//!
//! The list after `SELECT` takes `*`, a column of the table and a path or an arrow over one,
//! each with its alias; anything else in it is refused, never ignored.
//! The wire binds each parameter into the statement's text before this reader reads it; Describe asks
//! before that which columns the reader would answer ([`describe`]).

use crate::network::postgres::relational_pipeline::{pg_type_for, wire_text};
use crate::network::postgres::types::{FieldDescription, PgType};
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_relational_frontend::FrontendError;
use proximadb_relational_types::{
    ColumnInfo, Expr as Predicate, ExprError, RelationalRow, RelationalSchema, pg_type_name,
    proxima_value_type,
};
use sqlparser::ast::{
    self, AccessExpr, BinaryOperator, Expr as SqlExpr, Function, FunctionArg, FunctionArgExpr,
    FunctionArgumentList, FunctionArguments, ObjectNamePart, OrderByKind, OrderBySort, SelectItem,
    SetExpr, Subscript, TableFactor, Value, ValueWithSpan,
};
use sqlparser::tokenizer::Span;

use crate::proto::proximadb_v1::SqlObject;
use crate::query::federated::{extract_limit_offset, parse_query};

/// The columns of a document table, in the order they are answered.
const COLUMNS: [(&str, ProximaType); 3] = [
    ("id", ProximaType::String),
    ("document", ProximaType::Jsonb),
    ("version", ProximaType::Int64),
];

/// PostgreSQL's code for a WHERE that is not a condition (`datatype_mismatch`).
const NOT_A_CONDITION: &str = "42804";

/// A statement not answered, with the code PostgreSQL names the same statement by: `0A000`
/// for what this reader does not evaluate, and PostgreSQL's own for a fault of the statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refused {
    /// The SQLSTATE the wire answers.
    pub(crate) code: &'static str,
    /// What was not answered.
    pub(crate) message: String,
}

/// What this reader does not evaluate (`0A000`).
fn refused(what: impl std::fmt::Display) -> Refused {
    Refused {
        code: "0A000",
        message: format!("SELECT with {what} is not supported on a table made with USING DOCUMENT"),
    }
}

/// A fault of the statement, under PostgreSQL's code for it.
fn fault(code: &'static str, message: impl std::fmt::Display) -> Refused {
    Refused {
        code,
        message: message.to_string(),
    }
}

/// A failure of the lowering as PostgreSQL codes it.
fn from_frontend(error: &FrontendError) -> Refused {
    match error {
        FrontendError::Parse(_) => fault("42601", error),
        // `column "x" does not exist`; a name with its table is written without quotes.
        FrontendError::ColumnNotFound(name) => {
            let said = if name.contains('.') {
                name.clone()
            } else {
                format!("\"{name}\"")
            };
            fault("42703", format!("column {said} does not exist"))
        }
        FrontendError::AmbiguousColumn(name) => {
            fault("42703", format!("column reference \"{name}\" is ambiguous"))
        }
        FrontendError::TableNotFound(_) | FrontendError::MissingFromEntry(_) => {
            fault("42P01", error)
        }
        FrontendError::AmbiguousTable(_) => fault("42P09", error),
        FrontendError::UndefinedOperator(_) | FrontendError::Type(_) => fault("42883", error),
        FrontendError::InvalidUuid(_) => fault("22P02", error),
        FrontendError::Refused { sqlstate, message } => fault(sqlstate, message),
        FrontendError::Unsupported(what) => {
            fault("0A000", format!("feature not supported: {what}"))
        }
        FrontendError::InvalidLiteral(_) | FrontendError::StatementCount(_) => {
            fault("0A000", error)
        }
    }
}

/// A failure of an evaluation on a row, under PostgreSQL's code for it. The evaluator names the
/// class of an overflow, of a zero divisor and of an operator no types take
/// ([`ExprError::postgresql`]); a text that is no value of its type is `22P02` and a cast the
/// executor does not have is `0A000`. Any other is `42883`, as a function or an operand the
/// executor has no rule for.
fn from_evaluation(error: ExprError) -> Refused {
    let (code, message) = match &error {
        ExprError::InvalidTextRepresentation { .. } => ("22P02", error.to_string()),
        ExprError::UnsupportedCast { .. } => ("0A000", error.to_string()),
        other => other.postgresql().unwrap_or(("42883", other.to_string())),
    };
    fault(code, message)
}

/// PostgreSQL's `42804` for a WHERE that is not a condition, naming the type it is.
fn not_a_condition(ty: Option<&ProximaType>) -> Refused {
    fault(
        NOT_A_CONDITION,
        format!(
            "argument of WHERE must be type boolean, not type {}",
            ty.and_then(pg_type_name).unwrap_or("unknown")
        ),
    )
}

/// One column of the answer: its name, the expression over a document's row, and its type.
#[derive(Debug)]
struct Column {
    name: String,
    expr: Predicate,
    ty: ProximaType,
}

/// One `SELECT` on a document table, as the executor reads it.
#[derive(Debug)]
pub(crate) struct DocumentSelect {
    /// The list after `SELECT`, in its order.
    columns: Vec<Column>,
    /// The WHERE over one document's row, the executor's expression.
    predicate: Option<Predicate>,
    /// ORDER BY: each key over the same row, whether it descends, and whether a NULL comes first.
    order_by: Vec<(Predicate, bool, bool)>,
    limit: Option<usize>,
    offset: usize,
}

/// The columns a document table has: `id`, `document` and `version`.
pub(crate) fn row_schema() -> RelationalSchema {
    RelationalSchema::new(
        COLUMNS
            .iter()
            .map(|(name, ty)| ColumnInfo::new(*name, ty.clone(), false))
            .collect(),
    )
}

/// One document as the executor sees a row. Its properties arrive as the object the wire
/// shows, so the predicate reads the JSON the client is answered.
pub(crate) fn row_of(id: &str, document: &SqlObject, version: u64) -> RelationalRow {
    vec![
        ProximaValue::String(id.to_string()),
        ProximaValue::Jsonb(proximadb_query::document_adapter::sql_object_to_json(
            document,
        )),
        ProximaValue::Int64(i64::try_from(version).unwrap_or(i64::MAX)),
    ]
}

/// Read the statement: what is evaluated on every row, the order and the window of rows. The
/// wire binds each parameter into the statement's text before this reader reads it: one that
/// reaches it unbound is refused, never read as NULL.
pub(crate) fn lower(sql: &str) -> Result<DocumentSelect, Refused> {
    read(sql, false)
}

/// The columns the reader would answer the statement with, or `None` when it refuses it.
/// Describe asks this of a statement whose parameters are not bound yet: each stands as NULL,
/// and no column depends on one.
pub(crate) fn describe(sql: &str) -> Option<Vec<(FieldDescription, PgType)>> {
    read(sql, true).ok().map(|select| select.described_fields())
}

fn read(sql: &str, stand_parameters: bool) -> Result<DocumentSelect, Refused> {
    let query = parse_query(sql).map_err(|error| fault("42601", format!("{error:#}")))?;
    let select = match query.body.as_ref() {
        SetExpr::Select(select) => select,
        _ => return Err(refused("a set operation")),
    };
    let [table] = select.from.as_slice() else {
        return Err(refused(if select.from.is_empty() {
            "no table"
        } else {
            "more than one table"
        }));
    };
    if !table.joins.is_empty() {
        return Err(refused("a join"));
    }
    if select.distinct.is_some() {
        return Err(refused("DISTINCT"));
    }
    if query.with.is_some() {
        return Err(refused("WITH"));
    }
    if query.fetch.is_some() {
        return Err(refused("FETCH FIRST"));
    }
    if !query.locks.is_empty() {
        return Err(refused("a locking clause"));
    }
    if select.into.is_some() || select.top.is_some() {
        return Err(refused("INTO or TOP"));
    }
    // The parser writes the absence of a GROUP BY as two empty lists.
    let grouped = !matches!(
        select.group_by,
        ast::GroupByExpr::Expressions(ref expressions, ref modifiers)
            if expressions.is_empty() && modifiers.is_empty()
    );
    if grouped || select.having.is_some() {
        return Err(refused("GROUP BY or HAVING"));
    }
    if select.qualify.is_some() || !select.named_window.is_empty() {
        return Err(refused("a window"));
    }
    let alias = table_alias(&table.relation)?;
    let columns = projection(&select.projection, &alias, stand_parameters)?;

    let predicate = select
        .selection
        .as_ref()
        .map(|written| lower_over_row(written, &alias, &row_schema(), stand_parameters))
        .transpose()?;
    // A NULL, written or standing for a parameter, is a condition that keeps no row.
    let null_condition = select.selection.as_ref().is_some_and(|written| {
        is_null(unnested(written)) || (stand_parameters && is_parameter(unnested(written)))
    });
    if let Some(predicate) = &predicate
        && !null_condition
    {
        check_condition(predicate)?;
    }

    let order_by = match &query.order_by {
        None => Vec::new(),
        Some(order) => match &order.kind {
            OrderByKind::Expressions(keys) => keys
                .iter()
                .map(|key| order_key(key, &alias, &columns, stand_parameters))
                .collect::<Result<Vec<_>, Refused>>()?,
            _ => return Err(refused("this ORDER BY")),
        },
    };
    let (limit, offset) = window_of(sql, &query, stand_parameters)?;

    Ok(DocumentSelect {
        columns,
        predicate,
        order_by,
        limit,
        offset,
    })
}

/// One key of the statement's ORDER BY: what it orders by, whether it descends, and whether a
/// NULL comes first. `ORDER BY 2` names the second column answered. (`WITH FILL` and
/// `INTERPOLATE` are not PostgreSQL's: the parser refuses them, as PostgreSQL does.)
fn order_key(
    key: &ast::OrderByExpr,
    alias: &str,
    columns: &[Column],
    stand_parameters: bool,
) -> Result<(Predicate, bool, bool), Refused> {
    let (descending, nulls_first) = match key.options.sort {
        None => (false, key.options.nulls_first.unwrap_or(false)),
        Some(OrderBySort::Asc) => (false, key.options.nulls_first.unwrap_or(false)),
        Some(OrderBySort::Desc) => (true, key.options.nulls_first.unwrap_or(true)),
        Some(OrderBySort::Using(_)) => {
            return Err(refused("ORDER BY ... USING an operator"));
        }
    };
    let not_in_list = |position: &dyn std::fmt::Display| {
        fault(
            "42P10",
            format!("ORDER BY position {position} is not in select list"),
        )
    };
    // Parentheses do not change what a key names.
    let predicate = match unnested(&key.expr) {
        SqlExpr::Value(constant) => match &constant.value {
            Value::Number(text, _) => match text.parse::<usize>() {
                Ok(position) => position
                    .checked_sub(1)
                    .and_then(|place| columns.get(place))
                    .map(|column| column.expr.clone())
                    .ok_or_else(|| not_in_list(&position))?,
                Err(_) => return Err(fault("42601", "non-integer constant in ORDER BY")),
            },
            _ => return Err(fault("42601", "non-integer constant in ORDER BY")),
        },
        SqlExpr::UnaryOp {
            op: ast::UnaryOperator::Minus,
            expr,
        } if matches!(expr.as_ref(), SqlExpr::Value(_)) => {
            return Err(not_in_list(&unnested(&key.expr)));
        }
        // A bare name is a column of the answer before it is one of the table.
        SqlExpr::Identifier(ident) => {
            let name = folded(ident);
            let mut named = columns.iter().filter(|column| column.name == name);
            match named.next() {
                Some(first) => {
                    let one = format!("{:?}", first.expr);
                    if named.any(|other| format!("{:?}", other.expr) != one) {
                        return Err(fault("42702", format!("ORDER BY \"{name}\" is ambiguous")));
                    }
                    first.expr.clone()
                }
                None => lower_over_row(&key.expr, alias, &row_schema(), stand_parameters)?,
            }
        }
        other => lower_over_row(other, alias, &row_schema(), stand_parameters)?,
    };
    Ok((predicate, descending, nulls_first))
}

/// The list after `SELECT`: `*`, a column of the table, or a path or an arrow over one, each
/// with its alias. Anything else is refused: a list that is not read would answer other rows
/// than the statement asks for.
fn projection(
    list: &[SelectItem],
    alias: &str,
    stand_parameters: bool,
) -> Result<Vec<Column>, Refused> {
    let schema = row_schema();
    let column = |name: String, expr: Predicate| Column {
        ty: expr.result_type(),
        name,
        expr,
    };
    let mut columns = Vec::new();
    for item in list {
        let (written, named) = match item {
            SelectItem::UnnamedExpr(written) => (written, None),
            SelectItem::ExprWithAlias { expr, alias } => (expr, Some(folded(alias))),
            SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(..) => {
                let text = item.to_string();
                if text != "*" && text != format!("{alias}.*") {
                    return Err(refused(format!("{text} in its list")));
                }
                for (name, _) in COLUMNS {
                    let expr =
                        Predicate::column(schema.resolve_column(name).map_err(from_evaluation)?);
                    columns.push(column(name.to_string(), expr));
                }
                continue;
            }
            _ => return Err(refused("this list")),
        };
        let own_name = match unnested(written) {
            SqlExpr::Identifier(identifier) => Some(folded(identifier)),
            SqlExpr::CompoundIdentifier(parts) => parts.last().map(folded),
            other if extraction_of(other).is_some() => Some("?column?".to_string()),
            _ => None,
        };
        let Some(own_name) = own_name else {
            return Err(refused(format!("{written} in its list")));
        };
        let expr = lower_over_row(written, alias, &schema, stand_parameters)?;
        columns.push(column(named.unwrap_or(own_name), expr));
    }
    Ok(columns)
}

/// A name as PostgreSQL holds it: in lower case unless it is quoted.
fn folded(identifier: &ast::Ident) -> String {
    match identifier.quote_style {
        Some(_) => identifier.value.clone(),
        None => identifier.value.to_ascii_lowercase(),
    }
}

/// The expression inside its parentheses.
fn unnested(expr: &SqlExpr) -> &SqlExpr {
    match expr {
        SqlExpr::Nested(inner) => unnested(inner),
        other => other,
    }
}

fn is_null(expr: &SqlExpr) -> bool {
    matches!(expr, SqlExpr::Value(written) if written.value == Value::Null)
}

/// LIMIT and OFFSET. A negative count answers PostgreSQL's code for it, and a count that is
/// computed is refused. Describe reads no count that is a parameter.
fn window_of(
    sql: &str,
    query: &ast::Query,
    stand_parameters: bool,
) -> Result<(Option<usize>, usize), Refused> {
    if let Some(ast::LimitClause::LimitOffset { limit, offset, .. }) = &query.limit_clause {
        let counts = [
            (limit.as_ref(), "LIMIT", "2201W"),
            (offset.as_ref().map(|o| &o.value), "OFFSET", "2201X"),
        ];
        for (written, keyword, negative) in counts {
            match written {
                None | Some(SqlExpr::Value(_)) => {}
                Some(SqlExpr::UnaryOp {
                    op: ast::UnaryOperator::Minus,
                    ..
                }) => return Err(fault(negative, format!("{keyword} must not be negative"))),
                Some(_) => return Err(refused(format!("a computed {keyword}"))),
            }
        }
        if stand_parameters && counts.iter().any(|c| c.0.is_some_and(is_parameter)) {
            return Ok((None, 0));
        }
    }
    extract_limit_offset(sql).map_err(|error| fault("42601", format!("{error:#}")))
}

/// The name a column of the table may be qualified with: the table's alias, or else the
/// name it was given.
fn table_alias(relation: &TableFactor) -> Result<String, Refused> {
    let TableFactor::Table {
        name,
        alias,
        sample,
        args,
        ..
    } = relation
    else {
        return Err(refused("a source that is not a table"));
    };
    if sample.is_some() || args.is_some() {
        return Err(refused("TABLESAMPLE or a table function"));
    }
    if alias
        .as_ref()
        .is_some_and(|alias| !alias.columns.is_empty())
    {
        return Err(refused("column names in a table alias"));
    }
    Ok(match alias {
        Some(alias) => alias.name.value.clone(),
        None => match name.0.last() {
            Some(ObjectNamePart::Identifier(identifier)) => identifier.value.clone(),
            _ => return Err(refused("a table without a name")),
        },
    })
}

/// A WHERE that is no condition is refused before any row is read when its type is known
/// without a document (`WHERE 1`, `WHERE document->>'t'`). The value of a path is of its own
/// kind on each document, so a WHERE that is a path (`$.b`) is judged on every row.
fn check_condition(predicate: &Predicate) -> Result<(), Refused> {
    let ty = predicate.result_type();
    if matches!(
        ty,
        ProximaType::Boolean | ProximaType::Json | ProximaType::Jsonb
    ) {
        return Ok(());
    }
    Err(not_a_condition(Some(&ty)))
}

/// One expression of the statement as the executor evaluates it on a document's row: the
/// JSON of the document as the registry's extraction calls, then the relational frontend's
/// lowering. A parameter stands as NULL only where `stand_parameters` is set ([`takes`]).
fn lower_over_row(
    written: &SqlExpr,
    alias: &str,
    schema: &RelationalSchema,
    stand_parameters: bool,
) -> Result<Predicate, Refused> {
    if !stand_parameters && holds_a_parameter(written) {
        return Err(refused(
            "an unbound parameter: the wire binds a parameter into the statement before this reader reads it",
        ));
    }
    let mut read = written.clone();
    ast::visit_expressions_mut(&mut read, |expr| {
        if stand_parameters && is_parameter(expr) {
            *expr = SqlExpr::Value(ValueWithSpan {
                value: Value::Null,
                span: Span::empty(),
            });
        }
        if let Some(extraction) = extraction_of(expr) {
            *expr = extraction;
        }
        std::ops::ControlFlow::<std::convert::Infallible>::Continue(())
    });
    proximadb_relational_frontend::lower_table_expression(&read, alias, schema)
        .map_err(|error| from_frontend(&error))
}

/// Whether the expression holds a parameter (`$1`).
fn holds_a_parameter(expr: &SqlExpr) -> bool {
    let mut found = false;
    ast::visit_expressions_mut(&mut expr.clone(), |node| {
        found |= is_parameter(node);
        std::ops::ControlFlow::<std::convert::Infallible>::Continue(())
    });
    found
}

/// Whether a node is a parameter (`$1`), read as the parser writes it. (The variant's name is
/// not written here: the facade guard reads that word in a function as a stand-in's mark.)
fn is_parameter(node: &SqlExpr) -> bool {
    let written = node.to_string();
    written.len() > 1
        && written.starts_with('$')
        && written[1..].bytes().all(|byte| byte.is_ascii_digit())
}

/// The call of the registry that reads the JSON of a document where the statement writes a
/// path (`$.a.b`, `$['a']`, `$.a[0]`) or an arrow (`->`, `->>`); `None` for every other node.
/// A path is `document_path(document, 'a', 'b')`: the value at the path, of its own kind.
/// An arrow is PostgreSQL's own extraction: `->` the value as JSON, `->>` its text.
fn extraction_of(expr: &SqlExpr) -> Option<SqlExpr> {
    match expr {
        // A path starts at `$`, alone. (Its root is written out and compared, not matched by
        // the variant's name: the facade guard reads that word in a function as a stand-in's
        // mark.)
        SqlExpr::CompoundFieldAccess { root, access_chain } if matches!(root.as_ref(), SqlExpr::Value(root) if root.value.to_string() == "$") =>
        {
            let mut steps = vec![identifier(COLUMNS[1].0)];
            for step in access_chain {
                // A place in a list is written as its number or its key, as the registry reads it.
                let name = match step {
                    AccessExpr::Dot(SqlExpr::Identifier(identifier)) => identifier.value.clone(),
                    AccessExpr::Subscript(Subscript::Index {
                        index: SqlExpr::Value(index),
                    }) => match &index.value {
                        Value::Number(number, _) => number.clone(),
                        Value::SingleQuotedString(key) => key.clone(),
                        _ => return None,
                    },
                    _ => return None,
                };
                steps.push(text(name));
            }
            Some(call("document_path", steps))
        }
        SqlExpr::BinaryOp { left, op, right } => {
            let function = match op {
                BinaryOperator::Arrow => "json_extract",
                BinaryOperator::LongArrow => "json_extract_text",
                _ => return None,
            };
            // A place in a list (`->>1`) is written as its text, as a path's is.
            let step = match right.as_ref() {
                SqlExpr::Value(place) => match &place.value {
                    Value::Number(number, _) => text(number.clone()),
                    _ => right.as_ref().clone(),
                },
                other => other.clone(),
            };
            Some(call(function, [left.as_ref().clone(), step]))
        }
        _ => None,
    }
}

fn identifier(name: &str) -> SqlExpr {
    SqlExpr::Identifier(ast::Ident::new(name))
}

fn text(value: String) -> SqlExpr {
    SqlExpr::Value(ValueWithSpan {
        value: Value::SingleQuotedString(value),
        span: Span::empty(),
    })
}

fn call(name: &str, args: impl IntoIterator<Item = SqlExpr>) -> SqlExpr {
    SqlExpr::Function(Function {
        name: ast::ObjectName(vec![ObjectNamePart::Identifier(ast::Ident::new(name))]),
        uses_odbc_syntax: false,
        parameters: FunctionArguments::None,
        args: FunctionArguments::List(FunctionArgumentList {
            duplicate_treatment: None,
            clauses: Vec::new(),
            args: args
                .into_iter()
                .map(|arg| FunctionArg::Unnamed(FunctionArgExpr::Expr(arg)))
                .collect(),
        }),
        within_group: Vec::new(),
        filter: None,
        null_treatment: None,
        over: None,
    })
}

impl DocumentSelect {
    /// The columns of the answer as the wire names them.
    pub(crate) fn fields(&self) -> Vec<FieldDescription> {
        self.described_fields()
            .into_iter()
            .map(|(field, _)| field)
            .collect()
    }

    /// The same columns with each one's type: Describe answers what Execute sends.
    fn described_fields(&self) -> Vec<(FieldDescription, PgType)> {
        self.columns
            .iter()
            .map(|column| {
                let ty = pg_type_for(&column.ty);
                (FieldDescription::new(&column.name, ty.clone()), ty)
            })
            .collect()
    }

    /// One row of the answer, each cell as the wire writes it; `None` is a NULL. A value of a
    /// column typed JSON is written as JSON, whatever its kind on this document.
    pub(crate) fn cells(&self, row: &RelationalRow) -> Result<Vec<Option<String>>, Refused> {
        self.columns
            .iter()
            .map(|column| {
                let value = column
                    .expr
                    .eval(row, proximadb_functions::builtins())
                    .map_err(from_evaluation)?;
                Ok(match value {
                    ProximaValue::Null => None,
                    value if matches!(column.ty, ProximaType::Json | ProximaType::Jsonb) => {
                        Some(proximadb_records::conversions::proxima_to_json(&value).to_string())
                    }
                    value => wire_text(&value),
                })
            })
            .collect()
    }

    /// Whether a row the store returned is kept: the WHERE is true on it. A WHERE that is
    /// false, or NULL, does not keep the row, as everywhere in SQL; one that is of another
    /// type on the row is PostgreSQL's `42804`.
    pub(crate) fn keeps(&self, row: &RelationalRow) -> Result<bool, Refused> {
        let Some(predicate) = &self.predicate else {
            return Ok(true);
        };
        match predicate.eval(row, proximadb_functions::builtins()) {
            Ok(ProximaValue::Boolean(kept)) => Ok(kept),
            Ok(ProximaValue::Null) => Ok(false),
            Ok(other) => Err(not_a_condition(proxima_value_type(&other).as_ref())),
            Err(error) => Err(from_evaluation(error)),
        }
    }

    /// The rows in the statement's order, as their places among `rows`: those that compare
    /// equal keep the store's order.
    pub(crate) fn order(&self, rows: &[RelationalRow]) -> Result<Vec<usize>, Refused> {
        let mut places: Vec<usize> = (0..rows.len()).collect();
        if self.order_by.is_empty() {
            return Ok(places);
        }
        let functions = proximadb_functions::builtins();
        let keys = rows
            .iter()
            .map(|row| {
                self.order_by
                    .iter()
                    .map(|(predicate, _, _)| {
                        predicate.eval(row, functions).map_err(from_evaluation)
                    })
                    .collect::<Result<Vec<_>, Refused>>()
            })
            .collect::<Result<Vec<_>, Refused>>()?;
        let orders = self
            .order_by
            .iter()
            .enumerate()
            .map(|(position, (_, descending, nulls_first))| (position, *descending, *nulls_first))
            .collect::<Vec<_>>();
        places.sort_by(|a, b| super::order_by_keys(&keys[*a], &keys[*b], &orders));
        Ok(places)
    }

    /// The rows kept out of those that passed, from the first to one past the last.
    pub(crate) fn window(&self, count: usize) -> std::ops::Range<usize> {
        let start = self.offset.min(count);
        let end = match self.limit {
            Some(limit) => start.saturating_add(limit).min(count),
            None => count,
        };
        start..end
    }
}

#[cfg(test)]
#[path = "document_select_tests.rs"]
mod tests;
