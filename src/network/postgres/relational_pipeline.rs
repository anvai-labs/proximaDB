//! Bridge between the pgwire surface and the new relational
//! pipeline (algebra → planner → executor → engine). This is the
//! S5c integration point — when
//! `PROXIMADB_PGWIRE_RELATIONAL_PIPELINE=1` is set in the
//! environment, SELECT statements on tables that exist in the
//! global [`InMemoryRelationalEngine`] route through this module
//! instead of the legacy `QueryLowering` → vector-collection
//! path.
//!
//! Scope:
//!
//! - Read-only path (SELECT only). INSERT/UPDATE/DELETE on engine
//!   tables stay on the legacy path until a follow-up slice wires
//!   the write side.
//! - Tables are discovered from the engine's catalog
//!   ([`InMemoryRelationalEngine::schema_of`]).
//! - If the SQL doesn't lower cleanly (e.g. it's a pg-specific
//!   query like `SELECT current_schema()`), [`try_run_select`]
//!   returns `None` so the caller falls through to the legacy
//!   path.
//! - The engine is bootstrapped lazily once per process. When
//!   `PROXIMADB_RELATIONAL_BOOTSTRAP_DEMO_TABLE=1` is also set,
//!   a `demo_users(id BIGINT PRIMARY KEY, name TEXT, age INT)`
//!   table is seeded with 3 rows so operators can demonstrate
//!   the new path end-to-end via psql.

use crate::core::numeric_order::{DecimalRef, cmp_decimal_ref, float_order};
use crate::query::execution::{
    ExecutionControls, ExecutionPipelineResult, NativeVolcanoEngine, normalize_table_key,
};
#[cfg(feature = "datafusion-integration")]
use crate::query::execution::{QueryExecutionContext, execute_sql_with_backend};
use crate::services::ddl::is_pinned_external_layout;
use async_trait::async_trait;
use once_cell::sync::Lazy;
use proximadb_data_model::{ProximaType, ProximaValue, StatsTrust};
use proximadb_functions::builtins;
use proximadb_relational_algebra::TableId;
use proximadb_relational_engine::{
    EngineReaderFactory, InMemoryRelationalEngine, RelationalWriter,
};
use proximadb_relational_executor::{ExecError, NodeMetric, ReaderFactory};
use proximadb_relational_frontend::{CatalogLookup, LoweringDecline, lower_sql};
use proximadb_relational_planner::{
    CapabilityResolver, PhysicalPlan, Planner, StaticCapabilities, explain_physical,
    measure_geometry, stack_probe,
};
use proximadb_relational_reader::{ReaderCapabilities, ReaderError, RelationalReader, ScanContext};
use proximadb_relational_types::{ColumnInfo, Expr, ExprError, RelationalRow, RelationalSchema};
use sqlparser::ast::{
    BinaryOperator, DataType, Expr as SqlExpr, GroupByExpr, LimitClause, OrderByKind,
    Query as SqlQuery, Select, SelectItem, SetExpr, SetOperator, Statement, TableFactor,
    TableWithJoins, Value, Visit,
};
use sqlparser::dialect::{GenericDialect, PostgreSqlDialect};
use sqlparser::parser::Parser;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::Arc;

use crate::core::search::VectorFreshnessMode;
pub use crate::query::cache::olap::{
    GLOBAL_OLAP_CACHE_COORDINATOR, GLOBAL_OLAP_RESULT_CACHE, invalidate_olap_result_cache_for,
    olap_cache_coordinator, olap_result_cache,
};
use crate::query::cache::query_result_cache::{QueryKey, QueryResultCache, StructuralKey};
use crate::services::dml::DmlService;
use crate::services::record_store::TableRecordStoreRoute;
use crate::storage::tenant::context::TenantContext;
use proximadb_runtime::{OwnedPortIdentity, PortIdentity};
use proximadb_vector_query::{VectorSearchExpr, VectorSearchParams};

use super::types::PgType;

// =========================================================================
// Canonical pgvector SELECT lowering
// =========================================================================

/// Logical vector-search shape lowered from PostgreSQL's pgvector operators.
///
/// This lives at the query boundary, not in `protocol.rs`: pgwire supplies SQL
/// and identity, while the query plane owns parsing, semantics, and execution.
/// The private type deliberately exposes no second public vector API.
#[derive(Debug, Clone, PartialEq)]
struct PgVectorSelectPlan {
    search: VectorSearchExpr,
    output: Vec<PgVectorOutputColumn>,
}

#[derive(Debug, Clone, PartialEq)]
enum PgVectorOutputColumn {
    Id(String),
    Distance(String),
    Metadata { source: String, output: String },
}

impl PgVectorOutputColumn {
    fn schema_column(&self) -> ColumnInfo {
        match self {
            Self::Id(name) => ColumnInfo::new(name, ProximaType::String, false),
            Self::Distance(name) => ColumnInfo::new(name, ProximaType::Float64, false),
            Self::Metadata { output, .. } => ColumnInfo::new(output, ProximaType::Jsonb, false),
        }
    }

    fn field_description(&self) -> super::types::FieldDescription {
        match self {
            Self::Id(name) => super::types::FieldDescription::new(name, PgType::Text),
            Self::Distance(name) => super::types::FieldDescription::new(name, PgType::Float8),
            Self::Metadata { output, .. } => {
                super::types::FieldDescription::new(output, PgType::Jsonb)
            }
        }
    }
}

/// Whether `sql` is a pgvector KNN SELECT (`ORDER BY <col> <-> <vec> LIMIT
/// k`) that [`try_run_select`] would execute through a vector search service
/// — for callers that hold none, so they can reject it with a typed,
/// actionable error instead of an untyped execution failure.
///
/// True for a search that would be refused as well: it is no other route's
/// statement.
pub(crate) fn is_pgvector_knn_select(sql: &str) -> bool {
    !matches!(lower_pgvector_select(sql), Ok(None))
}

/// Apply `lower` to the search `sql` asks for; `None` when it is not one query
/// ordered by a pgvector distance. A refusal carries its SQLSTATE: 0A000 unless
/// it names another.
fn with_pgvector_search<T>(
    sql: &str,
    lower: impl FnOnce(&PgVectorSearch<'_>) -> Result<T, String>,
) -> Result<Option<T>, String> {
    let Ok(statements) = Parser::parse_sql(&PostgreSqlDialect {}, sql) else {
        return Ok(None);
    };
    let [Statement::Query(query)] = statements.as_slice() else {
        return Ok(None);
    };
    pgvector_search(query)
        .and_then(|search| search.as_ref().map(lower).transpose())
        .map_err(|error| match split_coded_error(&error) {
            Some(_) => error,
            None => coded_error("0A000", error),
        })
}

/// Lower the supported pgvector nearest-neighbour SELECT into one typed plan.
/// `Ok(None)` means the SQL is not a pgvector operator query. Once an operator
/// is present, malformed or unsupported semantics are errors; they must never
/// fall through to a string parser or silently widen a metadata predicate.
fn lower_pgvector_select(sql: &str) -> Result<Option<PgVectorSelectPlan>, String> {
    with_pgvector_search(sql, lower_pgvector_query)
}

fn lower_pgvector_query(search: &PgVectorSearch<'_>) -> Result<PgVectorSelectPlan, String> {
    let PgVectorSearch {
        ordering,
        table,
        projection,
        selection,
        limit,
    } = search;
    if !matches!(
        ordering.options.sort,
        None | Some(sqlparser::ast::OrderBySort::Asc)
    ) {
        return Err("pgvector nearest-neighbour ORDER BY must be ascending".to_string());
    }
    let (vector_column, query_vector) = pgvector_operands(ordering.left, ordering.right)?;

    let top_k = parse_positive_usize(limit, "LIMIT")?;
    let top_k = u32::try_from(top_k)
        .map_err(|_| "pgvector LIMIT exceeds the supported u32 result cardinality".to_string())?;
    // Shared server top_k cap (TD-SECSCAN-1 §5).
    proximadb_search_types::top_k_limit::check_top_k(u64::from(top_k))
        .map_err(|e| format!("pgvector LIMIT: {e}"))?;

    let filter = selection.map(lower_vector_filter).transpose()?;
    let output = lower_pgvector_projection(projection, ordering, Operands::Bound)?;

    Ok(PgVectorSelectPlan {
        search: VectorSearchExpr {
            collection: table.to_string(),
            vector_column: Some(vector_column),
            query_vector,
            top_k,
            threshold: None,
            metric: ordering.metric,
            filter,
            params: VectorSearchParams::default(),
        },
        output,
    })
}

/// The pgvector distance a query orders by.
struct PgVectorOrdering<'a> {
    metric: proximadb_distance_types::DistanceMetric,
    left: &'a SqlExpr,
    right: &'a SqlExpr,
    options: &'a sqlparser::ast::OrderByOptions,
}

/// The parts of a pgvector search. Every other clause has been refused.
struct PgVectorSearch<'a> {
    ordering: PgVectorOrdering<'a>,
    table: &'a sqlparser::ast::ObjectName,
    projection: &'a [SelectItem],
    selection: Option<&'a SqlExpr>,
    limit: &'a SqlExpr,
}

/// Whether every parameter of the statement has its value yet.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operands {
    /// The statement runs: an operand that is no vector is an error.
    Bound,
    /// The statement is described before Bind: an operand without a value is
    /// compared when the statement runs.
    MayBeUnbound,
}

/// The parts of the query, when it is a pgvector search. The search reads one
/// table and returns its nearest rows, so a clause it would drop is an error:
/// the answer would be to another question. The three patterns name every field
/// the parser has, so a clause it learns later does not compile until it is
/// handled here.
fn pgvector_search(query: &SqlQuery) -> Result<Option<PgVectorSearch<'_>>, String> {
    let Some(ordering) = pgvector_ordering(query)? else {
        return Ok(None);
    };
    let SqlQuery {
        with,
        body,
        order_by,
        limit_clause,
        fetch,
        locks,
        for_clause,
        settings,
        format_clause,
        pipe_operators,
    } = query;
    let SetExpr::Select(select) = body.as_ref() else {
        return Err("pgvector operators require a simple SELECT body".to_string());
    };
    let Select {
        select_token: _,
        // A hint changes no answer.
        optimizer_hints: _,
        distinct,
        select_modifiers,
        top,
        // Where the clause was written; the clause itself is below.
        top_before_distinct: _,
        projection,
        exclude,
        into,
        from,
        lateral_views,
        prewhere,
        selection,
        connect_by,
        group_by,
        cluster_by,
        distribute_by,
        sort_by,
        having,
        named_window,
        qualify,
        window_before_qualify: _,
        value_table_mode,
        flavor: _,
    } = select.as_ref();
    let [from] = from.as_slice() else {
        return Err("pgvector operators require exactly one source collection".to_string());
    };
    if !from.joins.is_empty() {
        return Err(
            "pgvector operator JOINs must use vector_search(...) in the relational pipeline"
                .to_string(),
        );
    }
    let TableFactor::Table {
        name: table,
        alias,
        args: None,
        with_hints,
        version,
        with_ordinality,
        partitions,
        json_path,
        sample,
        index_hints,
    } = &from.relation
    else {
        return Err("pgvector operators require a collection table source".to_string());
    };
    let grouped = match group_by {
        GroupByExpr::All(_) => true,
        GroupByExpr::Expressions(exprs, modifiers) => !exprs.is_empty() || !modifiers.is_empty(),
    };
    let filled = order_by.as_ref().is_some_and(|order_by| {
        order_by.interpolate.is_some()
            || matches!(&order_by.kind, OrderByKind::Expressions(exprs)
                if exprs.iter().any(|order| order.with_fill.is_some()))
    });
    let dropped = [
        ("WITH", with.is_some()),
        ("FETCH", fetch.is_some()),
        ("FOR UPDATE or FOR SHARE", !locks.is_empty()),
        ("FOR", for_clause.is_some()),
        ("SETTINGS", settings.is_some()),
        ("FORMAT", format_clause.is_some()),
        ("pipe operators", !pipe_operators.is_empty()),
        (
            "DISTINCT",
            matches!(
                distinct,
                Some(sqlparser::ast::Distinct::Distinct | sqlparser::ast::Distinct::On(_))
            ),
        ),
        ("SELECT modifiers", select_modifiers.is_some()),
        ("TOP", top.is_some()),
        ("EXCLUDE", exclude.is_some()),
        ("INTO", into.is_some()),
        ("LATERAL VIEW", !lateral_views.is_empty()),
        ("PREWHERE", prewhere.is_some()),
        ("CONNECT BY", !connect_by.is_empty()),
        ("GROUP BY", grouped),
        ("CLUSTER BY", !cluster_by.is_empty()),
        ("DISTRIBUTE BY", !distribute_by.is_empty()),
        ("SORT BY", !sort_by.is_empty()),
        ("HAVING", having.is_some()),
        ("WINDOW", !named_window.is_empty()),
        ("QUALIFY", qualify.is_some()),
        ("SELECT AS", value_table_mode.is_some()),
        (
            "column names in the table alias",
            alias
                .as_ref()
                .is_some_and(|alias| !alias.columns.is_empty()),
        ),
        ("table hints", !with_hints.is_empty()),
        ("a table version", version.is_some()),
        ("WITH ORDINALITY", *with_ordinality),
        ("PARTITION", !partitions.is_empty()),
        ("a path into the table", json_path.is_some()),
        ("TABLESAMPLE", sample.is_some()),
        ("index hints", !index_hints.is_empty()),
        ("NULLS FIRST", ordering.options.nulls_first == Some(true)),
        ("WITH FILL", filled),
    ];
    if let Some((clause, _)) = dropped.iter().find(|(_, present)| *present) {
        return Err(format!("pgvector search does not support {clause}"));
    }
    let limit = match limit_clause {
        Some(LimitClause::LimitOffset {
            limit: Some(limit),
            offset: None,
            limit_by,
        }) if limit_by.is_empty() => limit,
        None
        | Some(LimitClause::LimitOffset {
            limit: None,
            offset: None,
            ..
        }) => {
            return Err("pgvector search requires a LIMIT".to_string());
        }
        Some(_) => {
            return Err("pgvector search supports LIMIT without OFFSET or LIMIT BY".to_string());
        }
    };
    Ok(Some(PgVectorSearch {
        ordering,
        table,
        projection,
        selection: selection.as_ref(),
        limit,
    }))
}

/// The distance the query orders by, written as the operator itself or, as
/// PostgreSQL reads a bare name or number in ORDER BY, as the alias or the
/// position of a projected distance. `None` when no ordering expression is a
/// pgvector distance. Literal/comment text is deliberately irrelevant to this
/// routing decision.
fn pgvector_ordering(query: &SqlQuery) -> Result<Option<PgVectorOrdering<'_>>, String> {
    let Some(order_by) = query.order_by.as_ref() else {
        return Ok(None);
    };
    let OrderByKind::Expressions(order_exprs) = &order_by.kind else {
        return Ok(None);
    };
    let projection = match query.body.as_ref() {
        SetExpr::Select(select) => select.projection.as_slice(),
        _ => &[],
    };
    let mut ordering = None;
    for order in order_exprs {
        let Some((metric, left, right)) =
            pgvector_distance_expr(ordered_output(&order.expr, projection)?)
        else {
            continue;
        };
        ordering.get_or_insert(PgVectorOrdering {
            metric,
            left,
            right,
            options: &order.options,
        });
    }
    let Some(ordering) = ordering else {
        return Ok(None);
    };
    if order_exprs.len() != 1 {
        return Err(
            "pgvector search requires exactly one distance expression in ORDER BY".to_string(),
        );
    }
    Ok(Some(ordering))
}

/// The projected expression an ORDER BY item names by output name or position,
/// or the item itself when it names none. As in PostgreSQL, a name that two
/// different outputs carry is ambiguous; it is an error here when one of them
/// is a distance.
fn ordered_output<'a>(
    expr: &'a SqlExpr,
    projection: &'a [SelectItem],
) -> Result<&'a SqlExpr, String> {
    let named = match expr {
        SqlExpr::Identifier(name) => {
            let mut outputs = projection
                .iter()
                .filter(|item| {
                    output_name(item).is_some_and(|output| same_identifier(output, name))
                })
                .filter_map(output_expr);
            let first = outputs.next();
            if let Some(first) = first {
                let is_distance = |expr: &SqlExpr| pgvector_distance_expr(expr).is_some();
                for other in outputs {
                    if other != first && (is_distance(first) || is_distance(other)) {
                        return Err(coded_error(
                            "42702",
                            format!("ORDER BY {name} is ambiguous"),
                        ));
                    }
                }
            }
            first
        }
        SqlExpr::Value(value) => match &value.value {
            Value::Number(position, _) => position
                .parse::<usize>()
                .ok()
                .and_then(|position| projection.get(position.checked_sub(1)?))
                .and_then(output_expr),
            _ => None,
        },
        _ => None,
    };
    Ok(named.unwrap_or(expr))
}

fn output_expr(item: &SelectItem) -> Option<&SqlExpr> {
    match item {
        SelectItem::ExprWithAlias { expr, .. } | SelectItem::UnnamedExpr(expr) => Some(expr),
        _ => None,
    }
}

/// The name a projected item has in the result: its alias, or its column's name.
fn output_name(item: &SelectItem) -> Option<&sqlparser::ast::Ident> {
    match item {
        SelectItem::ExprWithAlias { alias, .. } => Some(alias),
        SelectItem::UnnamedExpr(SqlExpr::Identifier(name)) => Some(name),
        SelectItem::UnnamedExpr(SqlExpr::CompoundIdentifier(parts)) => parts.last(),
        _ => None,
    }
}

/// PostgreSQL folds an unquoted identifier to lower case and keeps a quoted one.
fn same_identifier(a: &sqlparser::ast::Ident, b: &sqlparser::ast::Ident) -> bool {
    let folded = |ident: &sqlparser::ast::Ident| match ident.quote_style {
        Some(_) => ident.value.clone(),
        None => ident.value.to_ascii_lowercase(),
    };
    folded(a) == folded(b)
}

/// `expr` as a pgvector distance: its metric and its two operands. A cast to a
/// floating-point type keeps the order; any other cast changes what the
/// statement sorts by, so such an expression is not the distance.
fn pgvector_distance_expr(
    expr: &SqlExpr,
) -> Option<(proximadb_distance_types::DistanceMetric, &SqlExpr, &SqlExpr)> {
    match expr {
        SqlExpr::Nested(expr) => pgvector_distance_expr(expr),
        SqlExpr::Cast {
            expr,
            data_type:
                DataType::Float(_)
                | DataType::Float4
                | DataType::Float8
                | DataType::Real
                | DataType::Double(_)
                | DataType::DoublePrecision,
            ..
        } => pgvector_distance_expr(expr),
        SqlExpr::BinaryOp { left, op, right } => {
            pgvector_metric(op).map(|metric| (metric, left.as_ref(), right.as_ref()))
        }
        _ => None,
    }
}

/// The vector column and the query vector of a pgvector distance.
fn pgvector_operands(left: &SqlExpr, right: &SqlExpr) -> Result<(String, Vec<f32>), String> {
    let vector_column = sql_column_name(left)
        .ok_or_else(|| "pgvector distance left operand must be a vector column".to_string())?;
    let query_vector = parse_vector_expr(right)?;
    if query_vector.is_empty() {
        return Err("pgvector query vector must not be empty".to_string());
    }
    Ok((vector_column, query_vector))
}

fn pgvector_metric(operator: &BinaryOperator) -> Option<proximadb_distance_types::DistanceMetric> {
    match operator {
        BinaryOperator::LtDashGt => Some(proximadb_distance_types::DistanceMetric::L2),
        BinaryOperator::Spaceship => Some(proximadb_distance_types::DistanceMetric::Cosine),
        BinaryOperator::Custom(operator) if operator == "<#>" => {
            Some(proximadb_distance_types::DistanceMetric::InnerProduct)
        }
        _ => None,
    }
}

fn lower_pgvector_projection(
    projection: &[SelectItem],
    ordering: &PgVectorOrdering<'_>,
    operands: Operands,
) -> Result<Vec<PgVectorOutputColumn>, String> {
    if matches!(projection, [SelectItem::Wildcard(_)]) {
        return Ok(vec![
            PgVectorOutputColumn::Id("id".to_string()),
            PgVectorOutputColumn::Distance("distance".to_string()),
            PgVectorOutputColumn::Metadata {
                source: "metadata".to_string(),
                output: "metadata".to_string(),
            },
        ]);
    }

    projection
        .iter()
        .map(|item| {
            let (expr, alias) = match item {
                SelectItem::UnnamedExpr(expr) => (expr, None),
                SelectItem::ExprWithAlias { expr, alias } => (expr, Some(alias.value.as_str())),
                _ => return Err(format!("unsupported pgvector projection: {item}")),
            };
            if let Some(column) = sql_column_name(expr) {
                return match column.to_ascii_lowercase().as_str() {
                    "id" => Ok(PgVectorOutputColumn::Id(
                        alias.unwrap_or(column.as_str()).to_string(),
                    )),
                    "payload" | "metadata" => Ok(PgVectorOutputColumn::Metadata {
                        source: column.clone(),
                        output: alias.unwrap_or(column.as_str()).to_string(),
                    }),
                    _ => Err(format!("unsupported pgvector projection column: {column}")),
                };
            }
            let Some((metric, left, right)) = pgvector_distance_expr(expr) else {
                return Err(format!("unsupported pgvector projection: {item}"));
            };
            if metric != ordering.metric {
                return Err("projected vector distance must use the ORDER BY metric".to_string());
            }
            // The search computes one distance per row: the ordering's. Another
            // column or vector here would be answered with that distance.
            let same_column = matches!(
                (sql_column_name(left), sql_column_name(ordering.left)),
                (Some(projected), Some(ordered)) if projected.eq_ignore_ascii_case(&ordered)
            );
            let same_vector = uncast(right) == uncast(ordering.right)
                || match (parse_vector_expr(right), parse_vector_expr(ordering.right)) {
                    (Ok(projected), Ok(ordered)) => projected == ordered,
                    _ => operands == Operands::MayBeUnbound,
                };
            if !same_column || !same_vector {
                return Err(
                    "projected vector distance must be the distance in ORDER BY: the same column \
                     and the same query vector"
                        .to_string(),
                );
            }
            Ok(PgVectorOutputColumn::Distance(
                alias.unwrap_or("distance").to_string(),
            ))
        })
        .collect()
}

pub(super) fn describe_pgvector_select(
    sql: &str,
) -> Result<Option<Vec<super::types::FieldDescription>>, String> {
    with_pgvector_search(sql, |search| {
        Ok(
            lower_pgvector_projection(search.projection, &search.ordering, Operands::MayBeUnbound)?
                .iter()
                .map(PgVectorOutputColumn::field_description)
                .collect(),
        )
    })
}

fn sql_column_name(expr: &SqlExpr) -> Option<String> {
    match expr {
        SqlExpr::Identifier(ident) => Some(ident.value.clone()),
        SqlExpr::CompoundIdentifier(parts) => parts.last().map(|ident| ident.value.clone()),
        SqlExpr::Nested(expr) => sql_column_name(expr),
        _ => None,
    }
}

fn uncast(expr: &SqlExpr) -> &SqlExpr {
    match expr {
        SqlExpr::Cast { expr, .. } | SqlExpr::Nested(expr) => uncast(expr),
        _ => expr,
    }
}

fn sql_string(expr: &SqlExpr) -> Option<&str> {
    let SqlExpr::Value(value) = uncast(expr) else {
        return None;
    };
    match &value.value {
        Value::SingleQuotedString(value)
        | Value::EscapedStringLiteral(value)
        | Value::DoubleQuotedString(value) => Some(value.as_str()),
        _ => None,
    }
}

fn parse_vector_expr(expr: &SqlExpr) -> Result<Vec<f32>, String> {
    let literal = sql_string(expr)
        .ok_or_else(|| "pgvector query operand must be a bound or literal vector".to_string())?;
    let values = literal
        .trim()
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .ok_or_else(|| "pgvector literal must use [x,y,...] syntax".to_string())?;
    values
        .split(',')
        .map(|value| {
            let parsed = value
                .trim()
                .parse::<f32>()
                .map_err(|error| format!("invalid pgvector component `{value}`: {error}"))?;
            if !parsed.is_finite() {
                return Err(format!(
                    "invalid pgvector component `{value}`: value must be finite"
                ));
            }
            Ok(parsed)
        })
        .collect()
}

fn parse_positive_usize(expr: &SqlExpr, label: &str) -> Result<usize, String> {
    let value = match uncast(expr) {
        SqlExpr::Value(value) => match &value.value {
            Value::Number(value, _) | Value::SingleQuotedString(value) => value.as_str(),
            _ => return Err(format!("{label} must be a positive integer")),
        },
        _ => return Err(format!("{label} must be a positive integer")),
    };
    let parsed = value
        .parse::<usize>()
        .map_err(|_| format!("{label} must be a positive integer"))?;
    if parsed == 0 {
        return Err(format!("{label} must be greater than zero"));
    }
    Ok(parsed)
}

fn lower_vector_filter(
    expr: &SqlExpr,
) -> Result<proximadb_filter_expression::FilterExpression, String> {
    use proximadb_filter_expression::{ComparisonOperator, FilterExpression};

    let SqlExpr::BinaryOp { left, op, right } = uncast(expr) else {
        return Err(format!("unsupported vector-search filter: {expr}"));
    };
    match op {
        BinaryOperator::And => Ok(FilterExpression::And(vec![
            lower_vector_filter(left)?,
            lower_vector_filter(right)?,
        ])),
        BinaryOperator::Or => Ok(FilterExpression::Or(vec![
            lower_vector_filter(left)?,
            lower_vector_filter(right)?,
        ])),
        BinaryOperator::Eq
        | BinaryOperator::NotEq
        | BinaryOperator::Gt
        | BinaryOperator::GtEq
        | BinaryOperator::Lt
        | BinaryOperator::LtEq => {
            let field = vector_filter_field(left)
                .ok_or_else(|| format!("unsupported vector-search filter field: {left}"))?;
            let value = vector_filter_value(right)
                .ok_or_else(|| format!("unsupported vector-search filter value: {right}"))?;
            let operator = match op {
                BinaryOperator::Eq => ComparisonOperator::Equals,
                BinaryOperator::NotEq => ComparisonOperator::NotEquals,
                BinaryOperator::Gt => ComparisonOperator::GreaterThan,
                BinaryOperator::GtEq => ComparisonOperator::GreaterThanOrEqual,
                BinaryOperator::Lt => ComparisonOperator::LessThan,
                BinaryOperator::LtEq => ComparisonOperator::LessThanOrEqual,
                _ => return Err(format!("unsupported vector-search filter: {expr}")),
            };
            Ok(FilterExpression::Comparison {
                field,
                operator,
                value,
            })
        }
        _ => Err(format!("unsupported vector-search filter: {expr}")),
    }
}

fn vector_filter_field(expr: &SqlExpr) -> Option<String> {
    if let Some(field) = sql_column_name(expr) {
        return Some(field);
    }
    if let SqlExpr::Function(function) = uncast(expr) {
        let name = function.name.to_string().to_ascii_lowercase();
        if matches!(
            name.rsplit('.').next(),
            Some("json_extract_text" | "json_extract_path_text")
        ) && let sqlparser::ast::FunctionArguments::List(arguments) = &function.args
            && arguments.clauses.is_empty()
            && arguments.args.len() >= 2
        {
            let mut args = arguments.args.iter().filter_map(|argument| match argument {
                sqlparser::ast::FunctionArg::Unnamed(sqlparser::ast::FunctionArgExpr::Expr(
                    expr,
                )) => Some(expr),
                _ => None,
            });
            let container = sql_column_name(args.next()?)?;
            let path = args.map(sql_string).collect::<Option<Vec<_>>>()?;
            if !path.is_empty() {
                return Some(format!("{container}.{}", path.join(".")));
            }
        }
    }
    let SqlExpr::BinaryOp { left, op, right } = uncast(expr) else {
        return None;
    };
    if !matches!(op, BinaryOperator::LongArrow) {
        return None;
    }
    let container = sql_column_name(left)?;
    if !matches!(
        container.to_ascii_lowercase().as_str(),
        "payload" | "metadata"
    ) {
        return None;
    }
    sql_string(right).map(|field| format!("{container}.{field}"))
}

fn vector_filter_value(expr: &SqlExpr) -> Option<serde_json::Value> {
    let SqlExpr::Value(value) = uncast(expr) else {
        return None;
    };
    match &value.value {
        Value::SingleQuotedString(value)
        | Value::EscapedStringLiteral(value)
        | Value::DoubleQuotedString(value) => Some(serde_json::Value::String(value.clone())),
        Value::Number(value, _) => value
            .parse::<i64>()
            .map(serde_json::Value::from)
            .or_else(|_| value.parse::<f64>().map(serde_json::Value::from))
            .ok(),
        Value::Boolean(value) => Some(serde_json::Value::Bool(*value)),
        Value::Null => Some(serde_json::Value::Null),
        _ => None,
    }
}

async fn execute_pgvector_plan(
    plan: PgVectorSelectPlan,
    dml: Option<&Arc<DmlService>>,
    vector_ops: Arc<dyn proximadb_runtime::VectorOpsPort>,
    identity: PortIdentity<'_>,
    tenant_context: Option<&TenantContext>,
    controls: ExecutionControls,
) -> Result<ExecutionPipelineResult, String> {
    controls
        .check_cancelled()
        .map_err(|error| error.to_string())?;
    // Catalog tables search their authoritative TableRecordStore primary. Native
    // collections search VectorOps. The catalog existence check is the one route
    // decision; there is no dual read and no empty-result fallback between stores.
    let results = if let Some(dml) = dml {
        let vector_column =
            plan.search.vector_column.as_deref().ok_or_else(|| {
                "pgvector table search requires a named vector column".to_string()
            })?;
        let requested_metadata: Vec<String> = plan
            .output
            .iter()
            .filter_map(|column| match column {
                PgVectorOutputColumn::Metadata { source, .. }
                    if !source.eq_ignore_ascii_case("metadata") =>
                {
                    Some(source.clone())
                }
                _ => None,
            })
            .collect();
        let metadata_columns = (!plan.output.iter().any(|column| {
            matches!(column, PgVectorOutputColumn::Metadata { source, .. } if source.eq_ignore_ascii_case("metadata"))
        }))
        .then_some(requested_metadata.as_slice());
        let exact = match dml
            .search_table_vectors_exact(
                &plan.search.collection,
                vector_column,
                &plan.search.query_vector,
                plan.search.top_k as usize,
                plan.search.filter.as_ref(),
                plan.search.metric,
                metadata_columns,
                tenant_context,
                identity,
                &controls,
            )
            .await
        {
            // A catalog entry this tenant may not see is no catalog table for
            // it: fall through to the collection path, which answers exactly
            // as for a name that does not exist.
            Err(error) if proximadb_catalog::TableNotVisible::is(&error) => None,
            other => {
                other.map_err(|error| format!("catalog-table vector search failed: {error}"))?
            }
        };
        match exact {
            Some(results) => results,
            None => vector_ops
                .unified_search_native(&plan.search, identity)
                .await
                .map_err(|error| format!("native collection vector search failed: {error}"))?,
        }
    } else {
        vector_ops
            .unified_search_native(&plan.search, identity)
            .await
            .map_err(|error| format!("native collection vector search failed: {error}"))?
    };

    let schema = RelationalSchema::new(
        plan.output
            .iter()
            .map(PgVectorOutputColumn::schema_column)
            .collect(),
    );
    let rows = results
        .into_iter()
        .map(|record| {
            plan.output
                .iter()
                .map(|column| match column {
                    PgVectorOutputColumn::Id(_) => Ok(ProximaValue::String(record.id.clone())),
                    PgVectorOutputColumn::Distance(_) => {
                        pgvector_distance(&record, plan.search.metric).map(ProximaValue::Float64)
                    }
                    PgVectorOutputColumn::Metadata { source, .. }
                        if source.eq_ignore_ascii_case("metadata") =>
                    {
                        serde_json::to_value(&record.metadata)
                            .map(ProximaValue::Jsonb)
                            .map_err(|error| format!("vector metadata conversion failed: {error}"))
                    }
                    PgVectorOutputColumn::Metadata { source, .. } => Ok(record
                        .metadata
                        .get(source)
                        .cloned()
                        .unwrap_or(ProximaValue::Null)),
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .collect::<Result<Vec<_>, String>>()?;
    ExecutionPipelineResult { schema, rows }
        .enforce_row_limit(controls.max_rows)
        .map_err(|error| error.to_string())
}

fn pgvector_distance(
    record: &proximadb_search_types::results::OptimizedSearchRecord,
    metric: proximadb_distance_types::DistanceMetric,
) -> Result<f64, String> {
    let expected = crate::services::dml::kernel_distance_metric(metric);
    let semantic = record.semantic_similarity.as_ref().ok_or_else(|| {
        format!(
            "vector search result '{}' omitted the requested {metric} distance",
            record.id
        )
    })?;
    if semantic.metric != expected {
        return Err(format!(
            "vector search result '{}' used {:?}, expected {:?}",
            record.id, semantic.metric, expected
        ));
    }
    Ok(semantic.distance as f64)
}

// =========================================================================
// Process-wide engine
// =========================================================================

/// Process-wide [`InMemoryRelationalEngine`] used by the new
/// pipeline. Initialised on first access. **Single-process only**:
/// real distribution will replace this with a SharedServices-owned
/// engine; for the MVP wire-in (S5c) this static keeps the
/// integration self-contained.
pub static GLOBAL_ENGINE: Lazy<Arc<InMemoryRelationalEngine>> = Lazy::new(|| {
    let engine = InMemoryRelationalEngine::new();
    if std::env::var("PROXIMADB_RELATIONAL_BOOTSTRAP_DEMO_TABLE").is_ok() {
        bootstrap_demo_table(&engine);
    }
    engine
});

fn bootstrap_demo_table(engine: &Arc<InMemoryRelationalEngine>) {
    let schema = RelationalSchema::new(vec![
        ColumnInfo::new("id", ProximaType::Int64, false),
        ColumnInfo::new("name", ProximaType::String, true),
        ColumnInfo::new("age", ProximaType::Int32, true),
    ]);
    if engine.create_table("demo_users", schema, vec![0]).is_ok() {
        let _ = engine.insert_rows(
            "demo_users",
            vec![
                vec![
                    ProximaValue::Int64(1),
                    ProximaValue::String("alice".into()),
                    ProximaValue::Int32(30),
                ],
                vec![
                    ProximaValue::Int64(2),
                    ProximaValue::String("bob".into()),
                    ProximaValue::Int32(25),
                ],
                vec![
                    ProximaValue::Int64(3),
                    ProximaValue::String("carol".into()),
                    ProximaValue::Int32(40),
                ],
            ],
        );
    }
}

/// Cheap canonical-WAL LSN read — the Strong-freshness anchor (ADR-051 D2 /
/// ADR-046). Returns `0` when WAL-manifest tracking is unavailable, which makes
/// Strong lookups bypass (never serve) — the safe default. Same source as the
/// vector-search path (`services::operations::vectors::legacy`).
async fn current_canonical_lsn() -> u64 {
    match crate::storage::persistence::write_ahead_log::manifest::get_service() {
        Some(svc) => svc.current_lsn().await,
        None => 0,
    }
}

/// Stamp a freshly-executed OLAP result into the result cache under its
/// structural key, with the LSN it was computed at. No-op when the cache is
/// disabled or LSN tracking is unavailable (`current_lsn == 0` → never
/// Strong-eligible, so don't waste a slot).
fn populate_olap_result_cache(
    cache: Option<&QueryResultCache<ExecutionPipelineResult>>,
    skey: &StructuralKey,
    lsn: u64,
    result: ExecutionPipelineResult,
    deps_table_keys: &HashMap<String, PreparedTable>,
) {
    let Some(cache) = cache else {
        return;
    };
    let computed_at_lsn = (lsn != 0).then_some(lsn);
    let deps: Vec<String> = deps_table_keys.keys().cloned().collect();
    if let Err(e) = cache.insert_fresh(skey.clone(), result, deps, computed_at_lsn) {
        tracing::debug!(
            target: "proximadb::pgwire::result_cache",
            error = ?e,
            "failed to cache OLAP result"
        );
    }
}

// =========================================================================
// FROM-less SELECT: evaluated by the DataFusion engine
// =========================================================================

/// `PROXIMADB_PGWIRE_RELATIONAL_PIPELINE=0`: the opt-out that forces pgwire's
/// legacy path.
fn relational_pipeline_disabled() -> bool {
    std::env::var("PROXIMADB_PGWIRE_RELATIONAL_PIPELINE")
        .ok()
        .as_deref()
        == Some("0")
}

/// Whether this build evaluates a FROM-less SELECT with the DataFusion engine.
/// It takes the engine (`datafusion-integration`, on by default) and the
/// pipeline itself: with the opt-out above set, pgwire answers such a
/// statement with its text echo, as it always did.
pub(super) fn constant_selects_are_evaluated() -> bool {
    cfg!(feature = "datafusion-integration") && !relational_pipeline_disabled()
}

/// The table functions the DataFusion floor registers. Each reads a
/// collection, so a FROM-less SELECT that calls one is never a constant select.
const REGISTERED_TABLE_FUNCTIONS: [&str; 4] = [
    "vector_search",
    "graph_traverse",
    "timeseries_range",
    "documents",
];

/// Is `sql` a constant select — a SELECT that reads no relation?
///
/// True for exactly one `Query` whose every `SELECT` has no `FROM` and names
/// no relation anywhere, directly or inside an expression:
///
/// - no subquery at any depth (a scalar subquery, `EXISTS`, `IN (SELECT …)`,
///   a CTE, a function argument), which can read a relation;
/// - no `FROM` item, table function call or wildcard (`*`, `t.*`) and no
///   qualified reference (`t.col`) — each names a relation;
/// - a plain `SELECT` body, a parenthesised `SELECT` (`(SELECT 1) LIMIT 1`), or
///   a set operation whose every operand is a plain or parenthesised `SELECT`
///   or a `VALUES` list (`SELECT 1 UNION SELECT 2`, `(SELECT 1) UNION SELECT 2`,
///   `SELECT 1 UNION (SELECT 2)`, `SELECT 1 UNION VALUES (2)`); a `TABLE t`
///   operand, a bare `VALUES` statement and data-changing bodies are not
///   evaluated here;
/// - no CTE and no pipe operator (`SELECT 1 |> WHERE 1 = 1`).
///
/// A bare identifier (`SELECT nosuch_col`) is a column reference that cannot
/// resolve without a `FROM`; the engine answers it, with PostgreSQL's 42703.
/// Also true for a `SELECT` with no `FROM` clause that does not parse: the
/// engine reports the syntax error (42601). Also true for a FROM-less SELECT
/// past the bounds of [`from_less_select`], which the pipeline refuses with
/// 54001 without planning it. Everything else is false and keeps the path it
/// had.
pub(super) fn is_constant_select(sql: &str) -> bool {
    matches!(
        from_less_select(sql),
        FromLessSelect::Evaluated | FromLessSelect::Unparsed | FromLessSelect::TooComplex
    )
}

use crate::query::sql_frontend::admission::ShapeSize;
pub(super) use crate::query::sql_frontend::admission::{
    MAX_OPERATORS as FROM_LESS_MAX_OPERATORS, MAX_PARENTHESIS_NESTING,
    MAX_SET_OPERANDS as FROM_LESS_MAX_OPERANDS, STATEMENT_TOO_COMPLEX, is_literal_token,
};

/// PostgreSQL MaxTupleAttributeNumber. Count actual targets per operand
/// rather than separators inside expressions or across a UNION.
const FROM_LESS_MAX_COLUMNS: usize = 1664;

/// The message of [`STATEMENT_TOO_COMPLEX`].
pub(super) fn statement_too_complex_message() -> String {
    format!(
        "statement too complex: a SELECT without FROM may have at most \
         {FROM_LESS_MAX_COLUMNS} columns per SELECT, {FROM_LESS_MAX_OPERANDS} operands in a set operation, \
         {FROM_LESS_MAX_OPERATORS} operators and {MAX_PARENTHESIS_NESTING} levels of \
         parentheses"
    )
}

/// What a statement is to the FROM-less SELECT path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FromLessSelect {
    /// Not a SELECT without FROM.
    No,
    /// A SELECT without FROM that names no relation: the engine evaluates it.
    Evaluated,
    /// A SELECT without FROM that names a relation, a wildcard or a subquery.
    Refused,
    /// Text that does not parse, `SELECT` its first word and no `FROM` clause
    /// in it: the engine reports its syntax error.
    Unparsed,
    /// A SELECT without FROM past the bounds: refused with 54001 before
    /// anything walks it.
    TooComplex,
}

/// Classify `sql` for the FROM-less SELECT path.
///
/// The parse tree of a long operator chain or set operation is as deep as the
/// chain is long, and every walk of it recurses once per level: the relation
/// check below, the engine's planner, and dropping the tree itself — one
/// statement deep enough (`SELECT 1 UNION SELECT 1 …` with 2,000 operands,
/// `SELECT 1 + 1 + …` with 20,000 terms) overflowed a worker's stack and
/// aborted the server. The statement's size is therefore read off its tokens
/// first, and a SELECT without `FROM` past the bounds is refused there, before
/// anything parses it: [`from_less_select_is_too_complex`] is the same reading
/// for pgwire's entry points. Within the bounds the tree is shallow enough
/// for the walks below, and the set operation's spine is followed with a loop
/// anyway. A statement with a `FROM` is not measured: it keeps the path it
/// had.
pub(super) fn from_less_select(sql: &str) -> FromLessSelect {
    use sqlparser::tokenizer::Tokenizer;

    let Ok(tokens) = Tokenizer::new(&GenericDialect {}, sql).tokenize() else {
        return FromLessSelect::No;
    };
    if too_complex_by_tokens(&tokens) {
        return FromLessSelect::TooComplex;
    }
    let statements = match Parser::parse_sql(&GenericDialect {}, sql) {
        Ok(statements) => statements,
        Err(_) if select_without_from_clause(&tokens) => return FromLessSelect::Unparsed,
        Err(_) => return FromLessSelect::No,
    };
    let [Statement::Query(query)] = statements.as_slice() else {
        return FromLessSelect::No;
    };
    if query.with.is_some()
        || !body_is_select_query(query.body.as_ref())
        || !body_has_no_from(query.body.as_ref())
    {
        return FromLessSelect::No;
    }
    // Width is an AST property. Check it after the token depth guard
    // and before planning, on both the Describe and Execute paths.
    let mut pending = vec![query.body.as_ref()];
    while let Some(body) = pending.pop() {
        match body {
            SetExpr::Select(select) if select.projection.len() > FROM_LESS_MAX_COLUMNS => {
                return FromLessSelect::TooComplex;
            }
            SetExpr::Query(inner) => pending.push(inner.body.as_ref()),
            SetExpr::SetOperation { left, right, .. } => {
                pending.push(left.as_ref());
                pending.push(right.as_ref());
            }
            _ => {}
        }
    }
    if query_names_no_relation(query) {
        FromLessSelect::Evaluated
    } else {
        FromLessSelect::Refused
    }
}

/// A SELECT without a `FROM` clause, past the bounds: read off the tokens
/// alone, so that nothing has to parse the statement to know it is refused.
fn too_complex_by_tokens(tokens: &[sqlparser::tokenizer::Token]) -> bool {
    ShapeSize::of(tokens).exceeds_bounds() && select_without_from_clause(tokens)
}

/// The 54001 a FROM-less SELECT past the bounds is refused with, for each
/// entry point to answer before anything else reads the statement: Parse, the
/// dispatcher both protocols execute through, the port every other SQL
/// surface enters by, and [`try_run_select`] ahead of its pgvector lowering.
/// Read off the statement's tokens; `None` for every
/// other statement, and whenever this build does not evaluate a FROM-less
/// SELECT ([`constant_selects_are_evaluated`]).
pub(crate) fn from_less_select_is_too_complex(sql: &str) -> Option<String> {
    use sqlparser::tokenizer::Tokenizer;

    if !constant_selects_are_evaluated() {
        return None;
    }
    let too_complex = Tokenizer::new(&GenericDialect {}, sql)
        .tokenize()
        .is_ok_and(|tokens| too_complex_by_tokens(&tokens));
    // The code in front of the message, as `coded_error` writes it. That
    // function belongs to the build with the engine; this is read without it.
    too_complex.then(|| {
        format!(
            "{STATEMENT_TOO_COMPLEX}: {}",
            statement_too_complex_message()
        )
    })
}

/// The names PostgreSQL gives the columns of a FROM-less SELECT that has
/// parameters, read off the statement as the client wrote it. A statement
/// past the bounds has none: it is refused with 54001 and nothing walks it.
#[cfg(feature = "datafusion-integration")]
pub(super) fn postgresql_column_names(sql: &str) -> Option<Vec<String>> {
    (from_less_select(sql) != FromLessSelect::TooComplex)
        .then(|| {
            crate::query::execution::datafusion_engine::constant_select::postgresql_column_names(
                sql,
            )
        })
        .flatten()
}

/// Before parsing, look for a FROM clause at the depth of each SELECT
/// operand. A FROM in EXTRACT, SUBSTRING or a subquery is inside parentheses,
/// and IS [NOT] DISTINCT FROM is a comparison at the operand's own depth.
fn select_without_from_clause(tokens: &[sqlparser::tokenizer::Token]) -> bool {
    use sqlparser::keywords::Keyword;
    use sqlparser::tokenizer::Token;

    let first = tokens.iter().find_map(|token| match token {
        Token::Word(word) => Some(word.keyword),
        _ => None,
    });
    // VALUES can lead a set operation whose remaining operands are SELECTs.
    if first != Some(Keyword::SELECT)
        && !(first == Some(Keyword::VALUES)
            && tokens
                .iter()
                .any(|t| matches!(t, Token::Word(w) if w.keyword == Keyword::SELECT)))
    {
        return false;
    }
    let mut depth = 0usize;
    let mut operand_depth = None;
    let mut after_distinct = false;
    for token in tokens {
        match token {
            Token::Whitespace(_) => continue,
            Token::LParen => depth += 1,
            Token::RParen => {
                if operand_depth == Some(depth) {
                    operand_depth = None;
                }
                depth = depth.saturating_sub(1);
            }
            Token::Word(word) => match word.keyword {
                Keyword::SELECT if operand_depth.is_none() => operand_depth = Some(depth),
                Keyword::FROM if operand_depth == Some(depth) && !after_distinct => return false,
                Keyword::UNION | Keyword::INTERSECT | Keyword::EXCEPT | Keyword::MINUS
                    if operand_depth == Some(depth) =>
                {
                    operand_depth = None
                }
                _ => {}
            },
            _ => {}
        }
        after_distinct = matches!(token, Token::Word(w) if w.keyword == Keyword::DISTINCT);
    }
    true
}

/// Whether a query body is a `SELECT` or a set operation, past parenthesised
/// wrappers. A loop: the wrappers of a statement are as many as it nests.
fn body_is_select_query(mut body: &SetExpr) -> bool {
    loop {
        match body {
            SetExpr::Select(_) | SetExpr::SetOperation { .. } => return true,
            SetExpr::Query(inner) => body = inner.body.as_ref(),
            _ => return false,
        }
    }
}

fn query_names_no_relation(query: &SqlQuery) -> bool {
    // Clauses a FROM-less SELECT never has. A CTE names relations for its
    // body, and a pipe operator is another
    // dialect's table read (`SELECT 1 |> WHERE 1 = 1`, the one of those the
    // generic parser accepts). Row locks, `FOR UPDATE`, dialect settings and
    // a format clause are not looked for: the generic parser accepts none of
    // them on a SELECT, so no parsed statement carries them.
    if query.with.is_some() || !query.pipe_operators.is_empty() {
        return false;
    }
    if !body_is_select_query(query.body.as_ref()) || !body_names_no_relation(query.body.as_ref()) {
        return false;
    }
    query.visit(&mut RelationNames).is_continue()
}

/// Whether a set-operation tree holds only plain or parenthesised `SELECT`s and
/// `VALUES` lists. The walk below stops at an expression subquery, a `FROM`
/// item and a table function, and this stops `TABLE t` and data-changing bodies
/// used as an operand of a set operation (`SELECT 1 UNION TABLE t`,
/// `SELECT 1 UNION (DELETE FROM t RETURNING 1)`).
fn body_names_no_relation(body: &SetExpr) -> bool {
    let mut pending = vec![body];
    while let Some(body) = pending.pop() {
        match body {
            SetExpr::Select(_) | SetExpr::Values(_) => {}
            SetExpr::SetOperation { left, right, .. } => {
                pending.push(right);
                pending.push(left);
            }
            SetExpr::Query(inner) if inner.with.is_none() && inner.pipe_operators.is_empty() => {
                pending.push(inner.body.as_ref());
            }
            _ => return false,
        }
    }
    true
}

/// The sqlparser walk of [`query_names_no_relation`]: it stops at the first
/// node that is, or names, a relation, or is a subquery inside an expression.
struct RelationNames;

impl RelationNames {
    fn select_names_no_from(select: &sqlparser::ast::Select) -> bool {
        select.from.is_empty()
            && select.into.is_none()
            && select.lateral_views.is_empty()
            && select.prewhere.is_none()
            && select.connect_by.is_empty()
            && select.cluster_by.is_empty()
            && select.distribute_by.is_empty()
            && select.sort_by.is_empty()
            && select.exclude.is_none()
            && select.value_table_mode.is_none()
            && select.projection.iter().all(|item| {
                !matches!(
                    item,
                    SelectItem::Wildcard { .. } | SelectItem::QualifiedWildcard(..)
                )
            })
    }
}

impl sqlparser::ast::Visitor for RelationNames {
    type Break = ();

    fn pre_visit_query(&mut self, query: &SqlQuery) -> ControlFlow<()> {
        if query.with.is_some()
            || !query.pipe_operators.is_empty()
            || !body_names_no_relation(query.body.as_ref())
        {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    fn pre_visit_select(&mut self, select: &sqlparser::ast::Select) -> ControlFlow<()> {
        if Self::select_names_no_from(select) {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    }

    fn pre_visit_expr(&mut self, expr: &SqlExpr) -> ControlFlow<()> {
        match expr {
            // A subquery inside an expression (scalar, EXISTS, IN) can read a
            // relation; `t.col` names the relation it qualifies.
            SqlExpr::Subquery(_)
            | SqlExpr::Exists { .. }
            | SqlExpr::InSubquery { .. }
            | SqlExpr::CompoundIdentifier(_) => ControlFlow::Break(()),
            SqlExpr::Function(function)
                if calls_table_function(function)
                    || matches!(
                        function.args,
                        sqlparser::ast::FunctionArguments::Subquery(_)
                    )
                    || matches!(
                        function.parameters,
                        sqlparser::ast::FunctionArguments::Subquery(_)
                    ) =>
            {
                ControlFlow::Break(())
            }
            _ => ControlFlow::Continue(()),
        }
    }
}

fn calls_table_function(function: &sqlparser::ast::Function) -> bool {
    let Some(sqlparser::ast::ObjectNamePart::Identifier(part)) = function.name.0.last() else {
        return true;
    };
    REGISTERED_TABLE_FUNCTIONS
        .iter()
        .any(|registered| part.value.eq_ignore_ascii_case(registered))
}

/// Evaluate a FROM-less SELECT with the DataFusion engine. It resolves no
/// table, so nothing is scoped to a tenant; it consults no cache and stamps
/// none (no write can change the answer, and a tenant-keyed entry for a
/// tenant-independent statement has nothing to invalidate it).
#[cfg(feature = "datafusion-integration")]
async fn run_constant_select(
    sql: &str,
    identity: &OwnedPortIdentity,
    controls: ExecutionControls,
) -> Result<ExecutionPipelineResult, String> {
    use crate::query::execution::datafusion_engine::constant_select;

    // Observable under a shape class of its own: a statement that reads no
    // table must not land in a table-backed shape's cost cells.
    crate::observability::io_trace::record_route(
        CONSTANT_SELECT_SHAPE_CLASS,
        &crate::query::compute_scheduler::backend_label(
            &crate::query::table_write_plan::ComputeBackend::DataFusionLocal,
        ),
    );
    match constant_select::execute(sql, identity, controls).await {
        Ok(result) => Ok(result),
        Err(error) => Err(coded_error(error.sqlstate(), error.into_message())),
    }
}

/// The io_trace route class of a FROM-less SELECT.
#[cfg(feature = "datafusion-integration")]
const CONSTANT_SELECT_SHAPE_CLASS: &str = "olap/table-less";

/// The result columns (name, type) of a FROM-less SELECT as Execute emits
/// them, planned — not run — with the engine that runs it. For `Describe`.
#[cfg(feature = "datafusion-integration")]
pub(super) async fn describe_constant_select(
    sql: &str,
    identity: PortIdentity<'_>,
) -> Result<Vec<(String, ProximaType)>, String> {
    // Nothing deeper than the bounds is planned: Execute refuses it with 54001.
    if from_less_select(sql) == FromLessSelect::TooComplex {
        return Err(coded_error(
            STATEMENT_TOO_COMPLEX,
            statement_too_complex_message(),
        ));
    }
    crate::query::execution::datafusion_engine::constant_select::describe(
        sql,
        &identity.into_owned(),
    )
    .await
    .map_err(|error| error.to_string())
}

/// Carry a SQLSTATE through the pipeline's text error channel:
/// `"<SQLSTATE>: <message>"`. PostgreSQL codes an engine failure by its class,
/// which `not_found_sqlstate` cannot read back from every engine's message;
/// the code travels in front of the message instead, and the wire sends both.
pub(crate) fn coded_error(sqlstate: &str, message: impl std::fmt::Display) -> String {
    format!("{sqlstate}: {message}")
}

/// The `("<SQLSTATE>", "<message>")` a pipeline error was built with by
/// [`coded_error`] — the `0A000: …` form included — or `None` for any other
/// message. A SQLSTATE is five characters of digits and upper-case letters
/// whose class, the first two, is written the way PostgreSQL writes its
/// classes: two digits, `0` and a letter, or `XX`. A message that merely
/// starts with a five-letter word and a colon (`ERROR: …`) is not read as one.
pub(crate) fn split_coded_error(message: &str) -> Option<(&str, &str)> {
    let (code, message) = message.split_once(": ")?;
    let is_sqlstate = code.len() == 5
        && code
            .bytes()
            .all(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
        && is_sqlstate_class(&code[..2]);
    is_sqlstate.then_some((code, message))
}

/// Catalog shortcuts require a read with a FROM clause of its own. A
/// comparison ending in `FROM pg_catalog.version()` and a scalar subquery
/// reading a catalog view both belong to the FROM-less dispatcher. A write
/// behind a WITH is also parsed as a query, so check its body too.
pub(super) fn is_catalog_read(sql: &str) -> bool {
    // Match relation identifiers, not substrings in user tables or functions.
    // A mixed user/catalog read must remain on the relational path.
    #[derive(Default)]
    struct CatalogRelations(bool);
    impl sqlparser::ast::Visitor for CatalogRelations {
        type Break = ();
        fn pre_visit_relation(&mut self, table: &sqlparser::ast::ObjectName) -> ControlFlow<()> {
            use sqlparser::ast::ObjectNamePart::Identifier;
            let catalog = match table.0.as_slice() {
                [Identifier(name)] => {
                    name.quote_style.is_none() && name.value.eq_ignore_ascii_case("pg_class")
                }
                [Identifier(schema), Identifier(_)] if schema.quote_style.is_none() => [
                    "pg_catalog",
                    "information_schema",
                    "xcatalog",
                    "proximadb_catalog",
                ]
                .iter()
                .any(|s| schema.value.eq_ignore_ascii_case(s)),
                _ => false,
            };
            if !catalog {
                return ControlFlow::Break(());
            }
            self.0 = true;
            ControlFlow::Continue(())
        }
    }
    let Ok(statements) = Parser::parse_sql(&GenericDialect {}, sql) else {
        return false;
    };
    let [Statement::Query(query)] = statements.as_slice() else {
        return false;
    };
    let mut relations = CatalogRelations::default();
    query_only_reads(query)
        && !body_has_no_from(&query.body)
        && query.visit(&mut relations).is_continue()
        && relations.0
}

fn query_only_reads(query: &SqlQuery) -> bool {
    query
        .with
        .iter()
        .flat_map(|with| with.cte_tables.iter())
        .all(|cte| query_only_reads(&cte.query))
        && body_only_reads(&query.body)
}

fn body_only_reads(body: &SetExpr) -> bool {
    // A loop over the set operation's spine, which is as long as the statement
    // has operands; a CTE's query nests only as deep as the parser allows.
    let mut pending = vec![body];
    while let Some(body) = pending.pop() {
        match body {
            // `SELECT ... INTO` creates a table; it is not a read.
            SetExpr::Select(select) if select.into.is_none() => {}
            SetExpr::Values(_) | SetExpr::Table(_) => {}
            SetExpr::Query(query)
                if query
                    .with
                    .iter()
                    .flat_map(|with| with.cte_tables.iter())
                    .all(|cte| query_only_reads(&cte.query)) =>
            {
                pending.push(query.body.as_ref());
            }
            SetExpr::SetOperation { left, right, .. } => {
                pending.push(right);
                pending.push(left);
            }
            // A write, `SELECT … INTO`, and anything a later parser adds.
            _ => return false,
        }
    }
    true
}

/// Is `sql` one `SELECT` with no `FROM`?
///
/// The AST's answer, where pgwire's text reader sees a newline or a tab after
/// `SELECT` as some other statement, and the word `FROM` inside a string
/// literal or a comment as a `FROM` clause. The operands of a set operation are
/// followed into their parentheses; a subquery is not entered, because its
/// `FROM` is not the statement's. A `TABLE t` or a `VALUES` list used as an
/// operand has no `FROM` either. A statement that does not parse, that is not
/// one query, that carries a `WITH` clause (which names relations for its
/// body), or whose body is not a `SELECT` (a `VALUES` or `TABLE` statement, a
/// data-changing one), is not one: those keep the path they had.
pub(super) fn is_from_less_select(sql: &str) -> bool {
    matches!(
        from_less_select(sql),
        FromLessSelect::Evaluated | FromLessSelect::Refused | FromLessSelect::TooComplex
    )
}

fn body_has_no_from(body: &SetExpr) -> bool {
    let mut pending = vec![body];
    while let Some(body) = pending.pop() {
        match body {
            SetExpr::Select(select) if select.from.is_empty() => {}
            SetExpr::SetOperation { left, right, .. } => {
                pending.push(right);
                pending.push(left);
            }
            SetExpr::Query(query) if query.with.is_none() => pending.push(query.body.as_ref()),
            SetExpr::Table(_) | SetExpr::Values(_) => {}
            _ => return false,
        }
    }
    true
}

/// Whether a two-character prefix is written like a PostgreSQL SQLSTATE
/// class: two digits (`22012`), `0` and an upper-case letter (`0A000`), or
/// `XX` (`XX000`).
fn is_sqlstate_class(class: &str) -> bool {
    class == "XX"
        || class.bytes().all(|b| b.is_ascii_digit())
        || (class.starts_with('0') && class[1..].bytes().all(|b| b.is_ascii_uppercase()))
}

// =========================================================================
// Public entry point
// =========================================================================

/// Try to run `sql` through the new pipeline.
///
/// Returns:
///
/// - `None` — SQL didn't lower cleanly
///   (the caller should fall through to the legacy SQL path).
/// - `Some(Ok(result))` — pipeline executed; caller should emit
///   the result to the pgwire client.
/// - `Some(Err(msg))` — pipeline reached execution and failed;
///   caller should report a pgwire `ERROR` to the client.
///
/// ADR-018 Phase 2: New pipeline is enabled by default for SELECT queries
/// that can be lowered by the relational frontend. This provides proper
/// multi-column ORDER BY support and other relational features.
/// Set PROXIMADB_PGWIRE_RELATIONAL_PIPELINE=0 to disable and force legacy path.
pub async fn try_run_select(
    sql: &str,
    dml: Option<&Arc<DmlService>>,
    vector_ops: Option<Arc<dyn proximadb_runtime::VectorOpsPort>>,
    graph_ops: Option<Arc<dyn proximadb_graph_query::service::GraphQueryReadService>>,
    identity: PortIdentity<'_>,
    controls: ExecutionControls,
    require_engagement: bool,
    namespace: Option<&str>,
    result_cache: Option<&QueryResultCache<ExecutionPipelineResult>>,
) -> Option<Result<ExecutionPipelineResult, String>> {
    try_run_select_typed(
        sql,
        dml,
        vector_ops,
        graph_ops,
        identity,
        controls,
        require_engagement,
        namespace,
        result_cache,
        &mut WireProjection::default(),
    )
    .await
}

/// Only the winning execution path can refine its output types. An ordinary
/// pipeline, a cache hit or another engine always uses the default mapping.
/// Kept query-local and separate from grants and cached result rows.
#[derive(Default)]
pub(super) struct WireProjection(pub Vec<bool>);

impl WireProjection {
    pub(super) fn field(
        &self,
        slot: usize,
        name: &str,
        ty: &ProximaType,
    ) -> (super::types::FieldDescription, PgType) {
        let ty = match (pg_type_for(ty), self.0.get(slot)) {
            (PgType::Text, Some(true)) => PgType::Varchar,
            (ty, _) => ty,
        };
        (super::types::FieldDescription::new(name, ty.clone()), ty)
    }

    pub(super) fn fields(&self, schema: &RelationalSchema) -> Vec<super::types::FieldDescription> {
        schema
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| self.field(i, &c.name, &c.ty).0)
            .collect()
    }
}

pub(super) async fn try_run_select_typed(
    sql: &str,
    dml: Option<&Arc<DmlService>>,
    #[cfg_attr(not(feature = "datafusion-integration"), allow(unused_variables))]
    vector_ops: Option<Arc<dyn proximadb_runtime::VectorOpsPort>>,
    #[cfg_attr(not(feature = "datafusion-integration"), allow(unused_variables))] graph_ops: Option<
        Arc<dyn proximadb_graph_query::service::GraphQueryReadService>,
    >,
    identity: PortIdentity<'_>,
    controls: ExecutionControls,
    // pgwire passes `true`: only joins/GROUP BY/aggregates/set-ops engage the
    // real-data relational engine, leaving simple SELECTs on pgwire's hardened
    // legacy path. Off-pgwire callers (gRPC/REST `ExecuteQuery`, TD-121) have no
    // such legacy single-table path, so they pass `false` to route *any*
    // resolvable relational SELECT through this tenant-scoped pipeline; queries
    // whose tables don't resolve return `None` and fall back to the caller's
    // vector/graph engine.
    require_engagement: bool,
    // Namespace / schema (pgwire `search_path`) — a structural key component so
    // identical SQL under different namespaces never collides.
    namespace: Option<&str>,
    // Shared OLAP result cache (default-OFF — `None` when
    // `PROXIMADB_QUERY_RESULT_CACHE` is unset). A hit short-circuits routing +
    // execution; a miss falls through normally and the result is stamped on the
    // real-data success paths.
    result_cache: Option<&QueryResultCache<ExecutionPipelineResult>>,
    #[cfg_attr(not(feature = "native-sql-tiles"), allow(unused_variables))]
    projection: &mut WireProjection,
) -> Option<Result<ExecutionPipelineResult, String>> {
    let identity = identity.into_owned();
    let tenant = identity.tenant_id.as_deref();
    // Governed identities must reach DML's canonical row-policy seam. The
    // process-local demo engine, subject-agnostic result cache, and bare-Parquet
    // engines cannot currently apply that predicate and are therefore
    // ineligible rather than silently widening access.
    #[cfg(feature = "abac-policy")]
    let relational_abac_required =
        dml.is_some_and(|service| service.relational_abac_required(identity.as_borrowed()));
    #[cfg(not(feature = "abac-policy"))]
    let relational_abac_required = false;
    // TD-064: the connection's tenant scopes every snapshot read to the tenant's
    // record partition (carried into the SnapshotCatalog → DmlTableReader).
    let tenant_ctx: Option<TenantContext> = tenant.filter(|t| !t.is_empty()).map(|tenant| {
        let mut context = TenantContext::for_tenant_id(tenant);
        context.tenant_stable_id = identity.tenant_stable_id;
        context
    });

    // A SELECT without FROM past the bounds is refused here, before the
    // pgvector lowering below parses the statement: the bounds are read off
    // its tokens, and dropping a tree a million levels deep overflowed a
    // worker's stack. Within them the order below is unchanged.
    #[cfg(feature = "datafusion-integration")]
    if let Some(error) = from_less_select_is_too_complex(sql) {
        return Some(Err(error));
    }

    // A FILTER clause on a function that is not an aggregate is an error in
    // PostgreSQL (42809). Refuse it here, before any route: a lowering that
    // drops the clause, or an engine planner that never reads it, would
    // answer as if it were absent.
    if let Some(error) = filter_on_non_aggregate_error(sql) {
        return Some(Err(error));
    }

    // TD-XMODAL-4: pgvector operators are a logical vector source in this
    // pipeline, not a protocol-level string-dispatch escape hatch. Parse them
    // before relational catalog lowering: a native vector collection need not
    // also masquerade as a relational table. Once an operator is recognized,
    // every lowering/execution failure is surfaced instead of falling through
    // to the legacy single-table parser or returning an empty success.
    match lower_pgvector_select(sql) {
        Ok(Some(plan)) => {
            let Some(vector_ops) = vector_ops else {
                return Some(Err("vector search service is unavailable".to_string()));
            };
            return Some(
                execute_pgvector_plan(
                    plan,
                    dml,
                    vector_ops,
                    identity.as_borrowed(),
                    tenant_ctx.as_ref(),
                    controls,
                )
                .await,
            );
        }
        Ok(None) => {}
        Err(error) => return Some(Err(error)),
    }

    // ADR-018 Phase 2: Allow opting out with explicit "0" value
    let disable_pipeline = relational_pipeline_disabled();

    // A SELECT that reads no relation (`SELECT 1 + 1`, `SELECT now()`) is the
    // engine's to evaluate, for every surface that reaches this seam. It comes
    // before any table is resolved: there is none to resolve, none to scope to
    // a tenant (a governed identity is answered too — no row exists for a
    // policy to filter), and no cache to consult (see `run_constant_select`).
    // A FROM-less SELECT that names a relation — `SELECT (SELECT max(id) FROM
    // t)` — is not a constant select and keeps the path below.
    #[cfg(feature = "datafusion-integration")]
    if !disable_pipeline {
        match from_less_select(sql) {
            FromLessSelect::TooComplex => {
                return Some(Err(coded_error(
                    STATEMENT_TOO_COMPLEX,
                    statement_too_complex_message(),
                )));
            }
            FromLessSelect::Evaluated | FromLessSelect::Unparsed => {
                return Some(run_constant_select(sql, &identity, controls).await);
            }
            FromLessSelect::No | FromLessSelect::Refused => {}
        }
    }

    // TD-OLAP-4 result-path probe: time ALL of `try_run_select` before execution
    // — including the path-1 engine-catalog `lower_sql` attempt below, which a
    // DataFusion-routed query pays and fails before reaching the path-2 setup.
    // The earlier per-query floor decomposition attributed ~0 ms to the path-2
    // setup alone; starting the clock here tests whether the ~46 ms remainder is
    // the (previously untimed) path-1 lowering attempt.
    let setup_start = std::time::Instant::now();
    // 1) Existing in-memory-engine path (preserves the demo table and any
    //    engine-resident tables). Only engages when the SQL lowers against the
    //    engine's own catalog; a catalog miss falls through to the real-data
    //    path below.
    let engine = GLOBAL_ENGINE.clone();
    let demo_plan = (!disable_pipeline && !relational_abac_required)
        .then(|| lower_sql(sql, &EngineCatalog(engine.clone())).ok())
        .flatten();

    // 2) Real-data path (gated, additive). Engage ONLY for queries the legacy
    //    single-table path can't serve — joins / GROUP BY / aggregates / HAVING
    //    / set-ops — leaving simple SELECTs on the (hardened) legacy path.
    let Some(dml) = dml else {
        let logical = demo_plan?;
        return Some(run_demo_select(engine, logical, controls).await);
    };
    let statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
    let [Statement::Query(query)] = statements.as_slice() else {
        return None;
    };
    // Pre-resolve every referenced table's SCHEMA from xCatalog (the sync
    // `CatalogLookup`/`ReaderFactory` traits can't await). Rows are fetched
    // lazily per scan in `DmlTableReader::open`, with the executor's
    // projection/predicate/limit pushed into storage.
    let (names, sql_names) = crate::core::utils::collect_query_binding_names(query);
    let mut tables: HashMap<String, PreparedTable> = HashMap::new();
    let mut seen_sql_names = std::collections::HashSet::new();
    let mut unresolved = None;
    #[cfg(feature = "native-sql-tiles")]
    let mut pinned = if namespace == Some("public") {
        published_public_inputs(&sql_names, dml, tenant)
            .await
            .unwrap_or_default()
    } else {
        HashMap::new()
    };
    #[cfg(not(feature = "native-sql-tiles"))]
    let mut pinned = HashMap::new();
    // Qualified inputs are resolved as a set. Never mix a public alias
    // with an unresolved table or a conventional catalog read.
    let explicit_public = !pinned.is_empty();
    let sql_names = if explicit_public {
        Vec::new()
    } else {
        sql_names
    };
    let mut in_vector_store = false;
    // P1: per-table Parquet location (object-store backed), populated only under the
    // `datafusion-integration` feature so the OLAP DataFusion route is never taken
    // (nor advertised) when the build can't honor it.
    #[cfg(feature = "datafusion-integration")]
    let mut parquet_loc_by_key: HashMap<String, String> = HashMap::new();
    // ADR-058 D5 / §9.A: per-table footer-stats trust, parallel to
    // `parquet_loc_by_key`. Drives whether the native route may answer
    // COUNT/MIN/MAX from the parquet FOOTER (Trusted) or must value-scan
    // (Untrusted — external/federated writer's footer is not trusted).
    #[cfg(feature = "datafusion-integration")]
    let mut parquet_trust_by_key: HashMap<String, StatsTrust> = HashMap::new();
    // ADR-025: per-table OLAP read-merge params (snapshot_lsn + PK column) for the
    // opted-in parquet-backed tables; empty ⇒ all reads stay on the bare Parquet path.
    #[cfg(feature = "datafusion-integration")]
    let mut olap_delta_tables: HashMap<
        String,
        crate::query::execution::olap_delta_merge::OlapDeltaTable,
    > = HashMap::new();
    // Governed vectorized SQL: per-table ABAC policies for Parquet-backed tables.
    // Fail-closed: if ANY referenced Parquet table has column masking or an
    // un-lowerable row predicate, `parquet_abac_enforceable` flips to `false` and
    // the query declines DataFusion and falls back to Volcano.
    #[cfg(feature = "datafusion-integration")]
    #[allow(unused_mut)]
    let mut parquet_table_abac: HashMap<
        String,
        crate::query::execution::engine::ParquetTableAbacPolicy,
    > = HashMap::new();
    #[cfg(feature = "datafusion-integration")]
    #[allow(unused_mut)]
    let mut parquet_abac_enforceable = true;
    // TD-OLAP-1 Test 2.1: per-table PAX-backed flag (has ProximaBlock format layout)
    let mut pax_tables: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (raw, sql_name) in names.iter().zip(sql_names) {
        if !seen_sql_names.insert((raw.as_str(), sql_name.clone())) {
            continue;
        }
        let exact = dml.resolve_relational_schema_exact(&sql_name, tenant).await;
        let resolved = match exact {
            Ok(schema)
                if raw == &sql_name
                    || schema.storage_layouts.iter().any(is_pinned_external_layout) =>
            {
                Ok(schema)
            }
            _ => match dml.resolve_relational_schema(raw, tenant).await {
                Ok(schema) if schema.storage_layouts.iter().any(is_pinned_external_layout) => {
                    return Some(Err(format!(
                        "pinned external table {sql_name} does not exist"
                    )));
                }
                other => other,
            },
        };
        match resolved {
            Ok(catalog_schema) => {
                in_vector_store |= TableRecordStoreRoute::for_schema(&catalog_schema)
                    != TableRecordStoreRoute::RelationalStorage;
                if catalog_schema
                    .storage_layouts
                    .iter()
                    .any(is_pinned_external_layout)
                {
                    match pinned.entry(sql_name) {
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(catalog_schema);
                        }
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            if entry.get().name != catalog_schema.name {
                                return Some(Err(format!(
                                    "ambiguous pinned table {}",
                                    entry.key()
                                )));
                            }
                        }
                    }
                    continue;
                }
                let key = normalize_table_key(raw);
                if tables.contains_key(&key) {
                    continue;
                }
                #[cfg(feature = "datafusion-integration")]
                if let Some(location) = catalog_table_is_parquet_backed(&catalog_schema) {
                    if let Some(params) = olap_delta_table_params(&catalog_schema, &location) {
                        olap_delta_tables.insert(key.clone(), params);
                    }
                    parquet_loc_by_key.insert(key.clone(), location);
                    parquet_trust_by_key.insert(key.clone(), parquet_stats_trust(&catalog_schema));
                    #[cfg(feature = "abac-policy")]
                    if relational_abac_required && parquet_abac_enforceable {
                        match dml
                            .resolve_parquet_abac_policy(identity.as_borrowed(), &catalog_schema)
                        {
                            Ok(Some(policy)) => {
                                let lowerable = match &policy {
                                    crate::query::execution::engine::ParquetTableAbacPolicy::Restricted(expr) => {
                                        abac_filter_catalog_types_exact_parity(expr, &catalog_schema)
                                            && crate::datafusion::engine_adapters::can_lower_abac_filter_for_schema(
                                                expr,
                                                &catalog_schema.to_arrow_schema(),
                                            )
                                    }
                                    _ => true,
                                };
                                if lowerable {
                                    parquet_table_abac.insert(key.clone(), policy);
                                } else {
                                    parquet_abac_enforceable = false;
                                }
                            }
                            Ok(None) => {
                                parquet_table_abac.insert(
                                    key.clone(),
                                    crate::query::execution::engine::ParquetTableAbacPolicy::Unrestricted,
                                );
                            }
                            Err(()) => {
                                // Column masking/forbid policy: fail closed off DataFusion Parquet.
                                parquet_abac_enforceable = false;
                            }
                        }
                    }
                }
                // TD-OLAP-1 Test 2.1: Track PAX-backed tables from catalog signals
                if catalog_table_is_pax_backed(&catalog_schema) {
                    pax_tables.insert(key.clone());
                }
                tables.insert(key, PreparedTable::from_catalog(raw, &catalog_schema));
            }
            Err(e) => {
                if tables.contains_key(&normalize_table_key(raw)) {
                    continue;
                }
                tracing::debug!(
                    target: "proximadb::pgwire::new_pipeline",
                    "relational schema resolve for `{raw}` failed: {e}; falling through to legacy"
                );
                // TD-USUB-2: the legacy path would drop a window function — but
                // say why this table has no relational route (a typo, a vector
                // collection) rather than suggest enabling one. System catalogs
                // keep their legacy stubs.
                unresolved.get_or_insert((raw, e));
            }
        }
    }

    if !pinned.is_empty() {
        if let Err(error) = admit_pinned_query(
            query,
            &names,
            namespace,
            explicit_public,
            !tables.is_empty() || unresolved.is_some(),
            disable_pipeline || relational_abac_required,
        ) {
            return Some(Err(error));
        }
        #[cfg(not(feature = "datafusion-integration"))]
        return Some(Err(
            "pinned external reads require datafusion-integration".into()
        ));
        #[cfg(feature = "native-sql-tiles")]
        if let Some(host) = crate::query::execution::native_published::current() {
            let native = crate::query::execution::native_published::execute(
                host,
                sql,
                pinned,
                identity,
                controls,
                setup_start,
            )
            .await;
            return Some(native.map(|(rows, varchar)| {
                projection.0 = varchar;
                rows
            }));
        }
        #[cfg(feature = "datafusion-integration")]
        return Some(
            execute_pinned_external_select(sql, pinned, identity, controls, setup_start).await,
        );
    }
    if let Some(logical) = demo_plan {
        return Some(run_demo_select(engine, logical, controls).await);
    }
    if disable_pipeline || (require_engagement && !query_engages_relational_engine(query)) {
        return None;
    }
    if let Some((raw, error)) = unresolved {
        if require_engagement && !is_system_catalog_relation(raw) {
            return unresolved_window_decline(query, raw, &error).map(Err);
        }
        return None;
    }

    #[cfg(feature = "datafusion-integration")]
    let publication_backed = !parquet_loc_by_key.is_empty();
    #[cfg(not(feature = "datafusion-integration"))]
    let publication_backed = false;

    // OLAP result cache lookup (ADR-051 D2 / mandate #16c). Strong freshness:
    // WAL freshness alone cannot detect an independently published snapshot.
    // Resolve dependencies first and bypass this cache for published inputs
    // until its key includes their pinned snapshot identities.
    // `cache_ctx` carries the (key, lsn) pair so the real-data success paths
    // below can stamp the result without recomputing it.
    let cache_ctx: Option<(StructuralKey, u64)> = if relational_abac_required || publication_backed
    {
        None
    } else if let Some(cache) = result_cache {
        let current_lsn = current_canonical_lsn().await;
        let skey = StructuralKey::new(
            tenant.unwrap_or(""),
            namespace.unwrap_or(""),
            QueryKey::from_sql(sql),
        );
        if let Some(cached) = cache.get_fresh(&skey, &VectorFreshnessMode::Strong, current_lsn) {
            tracing::debug!(
                target: "proximadb::pgwire::result_cache",
                tenant = tenant.unwrap_or(""),
                lsn = current_lsn,
                "OLAP result cache hit — short-circuiting route + execution"
            );
            return Some(Ok(cached.result.clone()));
        }
        Some((skey, current_lsn))
    } else {
        None
    };

    // Course-correction §5: compute the per-query Parquet-backed signal — only ever
    // true under `datafusion-integration`, where the DataFusion destination is
    // compiled — and feed it into the canonical `ComputeScheduler` so the ROUTE
    // DECISION and the physical DISPATCH come from ONE place. Mixed Parquet+native
    // queries report `false` here; they reach the DataFusion floor through
    // `native_registerable` (ADR-097 P3.1 PR 8).
    //
    // Governed vectorized SQL: Parquet tables are now admitted under ABAC when
    // EVERY referenced Parquet table's policy lowered losslessly to a mandatory
    // DataFusion `AbacTableProvider` wrapper (no column masking, no UDTFs).
    // Un-lowerable predicates or column-masked policies set
    // `parquet_abac_enforceable = false` and fall back cleanly to Volcano.
    #[cfg(feature = "datafusion-integration")]
    let has_udtf = query_has_table_function(query);
    #[cfg(feature = "datafusion-integration")]
    let parquet_abac_admitted = !relational_abac_required
        || (parquet_abac_enforceable
            && !has_udtf
            && parquet_loc_by_key
                .keys()
                .all(|k| parquet_table_abac.contains_key(k)));
    #[cfg(feature = "datafusion-integration")]
    let parquet_backed = parquet_abac_admitted
        && !tables.is_empty()
        && tables.keys().all(|k| parquet_loc_by_key.contains_key(k));
    #[cfg(not(feature = "datafusion-integration"))]
    let parquet_backed = false;

    // TD-USUB-2: every referenced table is a native relational table (no Parquet
    // layout) that can be registered with the DataFusion destination directly. This
    // is what makes CTEs / window functions / joins reachable without a manual
    // `ALTER TABLE … MATERIALIZE` — the capability cliff ADR-094 records as defect (b).
    //
    // ADR-097 P3.1 PR 8: a query MIXING Parquet-backed and native tables is admitted
    // too — the floor registers the Parquet tables (with their ADR-025 delta merge
    // and mandatory `AbacTableProvider` wrapper when governed) and the native ones
    // side by side, so a cross-representation join no longer falls back to Volcano.
    //
    // TD-USUB-3: a governed (ABAC-scoped) session IS admitted for an all-native
    // query (every native row comes from `LayerATableProvider` / `scan_table_relational`,
    // which resolves the ABAC row filter itself), and for Parquet / mixed queries
    // whenever `parquet_abac_admitted` holds.
    //
    // The one hole is a table-valued function: a UDTF never appears in `tables` and
    // resolves through `vector_ops`/`graph_ops`, which do not apply the relational row
    // filter. `has_udtf` is the fail-closed guard that keeps a governed query from
    // mixing governed rows with an ungoverned source.
    //
    // ADR-097 P3.2: a query over table functions ALONE (no catalog table — e.g. an
    // aggregate or join over `vector_search(...)`) is admitted too: the frontend
    // cannot lower a table function, so it used to fall through to the legacy
    // single-table path. Ungoverned sessions only, by the same guard.
    #[cfg(feature = "datafusion-integration")]
    let (native_registerable, mixed_registerable) = {
        let gate = crate::query::execution::native_table_provider::native_table_provider_enabled();
        let parquet = |k: &String| parquet_loc_by_key.contains_key(k);
        let all_native = !tables.is_empty()
            && tables.keys().all(|k| !parquet(k))
            && (!relational_abac_required || !has_udtf);
        let mixed = gate
            && parquet_abac_admitted
            && tables.keys().any(parquet)
            && tables.keys().any(|k| !parquet(k));
        // pgwire only (`require_engagement`): it hands the floor the vector and
        // graph ports, so every function the query names is registered; other
        // callers keep their own fallback for these queries.
        let udtf_only = gate
            && require_engagement
            && !relational_abac_required
            && tables.is_empty()
            && query_reads_only_table_functions(query);
        ((gate && all_native) || mixed || udtf_only, mixed)
    };
    #[cfg(not(feature = "datafusion-integration"))]
    let native_registerable = false;

    // TD-OLAP-1 Test 2.1: compute the per-query PAX-backed signal from catalog
    // PAX format detection. A table is PAX-backed if it has ANY storage layout
    // with ProximaBlock format (the native vector+relational hybrid format).
    // Mixed PAX+non-PAX queries report `false` (cross-engine join is later phase).
    let pax_backed = !relational_abac_required
        && !tables.is_empty()
        && tables.keys().all(|k| pax_tables.contains(k));

    // C4 Phase-2b: refine the shape-class with real fan-out / cardinality for
    // hot Parquet-backed tables, peeked from the in-memory stat cache warmed by
    // table opens (zero route-time I/O — a cold/never-scanned table stays
    // `Unknown`, backward-compatible). Finer classes let the cost model
    // discriminate within the OLAP-over-Parquet band where a Native↔DataFusion
    // override is freshness-safe.
    #[cfg(feature = "datafusion-integration")]
    let (partition_fanout, cardinality) = if parquet_backed {
        let locations: Vec<String> = parquet_loc_by_key.values().cloned().collect();
        crate::query::route_cost_model::classify_table_shapes(&locations)
    } else {
        (Default::default(), Default::default())
    };
    #[cfg(not(feature = "datafusion-integration"))]
    let (partition_fanout, cardinality) = (Default::default(), Default::default());

    // AST cardinality fallback: when the footer-warmed stat is `Unknown` (native
    // storage, or a cold Parquet table never yet scanned), derive a cheap
    // syntax-only hint (LIMIT / scalar aggregate) so the cost-model shape-class
    // still discriminates instead of collapsing to the coarse class. Pure AST
    // walk — zero route-time I/O (co-design P5).
    let cardinality = if cardinality == crate::query::compute_scheduler::CardinalityClass::Unknown {
        query_cardinality_hint(query)
    } else {
        cardinality
    };

    let operation_class = query_operation_class(query);
    // TD-EXEC-2 Slice 3: the geometry tier — bucketed depth × breaker bands
    // estimated from the AST, refining the cost-model class so EWMA cells
    // accumulate per shape⊕geometry (the dimension TD-OLAP-15 measured engines
    // win/lose on).
    let geometry = query_geometry_class(query);
    let shape = crate::query::compute_scheduler::QueryShape {
        engages_relational: true,
        parquet_backed,
        // TD-OLAP-1 Test 2.1: Route flip from catalog signals (no longer hard-coded)
        pax_backed,
        native_registerable,
        partition_fanout,
        cardinality,
        operation_class,
        geometry,
        join_bearing: query_join_bearing(query),
    };
    // TD-ROUTE-3: read the env master switches ONCE here (both are OnceLock-cached)
    // and thread them into the decision so `route_select_advised` — not the
    // dispatch — decides whether a native/duckdb primary is engaged. The decision
    // core stays env-free / unit-testable.
    //
    // Governed Parquet queries enforce ABAC via DataFusion's `AbacTableProvider`;
    // disable Native/DuckDB primaries whenever `relational_abac_required` is true.
    let route_flags = crate::query::compute_scheduler::RouteFlags {
        native_route: !relational_abac_required
            && crate::query::execution::native_engine::native_route_enabled(),
        // `duckdb_engine` compiles only under the `duckdb` feature; without it the
        // switch is inert (false), matching the absent DuckDB dispatch arm.
        #[cfg(feature = "duckdb")]
        duckdb_route: !relational_abac_required
            && crate::query::execution::duckdb_engine::duckdb_route_enabled(),
        #[cfg(not(feature = "duckdb"))]
        duckdb_route: false,
    };
    let decision = crate::query::compute_scheduler::ComputeScheduler::new().route_select_advised(
        shape,
        // C4: observe-mode advisory from the trace-driven cost model — augments
        // the reason for telemetry/EXPLAIN, never changes the backend.
        Some(&crate::query::route_cost_model::GLOBAL_ROUTE_COST_MODEL),
        route_flags,
    );
    tracing::debug!(
        target: "proximadb::compute_route",
        backend = ?decision.backend,
        workload = ?decision.workload_profile,
        source = decision.source.as_str(),
        reason = %decision.reason,
        "{}",
        decision.explain_line()
    );

    // P1 dispatch driven by the AUTHORITATIVE scheduler decision (TD-ROUTE-3).
    // `route_select_advised` has already folded eligibility (ADR-058) + the env
    // master switches + any cost-model override into `decision.backend`, so this
    // block does NOT re-decide — it is a thin `match decision.backend` over the
    // parquet-OLAP engines, each PRIMARY owning its own fall-through to the shared
    // DataFusion floor. The DataFusion arm exists only under the feature (and
    // `parquet_backed` or `native_registerable`), so a build without it never
    // enters and stays Volcano.
    //
    // The outer guard restricts entry to the three parquet-OLAP backends; any
    // other `decision.backend` (never produced for a parquet-OLAP shape) falls
    // through to the Volcano path below — exactly as before.
    #[cfg(feature = "datafusion-integration")]
    // TD-USUB-2 admits natively-registerable tables, so SQL capability stops depending
    // on whether someone ran `ALTER TABLE … MATERIALIZE`.
    //
    // Governed vectorized SQL: `parquet_backed` and `native_registerable` both carry
    // their respective ABAC admission checks (`parquet_abac_admitted` / `!has_udtf`).
    if (parquet_backed || native_registerable)
        && matches!(
            decision.backend,
            crate::query::table_write_plan::ComputeBackend::DataFusionLocal
                | crate::query::table_write_plan::ComputeBackend::Native
                | crate::query::table_write_plan::ComputeBackend::DuckDbCompat
        )
    {
        // Shared prep for the DuckDB primary + the DataFusion floor: per-table
        // Parquet locations and (ADR-058 D5 / §9.A) per-table footer-stats trust,
        // keyed by table_name (matching `parquet_tables`) and derived from
        // `parquet_trust_by_key` (keyed by the canonical table key). Drives adapter
        // elision gating.
        // TD-USUB-2: `filter_map`, not index. A natively-registerable query has no
        // Parquet location for its tables, and indexing would panic. When every table
        // IS Parquet-backed this is byte-identical to the previous `map`.
        let parquet_tables: Vec<(String, String)> = tables
            .iter()
            .filter_map(|(k, t)| {
                parquet_loc_by_key
                    .get(k)
                    .map(|loc| (t.table_name.clone(), loc.clone()))
            })
            .collect();
        let parquet_table_trust: HashMap<String, StatsTrust> = tables
            .iter()
            .filter_map(|(k, t)| {
                parquet_trust_by_key
                    .get(k)
                    .map(|tr| (t.table_name.clone(), *tr))
            })
            .collect();

        // PRIMARY dispatch — a thin match over the authoritative backend. Each arm
        // attempts its engine and RETURNS on success; on decline it falls through
        // to the shared DataFusion floor below (which re-stamps the io_trace route
        // so cost cells attribute to the engine that actually served). Eligibility
        // + enablement were decided upstream, so reaching an arm IS the
        // authorization to attempt it — no re-decision here (the TD-ROUTE-3 fix).
        match decision.backend {
            // TD-OLAP-4 "favor native by operation": the native vectorized engine
            // over the SAME external parquet, for the footer-elidable `COUNT(*)` /
            // `MIN` / `MAX` (MetadataElidable) and narrow unfiltered scalar
            // aggregates (ScalarAggregate) it measurably wins on. Its own fine
            // plan-shape gates (single-scan / width / trust) live inside
            // `try_native_over_parquet`; any decline falls to the floor.
            crate::query::table_write_plan::ComputeBackend::Native if !relational_abac_required => {
                let native_snapshot = SnapshotCatalog {
                    dml: dml.clone(),
                    tables: tables.clone(),
                    tenant: tenant_ctx.clone(),
                    identity: identity.clone(),
                };
                // Setup (planning/route) time is attributed here; the native engine
                // records its own `native-vectorized` compute sample inside the run.
                crate::observability::io_trace::record_setup_ms(
                    setup_start.elapsed().as_millis() as u64
                );
                if let Some(result) = try_native_over_parquet(
                    sql,
                    &native_snapshot,
                    &parquet_loc_by_key,
                    &parquet_trust_by_key,
                )
                .await
                {
                    tracing::debug!(
                        target: "proximadb::compute_route",
                        "native-over-parquet served as PRIMARY (op={:?}); DataFusion floor bypassed",
                        operation_class
                    );
                    if let Some((skey, lsn)) = &cache_ctx {
                        populate_olap_result_cache(
                            result_cache,
                            skey,
                            *lsn,
                            result.clone(),
                            &native_snapshot.tables,
                        );
                    }
                    return Some(Ok(result));
                }
                // Native declined → fall through to the DataFusion floor below.
            }
            // ADR-059: DuckDB-Local as PRIMARY for the join/agg-shaped parquet route
            // (the measured 100–700× DataFusion join-plan gap, TD-OLAP-15/TD-OLAP-2).
            // The remaining gate is the ADR-025 TRUST probe: DuckDB reads bare
            // parquet and cannot reconcile a post-snapshot WAL delta, so it serves
            // only when every referenced table's delta is EMPTY (the delta-merging
            // DataFusion floor serves everything else; a probe error fails closed to
            // the floor). The probe is the TD-OLAP-17 per-collection high-water
            // check DataFusion itself pays at table open, so the common no-writes
            // case costs no scan.
            #[cfg(feature = "duckdb")]
            crate::query::table_write_plan::ComputeBackend::DuckDbCompat
                if !relational_abac_required =>
            {
                let duckdb_delta_clean = {
                    use crate::query::execution::olap_delta_merge::OlapDeltaSource;
                    let mut clean = true;
                    for (tkey, params) in &olap_delta_tables {
                        match dml
                            .changed_oids_since(tkey, params.snapshot_lsn, tenant)
                            .await
                        {
                            Ok(oids) if oids.is_empty() => {}
                            _ => {
                                clean = false;
                                break;
                            }
                        }
                    }
                    clean
                };
                if duckdb_delta_clean {
                    let duck_context = QueryExecutionContext {
                        parquet_tables: parquet_tables.clone(),
                        parquet_table_trust: parquet_table_trust.clone(),
                        identity: identity.clone(),
                        controls: controls.clone(),
                        ..Default::default()
                    };
                    crate::observability::io_trace::record_setup_ms(
                        setup_start.elapsed().as_millis() as u64,
                    );
                    match execute_sql_with_backend(
                        crate::query::table_write_plan::ComputeBackend::DuckDbCompat,
                        sql,
                        duck_context,
                    )
                    .await
                    {
                        Ok(result) => {
                            crate::observability::io_trace::record_route(
                                &crate::query::route_cost_model::shape_class(&shape),
                                "DuckDbCompat",
                            );
                            tracing::debug!(
                                target: "proximadb::compute_route",
                                "duckdb-local served as PRIMARY (join/agg parquet shape); \
                                 DataFusion floor bypassed"
                            );
                            if let Some((skey, lsn)) = &cache_ctx {
                                populate_olap_result_cache(
                                    result_cache,
                                    skey,
                                    *lsn,
                                    result.clone(),
                                    &tables,
                                );
                            }
                            return Some(Ok(result));
                        }
                        Err(e) => {
                            tracing::debug!(
                                target: "proximadb::compute_route",
                                "duckdb-local PRIMARY declined ({e}); DataFusion floor serves"
                            );
                        }
                    }
                }
                // Not delta-clean or DuckDB declined → fall through to the floor.
            }
            // DataFusionLocal (or a DuckDbCompat decision in a non-`duckdb` build) →
            // the floor serves directly, no primary attempt.
            _ => {}
        }

        // === DataFusion floor (shared) ===
        // Reached directly for a DataFusionLocal decision, or by fall-through when a
        // Native/DuckDB PRIMARY declined. This IS the correctness floor for the
        // OLAP-over-parquet route.
        let context = QueryExecutionContext {
            parquet_tables,
            pinned_external_tables: Vec::new(),
            parquet_table_trust,
            parquet_abac_required: relational_abac_required,
            parquet_table_abac,
            vector_ops,
            graph_ops,
            identity: identity.clone(),
            // ADR-025: reconcile opted-in parquet-backed tables with their
            // post-snapshot WAL delta at scan time (default-ON for eligible
            // tables). `None` keeps the bare-Parquet read.
            // TD-USUB-2: native relational tables registered with the DataFusion
            // floor (and its `ctx.sql` fallback). `None` whenever the gate is off or
            // no table is native. A mixed query registers only its non-Parquet
            // tables here — the Parquet ones arrive through `parquet_tables` — so no
            // table is registered twice (ADR-097 P3.1 PR 8).
            native_tables: if native_registerable {
                Some(
                    crate::query::execution::native_table_provider::NativeTableConfig {
                        source: dml.clone(),
                        tables: tables
                            .iter()
                            .filter(|(k, _)| !parquet_loc_by_key.contains_key(*k))
                            .map(|(k, t)| (k.clone(), t.table_name.clone()))
                            .collect(),
                        row_cap:
                            crate::query::execution::native_table_provider::native_table_row_cap(),
                    },
                )
            } else {
                None
            },
            olap_delta: if olap_delta_tables.is_empty() {
                None
            } else {
                Some(crate::query::execution::olap_delta_merge::OlapDeltaConfig {
                    source: dml.clone(),
                    tables: olap_delta_tables,
                })
            },
            // Full ANSI SQL over pgwire: when the shared relational frontend can't
            // yet lower a query (e.g. typed DATE literals, certain subquery/window
            // shapes), execute it through DataFusion's own ANSI SQL planner over the
            // same registered Parquet tables. The query still routes through pgwire →
            // ComputeScheduler → the DataFusion engine; only the lowering frontend
            // differs. The shared logical plane stays the fast path where it works.
            allow_engine_sql_fallback: true,
            controls: controls.clone(),
        };
        // ADR-030 / TD-158: time the DataFusion execution so the always-on billing
        // observer can attribute KRU to this engine at scope close. `record_compute_ms`
        // no-ops outside an `io_trace` scope.
        crate::observability::io_trace::record_setup_ms(setup_start.elapsed().as_millis() as u64);
        let started = std::time::Instant::now();
        let floor_backend = crate::query::table_write_plan::ComputeBackend::DataFusionLocal;
        // Fold-attribution correctness (TD-ROUTE-3): if a Native/DuckDB PRIMARY was
        // decided but declined above, the floor is about to serve — re-stamp the
        // route to DataFusion ("last write wins") so the declined engine's cost
        // cells are not poisoned with DataFusion's measured quantities. A direct
        // DataFusionLocal decision was already stamped by `finalize_route`, so the
        // guard skips the redundant re-stamp.
        if !matches!(
            decision.backend,
            crate::query::table_write_plan::ComputeBackend::DataFusionLocal
        ) {
            crate::observability::io_trace::record_route(
                &crate::query::route_cost_model::shape_class(&shape),
                &crate::query::compute_scheduler::backend_label(&floor_backend),
            );
        }
        // ADR-095 D3: the OLAP engine reads Parquet plus the WAL change feed,
        // neither of which holds a transaction's staged writes. Answering from
        // here while the calling transaction has some would silently miss its
        // own earlier statements, so refuse (typed, before any result).
        if dml.staged_write_count() > 0 {
            return Some(Err(coded_error(
                "0A000",
                "this query routes to the parquet-backed OLAP engine, which cannot read the                  uncommitted rows of the current transaction; commit or roll back first",
            )));
        }
        let engine_result = execute_sql_with_backend(floor_backend.clone(), sql, context).await;
        crate::observability::io_trace::record_compute_ms(
            &crate::query::compute_scheduler::backend_label(&floor_backend),
            started.elapsed().as_millis() as u64,
        );
        // TD-OLAP-4 (engine dimension): optional native SHADOW — run the same query
        // on the native vectorized engine over the same parquet, purely to record a
        // `native-vectorized` compute sample next to DataFusion's for the trace.
        // Default-OFF, benchmark-only; the result is discarded (DataFusion's stands)
        // and any failure is swallowed, so it never affects correctness or latency
        // of the served query.
        if !relational_abac_required
            && crate::query::execution::native_engine::native_shadow_enabled()
        {
            let probe_snapshot = SnapshotCatalog {
                dml: dml.clone(),
                tables: tables.clone(),
                tenant: tenant_ctx.clone(),
                identity: identity.clone(),
            };
            shadow_probe_native_parquet(
                sql,
                &probe_snapshot,
                &parquet_loc_by_key,
                &parquet_trust_by_key,
            )
            .await;
        }
        match engine_result {
            Ok(result) => {
                // A table function's rows are not catalog-table dependencies, so
                // the cache could not invalidate them: never cached.
                if let Some((skey, lsn)) = cache_ctx.as_ref().filter(|_| !has_udtf) {
                    populate_olap_result_cache(result_cache, skey, *lsn, result.clone(), &tables);
                }
                return Some(Ok(result));
            }
            // Switching a published input to the native record store changes
            // its visibility authority. A row-cap decline cannot authorize that
            // fallback, even if opening the latest metadata found no DVs: a
            // concurrent publication could change that before the native scan.
            Err(e)
                if mixed_registerable
                    && e.to_string().contains(
                        crate::query::execution::native_table_provider::MIXED_QUERY_ROW_CAP_DECLINE,
                    ) =>
            {
                return Some(Err(format!(
                    "{e}; cannot fall back to native storage for published inputs without a shared snapshot"
                )));
            }
            // Fail-closed ABAC lowering decline (e.g. Parquet file schema drifted
            // from catalog schema so the predicate could not lower losslessly):
            // fall through to Volcano rather than serving unfiltered rows.
            Err(e)
                if relational_abac_required
                    && e.to_string().contains(
                        crate::datafusion::engine_adapters::ABAC_PARQUET_DECLINE_MARKER,
                    ) =>
            {
                tracing::debug!(
                    target: "proximadb::compute_route",
                    error = %e,
                    "ABAC Parquet lowering declined at scan open; falling back to Volcano"
                );
            }
            Err(e) => return Some(Err(e.to_string())),
        }
    }

    let snapshot = SnapshotCatalog {
        dml: dml.clone(),
        tables,
        tenant: tenant_ctx,
        identity,
    };
    // Lower + plan via the shared planning path (so EXPLAIN discloses exactly this
    // plan). `None` → lowering declined → fall through to legacy. From the planned
    // physical onward, errors are real and surface to the client.
    //
    // TD-USUB-2 fail-closed: the frontend always declines `OVER (…)` (TD-187), and a
    // windowed query that reaches here had no DataFusion route (e.g. a native table
    // with `PROXIMADB_NATIVE_TABLE_PROVIDER` off). pgwire's legacy single-table path
    // (`require_engagement`) would drop the window and serve a silently wrong answer,
    // so decline it explicitly instead. Off-pgwire callers keep their own fallback.
    let physical = match plan_over_snapshot(sql, &snapshot) {
        Some(Ok(p)) => p,
        Some(Err(e)) => return Some(Err(e)),
        None if !require_engagement => return None,
        None => {
            return window_decline(query, relational_abac_required || in_vector_store).map(Err);
        }
    };
    crate::observability::io_trace::record_setup_ms(setup_start.elapsed().as_millis() as u64);
    match execute_physical(physical, &snapshot, controls).await {
        Ok(result) => {
            if let Some((skey, lsn)) = &cache_ctx {
                populate_olap_result_cache(
                    result_cache,
                    skey,
                    *lsn,
                    result.clone(),
                    &snapshot.tables,
                );
            }
            Some(Ok(result))
        }
        Err(e) => Some(Err(e)),
    }
}

async fn run_demo_select(
    engine: Arc<InMemoryRelationalEngine>,
    logical: proximadb_relational_algebra::LogicalNode,
    controls: ExecutionControls,
) -> Result<ExecutionPipelineResult, String> {
    let factory = EngineReaderFactory::new(engine);
    let resolver = StaticCapabilities {
        caps: ReaderCapabilities::full(),
        pk_columns: Vec::new(),
        secondary_columns: Vec::new(),
    };
    run_plan(&factory, resolver, logical, controls).await
}

#[cfg(feature = "datafusion-integration")]
async fn execute_pinned_external_select(
    sql: &str,
    pinned: HashMap<String, proximadb_catalog::CatalogTableSchema>,
    identity: proximadb_runtime::OwnedPortIdentity,
    controls: ExecutionControls,
    setup_start: std::time::Instant,
) -> Result<ExecutionPipelineResult, String> {
    use crate::datafusion::engine_adapters::pinned_external;
    use crate::query::table_write_plan::ComputeBackend;

    #[cfg(feature = "duckdb")]
    let benchmark = {
        use crate::services::ddl::pinned_external::PinnedExternalFormat;
        crate::query::execution::duckdb_pinned::PinnedSession::current().filter(|_| {
            crate::query::execution::duckdb_pinned::eligible_sql(sql)
                && !controls.prepared_statement
                && pinned.iter().all(|(name, schema)| {
                    !name.bytes().any(|b| b.is_ascii_uppercase())
                        && schema.storage_layouts.iter().any(|layout| {
                            PinnedExternalFormat::for_layout(layout)
                                == Some(PinnedExternalFormat::Iceberg)
                        })
                })
        })
    };

    #[cfg(feature = "duckdb")]
    if let Some(session) = benchmark {
        use crate::observability::io_trace;
        use futures::{StreamExt, stream};
        io_trace::record_route("external-pinned", "DuckDbCompat");
        // Only the isolated experiment binds concurrently. Drain every
        // started attempt so the trace also accounts for failed inventories.
        let bindings: Vec<_> = stream::iter(pinned)
            .map(|(name, schema)| {
                let controls = &controls;
                async move {
                    let table = pinned_external::open_table(&schema, controls).await;
                    controls.check_cancelled().map_err(|e| e.to_string())?;
                    let provider =
                        table.map_err(|e| format!("pinned external table {name}: {e:#}"))?;
                    Ok::<_, String>((name, provider.into_source()))
                }
            })
            .buffered(4)
            .collect()
            .await;
        io_trace::record_setup_ms(setup_start.elapsed().as_millis() as u64);
        let sources = bindings.into_iter().collect::<Result<_, _>>()?;
        tracing::info!(target:"proximadb::duckdb_pinned", setup_us=setup_start.elapsed().as_micros() as u64,"bound pinned inventories");
        // Only unqualified public names reach this point. Match the floor's
        // full executor timer, including dispatch, conversion and failures.
        let start = std::time::Instant::now();
        let result = session
            .execute(sql, "public", identity, sources, controls)
            .await;
        io_trace::record_compute_ms("DuckDbCompat", start.elapsed().as_millis() as u64);
        return result.map_err(|e| format!("pinned DuckDB: {e}"));
    }
    let mut providers: Vec<(String, Arc<dyn datafusion::datasource::TableProvider>)> =
        Vec::with_capacity(pinned.len());
    for (name, schema) in pinned {
        let provider = pinned_external::open_table(&schema, &controls).await;
        let provider = controls
            .check_cancelled()
            .map_err(|e| e.to_string())
            .and_then(|()| provider.map_err(|e| format!("pinned external table {name}: {e:#}")))
            .inspect_err(|_| {
                crate::observability::io_trace::record_setup_ms(
                    setup_start.elapsed().as_millis() as u64
                );
            })?;
        providers.push((name, Arc::new(provider)));
    }
    let context = QueryExecutionContext {
        pinned_external_tables: providers,
        identity,
        allow_engine_sql_fallback: true,
        controls,
        ..Default::default()
    };
    crate::observability::io_trace::record_setup_ms(setup_start.elapsed().as_millis() as u64);
    let start = std::time::Instant::now();
    crate::observability::io_trace::record_route("external-pinned", "DataFusionLocal");
    let cancellation = context.controls.clone();
    let result = execute_sql_with_backend(ComputeBackend::DataFusionLocal, sql, context).await;
    cancellation.check_cancelled().map_err(|e| e.to_string())?;
    crate::observability::io_trace::record_compute_ms(
        "DataFusionLocal",
        start.elapsed().as_millis() as u64,
    );
    result.map_err(|e| e.to_string())
}

/// Plan + build + drain an executor for `logical` against `factory`, using
/// `resolver` for capability/PK-lookup planning (engine path → `StaticCapabilities`,
/// real-data path → `SnapshotCapabilities`).
async fn run_plan<F: ReaderFactory, R: CapabilityResolver>(
    factory: &F,
    resolver: R,
    logical: proximadb_relational_algebra::LogicalNode,
    controls: ExecutionControls,
) -> Result<ExecutionPipelineResult, String> {
    let planner = Planner::new(resolver);
    let physical = plan_instrumented(&planner, logical)?;
    execute_physical(physical, factory, controls).await
}

/// Plan `logical` and record the TD-EXEC-2 Slice-1 observe-only trace fields into
/// the active io_trace scope: planning wall ms, the planner recursion's measured
/// stack high-water mark (via `stack_probe`), and the served plan's geometry
/// vector (`measure_geometry`, iterative — safe on any depth). This is the
/// plan→execute seam the calibration ledger reads; it makes no decision and
/// changes no behavior, and every record call no-ops outside an io_trace scope.
fn plan_instrumented<R: CapabilityResolver>(
    planner: &Planner<R>,
    logical: proximadb_relational_algebra::LogicalNode,
) -> Result<PhysicalPlan, String> {
    let plan_start = std::time::Instant::now();
    let (planned, stack_hwm) = stack_probe::probe(|| planner.plan(logical));
    let physical = planned.map_err(|e| format!("plan: {e}"))?;
    crate::observability::io_trace::record_plan_ms(plan_start.elapsed().as_millis() as u64);
    if stack_hwm > 0 {
        crate::observability::io_trace::record_stack_hwm(stack_hwm);
    }
    let g = measure_geometry(&physical);
    let ops: Vec<(&str, u64)> = g
        .op_histogram
        .iter()
        .map(|(kind, count)| (kind.as_str(), u64::from(*count)))
        .collect();
    crate::observability::io_trace::record_plan_geometry(
        g.max_depth as u64,
        g.node_count as u64,
        g.leaf_count as u64,
        g.max_fanout as u64,
        u64::from(g.blocking_count),
        &ops,
    );
    Ok(physical)
}

/// Build + open + drain an executor for an already-planned `physical` plan.
/// Shared tail of `run_plan` and the real-data path so EXPLAIN (which plans
/// without executing) and execution run the SAME `PhysicalPlan`.
async fn execute_physical<F: ReaderFactory>(
    physical: PhysicalPlan,
    factory: &F,
    controls: ExecutionControls,
) -> Result<ExecutionPipelineResult, String> {
    if plan_has_raw_cross_join(&physical) {
        return Err(
            "0A000: native execution declined an unnormalized cross join; use an explicit equi-join or a vectorized backend"
                .to_string(),
        );
    }
    // ADR-030 / TD-158: feed the per-query I/O trace the native engine's compute
    // time so the always-on billing observer can emit KRU(tenant, "native") at
    // scope close. `record_compute_ms` no-ops outside an `io_trace` scope.
    let started = std::time::Instant::now();
    let result = NativeVolcanoEngine::execute_physical(physical, factory, controls)
        .await
        .map_err(|e| e.to_string());
    crate::observability::io_trace::record_compute_ms(
        "native",
        started.elapsed().as_millis() as u64,
    );
    result
}

/// Like [`execute_physical`] but meters every operator (EXPLAIN ANALYZE): returns the
/// result plus per-operator [`NodeMetric`]s in pre-order (aligned with
/// `explain_physical`'s line order). The executor tree is dropped before reading the
/// metrics so each `MeteredExec` has flushed its counters.
async fn execute_physical_metered<F: ReaderFactory>(
    physical: PhysicalPlan,
    factory: &F,
) -> Result<(ExecutionPipelineResult, Vec<NodeMetric>), String> {
    if plan_has_raw_cross_join(&physical) {
        return Err(
            "0A000: native execution declined an unnormalized cross join; use an explicit equi-join or a vectorized backend"
                .to_string(),
        );
    }
    NativeVolcanoEngine::execute_physical_metered(physical, factory, ExecutionControls::default())
        .await
        .map_err(|e| e.to_string())
}

/// Availability boundary for TD-REL-LOWER-2: after planner normalization,
/// Volcano must never enumerate a raw cross product. Equi predicates should
/// already have become inner/hash joins; remaining CROSS nodes fail loudly.
fn plan_has_raw_cross_join(plan: &PhysicalPlan) -> bool {
    match plan {
        PhysicalPlan::Join {
            left, right, kind, ..
        } => {
            *kind == proximadb_relational_algebra::JoinKind::Cross
                || plan_has_raw_cross_join(left)
                || plan_has_raw_cross_join(right)
        }
        PhysicalPlan::Filter { input, .. }
        | PhysicalPlan::Project { input, .. }
        | PhysicalPlan::Aggregate { input, .. }
        | PhysicalPlan::Sort { input, .. }
        | PhysicalPlan::Limit { input, .. }
        | PhysicalPlan::Distinct { input, .. }
        | PhysicalPlan::AssertMaxOneRow { input } => plan_has_raw_cross_join(input),
        PhysicalPlan::Union { inputs, .. } => inputs.iter().any(plan_has_raw_cross_join),
        PhysicalPlan::SetOp { left, right, .. } => {
            plan_has_raw_cross_join(left) || plan_has_raw_cross_join(right)
        }
        PhysicalPlan::Scan { .. } | PhysicalPlan::Values { .. } => false,
    }
}

/// Lower + plan a SELECT over an already-prepared `SnapshotCatalog` to a Volcano
/// `PhysicalPlan`. The single planning path shared by execution
/// ([`try_run_select`]) and `EXPLAIN` ([`explain_select_route_with_catalog`]) so
/// the disclosed plan is exactly the one that runs. `None` = lowering declined
/// (fall through to legacy); `Some(Err)` = a real planning error.
fn plan_over_snapshot(
    sql: &str,
    snapshot: &SnapshotCatalog,
) -> Option<Result<PhysicalPlan, String>> {
    let logical = match lower_sql(sql, snapshot) {
        Ok(p) => p,
        Err(e) => {
            tracing::debug!(
                target: "proximadb::pgwire::new_pipeline",
                "lower_sql declined `{sql}` over real data: {e}; falling through to legacy"
            );
            return None;
        }
    };
    // Per-table PK ordinals so the planner can rewrite PK-equality scans to
    // ScanAccess::PkLookup (single-column PK only — see PreparedTable).
    let pk_by_table: HashMap<String, Vec<usize>> = snapshot
        .tables
        .iter()
        .map(|(key, prepared)| (key.clone(), prepared.pk_columns.clone()))
        .collect();
    // TD-127: per-table secondary-indexed columns so the planner can rewrite a
    // non-PK equality / IN-list to ScanAccess::SecondaryLookup.
    let secondary_by_table: HashMap<String, Vec<String>> = snapshot
        .tables
        .iter()
        .map(|(key, prepared)| (key.clone(), prepared.secondary_columns.clone()))
        .collect();
    let resolver = SnapshotCapabilities {
        pk_by_table,
        secondary_by_table,
    };
    let planner = Planner::new(resolver);
    Some(plan_instrumented(&planner, logical))
}

// =========================================================================
// TD-OLAP-4 native SHADOW probe (engine dimension). Default-OFF, benchmark-only:
// run the SAME parquet SELECT on the native vectorized engine alongside DataFusion
// to record a `native-vectorized` compute sample in the io-trace. The native
// result is discarded (DataFusion's is authoritative) and all failures are
// swallowed, so the probe never changes the served result or fails a query.
// =========================================================================

/// Column names emitted by the plan's sole `Scan` node, or `None` if the plan has
/// zero or more than one scan (multi-table / no-table). Used to build the native
/// parquet reader's projection so it reads the same columns DataFusion does.
#[cfg(feature = "datafusion-integration")]
fn single_scan_columns(plan: &PhysicalPlan) -> Option<Vec<String>> {
    fn collect(plan: &PhysicalPlan, count: &mut usize, out: &mut Option<Vec<String>>) {
        match plan {
            PhysicalPlan::Scan { output_schema, .. } => {
                *count += 1;
                *out = Some(
                    output_schema
                        .columns
                        .iter()
                        .map(|c| c.name.clone())
                        .collect(),
                );
            }
            PhysicalPlan::Filter { input, .. }
            | PhysicalPlan::Project { input, .. }
            | PhysicalPlan::Aggregate { input, .. }
            | PhysicalPlan::Sort { input, .. }
            | PhysicalPlan::Limit { input, .. }
            | PhysicalPlan::Distinct { input, .. }
            | PhysicalPlan::AssertMaxOneRow { input } => collect(input, count, out),
            PhysicalPlan::Join { left, right, .. } => {
                collect(left, count, out);
                collect(right, count, out);
            }
            PhysicalPlan::Union { inputs, .. } => {
                for i in inputs {
                    collect(i, count, out);
                }
            }
            _ => {}
        }
    }
    let mut count = 0usize;
    let mut out = None;
    collect(plan, &mut count, &mut out);
    (count == 1).then_some(out).flatten()
}

/// Is this an unfiltered, ungrouped `COUNT(*)` (possibly under a `Limit`) directly
/// over a `Scan`? Then the answer is the sum of the parquet/PAX footer row counts —
/// a metadata read, no column scan. (`scan_cols` can't detect this: the relational
/// `Scan.output_schema` is full-width, so COUNT(*) would otherwise read all columns.)
#[cfg(feature = "datafusion-integration")]
fn is_pure_count_star(plan: &PhysicalPlan) -> bool {
    use proximadb_relational_algebra::AggregateExpr;
    match plan {
        // A `COUNT(*)` lowers to `Project(Aggregate(Scan))` (the Project names/orders
        // the output) — recurse through both Project and Limit to the Aggregate.
        PhysicalPlan::Limit { input, .. } | PhysicalPlan::Project { input, .. } => {
            is_pure_count_star(input)
        }
        PhysicalPlan::Aggregate {
            input,
            group_by,
            aggregates,
            having,
            ..
        } => {
            group_by.is_empty()
                && having.is_none()
                && !aggregates.is_empty()
                && aggregates.iter().all(|a| {
                    matches!(
                        &a.agg,
                        AggregateExpr::Count {
                            arg: None,
                            distinct: false
                        }
                    )
                })
                // MUST be an UNFILTERED scan: a pushed-down `Scan.predicate`
                // (`WHERE AdvEngineID<>0`, `WHERE URL LIKE …`) means the count is
                // over the FILTERED rows — footer elision would ignore the filter
                // and return the wrong (whole-table) count.
                && matches!(input.as_ref(), PhysicalPlan::Scan { predicate: None, .. })
        }
        _ => false,
    }
}

/// TD-OLAP-4 metadata elision: if the plan is an UNGROUPED, UNFILTERED aggregate
/// over a `Scan` whose aggregates are all `COUNT(*)` / `COUNT(col)` / `MIN(col)` /
/// `MAX(col)` on NUMERIC columns, build the answer row directly from the parquet
/// FOOTER (row count + per-column min/max/null_count) — zero column I/O, flat cost
/// (matching DataFusion's `AggregateStatistics`). Returns `None` (→ scan) for
/// SUM/AVG/DISTINCT, non-column args, string columns (truncated stats), or any
/// column lacking full footer coverage.
#[cfg(feature = "datafusion-integration")]
fn elidable_aggregate_batch(
    plan: &PhysicalPlan,
    table: &crate::datafusion::engine_adapters::ObjectStoreParquetTable,
    file_schema: &arrow::datatypes::SchemaRef,
) -> Option<arrow_array::RecordBatch> {
    use arrow_array::{ArrayRef, Float64Array, Int64Array};
    use proximadb_relational_algebra::AggregateExpr;
    use proximadb_relational_types::Expr;

    fn find_agg(p: &PhysicalPlan) -> Option<&PhysicalPlan> {
        match p {
            PhysicalPlan::Project { input, .. } | PhysicalPlan::Limit { input, .. } => {
                find_agg(input)
            }
            PhysicalPlan::Aggregate { .. } => Some(p),
            _ => None,
        }
    }
    let PhysicalPlan::Aggregate {
        input,
        group_by,
        aggregates,
        having,
        ..
    } = find_agg(plan)?
    else {
        return None;
    };
    if !group_by.is_empty()
        || having.is_some()
        || !matches!(
            input.as_ref(),
            PhysicalPlan::Scan {
                predicate: None,
                ..
            }
        )
    {
        return None;
    }
    // Resolve a catalog column name to the FILE column (case-insensitive — CamelCase
    // DDL over a lowercased parquet) → (parquet-stats key, Arrow type).
    let resolve = |name: &str| -> Option<(String, arrow::datatypes::DataType)> {
        file_schema
            .fields()
            .iter()
            .find(|f| f.name().eq_ignore_ascii_case(name))
            .map(|f| (f.name().clone(), f.data_type().clone()))
    };
    let rows = table.estimated_rows()?;
    let mut fields: Vec<arrow::datatypes::Field> = Vec::with_capacity(aggregates.len());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(aggregates.len());
    for na in aggregates {
        let (dt, arr): (arrow::datatypes::DataType, ArrayRef) = match &na.agg {
            AggregateExpr::Count {
                arg: None,
                distinct: false,
            } => (
                arrow::datatypes::DataType::Int64,
                std::sync::Arc::new(Int64Array::from(vec![rows as i64])),
            ),
            AggregateExpr::Count {
                arg: Some(Expr::Column(c)),
                distinct: false,
            } => {
                let (cn, _) = resolve(&c.name)?;
                let (_, _, nulls) = table.aggregate_numeric_bounds(&cn)?;
                (
                    arrow::datatypes::DataType::Int64,
                    std::sync::Arc::new(Int64Array::from(vec![rows.saturating_sub(nulls) as i64])),
                )
            }
            AggregateExpr::Min {
                arg: Expr::Column(c),
            }
            | AggregateExpr::Max {
                arg: Expr::Column(c),
            } => {
                let (cn, dt) = resolve(&c.name)?;
                let (lo, hi, _) = table.aggregate_numeric_bounds(&cn)?;
                let v = if matches!(na.agg, AggregateExpr::Max { .. }) {
                    hi
                } else {
                    lo
                };
                let arr = arrow::compute::cast(&Float64Array::from(vec![v]), &dt).ok()?;
                (dt, arr)
            }
            // SUM/AVG/DISTINCT/STRING_AGG/non-column → not footer-elidable.
            _ => return None,
        };
        fields.push(arrow::datatypes::Field::new(&na.name, dt, true));
        arrays.push(arr);
    }
    arrow_array::RecordBatch::try_new(
        std::sync::Arc::new(arrow::datatypes::Schema::new(fields)),
        arrays,
    )
    .ok()
}

/// Opt-in gate for native filtered parquet scans (see `try_native_over_parquet`).
#[cfg(feature = "datafusion-integration")]
fn native_filtered_scan_enabled() -> bool {
    std::env::var("PROXIMADB_NATIVE_FILTERED_SCAN").is_ok_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// The pushed-down predicate of the plan's single `Scan`, if any (descends the
/// same single-input chain as [`plan_scan_has_predicate`]; joins/unions → None).
#[cfg(feature = "datafusion-integration")]
fn single_scan_predicate(plan: &PhysicalPlan) -> Option<&proximadb_relational_types::Expr> {
    match plan {
        PhysicalPlan::Scan { predicate, .. } => predicate.as_ref(),
        PhysicalPlan::Filter { input, .. }
        | PhysicalPlan::Project { input, .. }
        | PhysicalPlan::Aggregate { input, .. }
        | PhysicalPlan::Sort { input, .. }
        | PhysicalPlan::Limit { input, .. }
        | PhysicalPlan::Distinct { input, .. }
        | PhysicalPlan::AssertMaxOneRow { input } => single_scan_predicate(input),
        _ => None,
    }
}

/// Does any `Scan` in the plan carry a pushed-down `predicate`? Native applies it
/// only on the injected-parquet path (FilterProject above the pruning scan, behind
/// `PROXIMADB_NATIVE_FILTERED_SCAN`); otherwise filtered scans route to DataFusion.
#[cfg(feature = "datafusion-integration")]
fn plan_scan_has_predicate(plan: &PhysicalPlan) -> bool {
    match plan {
        PhysicalPlan::Scan { predicate, .. } => predicate.is_some(),
        PhysicalPlan::Filter { input, .. }
        | PhysicalPlan::Project { input, .. }
        | PhysicalPlan::Aggregate { input, .. }
        | PhysicalPlan::Sort { input, .. }
        | PhysicalPlan::Limit { input, .. }
        | PhysicalPlan::Distinct { input, .. }
        | PhysicalPlan::AssertMaxOneRow { input } => plan_scan_has_predicate(input),
        PhysicalPlan::Join { left, right, .. } => {
            plan_scan_has_predicate(left) || plan_scan_has_predicate(right)
        }
        PhysicalPlan::Union { inputs, .. } => inputs.iter().any(plan_scan_has_predicate),
        _ => false,
    }
}

/// Does the plan contain an `Aggregate` with a non-empty `GROUP BY`? Native's
/// `HashAggregate` is in-memory with no spilling, so a high-cardinality group-by
/// (e.g. `GROUP BY UserID` over 100M rows) balloons the hash table to tens of GB
/// and OOMs. Until a bounded/spilling aggregate lands, the shadow declines grouped
/// aggregates — they route to DataFusion (its partitioned/spilling aggregation
/// handles them), which is itself the dispatch rule the trace confirms.
#[cfg(feature = "datafusion-integration")]
fn plan_has_grouped_aggregate(plan: &PhysicalPlan) -> bool {
    match plan {
        PhysicalPlan::Aggregate {
            input, group_by, ..
        } => !group_by.is_empty() || plan_has_grouped_aggregate(input),
        PhysicalPlan::Filter { input, .. }
        | PhysicalPlan::Project { input, .. }
        | PhysicalPlan::Sort { input, .. }
        | PhysicalPlan::Limit { input, .. }
        | PhysicalPlan::Distinct { input, .. }
        | PhysicalPlan::AssertMaxOneRow { input } => plan_has_grouped_aggregate(input),
        PhysicalPlan::Join { left, right, .. } => {
            plan_has_grouped_aggregate(left) || plan_has_grouped_aggregate(right)
        }
        PhysicalPlan::Union { inputs, .. } => inputs.iter().any(plan_has_grouped_aggregate),
        _ => false,
    }
}

/// Run the native vectorized engine over the same external parquet DataFusion just
/// served, purely to record a per-engine compute sample. Single-table parquet only
/// (MVP); declines silently on anything native can't yet serve. Thin wrapper over
/// [`try_native_over_parquet`] that discards the result — the sample it records via
/// the io-trace is the whole point; DataFusion's answer is the one served.
#[cfg(feature = "datafusion-integration")]
async fn shadow_probe_native_parquet(
    sql: &str,
    snapshot: &SnapshotCatalog,
    parquet_loc_by_key: &HashMap<String, String>,
    parquet_trust_by_key: &HashMap<String, StatsTrust>,
) {
    let _ = try_native_over_parquet(sql, snapshot, parquet_loc_by_key, parquet_trust_by_key).await;
}

/// Serve `sql` on the native vectorized engine over the SAME external parquet
/// DataFusion would read, returning `Some(result)` when native handled it as the
/// PRIMARY backend (its result is wire-identical to DataFusion's for the routed
/// shapes) or `None` to route to DataFusion. This is the single native-over-parquet
/// code path shared by the production route arm ([`try_run_select`], gated on
/// `native_route_enabled`) and the benchmark shadow probe (gated on
/// `native_shadow_enabled`) — every eligibility guard and source selection lives
/// here so the two callers can never diverge (TD-OLAP-4 "favor native by
/// operation").
///
/// Eligibility (any failure → `None`, DataFusion serves): single-table parquet,
/// a single-scan plan, no grouped aggregate (native's non-spilling HashAggregate
/// OOMs on high-cardinality `GROUP BY`), no filter predicate (native has no
/// predicate pushdown, so it would wrongly aggregate unfiltered rows), and a scan
/// no wider than the width cap. The served shapes are exactly the measured native
/// wins: footer-elidable `COUNT(*)`/`MIN`/`MAX` and narrow unfiltered scalar
/// aggregates.
#[cfg(feature = "datafusion-integration")]
async fn try_native_over_parquet(
    sql: &str,
    snapshot: &SnapshotCatalog,
    parquet_loc_by_key: &HashMap<String, String>,
    parquet_trust_by_key: &HashMap<String, StatsTrust>,
) -> Option<ExecutionPipelineResult> {
    // Single-table parquet only — joins are a separately-gated native path.
    if parquet_loc_by_key.len() != 1 {
        return None;
    }
    let table_key = parquet_loc_by_key.keys().next()?;
    let location = parquet_loc_by_key.values().next()?;
    // ADR-058 D5 / §9.A: footer-stats elision (below) is only sound when the
    // writer is authoritative. External/federated parquet (FederatedRead /
    // ExternalAuthoritative / ImportedSnapshot) ⇒ Untrusted ⇒ the
    // COUNT/MIN/MAX-from-footer paths are skipped and the query is served by
    // the trust-safe value-scan. Materialized parquet (ProjectionPublication,
    // which `ALTER TABLE … MATERIALIZE` produces) is ProximaDB-generated ⇒
    // Trusted ⇒ elision stays enabled.
    let stats_trust = parquet_trust_by_key
        .get(table_key)
        .copied()
        .unwrap_or(StatsTrust::Untrusted);
    let sqlp = &sql[..sql.len().min(70)];
    // Lower the SAME SQL to the relational physical plan (decline → skip).
    let physical = match plan_over_snapshot(sql, snapshot) {
        Some(Ok(p)) => p,
        _ => {
            tracing::debug!(target: "proximadb::native_route", "native SKIP plan-declined: {sqlp}");
            return None;
        }
    };
    let Some(scan_cols) = single_scan_columns(&physical) else {
        tracing::debug!(target: "proximadb::native_route", "native SKIP not-single-scan: {sqlp}");
        return None;
    };
    // Skip grouped aggregates: native's non-spilling HashAggregate OOMs on
    // high-cardinality GROUP BY at scale. These route to DataFusion.
    // Opt-in gate (PROXIMADB_NATIVE_ALLOW_GROUPED_AGG): allow grouped aggregates
    // when the caller knows the group cardinality is safe (e.g., SF=0.01 with
    // low-cardinality GROUP BY like Q1's l_returnflag/l_linestatus → 8 groups).
    if plan_has_grouped_aggregate(&physical)
        && std::env::var("PROXIMADB_NATIVE_ALLOW_GROUPED_AGG").is_err()
    {
        tracing::debug!(target: "proximadb::native_route", "native SKIP grouped-aggregate: {sqlp}");
        return None;
    }
    // Filtered scans: native applies the pushed `Scan.predicate` exactly (a
    // FilterProject above the injected parquet source) and prunes row groups /
    // pages with the engine-neutral pruning ladder (TD-OLAPFMT-2). Opt-in until the TPC ledger
    // shows parity (ADR-054 promotion rule): `PROXIMADB_NATIVE_FILTERED_SCAN=1`.
    let scan_predicate = single_scan_predicate(&physical);
    if plan_scan_has_predicate(&physical)
        && (!native_filtered_scan_enabled() || scan_predicate.is_none())
    {
        tracing::debug!(target: "proximadb::native_route", "native SKIP filtered-scan (PROXIMADB_NATIVE_FILTERED_SCAN off): {sqlp}");
        return None;
    }
    let prune_predicates = scan_predicate
        .map(crate::query::execution::native_scan::expr_to_prune_predicates)
        .unwrap_or_default();
    tracing::debug!(target: "proximadb::native_route", "native RUN: {sqlp}");
    // Open the same parquet DataFusion read (table-OPEN cache is warm from its run).
    let table = match crate::datafusion::engine_adapters::ObjectStoreParquetTable::open(location)
        .await
    {
        Ok(t) => t,
        Err(e) => {
            tracing::debug!(target: "proximadb::native_route", %e, "native: table open declined");
            return None;
        }
    };
    // The native file-only scanner/metadata shortcut cannot apply DVs yet.
    // Decline to the delete-aware provider before any raw footer elision.
    let (store, files, file_schema) = table.native_scan_inputs()?;
    // Metadata elision (TD-OLAP-4): unfiltered MIN/MAX/COUNT answered from the
    // parquet FOOTER — zero column I/O, flat cost. The single biggest native win at
    // scale (q07 MIN/MAX: a full-column vectorized scan → a footer read). Emits the
    // pre-computed row and bypasses the scan + HashAggregate entirely.
    // ADR-058 D5 / §9.A: footer-stats elision is TRUST-GATED — only Trusted
    // (ProximaDB-owned) parquet may answer from the footer; Untrusted
    // (external/federated) writer footers may be stale/absent ⇒ fall through to
    // the trust-safe value-scan below.
    if stats_trust == StatsTrust::Trusted
        && let Some(batch) = elidable_aggregate_batch(&physical, &table, &file_schema)
    {
        tracing::debug!(target: "proximadb::native_route", "native ELIDE (footer stats, trusted): {sqlp}");
        let src = Box::new(
            crate::query::execution::native_parquet_scan::StatsAggregateOperator::new(batch),
        );
        return native_result(
            crate::query::execution::native_engine::run_native_source_only(src).await,
            sqlp,
        );
    }
    // Unfiltered COUNT(*): parquet/PAX carry the row count in the FOOTER, so elide
    // the scan entirely — read footers only, emit the count (a metadata op, not a
    // scan). Detected from the PLAN, not `scan_cols`: the relational Scan schema is
    // full-width, so COUNT(*) would otherwise read all 105 columns. Trust-gated
    // (§9.A): the footer row-count is only authoritative for Trusted parquet.
    let source: Box<dyn proximadb_execution_contracts::ExecutionOperator> =
        if stats_trust == StatsTrust::Trusted && is_pure_count_star(&physical) {
            Box::new(
                crate::query::execution::native_parquet_scan::ParquetScanOperator::new_count_only(
                    store, files,
                ),
            )
        } else {
            // The relational Scan schema is full-width (no projection pushdown yet), so
            // `scan_cols` reads every column the scan declares. Native has neither
            // projection nor predicate pushdown, so a wide scan reads all columns
            // row-wise — impractically slow at scale. Cap it: route wide scans to
            // DataFusion (which prunes columns + row groups). This IS the dispatch rule
            // the trace confirms; narrow scans still sample native. (Lifting the cap
            // needs projection/predicate pushdown — the medium-tier native enabler.)
            const NATIVE_SCAN_WIDTH_CAP: usize = 8;
            if scan_cols.len() > NATIVE_SCAN_WIDTH_CAP {
                tracing::debug!(
                    target: "proximadb::native_route",
                    cols = scan_cols.len(),
                    "native SKIP wide-scan (no pushdown): {sqlp}"
                );
                return None;
            }
            // Map the plan's Scan columns → parquet leaf indices by name; build the
            // native scan output schema from the FILE fields (exact Arrow types). Sort
            // ascending so the reader's file-order `ProjectionMask::roots` matches the
            // operator schema — when the plan preserves declared column order (the
            // common case) native aligns; otherwise the native lowering declines and no
            // sample is recorded.
            let mut paired: Vec<(usize, arrow::datatypes::Field)> =
                Vec::with_capacity(scan_cols.len());
            for name in &scan_cols {
                // Match case-insensitively: the catalog/DDL may declare CamelCase
                // columns over a lowercased parquet (e.g. ClickBench). Ordinals still
                // align positionally — native ops reference columns by ordinal, not name.
                let Some((idx, field)) = file_schema
                    .fields()
                    .iter()
                    .enumerate()
                    .find(|(_, f)| f.name().eq_ignore_ascii_case(name))
                else {
                    return None; // column absent from file (schema drift) → never risk a sample
                };
                paired.push((idx, field.as_ref().clone()));
            }
            paired.sort_by_key(|(i, _)| *i);
            let projection: Vec<usize> = paired.iter().map(|(i, _)| *i).collect();
            let out_schema = Arc::new(arrow::datatypes::Schema::new(
                paired.into_iter().map(|(_, f)| f).collect::<Vec<_>>(),
            ));
            Box::new(
                crate::query::execution::native_parquet_scan::ParquetScanOperator::new(
                    store,
                    files,
                    Some(projection),
                    out_schema,
                )
                .with_predicates(prune_predicates),
            )
        };
    native_result(
        crate::query::execution::native_engine::run_native_over_parquet(&physical, source).await,
        sqlp,
    )
}

/// Interpret a native-engine run result for [`try_native_over_parquet`]: `Ok(Some)`
/// → native served it (return the result); `Ok(None)` → native declined the shape;
/// `Err` → native errored. In both non-served cases the caller routes to DataFusion.
#[cfg(feature = "datafusion-integration")]
fn native_result(
    run: Result<Option<ExecutionPipelineResult>, crate::query::execution::engine::ExecutionError>,
    sqlp: &str,
) -> Option<ExecutionPipelineResult> {
    match run {
        Ok(Some(result)) => {
            tracing::debug!(target: "proximadb::native_route", "native served: {sqlp}");
            Some(result)
        }
        Ok(None) => {
            tracing::debug!(target: "proximadb::native_route", "native declined (shape/align): {sqlp}");
            None
        }
        Err(e) => {
            tracing::debug!(target: "proximadb::native_route", %e, "native errored: {sqlp}");
            None
        }
    }
}

// =========================================================================
// P1: DataFusion OLAP route over Parquet-backed tables (course-correction §6 P1)
// Gated on `datafusion-integration`; when the feature is off none of this is
// compiled and `try_run_select` behaves exactly as before (Volcano only).
// =========================================================================

/// The layout MATERIALIZE publishes.
#[cfg(feature = "datafusion-integration")]
const PUBLISHED_COPY: &str = "parquet-snapshot";

/// If `schema` is backed by an external Parquet file (object store / open format),
/// return its location URI. Detects the `CatalogStorageLayout` the route branches on:
/// `physical_format == Parquet` + a read-federation/external authority + a location.
///
/// A copy MATERIALIZE published from a table in the vector store is not one: that
/// store has no change feed, so nothing can tell the reader which rows changed
/// after the copy. SQL reads such a table's own rows; the copy stays available to
/// Iceberg readers.
#[cfg(feature = "datafusion-integration")]
fn catalog_table_is_parquet_backed(
    schema: &proximadb_catalog::CatalogTableSchema,
) -> Option<String> {
    use proximadb_catalog::{CatalogAuthorityMode, CatalogPhysicalFormat};
    let has_change_feed =
        TableRecordStoreRoute::for_schema(schema) == TableRecordStoreRoute::RelationalStorage;
    schema.storage_layouts.iter().find_map(|layout| {
        if layout.name == PUBLISHED_COPY && !has_change_feed {
            return None;
        }
        let format_ok = matches!(layout.physical_format, CatalogPhysicalFormat::Parquet);
        let authority_ok = matches!(
            layout.authority,
            CatalogAuthorityMode::FederatedRead
                | CatalogAuthorityMode::ExternalAuthoritative
                | CatalogAuthorityMode::ImportedSnapshot
                | CatalogAuthorityMode::ExportedPublication
                | CatalogAuthorityMode::ProjectionPublication
        );
        if format_ok && authority_ok {
            layout.location.clone()
        } else {
            None
        }
    })
}

/// Check if a catalog table is PAX-backed (has ProximaBlock format storage layout).
///
/// Returns `true` if the table has ANY storage layout with `ProximaBlock` format,
/// `false` otherwise. This is the PAX analog of `catalog_table_is_parquet_backed`
/// but returns a bool instead of an optional location (PAX location is derived
/// via `DrPathBuilder`, not catalog.location).
pub(crate) fn catalog_table_is_pax_backed(schema: &proximadb_catalog::CatalogTableSchema) -> bool {
    use proximadb_catalog::CatalogPhysicalFormat;
    schema
        .storage_layouts
        .iter()
        .any(|layout| matches!(layout.physical_format, CatalogPhysicalFormat::ProximaBlock))
}

/// Derive a parquet table's [`StatsTrust`] from its catalog authority. The ONLY
/// untrusted writers are external sources ProximaDB did not generate —
/// `FederatedRead` / `ExternalAuthoritative` / `ImportedSnapshot` (their parquet
/// footer stats may be stale or absent ⇒ [`StatsTrust::Untrusted`]). Everything
/// ProximaDB generated — materialized parquet (`ProjectionPublication`, the form
/// `ALTER TABLE … MATERIALIZE` produces), `ExportedPublication`, the WAL-owned
/// authorities — is [`StatsTrust::Trusted`] (ProximaDB wrote the footer).
#[cfg_attr(not(feature = "datafusion-integration"), allow(dead_code))]
fn parquet_stats_trust(schema: &proximadb_catalog::CatalogTableSchema) -> StatsTrust {
    use proximadb_catalog::CatalogAuthorityMode;
    let external = schema
        .storage_layouts
        .iter()
        .filter(|l| {
            matches!(
                l.physical_format,
                proximadb_catalog::CatalogPhysicalFormat::Parquet
            )
        })
        .any(|l| {
            matches!(
                l.authority,
                CatalogAuthorityMode::FederatedRead
                    | CatalogAuthorityMode::ExternalAuthoritative
                    | CatalogAuthorityMode::ImportedSnapshot
            )
        });
    if external {
        StatsTrust::Untrusted
    } else {
        StatsTrust::Trusted
    }
}

// Master switch for the ADR-025 OLAP read-merge. **Default-ON** (ADR-025 PR3):
// once a table is materialized, OLAP `SELECT`s reconcile its cold Parquet base
// with the authoritative post-snapshot WAL delta so `DELETE`/`UPDATE`/`INSERT`
// written after `MATERIALIZE` are reflected. Read-mostly tables (nothing changed
// since the snapshot) take the empty-delta fast path — a bare Parquet read — so
// default-ON is correctness- and cost-neutral for them.
//
// Kill-switch: set `PROXIMADB_OLAP_DELTA_MERGE` to a falsy token
// (`0`/`false`/`off`/`no`, case-insensitive) to force the legacy bare-Parquet
// read engine-wide; individual tables can still opt back in via the
// `olap_delta_merge` storage-layout property. Any other value — or leaving it
// unset — keeps the merge on.
//
// Env read via the shared env_kill_switch! macro (#2450 follow-up, exact-shape
// migration: identical falsy set, default-ON, non-memoized so the pgwire-accuracy
// e2e lane can toggle it mid-process); olap_delta_merge_on below remains as the
// test seam and MUST mirror the macro's kill set (0|false|off|no, trimmed,
// case-insensitive).
//
// (Doc comments must stay OUTSIDE as `//`: `///` above a macro invocation is
// dropped by rustdoc and fires `unused_doc_comment` — the repo-wide convention
// at every env_kill_switch! site; the fn's rustdoc lives inside the braces.)
#[cfg(feature = "datafusion-integration")]
proximadb_config::env_kill_switch! {
    /// Master switch for the ADR-025 OLAP read-merge: reconciles a materialized
    /// table's cold Parquet base with the authoritative post-snapshot WAL delta.
    /// Engine-wide kill-switch; default ON. Per-table re-opt-in via the
    /// `olap_delta_merge` storage-layout property.
    fn olap_delta_merge_enabled() { gate: "PROXIMADB_OLAP_DELTA_MERGE", default: true }
}

/// Pure kill-switch policy mirroring the `env_kill_switch!` read in
/// [`olap_delta_merge_enabled`] — the test seam (unit-testable without mutating
/// the process environment): `None` (unset) or any non-falsy value ⇒ merge ON;
/// only an explicit falsy token turns it OFF.
#[cfg(all(test, feature = "datafusion-integration"))]
fn olap_delta_merge_on(var: Option<&str>) -> bool {
    match var {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Resolve the ADR-025 read-merge parameters for a parquet-backed table, or `None`
/// when it is ineligible (no single-column PK, no recorded `snapshot_lsn`, or not
/// opted in). Ineligible tables fall back to the bare Parquet read.
#[cfg(feature = "datafusion-integration")]
fn olap_delta_table_params(
    schema: &proximadb_catalog::CatalogTableSchema,
    location: &str,
) -> Option<crate::query::execution::olap_delta_merge::OlapDeltaTable> {
    use proximadb_catalog::{CatalogAuthorityMode, CatalogPhysicalFormat};
    // Single-column PK required: the merge recomputes each base row's canonical oid
    // from its PK column. Keyless heaps fall back to the bare Parquet read.
    let pk_column = match schema.primary_key.as_slice() {
        [pk] => pk.clone(),
        _ => return None,
    };
    let layout = schema.storage_layouts.iter().find(|l| {
        matches!(l.physical_format, CatalogPhysicalFormat::Parquet)
            && matches!(
                l.authority,
                CatalogAuthorityMode::FederatedRead
                    | CatalogAuthorityMode::ExternalAuthoritative
                    | CatalogAuthorityMode::ImportedSnapshot
                    | CatalogAuthorityMode::ExportedPublication
                    | CatalogAuthorityMode::ProjectionPublication
            )
    })?;
    let opted_in = olap_delta_merge_enabled()
        || matches!(
            layout
                .properties
                .get("olap_delta_merge")
                .map(String::as_str),
            Some("1" | "true" | "on" | "yes")
        );
    if !opted_in {
        return None;
    }
    // The (version, LSN) pair the ordered-DV merge trusts must come from ONE
    // layout: the `parquet-snapshot` at the opened location. When that layout
    // records its publication, BOTH come from it; otherwise the legacy LSN of
    // the format/authority match is used and no version is trusted (a DV base
    // then refuses, as before).
    let (recorded_metadata_version, snapshot_lsn) = match recorded_publication_at(schema, location)
    {
        Some((version, lsn)) => (Some(version), lsn),
        None => (None, layout.properties.get("snapshot_lsn")?.parse().ok()?),
    };
    Some(crate::query::execution::olap_delta_merge::OlapDeltaTable {
        snapshot_lsn,
        pk_column,
        recorded_metadata_version,
    })
}

/// The `(metadata version, snapshot LSN)` pair recorded by the table's
/// `parquet-snapshot` layout, bound to the location actually being opened. The
/// pair the merge trusts must come from the SAME layout as the base it opens:
/// the delta-merge parameters above select a layout by format and authority,
/// and the opened location comes from a separate scan, so a decoy layout could
/// otherwise lend its version or LSN to another layout's files.
#[cfg(feature = "datafusion-integration")]
fn recorded_publication_at(
    schema: &proximadb_catalog::CatalogTableSchema,
    location: &str,
) -> Option<(u64, u64)> {
    let layout = schema
        .storage_layouts
        .iter()
        .find(|l| l.name == "parquet-snapshot" && l.location.as_deref() == Some(location))?;
    crate::services::dml::recorded_publication(std::slice::from_ref(layout))
}

/// Sync `CatalogLookup` wrapper for the process-wide engine.
struct EngineCatalog(Arc<InMemoryRelationalEngine>);

impl CatalogLookup for EngineCatalog {
    fn lookup_table(&self, name: &str) -> Option<std::sync::Arc<RelationalSchema>> {
        self.0.schema_of(name).map(std::sync::Arc::new)
    }
}

/// Per-table schema/PK cache for a query, pre-resolved from xCatalog.
#[derive(Clone, Debug)]
struct PreparedTable {
    table_name: String,
    /// Shared per-connection snapshot: readers clone the Arc, not the whole
    /// column list, on every open (the schema Vec was deep-cloned per
    /// reader-open and per planner lookup before).
    schema: std::sync::Arc<RelationalSchema>,
    pk_columns: Vec<usize>,
    /// TD-127: names of this table's single-column non-PK secondary indexes
    /// (from `schema_secondary_index_columns`). Threaded into the planner's
    /// `CapabilityResolver::secondary_index_columns` so an equality / IN on
    /// one of these columns can rewrite to `ScanAccess::SecondaryLookup`.
    secondary_columns: Vec<String>,
}

impl PreparedTable {
    fn from_catalog(name: &str, schema: &proximadb_catalog::CatalogTableSchema) -> Self {
        let cols: Vec<ColumnInfo> = schema
            .columns
            .iter()
            .map(|c| ColumnInfo::new(&c.name, c.data_type.clone(), c.nullable))
            .collect();
        let mut pk = Vec::new();
        for (i, c) in schema.columns.iter().enumerate() {
            if schema.primary_key.contains(&c.name) {
                pk.push(i);
            }
        }
        Self {
            table_name: name.to_string(),
            schema: std::sync::Arc::new(RelationalSchema::new(cols)),
            pk_columns: pk,
            secondary_columns: crate::services::record_store::schema_secondary_index_columns(
                schema,
            ),
        }
    }
}

struct SnapshotCatalog {
    dml: Arc<DmlService>,
    tables: HashMap<String, PreparedTable>,
    /// TD-064: connection tenant scope threaded into every snapshot reader so
    /// relational scans/point-lookups read the tenant's record partition.
    tenant: Option<TenantContext>,
    /// ADR-087 canonical caller identity. Owned because readers outlive the
    /// protocol stack frame; projected back to PortIdentity only at the DML
    /// enforcement boundary.
    identity: OwnedPortIdentity,
}

impl CatalogLookup for SnapshotCatalog {
    fn lookup_table(&self, name: &str) -> Option<std::sync::Arc<RelationalSchema>> {
        // Refcount bump — the per-lookup schema deep clone is gone.
        self.tables
            .get(&normalize_table_key(name))
            .map(|t| std::sync::Arc::clone(&t.schema))
    }
}

impl ReaderFactory for SnapshotCatalog {
    fn open_reader(&self, table: &TableId) -> Result<Box<dyn RelationalReader>, ExecError> {
        let key = normalize_table_key(&table.name);
        let prepared = self
            .tables
            .get(&key)
            .ok_or_else(|| ExecError::Internal(format!("table not snapshotted: {}", table.name)))?;
        Ok(Box::new(DmlTableReader {
            dml: self.dml.clone(),
            table_name: prepared.table_name.clone(),
            full_schema: std::sync::Arc::clone(&prepared.schema),
            pk_columns: prepared.pk_columns.clone(),
            tenant: self.tenant.clone(),
            identity: self.identity.clone(),
            open_state: None,
        }))
    }
}

/// `CapabilityResolver` for the real-data pipeline; mirrors the canonical
/// [`StaticCapabilities`]. Supplies per-table single-column PK ordinals so the
/// planner can rewrite a PK-equality scan to `ScanAccess::PkLookup`.
///
/// Route metadata for the PK-lookup it enables: `workload_profile=Oltp`,
/// `authority_mode=ProximaAuthoritative`, `policy_boundary=engine-enforced`,
/// `freshness=latest-committed` (NativeRecord — not an external open-format
/// route). ADR-018 Phase 2 (pgwire SQL parity); TD-076.
struct SnapshotCapabilities {
    pk_by_table: HashMap<String, Vec<usize>>,
    /// TD-127: per-table secondary-indexed column names. Empty / absent =
    /// no secondary index → planner keeps a full scan + filter.
    secondary_by_table: HashMap<String, Vec<String>>,
}

impl CapabilityResolver for SnapshotCapabilities {
    fn capabilities(&self, _table: &TableId) -> ReaderCapabilities {
        // Unchanged pushdown behavior (projection/predicate). PK-lookup,
        // PK-batch (TD-128) and secondary-lookup (TD-127) are advertised here
        // but gated per-table by `primary_key` / `secondary_index_columns`
        // below, so a table without the relevant index keeps a full scan.
        ReaderCapabilities::full()
            .with_pk_lookup_batch(true)
            .with_secondary_lookup(true)
    }

    fn primary_key(&self, table: &TableId) -> Vec<usize> {
        self.pk_by_table
            .get(&normalize_table_key(&table.name))
            .cloned()
            .unwrap_or_default()
    }

    fn secondary_index_columns(&self, table: &TableId) -> Vec<String> {
        self.secondary_by_table
            .get(&normalize_table_key(&table.name))
            .cloned()
            .unwrap_or_default()
    }
}

// =========================================================================
// DmlTableReader — lazy reader that pushes projection/predicate/limit into
// the DmlService scan (only matching, projected rows are materialized).
// =========================================================================

/// Per-scan state captured at `open`: the projected output schema + the rows
/// already fetched (predicate-filtered + projected + limited at the store).
struct ReaderOpenState {
    output_schema: Arc<RelationalSchema>,
    rows: Vec<RelationalRow>,
    cursor: usize,
}

struct DmlTableReader {
    dml: Arc<DmlService>,
    table_name: String,
    full_schema: Arc<RelationalSchema>,
    /// Single-column PK ordinal(s) for the PK-lookup arity check (empty when the
    /// planner won't pick PkLookup for this table).
    pk_columns: Vec<usize>,
    /// TD-064: connection tenant scope for this reader's record partition.
    tenant: Option<TenantContext>,
    /// ADR-087 whole caller identity retained to the enforcement seam.
    identity: OwnedPortIdentity,
    open_state: Option<ReaderOpenState>,
}

impl DmlTableReader {
    /// Resolve the projected output schema from `ScanContext::projection`
    /// (`None` = full schema), mirroring the `VecReader` contract.
    fn resolve_output_schema(
        &self,
        projection: &Option<Vec<String>>,
    ) -> Result<Arc<RelationalSchema>, ReaderError> {
        let Some(names) = projection else {
            return Ok(Arc::clone(&self.full_schema));
        };
        let mut cols = Vec::with_capacity(names.len());
        for n in names {
            let (_idx, info) = self
                .full_schema
                .column_by_name(n)
                .ok_or_else(|| ReaderError::InvalidProjection(n.clone()))?;
            cols.push(info.clone());
        }
        Ok(Arc::new(RelationalSchema::new(cols)))
    }
}

#[async_trait]
impl RelationalReader for DmlTableReader {
    fn name(&self) -> &'static str {
        "dml_relational"
    }

    fn capabilities(&self) -> ReaderCapabilities {
        // Honors projection + predicate + limit + single-column PK lookup
        // (see `lookup_pk`), discrete PK batch (TD-128, `lookup_pk_batch`) and
        // OLTP secondary lookup (TD-127, `lookup_secondary`). The planner gates
        // each per-table via the resolver's `primary_key` /
        // `secondary_index_columns`, so these flags are informational here.
        ReaderCapabilities::full()
            .with_pk_lookup(true)
            .with_pk_lookup_batch(true)
            .with_secondary_lookup(true)
    }

    fn schema(&self) -> &RelationalSchema {
        match &self.open_state {
            Some(state) => &state.output_schema,
            None => &self.full_schema,
        }
    }

    async fn open(&mut self, ctx: &ScanContext) -> Result<(), ReaderError> {
        let output_schema = self.resolve_output_schema(&ctx.projection)?;
        // Predicate ordinals bind to the FULL table schema; evaluate before
        // projection (same contract as VecReader). Type-check up-front.
        if let Some(pred) = &ctx.predicate {
            pred.type_check(&self.full_schema)
                .map_err(ReaderError::PredicateEval)?;
        }
        let predicate: Option<Expr> = ctx.predicate.clone();
        // ADR-043 Invariant 1 — fail-loud predicate: evaluate against the real
        // builtin registry and PROPAGATE any eval error (unknown function, cast,
        // arithmetic, type) instead of coercing it to `false`. The empty registry
        // (`NoFunctions`) and the error-swallowing `matches!(…, Ok(Boolean(true)))`
        // here were a silent-data-loss seam: a pushed-down predicate the native
        // engine could not evaluate dropped every row and presented as a clean empty
        // result. `scan_table_relational` now surfaces the captured error; a query
        // native cannot serve fails loudly and the OLAP route answers it (ADR-039).
        let row_pred = move |full_row: &[ProximaValue]| -> Result<bool, ExprError> {
            match &predicate {
                Some(expr) => match expr.eval(&full_row.to_vec(), builtins())? {
                    ProximaValue::Boolean(b) => Ok(b),
                    // SQL three-valued logic: NULL (and any non-boolean predicate
                    // result) is not TRUE, so the row is excluded — this is a
                    // *value*, not an error, and is the correct filter semantics.
                    _ => Ok(false),
                },
                None => Ok(true),
            }
        };
        let row_pred_ref: Option<
            &(dyn Fn(&[ProximaValue]) -> Result<bool, ExprError> + Send + Sync),
        > = if ctx.predicate.is_some() {
            Some(&row_pred)
        } else {
            None
        };
        let limit = ctx.limit.map(|l| l as usize);
        let (_schema, rows) = self
            .dml
            .scan_table_relational(
                &self.table_name,
                ctx.projection.as_deref(),
                row_pred_ref,
                limit,
                self.tenant.as_ref(),
                self.identity.as_borrowed(),
            )
            .await
            .map_err(|e| ReaderError::Storage(e.to_string()))?;
        self.open_state = Some(ReaderOpenState {
            output_schema,
            rows,
            cursor: 0,
        });
        Ok(())
    }

    async fn next_row(&mut self) -> Result<Option<RelationalRow>, ReaderError> {
        let state = self.open_state.as_mut().ok_or(ReaderError::NotOpen)?;
        if state.cursor >= state.rows.len() {
            return Ok(None);
        }
        let row = state.rows[state.cursor].clone();
        state.cursor += 1;
        Ok(Some(row))
    }

    /// OLTP point-read fast path: resolve a single row by primary key via
    /// `DmlService::point_lookup_relational`. Returns the FULL row (the executor
    /// re-applies projection from `schema()`, which is the full schema on the
    /// PkLookup path — `open` is not called). Single-column PK only.
    /// ADR-018 Phase 2 (pgwire SQL parity); TD-076.
    async fn lookup_pk(&self, key: &[ProximaValue]) -> Result<Option<RelationalRow>, ReaderError> {
        if key.len() != 1 {
            return Err(ReaderError::PkArityMismatch {
                expected: self.pk_columns.len().max(1),
                actual: key.len(),
            });
        }
        // Convert the PK value to the stored `record.oid` string (the same
        // canonical text form used for int/string/uuid keys). SQL NULL → no row.
        let Some(key_str) = text_encode(&key[0]) else {
            return Ok(None);
        };
        tracing::debug!(
            target: "proximadb::pgwire::new_pipeline",
            access_path = "PkLookup",
            table = %self.table_name,
            "relational PK point lookup"
        );
        self.dml
            .point_lookup_relational(&self.table_name, &key_str, self.tenant.as_ref())
            .await
            .map_err(|e| ReaderError::Storage(e.to_string()))
    }

    /// TD-128: discrete multi-key OLTP point-read (`PK IN (...)` / eq-OR).
    /// Forwards to [`DmlService::point_lookup_batch_relational`], which reuses
    /// the same `get_by_key` path (dead-record-filtered) as the single-key
    /// fast-path. Single-column PK only; SQL NULL keys can't match a stored oid
    /// and are skipped. Returns the FULL candidate rows (the executor narrows).
    async fn lookup_pk_batch(
        &self,
        keys: &[Vec<ProximaValue>],
    ) -> Result<Vec<RelationalRow>, ReaderError> {
        let mut key_strs = Vec::with_capacity(keys.len());
        for key in keys {
            if key.len() != 1 {
                return Err(ReaderError::PkArityMismatch {
                    expected: 1,
                    actual: key.len(),
                });
            }
            if let Some(s) = text_encode(&key[0]) {
                key_strs.push(s);
            }
        }
        tracing::debug!(
            target: "proximadb::pgwire::new_pipeline",
            access_path = "PkLookupBatch",
            table = %self.table_name,
            keys = key_strs.len(),
            "relational PK batch point lookup"
        );
        self.dml
            .point_lookup_batch_relational(&self.table_name, &key_strs, self.tenant.as_ref())
            .await
            .map_err(|e| ReaderError::Storage(e.to_string()))
    }

    /// TD-127: OLTP secondary-index point-read. Forwards to
    /// [`DmlService::secondary_lookup_relational`], which probes the store's
    /// single-column hash index and re-materializes each live candidate via
    /// `get_by_key` (dead-record-filtered). `Ok(None)` (no built index, or all
    /// probe values NULL) → the executor falls back to a full scan + the
    /// residual filter; `Ok(Some(rows))` → FULL candidate rows (the executor
    /// narrows and the residual filter re-checks — the index only narrows).
    async fn lookup_secondary(
        &self,
        column: &str,
        values: &[ProximaValue],
    ) -> Result<Option<Vec<RelationalRow>>, ReaderError> {
        let mut value_strs = Vec::with_capacity(values.len());
        for v in values {
            if let Some(s) = text_encode(v) {
                value_strs.push(s);
            }
        }
        if value_strs.is_empty() {
            // No probe-able (non-NULL) values — let the executor scan + filter.
            return Ok(None);
        }
        tracing::debug!(
            target: "proximadb::pgwire::new_pipeline",
            access_path = "SecondaryLookup",
            table = %self.table_name,
            column = %column,
            "relational secondary index point lookup"
        );
        self.dml
            .secondary_lookup_relational(
                &self.table_name,
                column,
                &value_strs,
                self.tenant.as_ref(),
            )
            .await
            .map_err(|e| ReaderError::Storage(e.to_string()))
    }

    async fn close(&mut self) -> Result<(), ReaderError> {
        self.open_state = None;
        Ok(())
    }
}

// =========================================================================
// PgType / text encoding helpers
// =========================================================================

/// Map a [`ProximaType`] to the closest [`PgType`] for
/// `RowDescription` emission. Unknowns map to `Text` so clients
/// can still display values.
pub fn pg_type_for(t: &ProximaType) -> PgType {
    match t {
        ProximaType::Boolean => PgType::Bool,
        ProximaType::Int8 | ProximaType::Int16 => PgType::Int2,
        ProximaType::Int32 => PgType::Int4,
        ProximaType::Int64 => PgType::Int8,
        ProximaType::UInt8 | ProximaType::UInt16 => PgType::Int4,
        ProximaType::UInt32 | ProximaType::UInt64 => PgType::Int8,
        ProximaType::Float16 | ProximaType::Float32 => PgType::Float4,
        ProximaType::Float64 => PgType::Float8,
        ProximaType::Decimal { .. } => PgType::Numeric,
        ProximaType::String | ProximaType::Symbol => PgType::Text,
        ProximaType::Binary => PgType::Bytea,
        ProximaType::Date => PgType::Date,
        ProximaType::Timestamp(_) => PgType::Timestamp,
        ProximaType::TimestampTz(_) => PgType::Timestamptz,
        ProximaType::Json => PgType::Json,
        ProximaType::Jsonb => PgType::Jsonb,
        ProximaType::Uuid | ProximaType::ULID => PgType::Uuid,
        _ => PgType::Text,
    }
}

/// Nanoseconds in one `unit`.
fn unit_nanos(unit: proximadb_data_model::TimeUnit) -> i64 {
    use proximadb_data_model::TimeUnit as U;
    match unit {
        U::Second => 1_000_000_000,
        U::Millisecond => 1_000_000,
        U::Microsecond => 1_000,
        U::Nanosecond => 1,
    }
}

/// `HH:MM:SS[.ffffff]`, Postgres style: up to microseconds, trailing zeros trimmed.
fn pg_time_of_day(t: chrono::NaiveTime) -> String {
    use chrono::Timelike;
    let base = t.format("%H:%M:%S").to_string();
    let micros = t.nanosecond() / 1_000;
    if micros == 0 {
        base
    } else {
        let frac = format!("{micros:06}");
        format!("{base}.{}", frac.trim_end_matches('0'))
    }
}

/// pgwire **result-cell** text: the Postgres text output a client parses for
/// the advertised type (`pg_type_for`). DATE is `YYYY-MM-DD`, TIMESTAMP is
/// `YYYY-MM-DD HH:MM:SS[.ffffff]`, TIMESTAMPTZ appends `+00`, TIME is
/// `HH:MM:SS[.ffffff]`; every other value renders as [`text_encode`].
///
/// [`text_encode`] stays the canonical *key* form (PK / secondary-index probes
/// match the stored oid text, e.g. a DATE key's day count), so the two must not
/// be merged: this one is only for DataRow cells.
pub fn wire_text(v: &ProximaValue) -> Option<String> {
    use ProximaValue as V;
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)?.and_hms_opt(0, 0, 0)?;
    let datetime = |ticks: i64, unit| {
        let nanos = (ticks as i128) * (unit_nanos(unit) as i128);
        let secs = nanos.div_euclid(1_000_000_000) as i64;
        let sub = nanos.rem_euclid(1_000_000_000) as u32;
        chrono::DateTime::from_timestamp(secs, sub).map(|d| d.naive_utc())
    };
    match v {
        V::Date(days) => Some(
            epoch
                .date()
                .checked_add_signed(chrono::Duration::days(*days as i64))
                .map(|d| d.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|| days.to_string()),
        ),
        V::Timestamp(t, unit) => Some(
            datetime(*t, *unit)
                .map(|d| format!("{} {}", d.format("%Y-%m-%d"), pg_time_of_day(d.time())))
                .unwrap_or_else(|| t.to_string()),
        ),
        V::TimestampTz(t, unit) => Some(
            datetime(*t, *unit)
                .map(|d| format!("{} {}+00", d.format("%Y-%m-%d"), pg_time_of_day(d.time())))
                .unwrap_or_else(|| t.to_string()),
        ),
        V::Time(t, unit) => Some(
            datetime(*t, *unit)
                .map(|d| pg_time_of_day(d.time()))
                .unwrap_or_else(|| t.to_string()),
        ),
        // PostgreSQL spells infinity in full. Preserve the existing
        // canonical encoding for secondary index and lookup keys.
        V::Float16(x) | V::Float32(x) if x.is_infinite() => Some(
            if x.is_sign_negative() {
                "-Infinity"
            } else {
                "Infinity"
            }
            .into(),
        ),
        V::Float64(x) if x.is_infinite() => Some(
            if x.is_sign_negative() {
                "-Infinity"
            } else {
                "Infinity"
            }
            .into(),
        ),
        other => text_encode(other),
    }
}

/// Text-encode a [`ProximaValue`] for the pgwire text format.
/// Returns `None` for SQL `NULL` (the caller emits the pgwire
/// null sentinel `-1` length).
pub fn text_encode(v: &ProximaValue) -> Option<String> {
    use ProximaValue as V;
    Some(match v {
        V::Null => return None,
        V::Boolean(b) => (if *b { "t" } else { "f" }).into(),
        V::Int8(x) => x.to_string(),
        V::Int16(x) => x.to_string(),
        V::Int32(x) => x.to_string(),
        V::Int64(x) => x.to_string(),
        V::UInt8(x) => x.to_string(),
        V::UInt16(x) => x.to_string(),
        V::UInt32(x) => x.to_string(),
        V::UInt64(x) => x.to_string(),
        V::Float16(x) | V::Float32(x) => x.to_string(),
        V::Float64(x) => x.to_string(),
        V::Decimal(s) => s.clone(),
        V::String(s) | V::Symbol(s) => s.clone(),
        V::Binary(b) | V::BinaryVector(b) => {
            let mut s = String::with_capacity(2 + b.len() * 2);
            s.push_str("\\x");
            for byte in b {
                s.push_str(&format!("{:02x}", byte));
            }
            s
        }
        V::Date(d) => d.to_string(),
        V::Time(t, _) | V::Timestamp(t, _) | V::TimestampTz(t, _) => t.to_string(),
        V::Uuid(u) | V::ULID(u) => format!(
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            u[0],
            u[1],
            u[2],
            u[3],
            u[4],
            u[5],
            u[6],
            u[7],
            u[8],
            u[9],
            u[10],
            u[11],
            u[12],
            u[13],
            u[14],
            u[15]
        ),
        V::Json(j) | V::Jsonb(j) => j.to_string(),
        V::Array(values) => {
            // Element NULL renders as the empty field in a Postgres array
            // literal (same convention as the legacy simple-query encoder).
            let parts = values
                .iter()
                .map(text_encode)
                .map(Option::unwrap_or_default)
                .collect::<Vec<_>>();
            format!("{{{}}}", parts.join(","))
        }
        V::Map(value) | V::Struct(value) => {
            serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string())
        }
        V::DenseVector(values) => {
            let parts = values.iter().map(ToString::to_string).collect::<Vec<_>>();
            format!("[{}]", parts.join(","))
        }
        V::SparseVector { indices, values } => serde_json::json!({
            "indices": indices,
            "values": values,
        })
        .to_string(),
    })
}

/// A total order over [`ProximaValue`] for `ORDER BY`.
///
/// The single-table reader used to compare the cells' text, which is right
/// for strings and wrong for numbers: `ORDER BY id` answered 1, 2, 20, 3, 30.
///
/// The relation is an order in the mathematical sense (reflexive, antisymmetric
/// and transitive), across kinds too, which `slice::sort_by` relies on: since
/// Rust 1.81 it may panic under a comparison that is not.
///
/// * `Null` is the least value. A sort that places NULLs first or last decides
///   that before it calls `order_of`.
/// * Numbers (every integer width, floats and the decimals that parse) compare
///   by their exact value, as PostgreSQL orders them: minus infinity below
///   every finite value, plus infinity above it, a NaN above everything and
///   equal to another NaN, and the two zeros equal. A decimal against another
///   decimal is compared through its text, with nothing copied.
/// * Booleans, text, binary, UUIDs, ULIDs, dates, times and timestamps compare
///   by their value, times and timestamps by their nanoseconds whatever unit
///   each is written in. A decimal that does not parse orders by its text.
/// * An array compares element by element, a shorter prefix first; inside an
///   array a NULL comes after every other element, as in PostgreSQL.
/// * JSON orders as PostgreSQL's `jsonb`: a null, then a string, a number, a
///   boolean, an array and an object. A number compares by its value; an array
///   by its length and then element by element; an object by its number of
///   pairs and then pair by pair, its keys taken shorter first and keys of one
///   length by their bytes, as PostgreSQL stores them. A JSON value that
///   is itself an empty array is below every other value, as in PostgreSQL.
/// * Vectors, maps and structs compare deterministically within their kind.
/// * Values of two kinds keep a fixed order of kinds.
pub fn order_of(a: &ProximaValue, b: &ProximaValue) -> std::cmp::Ordering {
    use std::cmp::Ordering;

    let ka = OrderKey::from_value(a);
    let kb = OrderKey::from_value(b);
    let rank_cmp = ka.rank().cmp(&kb.rank());
    if rank_cmp != Ordering::Equal {
        return rank_cmp;
    }
    match (ka, kb) {
        (OrderKey::Null, OrderKey::Null) => Ordering::Equal,
        (OrderKey::Boolean(x), OrderKey::Boolean(y)) => x.cmp(&y),
        (OrderKey::Number(x), OrderKey::Number(y)) => cmp_numeric(&x, &y),
        (OrderKey::Text(x), OrderKey::Text(y)) => x.cmp(y),
        (OrderKey::Binary(x), OrderKey::Binary(y)) => x.cmp(y),
        (OrderKey::Uuid(x), OrderKey::Uuid(y)) => x.cmp(y),
        (OrderKey::Ulid(x), OrderKey::Ulid(y)) => x.cmp(y),
        (OrderKey::Date(x), OrderKey::Date(y)) => x.cmp(&y),
        (OrderKey::Time(x), OrderKey::Time(y)) => x.cmp(&y),
        (OrderKey::Timestamp(x), OrderKey::Timestamp(y)) => x.cmp(&y),
        (OrderKey::TimestampTz(x), OrderKey::TimestampTz(y)) => x.cmp(&y),
        (OrderKey::UnparsedDecimal(x), OrderKey::UnparsedDecimal(y)) => x.cmp(y),
        (OrderKey::BinaryVector(x), OrderKey::BinaryVector(y)) => x.cmp(y),
        (OrderKey::DenseVector(x), OrderKey::DenseVector(y)) => cmp_f32_slice(x, y),
        (OrderKey::SparseVector(ix, vx), OrderKey::SparseVector(iy, vy)) => {
            ix.cmp(iy).then_with(|| cmp_f32_slice(vx, vy))
        }
        (OrderKey::Array(x), OrderKey::Array(y)) => cmp_value_slice(x, y),
        (OrderKey::Json(x), OrderKey::Json(y)) => cmp_json_root(x, y),
        (OrderKey::Map(x), OrderKey::Map(y)) | (OrderKey::Struct(x), OrderKey::Struct(y)) => {
            cmp_map(x, y)
        }
        // Unreachable: distinct ranks returned above.
        _ => Ordering::Equal,
    }
}

enum OrderKey<'a> {
    Null,
    Boolean(bool),
    Number(Numeric<'a>),
    Text(&'a str),
    Binary(&'a [u8]),
    Uuid(&'a [u8; 16]),
    Ulid(&'a [u8; 16]),
    Date(i32),
    Time(i128),
    Timestamp(i128),
    TimestampTz(i128),
    UnparsedDecimal(&'a str),
    BinaryVector(&'a [u8]),
    DenseVector(&'a [f32]),
    SparseVector(&'a [u32], &'a [f32]),
    Array(&'a [ProximaValue]),
    Json(&'a serde_json::Value),
    Map(&'a std::collections::HashMap<String, ProximaValue>),
    Struct(&'a std::collections::HashMap<String, ProximaValue>),
}

impl<'a> OrderKey<'a> {
    fn from_value(value: &'a ProximaValue) -> Self {
        use ProximaValue as V;
        match value {
            V::Null => Self::Null,
            V::Boolean(b) => Self::Boolean(*b),
            V::Int8(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Int16(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Int32(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Int64(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt8(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt16(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt32(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt64(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Float16(x) | V::Float32(x) => Self::Number(Numeric::Float(f64::from(*x))),
            V::Float64(x) => Self::Number(Numeric::Float(*x)),
            V::Decimal(s) => match DecimalRef::parse(s) {
                Some(dec) => Self::Number(Numeric::Decimal(dec)),
                None => Self::UnparsedDecimal(s),
            },
            V::String(s) | V::Symbol(s) => Self::Text(s),
            V::Binary(b) => Self::Binary(b),
            V::Uuid(u) => Self::Uuid(u),
            V::ULID(u) => Self::Ulid(u),
            V::Date(d) => Self::Date(*d),
            V::Time(count, unit) => Self::Time(nanoseconds_of(*count, *unit)),
            V::Timestamp(count, unit) => Self::Timestamp(nanoseconds_of(*count, *unit)),
            V::TimestampTz(count, unit) => Self::TimestampTz(nanoseconds_of(*count, *unit)),
            V::BinaryVector(b) => Self::BinaryVector(b),
            V::DenseVector(v) => Self::DenseVector(v),
            V::SparseVector { indices, values } => Self::SparseVector(indices, values),
            V::Array(items) => Self::Array(items),
            V::Json(j) | V::Jsonb(j) => Self::Json(j),
            V::Map(m) => Self::Map(m),
            V::Struct(m) => Self::Struct(m),
        }
    }

    fn rank(&self) -> u8 {
        match self {
            Self::Null => 0,
            Self::Boolean(_) => 1,
            Self::Number(_) => 2,
            Self::Text(_) => 3,
            Self::Binary(_) => 4,
            Self::Uuid(_) => 5,
            Self::Ulid(_) => 6,
            Self::Date(_) => 7,
            Self::Time(_) => 8,
            Self::Timestamp(_) => 9,
            Self::TimestampTz(_) => 10,
            Self::UnparsedDecimal(_) => 11,
            Self::BinaryVector(_) => 12,
            Self::DenseVector(_) => 13,
            Self::SparseVector(_, _) => 14,
            Self::Array(_) => 15,
            Self::Json(_) => 16,
            Self::Map(_) => 17,
            Self::Struct(_) => 18,
        }
    }
}

#[derive(Clone, Copy)]
enum Numeric<'a> {
    Int(i128),
    Float(f64),
    Decimal(DecimalRef<'a>),
}

enum ParsedDecimal {
    NegInf,
    Finite {
        negative: bool,
        /// Significant base-10 digits (`0..=9`), no leading or trailing zeros,
        /// always non-empty. Value is `(-1)^negative * 0.d_0 d_1 ... * 10^exp10`.
        digits: Vec<u8>,
        exp10: i64,
    },
    Zero,
    PosInf,
    Nan,
}

fn cmp_numeric(a: &Numeric, b: &Numeric) -> std::cmp::Ordering {
    use Numeric as N;
    match (a, b) {
        (N::Int(x), N::Int(y)) => x.cmp(y),
        (N::Float(x), N::Float(y)) => float_order(*x, *y),
        (N::Int(x), N::Float(y)) => cmp_i128_f64(*x, *y),
        (N::Float(x), N::Int(y)) => cmp_i128_f64(*y, *x).reverse(),
        (N::Decimal(x), N::Decimal(y)) => cmp_decimal_ref(*x, *y),
        (N::Int(x), N::Decimal(y)) => cmp_decimal(&decimal_from_i128(*x), &y.into_owned()),
        (N::Decimal(x), N::Int(y)) => cmp_decimal(&x.into_owned(), &decimal_from_i128(*y)),
        (N::Float(x), N::Decimal(y)) => cmp_decimal(&decimal_from_f64(*x), &y.into_owned()),
        (N::Decimal(x), N::Float(y)) => cmp_decimal(&x.into_owned(), &decimal_from_f64(*y)),
    }
}

/// Exact mathematical comparison of an `i128` against an IEEE 754 `f64`
/// (`-inf < finite < +inf < NaN`, `+0.0 == -0.0`).
fn cmp_i128_f64(i: i128, f: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if f.is_nan() || f == f64::INFINITY {
        return Ordering::Less;
    }
    if f == f64::NEG_INFINITY {
        return Ordering::Greater;
    }
    // `i128::MIN = -2^127` and `-i128::MIN = +2^127` are exact in IEEE 754 f64.
    const MIN_I128_F64: f64 = i128::MIN as f64;
    const TWO_POW_127: f64 = -(i128::MIN as f64);
    if f < MIN_I128_F64 {
        return Ordering::Greater;
    }
    if f >= TWO_POW_127 {
        return Ordering::Less;
    }
    // `f` lies in `[-2^127, 2^127)`: `f.trunc()` is an exact integer in `i128`.
    let trunc = f.trunc();
    let ti = trunc as i128;
    let frac = f - trunc;
    i.cmp(&ti)
        .then_with(|| 0.0_f64.partial_cmp(&frac).unwrap_or(Ordering::Equal))
}

impl DecimalRef<'_> {
    /// The same decimal with its digits copied out, for the comparison that
    /// needs them: the rare one against an integer or a float.
    fn into_owned(self) -> ParsedDecimal {
        match self {
            Self::NegInf => ParsedDecimal::NegInf,
            Self::Zero => ParsedDecimal::Zero,
            Self::PosInf => ParsedDecimal::PosInf,
            Self::Nan => ParsedDecimal::Nan,
            Self::Finite {
                negative,
                exp10,
                len,
                ..
            } => ParsedDecimal::Finite {
                negative,
                digits: (0..len).map(|k| self.digit(k)).collect(),
                exp10,
            },
        }
    }
}

fn decimal_from_i128(n: i128) -> ParsedDecimal {
    if n == 0 {
        return ParsedDecimal::Zero;
    }
    let negative = n < 0;
    let mut mag = n.unsigned_abs();
    let mut digits = Vec::with_capacity(40);
    while mag > 0 {
        digits.push((mag % 10) as u8);
        mag /= 10;
    }
    let exp10 = digits.len() as i64;
    digits.reverse();
    while digits.last() == Some(&0) {
        digits.pop();
    }
    ParsedDecimal::Finite {
        negative,
        digits,
        exp10,
    }
}

/// Exact decimal expansion of an IEEE 754 `f64`, used only when comparing a
/// float cell against a decimal cell so cross-type numeric ordering is exact
/// and strictly transitive.
fn decimal_from_f64(f: f64) -> ParsedDecimal {
    if f.is_nan() {
        return ParsedDecimal::Nan;
    }
    if f == f64::INFINITY {
        return ParsedDecimal::PosInf;
    }
    if f == f64::NEG_INFINITY {
        return ParsedDecimal::NegInf;
    }
    if f == 0.0 {
        return ParsedDecimal::Zero;
    }

    let bits = f.to_bits();
    let negative = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & ((1u64 << 52) - 1);
    let (mut mantissa, mut exp2) = if exp_bits == 0 {
        (frac_bits, -1074_i32)
    } else {
        ((1u64 << 52) | frac_bits, exp_bits - 1023 - 52)
    };
    let tz = mantissa.trailing_zeros() as i32;
    mantissa >>= tz;
    exp2 += tz;

    const BASE: u64 = 1_000_000_000;
    let mut limbs: Vec<u32> = Vec::with_capacity(90);
    let mut v = mantissa;
    while v > 0 {
        limbs.push((v % BASE) as u32);
        v /= BASE;
    }
    let mul_small = |limbs: &mut Vec<u32>, factor: u64| {
        let mut carry = 0u64;
        for limb in limbs.iter_mut() {
            let prod = u64::from(*limb) * factor + carry;
            *limb = (prod % BASE) as u32;
            carry = prod / BASE;
        }
        while carry > 0 {
            limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
    };
    if exp2 > 0 {
        let mut rem = exp2 as u32;
        while rem >= 29 {
            mul_small(&mut limbs, 1u64 << 29);
            rem -= 29;
        }
        if rem > 0 {
            mul_small(&mut limbs, 1u64 << rem);
        }
    } else if exp2 < 0 {
        let mut rem = (-exp2) as u32;
        const POW5_12: u64 = 244_140_625;
        while rem >= 12 {
            mul_small(&mut limbs, POW5_12);
            rem -= 12;
        }
        if rem > 0 {
            mul_small(&mut limbs, 5u64.pow(rem));
        }
    }

    let mut digits = Vec::with_capacity(limbs.len() * 9);
    for (idx, &limb) in limbs.iter().rev().enumerate() {
        let mut buf = [0u8; 9];
        let mut x = limb;
        for slot in buf.iter_mut().rev() {
            *slot = (x % 10) as u8;
            x /= 10;
        }
        if idx == 0 {
            let first = buf.iter().position(|&d| d != 0).unwrap_or(buf.len());
            digits.extend_from_slice(&buf[first..]);
        } else {
            digits.extend_from_slice(&buf);
        }
    }
    let total_digits = digits.len() as i64;
    while digits.last() == Some(&0) {
        digits.pop();
    }
    let exp10 = if exp2 < 0 {
        total_digits + i64::from(exp2)
    } else {
        total_digits
    };
    ParsedDecimal::Finite {
        negative,
        digits,
        exp10,
    }
}

fn cmp_decimal(a: &ParsedDecimal, b: &ParsedDecimal) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let tier = |d: &ParsedDecimal| -> u8 {
        match d {
            ParsedDecimal::NegInf => 0,
            ParsedDecimal::Finite { negative: true, .. } => 1,
            ParsedDecimal::Zero => 2,
            ParsedDecimal::Finite {
                negative: false, ..
            } => 3,
            ParsedDecimal::PosInf => 4,
            ParsedDecimal::Nan => 5,
        }
    };
    let t = tier(a).cmp(&tier(b));
    if t != Ordering::Equal {
        return t;
    }
    match (a, b) {
        (
            ParsedDecimal::Finite {
                negative: true,
                digits: da,
                exp10: ea,
            },
            ParsedDecimal::Finite {
                negative: true,
                digits: db,
                exp10: eb,
            },
        ) => eb.cmp(ea).then_with(|| db.cmp(da)),
        (
            ParsedDecimal::Finite {
                negative: false,
                digits: da,
                exp10: ea,
            },
            ParsedDecimal::Finite {
                negative: false,
                digits: db,
                exp10: eb,
            },
        ) => ea.cmp(eb).then_with(|| da.cmp(db)),
        _ => Ordering::Equal,
    }
}

/// A time or a timestamp in nanoseconds, in a width no unit overflows.
fn nanoseconds_of(count: i64, unit: proximadb_data_model::TimeUnit) -> i128 {
    use proximadb_data_model::TimeUnit;
    match unit {
        TimeUnit::Second => i128::from(count) * 1_000_000_000,
        TimeUnit::Millisecond => i128::from(count) * 1_000_000,
        TimeUnit::Microsecond => i128::from(count) * 1_000,
        TimeUnit::Nanosecond => i128::from(count),
    }
}

fn cmp_f32_slice(a: &[f32], b: &[f32]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let c = float_order(f64::from(*x), f64::from(*y));
        if c != std::cmp::Ordering::Equal {
            return c;
        }
    }
    a.len().cmp(&b.len())
}

fn cmp_value_slice(a: &[ProximaValue], b: &[ProximaValue]) -> std::cmp::Ordering {
    use ProximaValue as V;
    use std::cmp::Ordering;
    for (x, y) in a.iter().zip(b.iter()) {
        let by_element = match (x, y) {
            (V::Null, V::Null) => Ordering::Equal,
            (V::Null, _) => Ordering::Greater,
            (_, V::Null) => Ordering::Less,
            _ => order_of(x, y),
        };
        if by_element != Ordering::Equal {
            return by_element;
        }
    }
    a.len().cmp(&b.len())
}

/// Two JSON values as PostgreSQL orders `jsonb` inside a value: a null first,
/// then a string, a number, a boolean, an array and an object; two of one kind
/// by their value. An array of a different length comes before a longer one,
/// whatever either holds.
fn cmp_json(a: &serde_json::Value, b: &serde_json::Value) -> std::cmp::Ordering {
    use serde_json::Value as J;
    use std::cmp::Ordering;
    let kind = |v: &J| -> u8 {
        match v {
            J::Null => 0,
            J::String(_) => 1,
            J::Number(_) => 2,
            J::Bool(_) => 3,
            J::Array(_) => 4,
            J::Object(_) => 5,
        }
    };
    let by_kind = kind(a).cmp(&kind(b));
    if by_kind != Ordering::Equal {
        return by_kind;
    }
    match (a, b) {
        (J::String(x), J::String(y)) => x.cmp(y),
        (J::Number(x), J::Number(y)) => cmp_numeric(&json_number(x), &json_number(y)),
        (J::Bool(x), J::Bool(y)) => x.cmp(y),
        (J::Array(x), J::Array(y)) => {
            // PostgreSQL orders two arrays of different lengths by the length.
            let by_len = x.len().cmp(&y.len());
            if by_len != Ordering::Equal {
                return by_len;
            }
            for (x, y) in x.iter().zip(y.iter()) {
                let by_element = cmp_json(x, y);
                if by_element != Ordering::Equal {
                    return by_element;
                }
            }
            Ordering::Equal
        }
        (J::Object(x), J::Object(y)) => cmp_json_object(x, y),
        _ => Ordering::Equal,
    }
}

/// Two JSON values as PostgreSQL orders `jsonb` when each is a value of its
/// own: at the root an empty array is below every other value. Inside a value
/// PostgreSQL has no such rule, so an empty array there takes its place among
/// the arrays.
fn cmp_json_root(a: &serde_json::Value, b: &serde_json::Value) -> std::cmp::Ordering {
    use serde_json::Value as J;
    use std::cmp::Ordering;
    let empty_array = |v: &J| matches!(v, J::Array(items) if items.is_empty());
    match (empty_array(a), empty_array(b)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => cmp_json(a, b),
    }
}

/// Two JSON objects as PostgreSQL orders them: the one with fewer pairs
/// first, then pair by pair in the order PostgreSQL stores the keys (the
/// shorter key first), each key by its bytes and then the value under it.
fn cmp_json_object(
    a: &serde_json::Map<String, serde_json::Value>,
    b: &serde_json::Map<String, serde_json::Value>,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let by_len = a.len().cmp(&b.len());
    if by_len != Ordering::Equal {
        return by_len;
    }
    let a = sorted_pairs(a);
    let b = sorted_pairs(b);
    for ((key_a, value_a), (key_b, value_b)) in a.iter().zip(b.iter()) {
        let by_pair = key_a.cmp(key_b).then_with(|| cmp_json(value_a, value_b));
        if by_pair != Ordering::Equal {
            return by_pair;
        }
    }
    Ordering::Equal
}

/// A JSON object's pairs in the order PostgreSQL's `jsonb` stores them and
/// walks them when it compares two objects: the shorter key first, keys of
/// one length by their bytes.
fn sorted_pairs(m: &serde_json::Map<String, serde_json::Value>) -> Vec<(&str, &serde_json::Value)> {
    let mut pairs: Vec<(&str, &serde_json::Value)> =
        m.iter().map(|(k, v)| (k.as_str(), v)).collect();
    pairs.sort_unstable_by_key(|(k, _)| (k.len(), *k));
    pairs
}

/// A JSON number for the numeric comparison: an integer of either width, or
/// a float.
fn json_number(n: &serde_json::Number) -> Numeric<'static> {
    if let Some(i) = n.as_i64() {
        Numeric::Int(i128::from(i))
    } else if let Some(u) = n.as_u64() {
        Numeric::Int(i128::from(u))
    } else {
        Numeric::Float(n.as_f64().unwrap_or(f64::NAN))
    }
}

fn cmp_map(
    a: &std::collections::HashMap<String, ProximaValue>,
    b: &std::collections::HashMap<String, ProximaValue>,
) -> std::cmp::Ordering {
    let mut ka: Vec<(&str, &ProximaValue)> = a.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut kb: Vec<(&str, &ProximaValue)> = b.iter().map(|(k, v)| (k.as_str(), v)).collect();
    ka.sort_unstable_by_key(|(k, _)| *k);
    kb.sort_unstable_by_key(|(k, _)| *k);
    for ((k1, v1), (k2, v2)) in ka.iter().zip(kb.iter()) {
        let c = k1.cmp(k2).then_with(|| order_of(v1, v2));
        if c != std::cmp::Ordering::Equal {
            return c;
        }
    }
    ka.len().cmp(&kb.len())
}

// =========================================================================
// Read-route EXPLAIN surface (course-correction §5 / ADR-004)
// =========================================================================

/// Compute the read-route decision for a `SELECT` without executing it.
///
/// Returns `None` when `sql` is not a single relational query (so the caller has
/// no route to report). Catalog-free in P0 — routes on query shape only via the
/// canonical [`crate::query::compute_scheduler::ComputeScheduler`]; P1 adds the
/// Parquet-backed signal that flips the OLAP arm to DataFusion.
pub fn classify_select_route(
    sql: &str,
) -> Option<crate::query::compute_scheduler::SelectRouteDecision> {
    let statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
    let [Statement::Query(query)] = statements.as_slice() else {
        return None;
    };
    let engages = query_engages_relational_engine(query);
    Some(
        crate::query::compute_scheduler::ComputeScheduler::new().route_select_advised(
            crate::query::compute_scheduler::QueryShape {
                engages_relational: engages,
                parquet_backed: false,
                cardinality: query_cardinality_hint(query),
                join_bearing: query_join_bearing(query),
                ..Default::default()
            },
            Some(&crate::query::route_cost_model::GLOBAL_ROUTE_COST_MODEL),
            // `parquet_backed: false` here — the env master switches gate only the
            // parquet-OLAP primary arm, so flags are inert; default is exact.
            crate::query::compute_scheduler::RouteFlags::default(),
        ),
    )
}

/// Serializable read-route explanation for `EXPLAIN SELECT` (JSON over Jsonb).
///
/// Field vocabulary mirrors `table_write_plan::RouteDecisionMetadata` so read and
/// write EXPLAIN share one contract (ADR-004 unified EXPLAIN).
/// Native-lowering disclosure for the `EXPLAIN` trace (ADR-064 / TD-TRACE-1).
/// Layered onto [`SelectRouteExplanation`] so a query that declines native
/// lowering surfaces the real reason rather than silence (or a text-guessed
/// mask). Default/empty for queries that lowered or routed elsewhere.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LoweringTrace {
    /// Named lowering rules that fired. Populated once the ADR-064 lowering
    /// rule-seam lands (Phase 2 / TD-REL-LOWER-5); empty today.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rules_fired: Vec<String>,
    /// Structured `{node, why}` decline reasons when native lowering could not
    /// serve the shape. Empty when the query lowered (or was not routed native).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub declines: Vec<LoweringDecline>,
}

impl LoweringTrace {
    /// True when there is nothing to disclose (skips the field in EXPLAIN JSON).
    fn is_empty(&self) -> bool {
        self.rules_fired.is_empty() && self.declines.is_empty()
    }
}

/// One physical-plan operator's metered execution actuals for the structured
/// `EXPLAIN ANALYZE` surface (TD-TRACE-1 Slice 2). Pre-order, index-aligned with
/// `physical_plan`. Mirrors the io_trace `ExecOpTrace` snapshot shape but is the
/// EXPLAIN JSON view. `bytes`/`spill` are `None`/`false` for the row-oriented
/// native Volcano executor (the DataFusion adapter, Slice 3, fills them).
#[derive(Debug, Clone, serde::Serialize)]
pub struct ExecOp {
    /// Operator keyword (matches the `physical_plan` line at the same index).
    pub op: String,
    /// Rows fed into this operator = sum of its direct children's `rows_out`.
    pub rows_in: u64,
    /// Rows this operator emitted.
    pub rows_out: u64,
    /// Exclusive (self) milliseconds — inclusive minus children.
    pub ms_self: u64,
    /// Bytes processed when the engine tracks it; `None` for native.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    /// Whether this operator spilled to disk; always `false` for native.
    pub spill: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SelectRouteExplanation {
    /// Selected physical engine label (e.g. `Native(Volcano)`, `DataFusionLocal`).
    pub compute_route: String,
    /// Workload classification (`Oltp`/`Olap`).
    pub workload_profile: String,
    /// Control-plane routing decision — no durable authority is moved.
    pub authority_mode: String,
    /// Routing granularity — one engine per query plan, never per row.
    pub policy_boundary: String,
    /// Freshness guarantee of the selected route.
    pub freshness_sla: String,
    /// Human-readable reason for the choice.
    pub reason: String,
    /// Structured, axis-tagged routing reasons (ADR-058
    /// eligibility→selection→trust) behind the chosen route (ADR-064 /
    /// TD-TRACE-1). Always non-empty for a real route; the machine-readable
    /// record the cost model and tooling read instead of parsing `reason`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub routing_reasons: Vec<crate::query::compute_scheduler::RouteReason>,
    /// Native-lowering trace: which rules fired and, on a decline, the REAL
    /// structured `{node, why}` reason — so a declining query discloses *why* in
    /// EXPLAIN instead of the pgwire path re-guessing it from SQL text
    /// (ADR-064 Decision 3 / TD-TRACE-1). Omitted when empty.
    #[serde(skip_serializing_if = "LoweringTrace::is_empty")]
    pub lowering: LoweringTrace,
    /// Typed read-route contract that future split-aware DataFusion/Ballista
    /// execution will consume. Kept nested so existing top-level fields remain
    /// stable while ADR-004 diagnostics converge on `RoutedReadPlan`.
    pub read_route: crate::query::read_route::ReadRouteExplanation,
    /// Structural disclosure of the planned physical plan (one string per
    /// operator, indented), when the query engages the native (Volcano) PATH B
    /// engine. `None` for simple/legacy SELECTs and non-native routes. No cost
    /// estimates — the planner is rule-based (ADR-004; CBO is a follow-up).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub physical_plan: Option<Vec<String>>,
    /// EXPLAIN ANALYZE only: rows the executed plan actually returned. `None` for
    /// plain EXPLAIN (the query is not executed) and non-native routes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_rows: Option<u64>,
    /// EXPLAIN ANALYZE only: wall-clock microseconds to execute the whole plan
    /// (build + open + drain). `None` for plain EXPLAIN. Whole-query granularity —
    /// per-operator timing is a follow-up (no Volcano instrumentation yet).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_elapsed_us: Option<u64>,
    /// ADR-004 / TD-174 (gap #4): stats-backed estimated selectivity of the
    /// `WHERE` clause — the product of per-`col = ?` equality selectivities
    /// (`1/ndistinct` from the resident HLL distinct count, ADR-037 producer).
    /// A 0..1 fraction the AnvaiOps cost consumer prices. `None` (omitted) when
    /// the query has no equality predicate, targets multiple tables, or the
    /// collection has no resident statistics yet — correct-or-absent, never a
    /// guessed value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_selectivity: Option<f64>,
    /// Estimated surviving rows = `record_count × estimated_selectivity`, when
    /// both the selectivity and the resident `record_count` are known. `None`
    /// (omitted) otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_rows: Option<u64>,
    /// EXPLAIN ANALYZE only: per-operator execution actuals in pre-order
    /// (TD-TRACE-1 Slice 2) — `{op, rows_in, rows_out, ms_self, bytes, spill}`,
    /// index-aligned with `physical_plan`. Empty (and omitted) for plain EXPLAIN
    /// and non-native routes; the structured counterpart of the per-op text
    /// annotations on `physical_plan`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub exec: Vec<ExecOp>,
}

/// Build the `EXPLAIN SELECT` payload. `Err` if `sql` is not a routable single
/// relational query.
/// Render a route decision to the serializable EXPLAIN payload (single source so the
/// catalog-free and catalog-aware EXPLAIN variants stay consistent).
fn decision_to_explanation(
    decision: &crate::query::compute_scheduler::SelectRouteDecision,
) -> SelectRouteExplanation {
    let read_route = decision.routed_read_plan().route_explanation();
    SelectRouteExplanation {
        compute_route: decision.compute_route_label(),
        workload_profile: format!("{:?}", decision.workload_profile),
        authority_mode: read_route.authority_mode.clone(),
        policy_boundary: read_route.policy_boundary.clone(),
        freshness_sla: read_route.freshness_sla.clone(),
        reason: decision.reason.clone(),
        routing_reasons: decision.reasons.clone(),
        lowering: LoweringTrace::default(),
        read_route,
        // Populated by the catalog-aware EXPLAIN once the plan is built; the
        // catalog-free route disclosure has no plan to render. ANALYZE metrics are
        // filled only when the catalog-aware ANALYZE path actually executes.
        physical_plan: None,
        execution_rows: None,
        execution_elapsed_us: None,
        estimated_selectivity: None,
        estimated_rows: None,
        exec: Vec::new(),
    }
}

/// Collect the LHS column names of top-level `col = <literal>` equality predicates
/// in a single-table SELECT's `WHERE` clause (AND-chained). Non-equality
/// predicates, OR branches, and `col = col` (no literal) are ignored — only the
/// shapes statistics can estimate. Returns an empty Vec for anything else.
fn equality_predicate_columns(query: &SqlQuery) -> Vec<String> {
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Vec::new();
    };
    let Some(selection) = select.selection.as_ref() else {
        return Vec::new();
    };
    let mut cols = Vec::new();
    collect_eq_columns(selection, &mut cols);
    cols
}

fn collect_eq_columns(expr: &SqlExpr, out: &mut Vec<String>) {
    match expr {
        SqlExpr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            collect_eq_columns(left, out);
            collect_eq_columns(right, out);
        }
        SqlExpr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } => {
            // `col = <literal>`: a bare identifier on one side, a literal value on
            // the other (either order). `col = col` has no literal → not estimable.
            if let (Some(col), true) = (ident_name(left), is_literal(right)) {
                out.push(col);
            } else if let (Some(col), true) = (ident_name(right), is_literal(left)) {
                out.push(col);
            }
        }
        _ => {}
    }
}

fn ident_name(expr: &SqlExpr) -> Option<String> {
    match expr {
        SqlExpr::Identifier(id) => Some(id.value.clone()),
        // `t.col` → the bare column name (stats are keyed by column).
        SqlExpr::CompoundIdentifier(parts) => parts.last().map(|p| p.value.clone()),
        _ => None,
    }
}

fn is_literal(expr: &SqlExpr) -> bool {
    matches!(expr, SqlExpr::Value(_))
}

/// Stats-backed selectivity + row estimate for a single-table SELECT's equality
/// `WHERE` predicates. `eq_sel(field) -> Option<f64>` returns the per-field
/// equality selectivity (DI seam for testing; production passes the registry).
/// Returns `(selectivity, estimated_rows)` only when at least one predicate has a
/// resident statistic — else `None` (caller leaves EXPLAIN unchanged). Multiple
/// predicates multiply (independence assumption, standard CBO).
fn stats_filter_estimate(
    cols: &[String],
    record_count: Option<u64>,
    eq_sel: impl Fn(&str) -> Option<f64>,
) -> Option<(f64, Option<u64>)> {
    let mut selectivity = 1.0_f64;
    let mut any = false;
    for col in cols {
        if let Some(s) = eq_sel(col) {
            selectivity *= s;
            any = true;
        }
    }
    if !any {
        return None;
    }
    let rows = record_count.map(|n| (n as f64 * selectivity).ceil() as u64);
    Some((selectivity, rows))
}

/// Prepare an engaging SELECT for EXPLAIN (cold path): resolve table schemas, build
/// the snapshot, then lower + plan via the SAME [`plan_over_snapshot`] execution
/// uses. Returns the snapshot+plan so EXPLAIN can render the tree and (for ANALYZE)
/// execute it via [`execute_physical`]. `None` when a schema can't be resolved,
/// lowering declines, or planning errors — EXPLAIN then falls back to route-only.
async fn prepare_select_plan(
    sql: &str,
    query: &SqlQuery,
    dml: &Arc<DmlService>,
    identity: PortIdentity<'_>,
) -> Option<(SnapshotCatalog, PhysicalPlan)> {
    let snapshot = build_snapshot(query, dml, identity).await?;
    match plan_over_snapshot(sql, &snapshot)? {
        Ok(physical) => Some((snapshot, physical)),
        Err(_) => None,
    }
}

/// Resolve every table a SELECT references into a [`SnapshotCatalog`] under the
/// connection tenant. `None` if any referenced schema can't be resolved. Split
/// out of [`prepare_select_plan`] so the EXPLAIN path can build the snapshot once
/// and, on a lowering decline, re-lower to disclose the REAL structured reason
/// (ADR-064 / TD-TRACE-1) instead of leaving EXPLAIN silent.
async fn build_snapshot(
    query: &SqlQuery,
    dml: &Arc<DmlService>,
    identity: PortIdentity<'_>,
) -> Option<SnapshotCatalog> {
    let tenant = identity.tenant_id;
    let mut names = Vec::new();
    collect_table_names(query, &mut names);
    let mut tables: HashMap<String, PreparedTable> = HashMap::new();
    for raw in &names {
        let key = normalize_table_key(raw);
        if tables.contains_key(&key) {
            continue;
        }
        // Resolve under the connection tenant so EXPLAIN finds the tenant's
        // schema row (and, for ANALYZE, reads the tenant's partition).
        let schema = dml.resolve_relational_schema(raw, tenant).await.ok()?;
        tables.insert(key, PreparedTable::from_catalog(raw, &schema));
    }
    Some(SnapshotCatalog {
        dml: dml.clone(),
        tables,
        tenant: tenant.filter(|t| !t.is_empty()).map(|tenant| {
            let mut context = TenantContext::for_tenant_id(tenant);
            context.tenant_stable_id = identity.tenant_stable_id;
            context
        }),
        // EXPLAIN ANALYZE executes the query, so it retains the exact same full
        // identity and composition semantics as normal execution.
        identity: identity.into_owned(),
    })
}

/// The scope-aware collector has already excluded CTE references and
/// retained quotes around indivisible identifiers containing a dot.
/// Accept only a bare name or an explicit, normalized public schema.
#[cfg(feature = "native-sql-tiles")]
fn public_bare_names(names: &[String]) -> Option<Vec<&str>> {
    if !names.iter().any(|n| n.starts_with("public.")) {
        return None;
    }
    names
        .iter()
        .map(|name| {
            let bare = name.strip_prefix("public.").unwrap_or(name);
            (!bare.is_empty() && !bare.contains('.')).then_some(bare)
        })
        .collect()
}

/// PGWire exposes the default schema as public. A catalog can also
/// have a literal namespace of that name. Never shadow it, broaden
/// search_path, case-fold a quoted identifier, or rewrite SQL text.
#[cfg(feature = "native-sql-tiles")]
pub(super) async fn published_public_inputs(
    names: &[String],
    dml: &DmlService,
    tenant: Option<&str>,
) -> Option<HashMap<String, proximadb_catalog::CatalogTableSchema>> {
    public_bare_names(names)?;
    crate::query::execution::native_published::current()?;
    lookup_published_inputs(names, dml, tenant)
        .await
        .ok()
        .flatten()
}

/// Preserve a partial published match even when a missing input comes first.
/// A literal public namespace always takes precedence over its default alias.
#[cfg(feature = "native-sql-tiles")]
async fn lookup_published_inputs(
    names: &[String],
    dml: &DmlService,
    tenant: Option<&str>,
) -> Result<Option<HashMap<String, proximadb_catalog::CatalogTableSchema>>, String> {
    let mut tables = HashMap::new();
    let mut incomplete = false;
    for original in names {
        let name = match original.strip_prefix("public.") {
            Some(bare) if !bare.is_empty() && !bare.contains('.') => {
                match dml.table_visible_for_tenant(original, tenant).await {
                    Ok(false) => bare,
                    Ok(true) => original.as_str(),
                    Err(_) => return Err("0A000: cannot resolve published namespace".into()),
                }
            }
            _ => original.as_str(),
        };
        if tables.contains_key(name) {
            continue;
        }
        match dml.resolve_relational_schema_exact(name, tenant).await {
            Ok(table) if table.storage_layouts.iter().any(is_pinned_external_layout) => {
                incomplete |= name.contains('.');
                tables.insert(name.to_owned(), table);
            }
            _ => incomplete = true,
        }
    }
    if tables.is_empty() {
        Ok(None)
    } else if incomplete {
        Err("0A000: partial published binding".into())
    } else {
        Ok(Some(tables))
    }
}

/// Name the exact scoped inputs for the restricted pinned pgwire route.
#[cfg(feature = "datafusion-integration")]
pub(super) fn pinned_query_table_names(sql: &str) -> Option<Vec<String>> {
    let statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
    let [Statement::Query(query)] = statements.as_slice() else {
        return None;
    };
    if !query_reads_only_bound_relations(query) {
        return None;
    }
    let (_, mut names) = crate::core::utils::collect_query_binding_names(query);
    if names.is_empty() {
        return None;
    }
    if names.iter().any(|name| name.contains('.')) {
        // Qualified names belong to regular catalog Describe unless the
        // published host is resolving an explicit default-schema reference.
        #[cfg(feature = "native-sql-tiles")]
        if crate::query::execution::native_published::current().is_none()
            || public_bare_names(&names).is_none()
        {
            return None;
        }
        #[cfg(not(feature = "native-sql-tiles"))]
        return None;
    }
    names.sort_unstable();
    names.dedup();
    Some(names)
}

/// The native route must authorize a complete, exact set of published
/// bindings. Never turn a partial match into a preview of the other tables.
#[cfg(feature = "native-sql-tiles")]
pub(super) async fn inspect_published(
    sql: &str,
    dml: &DmlService,
    identity: proximadb_runtime::OwnedPortIdentity,
    namespace: &str,
    controls: ExecutionControls,
    analyze: bool,
    compatible_binding: bool,
) -> Option<Result<crate::query::execution::native_published::Inspection, String>> {
    use crate::query::execution::native_published;
    let host = native_published::current()?;
    let start = std::time::Instant::now();
    if let Some(error) = from_less_select_is_too_complex(sql) {
        return Some(Err(error));
    }
    let statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
    let [Statement::Query(query)] = statements.as_slice() else {
        return None;
    };
    let (names, sql_names) = crate::core::utils::collect_query_binding_names(query);
    let tenant = identity.tenant_id.as_deref();
    let tables = match lookup_published_inputs(&sql_names, dml, tenant).await {
        Ok(Some(tables)) => tables,
        Ok(None) => return None,
        Err(error) => return Some(Err(error)),
    };
    // An ordinary Bind may have rendered int4 values as quoted text.
    // Never re-interpret that SQL as a typed published statement, even
    // after a search_path change between Bind and Execute.
    if !compatible_binding {
        return Some(Err(coded_error(
            "0A000",
            "published inspection requires reprepare",
        )));
    }
    let explicit_public = public_bare_names(&sql_names).is_some();
    #[cfg(feature = "abac-policy")]
    let governed = dml.relational_abac_required(identity.as_borrowed());
    #[cfg(not(feature = "abac-policy"))]
    let governed = false;
    if let Err(error) = admit_pinned_query(
        query,
        &names,
        Some(namespace),
        explicit_public,
        false,
        relational_pipeline_disabled() || governed,
    ) {
        return Some(Err(error));
    }
    Some(native_published::inspect(host, sql, tables, identity, controls, start, analyze).await)
}

fn admit_pinned_query(
    query: &SqlQuery,
    names: &[String],
    namespace: Option<&str>,
    explicit_public: bool,
    incomplete: bool,
    disabled: bool,
) -> Result<(), String> {
    if disabled {
        return Err("pinned external read is unavailable under the active execution policy".into());
    }
    if namespace.is_some_and(|ns| ns != "public")
        || incomplete
        || (!explicit_public && names.iter().any(|name| name.contains('.')))
        || !query_reads_only_bound_relations(query)
    {
        return Err("pinned external reads require only unqualified pinned tables or CTEs".into());
    }
    Ok(())
}

/// Catalog-free `EXPLAIN SELECT` route (shape only). Reports the Volcano/Native route;
/// use [`explain_select_route_with_catalog`] when a `DmlService` is available so
/// Parquet-backed tables disclose the DataFusion route they actually take.
pub fn explain_select_route(sql: &str) -> Result<SelectRouteExplanation, String> {
    let decision =
        classify_select_route(sql).ok_or_else(|| "not a routable relational SELECT".to_string())?;
    Ok(decision_to_explanation(&decision))
}

/// Catalog-aware `EXPLAIN SELECT`: resolves referenced tables so the disclosed route
/// matches what [`try_run_select`] executes. Discloses the planned physical plan but
/// does NOT execute the query. Under `datafusion-integration`, an all-Parquet-backed
/// query discloses `DataFusionLocal`; otherwise it discloses the Volcano/Native route.
pub async fn explain_select_route_with_catalog(
    sql: &str,
    dml: &Arc<DmlService>,
    identity: PortIdentity<'_>,
) -> Result<SelectRouteExplanation, String> {
    route_and_plan_select(sql, dml, false, identity).await
}

/// Catalog-aware `EXPLAIN ANALYZE SELECT`: like [`explain_select_route_with_catalog`]
/// but ALSO executes the planned native (Volcano) plan and attaches the measured
/// `execution_rows` + `execution_elapsed_us`. SELECT is read-only, so executing it is
/// side-effect free (matches Postgres EXPLAIN ANALYZE). Execution errors propagate.
pub async fn explain_analyze_select_with_catalog(
    sql: &str,
    dml: &Arc<DmlService>,
    identity: PortIdentity<'_>,
) -> Result<SelectRouteExplanation, String> {
    route_and_plan_select(sql, dml, true, identity).await
}

/// Shared core for catalog-aware `EXPLAIN [ANALYZE] SELECT`. Routes the query, then for
/// an engaging native plan renders the physical tree; when `analyze`, also executes it
/// (timed) and records actual rows + wall-clock. The plan is built ONCE via
/// [`prepare_select_plan`] and (for ANALYZE) executed via the same [`execute_physical`]
/// path real queries use — so the disclosed plan and the measured run never diverge.
async fn route_and_plan_select(
    sql: &str,
    dml: &Arc<DmlService>,
    analyze: bool,
    identity: PortIdentity<'_>,
) -> Result<SelectRouteExplanation, String> {
    let tenant = identity.tenant_id;
    let statements =
        Parser::parse_sql(&GenericDialect {}, sql).map_err(|e| format!("parse: {e}"))?;
    let [Statement::Query(query)] = statements.as_slice() else {
        return Err("not a routable relational SELECT".to_string());
    };
    let engages = query_engages_relational_engine(query);

    #[allow(unused_mut)]
    let mut parquet_backed = false;
    // Locations of the all-Parquet table set, captured during the route check so the
    // EXPLAIN split disclosure can reopen exactly the objects the executor scans.
    #[cfg(feature = "datafusion-integration")]
    let mut parquet_locations: Vec<String> = Vec::new();
    #[cfg(feature = "datafusion-integration")]
    {
        let mut names = Vec::new();
        collect_table_names(query, &mut names);
        if !names.is_empty() {
            let mut all_parquet = true;
            let mut locations = Vec::with_capacity(names.len());
            for raw in &names {
                match dml.resolve_relational_schema(raw, tenant).await {
                    Ok(schema) if schema.storage_layouts.iter().any(is_pinned_external_layout) => {
                        return Err("EXPLAIN for pinned external reads is unavailable".into());
                    }
                    Ok(schema) => match catalog_table_is_parquet_backed(&schema) {
                        Some(location) => locations.push(location),
                        None => all_parquet = false,
                    },
                    _ => all_parquet = false,
                }
            }
            parquet_backed = all_parquet;
            if all_parquet {
                parquet_locations = locations;
            }
        }
    }
    let decision = crate::query::compute_scheduler::ComputeScheduler::new().route_select_advised(
        crate::query::compute_scheduler::QueryShape {
            engages_relational: engages,
            parquet_backed,
            cardinality: query_cardinality_hint(query),
            join_bearing: query_join_bearing(query),
            ..Default::default()
        },
        Some(&crate::query::route_cost_model::GLOBAL_ROUTE_COST_MODEL),
        // EXPLAIN must disclose the SAME backend the real path picks, so thread the
        // real env master switches (TD-ROUTE-3), not a default.
        crate::query::compute_scheduler::RouteFlags {
            native_route: crate::query::execution::native_engine::native_route_enabled(),
            #[cfg(feature = "duckdb")]
            duckdb_route: crate::query::execution::duckdb_engine::duckdb_route_enabled(),
            #[cfg(not(feature = "duckdb"))]
            duckdb_route: false,
        },
    );
    let mut explanation = decision_to_explanation(&decision);

    // ADR-004 / TD-174 (gap #4): disclose stats-backed selectivity for a
    // single-table SELECT with `col = ?` equality predicate(s). Resolve the table
    // to the canonical collection id (the key the flush path stamps stats under),
    // multiply the resident per-field equality selectivities, and estimate
    // surviving rows from the resident record_count. Best-effort and
    // correct-or-absent: any unresolved table / absent statistics leaves the
    // fields `None` (omitted from EXPLAIN) rather than guessing.
    {
        let mut table_names = Vec::new();
        collect_table_names(query, &mut table_names);
        if table_names.len() == 1 {
            let cols = equality_predicate_columns(query);
            if !cols.is_empty()
                && let Some(collection_id) =
                    dml.resolve_collection_id(&table_names[0], tenant).await
            {
                let registry = crate::core::statistics::statistics_registry();
                let record_count = registry.envelope(&collection_id).map(|e| e.record_count);
                if let Some((selectivity, rows)) = stats_filter_estimate(&cols, record_count, |f| {
                    registry.equality_selectivity(&collection_id, f)
                }) {
                    explanation.estimated_selectivity = Some(selectivity);
                    explanation.estimated_rows = rows;
                }
            }
        }
    }
    // For the DataFusion route, disclose the concrete Parquet row-group split
    // inventory (partition count + footer row/byte estimates) in place of the
    // conservative whole-collection placeholder, by reading the same object-store
    // tables the executor will scan. Best-effort: any open failure leaves the
    // conservative summary intact rather than failing EXPLAIN.
    #[cfg(feature = "datafusion-integration")]
    if matches!(
        decision.backend,
        crate::query::table_write_plan::ComputeBackend::DataFusionLocal
    ) && let Some(summary) = parquet_split_summary(&parquet_locations).await
    {
        explanation.read_route = decision
            .routed_read_plan_with_splits(summary)
            .route_explanation();
    }
    // Disclose the planned physical plan for native (Volcano) PATH B queries — the same
    // plan execution runs (via the shared `prepare_select_plan` / `execute_physical`).
    if engages
        && matches!(
            decision.backend,
            crate::query::table_write_plan::ComputeBackend::Native
        )
    {
        match prepare_select_plan(sql, query, dml, identity).await {
            Some((snapshot, physical)) => {
                let base_lines = explain_physical(&physical);
                if analyze {
                    // EXPLAIN ANALYZE: run the query (read-only) and record actuals —
                    // whole-query totals plus per-operator rows/time annotated onto the
                    // plan lines (metrics are pre-order aligned with `base_lines`).
                    let started = std::time::Instant::now();
                    let (result, node_metrics) =
                        execute_physical_metered(physical, &snapshot).await?;
                    explanation.execution_rows = Some(result.rows.len() as u64);
                    explanation.execution_elapsed_us = Some(started.elapsed().as_micros() as u64);
                    // TD-TRACE-1 Slice 2: the structured per-operator vector, plus
                    // the same data pushed into the active io_trace scope (neutral
                    // primitive tuples, like `record_plan_geometry`) so the cost
                    // model / billing see per-op detail. No-ops if no scope active.
                    let exec = build_exec_ops(&node_metrics);
                    let exec_tuples: Vec<crate::observability::io_trace::ExecOpSample> = exec
                        .iter()
                        .map(|e| {
                            (
                                e.op.as_str(),
                                e.rows_in,
                                e.rows_out,
                                e.ms_self,
                                e.bytes,
                                e.spill,
                            )
                        })
                        .collect();
                    crate::observability::io_trace::record_exec_vector(&exec_tuples);
                    explanation.exec = exec;
                    explanation.physical_plan =
                        Some(annotate_plan_lines(base_lines, &node_metrics));
                } else {
                    explanation.physical_plan = Some(base_lines);
                }
            }
            None => {
                // No native plan was produced. If the tables resolve but native
                // LOWERING declined, disclose the REAL structured `{node, why}`
                // reason (ADR-064 / TD-TRACE-1) — the same decline the legacy path
                // otherwise re-guesses from SQL text. A re-lower here is cheap and
                // EXPLAIN is a cold, diagnostic path (never the hot query path).
                if let Some(snapshot) = build_snapshot(query, dml, identity).await
                    && let Err(e) = lower_sql(sql, &snapshot)
                {
                    explanation.lowering.declines.push(e.decline());
                }
            }
        }
    }
    Ok(explanation)
}

/// Open the object-store Parquet tables backing a DataFusion-routed query and sum
/// their row-group split inventory into a [`crate::query::read_route::ReadSplitSummary`]
/// for EXPLAIN. Returns `None` (caller keeps the conservative whole-collection
/// summary) when there are no locations or any table fails to open — split
/// disclosure is diagnostic and must never make EXPLAIN itself fail.
#[cfg(feature = "datafusion-integration")]
async fn parquet_split_summary(
    locations: &[String],
) -> Option<crate::query::read_route::ReadSplitSummary> {
    use crate::datafusion::engine_adapters::ObjectStoreParquetTable;
    if locations.is_empty() {
        return None;
    }
    let mut partitions = 0usize;
    let (mut rows, mut bytes) = (0u64, 0u64);
    let (mut any_rows, mut any_bytes) = (false, false);
    for location in locations {
        let table = ObjectStoreParquetTable::open(location).await.ok()?;
        let splits = table.split_count();
        let est_rows = table.estimated_rows();
        partitions += splits;
        if let Some(r) = est_rows {
            rows = rows.saturating_add(r);
            any_rows = true;
        }
        if let Some(b) = table.estimated_bytes() {
            bytes = bytes.saturating_add(b);
            any_bytes = true;
        }
        // EXPLAIN opens the footer anyway — warm the route-time shape cache so
        // the next SELECT's route decision can classify this location's fan-out
        // / cardinality without a cold read (co-design: zero extra I/O).
        crate::query::route_cost_model::record_table_shape_stat(location, splits as u32, est_rows);
    }
    Some(crate::query::read_route::ReadSplitSummary::row_groups(
        partitions,
        any_rows.then_some(rows),
        any_bytes.then_some(bytes),
    ))
}

/// Append per-operator actuals to each physical-plan line. Metrics are pre-order
/// aligned with the lines (both walk the plan parent-first, left-to-right); if the
/// counts ever disagree, leave the lines unannotated (whole-query metrics still
/// reported) rather than mislabel. `time` is inclusive of children (Postgres "actual
/// time"); `self` subtracts the direct children's inclusive time — the operator's own
/// cost (the headline "which node is actually slow").
/// Build the structured per-operator `exec[]` vector (TD-TRACE-1 Slice 2) from the
/// metered `NodeMetric`s. Pre-order, index-aligned with the plan lines: `rows_out`
/// is the operator's emitted rows, `rows_in` the sum of its direct children's
/// `rows_out` (via `child_input_rows`), `ms_self` the exclusive time in
/// milliseconds (via `self_times`, matching the `compute_ms` billing unit).
/// `bytes`/`spill` are `None`/`false` for the row-oriented native executor (the
/// DataFusion adapter fills them in a later slice).
fn build_exec_ops(metrics: &[NodeMetric]) -> Vec<ExecOp> {
    let self_ns = proximadb_relational_executor::self_times(metrics);
    let rows_in = proximadb_relational_executor::child_input_rows(metrics);
    metrics
        .iter()
        .enumerate()
        .map(|(i, m)| ExecOp {
            op: m.label.clone(),
            rows_in: rows_in[i],
            rows_out: m.rows,
            ms_self: (self_ns[i] / 1_000_000) as u64,
            bytes: None,
            spill: false,
        })
        .collect()
}

fn annotate_plan_lines(lines: Vec<String>, metrics: &[NodeMetric]) -> Vec<String> {
    if lines.len() != metrics.len() {
        return lines;
    }
    let self_ns = proximadb_relational_executor::self_times(metrics);
    lines
        .into_iter()
        .zip(metrics)
        .zip(self_ns)
        .map(|((line, m), self_ns)| {
            format!(
                "{line} (actual rows={} time={}us self={}us)",
                m.rows,
                m.elapsed_ns / 1000,
                self_ns / 1000
            )
        })
        .collect()
}

#[cfg(test)]
mod order_tests {
    use super::*;
    use proximadb_data_model::TimeUnit;

    /// `ORDER BY` compares values, not their text.
    ///
    /// Fails at the first assertion if numbers are compared as text.
    #[test]
    fn order_is_by_value_not_by_text() {
        use ProximaValue as V;
        use std::cmp::Ordering::{Equal, Greater, Less};

        // Integers of any width: 2 is less than 10, and exactly so beyond
        // the range a float keeps whole.
        assert_eq!(order_of(&V::Int32(2), &V::Int32(10)), Less);
        assert_eq!(order_of(&V::Int64(10), &V::Int32(2)), Greater);
        assert_eq!(order_of(&V::UInt8(255), &V::Int16(-1)), Greater);
        assert_eq!(
            order_of(
                &V::Int64(9_007_199_254_740_993),
                &V::Int64(9_007_199_254_740_992)
            ),
            Greater
        );
        // An integer and a float, two floats, a decimal.
        assert_eq!(order_of(&V::Float64(1.5), &V::Int64(2)), Less);
        assert_eq!(order_of(&V::Int64(2), &V::Float32(2.0)), Equal);
        assert_eq!(order_of(&V::Decimal("2.5".into()), &V::Int32(3)), Less);
        assert_eq!(
            order_of(&V::Decimal("10".into()), &V::Decimal("9.5".into())),
            Greater
        );
        // Two decimals that share an exponent: their digits decide, and a
        // trailing zero or a plus sign makes no difference.
        assert_eq!(
            order_of(&V::Decimal("1.5".into()), &V::Decimal("1.25".into())),
            Greater
        );
        assert_eq!(
            order_of(&V::Decimal("-1.5".into()), &V::Decimal("-1.25".into())),
            Less
        );
        assert_eq!(
            order_of(&V::Decimal("0.5".into()), &V::Decimal("0.50".into())),
            Equal
        );
        assert_eq!(
            order_of(&V::Decimal("+7.0".into()), &V::Decimal("7".into())),
            Equal
        );
        // As PostgreSQL: NaN is greatest, and the two zeros are equal.
        assert_eq!(
            order_of(&V::Float64(f64::NAN), &V::Float64(f64::INFINITY)),
            Greater
        );
        assert_eq!(
            order_of(&V::Float64(f64::NAN), &V::Float64(f64::NAN)),
            Equal
        );
        assert_eq!(order_of(&V::Float64(f64::NEG_INFINITY), &V::Int32(0)), Less);
        assert_eq!(order_of(&V::Float64(0.0), &V::Float64(-0.0)), Equal);
        // A decimal that does not parse orders after numeric values and by text among unparsed decimals.
        assert_eq!(
            order_of(&V::Decimal("x".into()), &V::Decimal("10".into())),
            Greater
        );
        assert_eq!(
            order_of(&V::Decimal("a".into()), &V::Decimal("b".into())),
            Less
        );
        // By value: booleans, dates, bytes.
        assert_eq!(order_of(&V::Boolean(false), &V::Boolean(true)), Less);
        assert_eq!(order_of(&V::Date(2), &V::Date(10)), Less);
        assert_eq!(
            order_of(&V::Binary(vec![1, 255]), &V::Binary(vec![2, 0])),
            Less
        );
        // A time and a timestamp by their nanoseconds, whatever the unit.
        assert_eq!(
            order_of(
                &V::Time(1, TimeUnit::Second),
                &V::Time(999, TimeUnit::Millisecond)
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &V::Time(1, TimeUnit::Second),
                &V::Time(1_000, TimeUnit::Millisecond)
            ),
            Equal
        );
        assert_eq!(
            order_of(
                &V::TimestampTz(-1, TimeUnit::Second),
                &V::TimestampTz(1, TimeUnit::Nanosecond)
            ),
            Less
        );
        // Strings keep the text's order, and NULL sorts before every value.
        assert_eq!(
            order_of(&V::String("10".into()), &V::String("2".into())),
            Less
        );
        assert_eq!(order_of(&V::Null, &V::Int32(-5)), Less);
        assert_eq!(order_of(&V::Int32(5), &V::Null), Greater);
        // Two values of different kinds keep the order of kinds; JSON numbers,
        // like every other number, compare by their value.
        assert_eq!(order_of(&V::Boolean(true), &V::String("zzz".into())), Less);
        assert_eq!(
            order_of(
                &V::Json(serde_json::json!(10)),
                &V::Json(serde_json::json!(9))
            ),
            Greater
        );
        // Exact precision across integers, floats, and arbitrary-precision decimals.
        assert_eq!(
            order_of(
                &V::Int64(9_007_199_254_740_993),
                &V::Float64(9_007_199_254_740_992.0)
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &V::Decimal("9007199254740993".into()),
                &V::Decimal("9007199254740992".into())
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &V::Decimal("1000000000000000000.02".into()),
                &V::Decimal("1000000000000000000.01".into())
            ),
            Greater
        );
        assert_eq!(order_of(&V::Decimal("-0.00".into()), &V::Int32(0)), Equal);
        assert_eq!(
            order_of(&V::Decimal("1.50".into()), &V::Float64(1.5)),
            Equal
        );
        assert_eq!(
            order_of(&V::Decimal("NaN".into()), &V::Float64(f64::INFINITY)),
            Greater
        );
        assert_eq!(
            order_of(&V::Decimal("NaN".into()), &V::Float64(f64::NAN)),
            Equal
        );
        assert_eq!(
            order_of(&V::Decimal("-Infinity".into()), &V::Int64(i64::MIN)),
            Less
        );
        assert_eq!(order_of(&V::UInt64(u64::MAX), &V::Float64(1e300)), Less);
        assert_eq!(
            order_of(&V::Array(vec![V::Int32(2)]), &V::Array(vec![V::Int32(10)])),
            Less
        );
        // An array compares element by element, and inside it a NULL comes last.
        assert_eq!(
            order_of(&V::Array(vec![V::Null]), &V::Array(vec![V::Int32(1)])),
            Greater
        );
        assert_eq!(
            order_of(&V::Array(vec![V::Null]), &V::Array(vec![V::Null])),
            Equal
        );
        assert_eq!(
            order_of(
                &V::Array(vec![V::Int32(1)]),
                &V::Array(vec![V::Int32(1), V::Null])
            ),
            Less
        );

        // JSON as PostgreSQL orders jsonb: a null, a string, a number, a
        // boolean, an array, an object; a number by its value.
        let json = |v: serde_json::Value| V::Json(v);
        assert_eq!(
            order_of(
                &json(serde_json::json!(null)),
                &json(serde_json::json!("a"))
            ),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!("10")), &json(serde_json::json!(9))),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!(9)), &json(serde_json::json!(false))),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!(false)),
                &json(serde_json::json!(true))
            ),
            Less
        );
        // A boolean comes before an array that holds anything.
        assert_eq!(
            order_of(
                &json(serde_json::json!(true)),
                &json(serde_json::json!([null]))
            ),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!({}))),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([1, 10])),
                &json(serde_json::json!([1, 9]))
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([1])),
                &json(serde_json::json!([1, null]))
            ),
            Less
        );
        // An object: fewer pairs first, then its keys in order and their values.
        // The order its keys were written in does not matter.
        assert_eq!(
            order_of(
                &json(serde_json::json!({"a": 1})),
                &json(serde_json::json!({"a": 1, "b": 2}))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!({"a": 2, "b": 1})),
                &json(serde_json::json!({"a": 1, "b": 9}))
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!({"a": 1, "b": 2})),
                &json(serde_json::json!({"b": 2, "a": 1}))
            ),
            Equal
        );
        // Two arrays of different lengths: the shorter first, whatever either
        // holds; two of one length: element by element.
        assert_eq!(
            order_of(
                &json(serde_json::json!([true])),
                &json(serde_json::json!([null, 1]))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([2])),
                &json(serde_json::json!([1, 1]))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([null])),
                &json(serde_json::json!([0]))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([1, null])),
                &json(serde_json::json!([1, []]))
            ),
            Less
        );
        // A JSON value that is itself an empty array is below every other value.
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!(null))),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!({}))),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!([]))),
            Equal
        );
    }

    /// PostgreSQL 14.25's order of these JSON values, read on 2026-12-09 with
    /// `ORDER BY v::jsonb`. Strings a collation could order differently are
    /// left out: JSON strings compare by their bytes here.
    ///
    /// The answers are recorded here, so the test needs no PostgreSQL. To read
    /// them again, on the PostgreSQL you target:
    ///
    /// ```sql
    /// SELECT string_agg(v, chr(10) ORDER BY v::jsonb)
    /// FROM unnest(ARRAY[<the values below, as quoted text>]::text[]) AS v;
    /// ```
    ///
    /// One value per line comes back, least first. A different answer is a
    /// finding about this order, not a fixture to refresh quietly.
    const POSTGRESQL_JSONB_ORDER: &[&str] = &[
        "[]",
        "null",
        "\"\"",
        "\"a\"",
        "\"ab\"",
        "\"abc\"",
        "\"b\"",
        "-1e300",
        "-1",
        "0",
        "0.5",
        "2",
        "3.14159",
        "10",
        "1000",
        "100000000000000000000",
        "false",
        "true",
        "[null]",
        "[0]",
        "[2]",
        "[true]",
        "[[1]]",
        "[[[]]]",
        "[{}]",
        "[{\"a\":1}]",
        "[{\"ab\":1,\"b\":1}]",
        "[{\"aa\":1,\"c\":1}]",
        "[null,1]",
        "[0,9]",
        "[1,1]",
        "[1,2]",
        "[1,[]]",
        "[[],1]",
        "[[1],[5]]",
        "{}",
        "{\"a\":null}",
        "{\"a\":1}",
        "{\"a\":2}",
        "{\"a\":[]}",
        "{\"a\":[1]}",
        "{\"a\":{}}",
        "{\"aa\":1}",
        "{\"abc\":1}",
        "{\"b\":1}",
        "{\"x\":{\"ab\":1,\"b\":1}}",
        "{\"x\":{\"aa\":1,\"c\":1}}",
        "{\"a\":1,\"b\":2}",
        "{\"a\":2,\"b\":1}",
        "{\"zz\":1,\"a\":9}",
        "{\"b\":0,\"c\":0}",
        "{\"b\":1,\"aa\":2}",
        "{\"ab\":1,\"b\":1}",
        "{\"aa\":1,\"c\":1}",
        "{\"x\":1,\"y\":2,\"z\":3}",
    ];

    /// JSON orders as PostgreSQL orders `jsonb`: these values, sorted from
    /// the reverse of PostgreSQL's order, come back in PostgreSQL's order.
    #[test]
    fn json_orders_as_postgresql_orders_jsonb() {
        let parse =
            |s: &str| serde_json::from_str::<serde_json::Value>(s).expect("the golden JSON parses");
        let want: Vec<String> = POSTGRESQL_JSONB_ORDER
            .iter()
            .map(|s| parse(s).to_string())
            .collect();
        let mut values: Vec<ProximaValue> = POSTGRESQL_JSONB_ORDER
            .iter()
            .rev()
            .map(|s| ProximaValue::Json(parse(s)))
            .collect();
        values.sort_by(order_of);
        let got: Vec<String> = values
            .iter()
            .map(|v| match v {
                ProximaValue::Json(v) => v.to_string(),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(got, want);
    }

    /// `order_of` satisfies reflexivity, antisymmetry, and transitivity on
    /// every triple across all `ProximaValue` variants, so `slice::sort_by`
    /// can never panic on an ordering violation.
    #[test]
    fn order_of_is_a_strict_weak_ordering_across_all_variants() {
        use ProximaValue as V;
        use std::cmp::Ordering;
        use std::collections::HashMap;

        let mut map_a = HashMap::new();
        map_a.insert("a".to_string(), V::Int32(2));
        map_a.insert("b".to_string(), V::Int32(10));
        let mut map_b = HashMap::new();
        map_b.insert("b".to_string(), V::Int32(10));
        map_b.insert("a".to_string(), V::Int32(2));
        let mut map_c = HashMap::new();
        map_c.insert("a".to_string(), V::Int32(10));

        let corpus = vec![
            V::Null,
            V::Boolean(false),
            V::Boolean(true),
            V::Float64(f64::NEG_INFINITY),
            V::Decimal("-Infinity".into()),
            V::Float64(-1e300),
            V::Int64(i64::MIN),
            V::Int8(-10),
            V::Int16(-2),
            V::Decimal("-0.5".into()),
            V::Float64(-0.0),
            V::Int32(0),
            V::Decimal("0.00".into()),
            V::Float64(0.0),
            V::Float64(f64::MIN_POSITIVE),
            V::Float64(f64::from_bits(1)), // smallest subnormal
            V::Decimal("0.1".into()),
            V::Float64(0.1),
            V::Float16(1.5),
            V::Float32(0.5),
            V::Decimal("1.50".into()),
            V::UInt8(2),
            V::UInt16(10),
            V::UInt32(20),
            V::Int64(9_007_199_254_740_992),
            V::Float64(9_007_199_254_740_992.0),
            V::Int64(9_007_199_254_740_993),
            V::Decimal("9007199254740993".into()),
            V::UInt64(u64::MAX),
            V::Float64(f64::MAX),
            V::Decimal("1e400".into()),
            V::Float64(f64::INFINITY),
            V::Decimal("Infinity".into()),
            V::Float64(f64::NAN),
            V::Decimal("NaN".into()),
            V::String("10".into()),
            V::Symbol("2".into()),
            V::Binary(vec![1, 255]),
            V::Uuid([0; 16]),
            V::ULID([1; 16]),
            V::Date(-1),
            V::Date(10),
            V::Time(999, TimeUnit::Millisecond),
            V::Time(1, TimeUnit::Second),
            V::Timestamp(1, TimeUnit::Second),
            V::TimestampTz(1, TimeUnit::Nanosecond),
            V::Decimal("not-a-number".into()),
            V::Decimal("zzz".into()),
            V::BinaryVector(vec![0xff]),
            V::DenseVector(vec![1.0, f32::NAN]),
            V::SparseVector {
                indices: vec![0, 2],
                values: vec![1.0, 2.0],
            },
            V::Array(vec![V::Int32(2)]),
            V::Array(vec![V::Int32(10)]),
            V::Array(vec![V::Null]),
            V::Json(serde_json::json!({"k": 1})),
            V::Jsonb(serde_json::json!({"k": 2})),
            V::Json(serde_json::json!({"a": 1, "b": 2})),
            V::Json(serde_json::json!({"b": 2, "a": 1})),
            V::Json(serde_json::json!([])),
            V::Json(serde_json::json!([true])),
            V::Json(serde_json::json!([null, 1])),
            V::Json(serde_json::json!([1, []])),
            V::Map(map_a),
            V::Map(map_b),
            V::Struct(map_c),
        ];

        for (i, a) in corpus.iter().enumerate() {
            assert_eq!(order_of(a, a), Ordering::Equal, "reflexivity failed at {i}");
            for (j, b) in corpus.iter().enumerate() {
                let ab = order_of(a, b);
                let ba = order_of(b, a);
                assert_eq!(ab, ba.reverse(), "antisymmetry failed for ({i}, {j})");
                for (k, c) in corpus.iter().enumerate() {
                    let bc = order_of(b, c);
                    let ac = order_of(a, c);
                    if ab != Ordering::Greater && bc != Ordering::Greater {
                        assert_ne!(
                            ac,
                            Ordering::Greater,
                            "transitivity of <= failed for ({i}, {j}, {k}): {a:?} <= {b:?} <= {c:?} but {a:?} > {c:?}"
                        );
                    }
                    if ab == Ordering::Equal && bc == Ordering::Equal {
                        assert_eq!(
                            ac,
                            Ordering::Equal,
                            "transitivity of == failed for ({i}, {j}, {k}): {a:?} == {b:?} == {c:?} but {ac:?}"
                        );
                    }
                    if (ab == Ordering::Less && bc != Ordering::Greater)
                        || (ab != Ordering::Greater && bc == Ordering::Less)
                    {
                        assert_eq!(
                            ac,
                            Ordering::Less,
                            "strict transitivity failed for ({i}, {j}, {k}): {a:?}, {b:?}, {c:?}"
                        );
                    }
                }
            }
        }

        // Sort reversed and interleaved copies with driftsort (panics in Rust 2024 on bad Ord).
        let mut rev: Vec<ProximaValue> = corpus.iter().rev().cloned().collect();
        rev.sort_by(order_of);
        for pair in rev.windows(2) {
            assert_ne!(order_of(&pair[0], &pair[1]), Ordering::Greater);
        }
    }

    #[test]
    fn order_matches_exact_golden_vectors() {
        use ProximaValue as V;
        use std::cmp::Ordering::{Equal, Greater, Less};

        let to_ord = |code: i8| match code {
            -1 => Less,
            0 => Equal,
            1 => Greater,
            other => panic!("unexpected golden ordering code {other}"),
        };

        for &(bits, exact, lower, upper) in super::order_golden::EXPANSIONS {
            let f = f64::from_bits(bits);
            assert_eq!(
                order_of(&V::Float64(f), &V::Decimal(exact.into())),
                Equal,
                "float {f} ({bits:#018x}) must equal its exact expansion {exact}"
            );
            assert_eq!(
                order_of(&V::Float64(f), &V::Decimal(lower.into())),
                Greater,
                "float {f} ({bits:#018x}) must be greater than lower bracket {lower}"
            );
            assert_eq!(
                order_of(&V::Float64(f), &V::Decimal(upper.into())),
                Less,
                "float {f} ({bits:#018x}) must be less than upper bracket {upper}"
            );
        }

        for &(i, bits, want) in super::order_golden::INT_VS_FLOAT {
            let f = f64::from_bits(bits);
            let expected = to_ord(want);
            assert_eq!(
                cmp_i128_f64(i, f),
                expected,
                "cmp_i128_f64({i}, {f} [{bits:#018x}])"
            );
            if let Ok(i64_v) = i64::try_from(i) {
                assert_eq!(
                    order_of(&V::Int64(i64_v), &V::Float64(f)),
                    expected,
                    "order_of(Int64({i64_v}), Float64({f}))"
                );
                assert_eq!(
                    order_of(&V::Float64(f), &V::Int64(i64_v)),
                    expected.reverse(),
                    "order_of(Float64({f}), Int64({i64_v}))"
                );
            } else if let Ok(u64_v) = u64::try_from(i) {
                assert_eq!(
                    order_of(&V::UInt64(u64_v), &V::Float64(f)),
                    expected,
                    "order_of(UInt64({u64_v}), Float64({f}))"
                );
            }
        }

        for &(dec_str, i, want) in super::order_golden::DECIMAL_VS_INT {
            let expected = to_ord(want);
            let parsed = DecimalRef::parse(dec_str)
                .map(DecimalRef::into_owned)
                .unwrap_or_else(|| panic!("golden decimal must parse: {dec_str}"));
            assert_eq!(
                cmp_decimal(&parsed, &decimal_from_i128(i)),
                expected,
                "cmp_decimal({dec_str}, {i})"
            );
            if let Ok(i64_v) = i64::try_from(i) {
                assert_eq!(
                    order_of(&V::Decimal(dec_str.into()), &V::Int64(i64_v)),
                    expected,
                    "order_of(Decimal({dec_str}), Int64({i64_v}))"
                );
            }
        }

        for &(a, b, want) in super::order_golden::DECIMAL_PAIRS {
            let expected = to_ord(want);
            assert_eq!(
                order_of(&V::Decimal(a.into()), &V::Decimal(b.into())),
                expected,
                "order_of(Decimal({a}), Decimal({b}))"
            );
            assert_eq!(
                order_of(&V::Decimal(b.into()), &V::Decimal(a.into())),
                expected.reverse(),
                "antisymmetry on ({b}, {a})"
            );
        }
    }
}

#[cfg(test)]
#[path = "relational_pipeline_order_golden.rs"]
mod order_golden;

#[cfg(test)]
mod route_explain_tests {
    use super::*;

    #[test]
    fn native_containment_rejects_any_remaining_cross_join() {
        let values = || PhysicalPlan::Values {
            rows: Vec::new(),
            output_schema: RelationalSchema::new(Vec::new()),
        };
        let raw_cross = PhysicalPlan::Join {
            left: Box::new(values()),
            right: Box::new(values()),
            kind: proximadb_relational_algebra::JoinKind::Cross,
            on: None,
            strategy: proximadb_relational_algebra::JoinStrategy::NestedLoop,
        };
        assert!(plan_has_raw_cross_join(&raw_cross));

        let inner = PhysicalPlan::Join {
            left: Box::new(values()),
            right: Box::new(values()),
            kind: proximadb_relational_algebra::JoinKind::Inner,
            on: None,
            strategy: proximadb_relational_algebra::JoinStrategy::NestedLoop,
        };
        assert!(!plan_has_raw_cross_join(&inner));
    }

    #[test]
    fn olap_select_explains_as_olap() {
        let expl = explain_select_route("SELECT service, count(*) FROM events GROUP BY service")
            .expect("routable");
        assert_eq!(expl.workload_profile, "Olap");
        // P0 invariant: OLAP shape still executes on Volcano.
        assert_eq!(expl.compute_route, "Native(Volcano)");
        assert_eq!(expl.freshness_sla, "synchronous");
        assert_eq!(expl.read_route.selected_backend, "Native");
        assert_eq!(expl.read_route.split_strategy, "whole_collection");
    }

    #[test]
    fn simple_select_explains_as_oltp() {
        let expl =
            explain_select_route("SELECT id, name FROM users WHERE id = 1").expect("routable");
        assert_eq!(expl.workload_profile, "Oltp");
        assert_eq!(expl.compute_route, "Native(Volcano)");
    }

    #[test]
    fn non_select_is_not_routable() {
        assert!(explain_select_route("INSERT INTO t VALUES (1)").is_err());
    }

    #[test]
    fn catalog_free_route_carries_no_physical_plan() {
        // The catalog-free route disclosure has no planner output to render, so
        // `physical_plan` stays None and is omitted from the JSON. The physical
        // plan is only attached by the catalog-aware variant (covered e2e).
        let expl = explain_select_route("SELECT service, count(*) FROM events GROUP BY service")
            .expect("routable");
        assert!(expl.physical_plan.is_none());
        let json = serde_json::to_string(&expl).unwrap();
        assert!(
            !json.contains("physical_plan"),
            "None physical_plan is skipped in JSON: {json}"
        );
    }

    #[test]
    fn explain_carries_structured_routing_reasons() {
        // ADR-064 / TD-TRACE-1: EXPLAIN discloses the structured, axis-tagged
        // routing reasons (not just the flat `reason` string) so tooling/cost
        // model read them without parsing prose.
        use crate::query::compute_scheduler::RouteAxis;
        let expl =
            explain_select_route("SELECT id, name FROM users WHERE id = 1").expect("routable");
        assert!(
            !expl.routing_reasons.is_empty(),
            "routing_reasons must be populated"
        );
        assert!(
            expl.routing_reasons
                .iter()
                .any(|r| matches!(r.axis, RouteAxis::Selection)),
            "a Selection reason is always present: {:?}",
            expl.routing_reasons
        );
        // The structured reasons serialize into the EXPLAIN JSON.
        let json = serde_json::to_string(&expl).unwrap();
        assert!(
            json.contains("routing_reasons") && json.contains("Selection"),
            "routing_reasons surface in EXPLAIN JSON: {json}"
        );
        // No native lowering was attempted (catalog-free), so no declines and the
        // empty `lowering` trace is omitted from the JSON.
        assert!(expl.lowering.is_empty());
        assert!(
            !json.contains("lowering"),
            "empty lowering trace is skipped: {json}"
        );
    }

    #[test]
    fn route_only_explanation_omits_analyze_metrics() {
        // Plain (non-ANALYZE) route disclosure never executes, so the ANALYZE metric
        // fields stay None and are omitted from the JSON. They are populated only by
        // the catalog-aware ANALYZE path that actually runs the plan (covered e2e).
        let expl = explain_select_route("SELECT service, count(*) FROM events GROUP BY service")
            .expect("routable");
        assert!(expl.execution_rows.is_none() && expl.execution_elapsed_us.is_none());
        // TD-TRACE-1 Slice 2: the per-op exec[] vector is ANALYZE-only too.
        assert!(expl.exec.is_empty());
        let json = serde_json::to_string(&expl).unwrap();
        assert!(
            !json.contains("execution_rows")
                && !json.contains("execution_elapsed_us")
                && !json.contains("\"exec\""),
            "None ANALYZE metrics (incl. exec[]) are skipped in JSON: {json}"
        );
    }

    #[test]
    fn build_exec_ops_maps_metered_metrics_pre_order() {
        // Aggregate(1 child, 1 row, 5ms incl) over Scan(0 children, 10 rows, 2ms):
        //   Aggregate: rows_in=10 (Scan's rows_out), rows_out=1, ms_self=5-2=3
        //   Scan:      rows_in=0 (leaf),               rows_out=10, ms_self=2
        let metrics = vec![
            NodeMetric {
                label: "Aggregate".into(),
                arity: 1,
                rows: 1,
                elapsed_ns: 5_000_000,
            },
            NodeMetric {
                label: "Scan".into(),
                arity: 0,
                rows: 10,
                elapsed_ns: 2_000_000,
            },
        ];
        let exec = build_exec_ops(&metrics);
        assert_eq!(exec.len(), 2);
        assert_eq!(exec[0].op, "Aggregate");
        assert_eq!(exec[0].rows_in, 10);
        assert_eq!(exec[0].rows_out, 1);
        assert_eq!(exec[0].ms_self, 3);
        assert_eq!(exec[1].op, "Scan");
        assert_eq!(exec[1].rows_in, 0);
        assert_eq!(exec[1].rows_out, 10);
        assert_eq!(exec[1].ms_self, 2);
        // Native never tracks per-op bytes and never spills.
        assert!(exec.iter().all(|e| e.bytes.is_none() && !e.spill));
    }

    #[test]
    fn explain_surfaces_cost_model_advisory_once_warm() {
        // C4 slice 3: once the trace-driven cost model has warmed history for a
        // shape-class, the EXPLAIN reason discloses its (observe-mode) advisory.
        use crate::observability::io_trace::IoTraceSnapshot;
        use crate::query::route_cost_model::GLOBAL_ROUTE_COST_MODEL;
        let snap = IoTraceSnapshot {
            get_ops: 5,
            bytes_read: 1 << 20,
            ..Default::default()
        };
        // The GROUP BY query classifies as "olap/native"; warm Native there.
        for _ in 0..3 {
            GLOBAL_ROUTE_COST_MODEL.observe_by_label("olap/native", "Native(Volcano)", &snap);
        }
        // Publish the frozen consult table so the advisory is visible this query
        // (production recomputes debounced every N observations; tests force it).
        GLOBAL_ROUTE_COST_MODEL.recompute();
        let expl = explain_select_route("SELECT service, count(*) FROM events GROUP BY service")
            .expect("routable");
        // Observe-mode: the chosen engine is unchanged ...
        assert_eq!(expl.compute_route, "Native(Volcano)");
        // ... but the cost-model advisory is now visible in the EXPLAIN reason.
        assert!(
            expl.reason.contains("cost-model"),
            "advisory surfaced in EXPLAIN reason: {}",
            expl.reason
        );
    }
}

// =========================================================================
// Engagement gate + table-name collection (over the parsed AST)
// =========================================================================

/// TD-PGEXT-1: whether `sql` is a SELECT the relational pipeline routes
/// (joins, aggregates, GROUP BY, set operations, CTEs) rather than pgwire's
/// legacy single-table reader. Mirrors `try_run_select`'s gate — same dialect,
/// same opt-out — so `Describe` can follow the route `Execute` takes.
pub(super) fn select_engages_relational_engine(sql: &str) -> bool {
    if relational_pipeline_disabled() {
        return false;
    }
    match Parser::parse_sql(&GenericDialect {}, sql) {
        Ok(statements) => matches!(
            statements.as_slice(),
            [Statement::Query(query)] if query_engages_relational_engine(query)
        ),
        Err(_) => false,
    }
}

/// True iff the query uses a feature the legacy single-table path can't serve
/// (join / GROUP BY / HAVING / aggregate projection / set-op / WITH), so it
/// should be routed to the algebra engine over real data. Simple single-table
/// SELECTs return false and stay on the legacy path.
fn query_engages_relational_engine(query: &SqlQuery) -> bool {
    // TD-185a: a WITH (CTE) header is itself beyond the legacy single-table
    // path — the CTE name is not a catalog table, so the legacy FROM-token
    // walk can only misparse it. Engage the relational/OLAP route; the
    // frontend's CTE decline then falls the query through to the DataFusion
    // floor (which plans CTEs, recursive included, natively).
    query.with.is_some()
        || set_expr_engages(&query.body)
        // TD-USUB-2: a window function anywhere (ORDER BY, a nested
        // expression) is beyond the legacy path just as a projected one is.
        || query_window_function_name(query).is_some()
}

/// TD-OLAP-4 operation dimension: classify the SELECT's OLAP operation from the AST
/// (syntax-only, zero route-time I/O). Feeds the cost-model shape-class so per-engine
/// samples accumulate per operation — the geometry the shadow ledger showed engines
/// win/lose on. Priority: grouped > string-heavy > metadata-elidable > scalar-agg.
fn query_operation_class(query: &SqlQuery) -> crate::query::compute_scheduler::OperationClass {
    use crate::query::compute_scheduler::OperationClass;
    let SetExpr::Select(select) = query.body.as_ref() else {
        return OperationClass::Other;
    };
    let has_group_by = match &select.group_by {
        GroupByExpr::All(_) => true,
        GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
    };
    if has_group_by {
        return OperationClass::Grouped;
    }
    // A LIKE/regex predicate → native can't push it down → DataFusion class.
    if select.selection.as_ref().is_some_and(expr_is_string_heavy) {
        return OperationClass::StringHeavy;
    }
    let has_agg = select.projection.iter().any(select_item_has_aggregate);
    if has_agg && select.having.is_none() {
        // Unfiltered + every projection a COUNT/MIN/MAX → footer-elidable.
        if select.selection.is_none()
            && select
                .projection
                .iter()
                .all(select_item_is_elidable_aggregate)
        {
            return OperationClass::MetadataElidable;
        }
        return OperationClass::ScalarAggregate;
    }
    OperationClass::Other
}

/// TD-ROUTE-1 eligibility signal (ADR-058: eligibility precedes selection):
/// does the plan anywhere contain a JOIN — top-level, inside a derived table /
/// nested join / CTE, or implied by a subquery PATH B lowers to a
/// semi/anti/left join? The Native arm cannot serve a join-bearing plan over
/// Parquet: Volcano *does* have hash/nested-loop join executors, but no
/// external-parquet scan is wired for it, and the vectorized
/// native-over-parquet path is single-scan-only — a flipped plan would be
/// served by the DataFusion floor while `finalize_route` stamps Native into
/// the io_trace (poisoning the cost model's EWMA cells), and `EXPLAIN ANALYZE`
/// would execute a diverging plan. [`query_operation_class`] cannot carry the
/// signal — a `JOIN … GROUP BY` classifies as `Grouped` (the FROM clause is
/// never inspected there) — hence a dedicated shape bit. Fail-closed: set-op /
/// non-`SELECT` bodies count as join-bearing.
/// TD-USUB-3: does the query reference a table-valued function anywhere?
///
/// **This is a security guard, not an optimization.** `collect_table_names` only
/// gathers `TableFactor::Table { args: None, .. }` — plain catalog tables — so a
/// UDTF (`vector_search(...)`, `graph_traverse(...)`, `timeseries_range(...)`,
/// `documents(...)`) never appears in the prepared `tables` map. A UDTF resolves
/// instead through its registered DataFusion table function, backed by
/// `vector_ops`/`graph_ops`, which do **not** apply the relational ABAC row filter.
///
/// The native table provider (TD-USUB-2) is safe for a governed subject precisely
/// because every row it registers came from `scan_table_relational`, which resolves
/// the row filter itself. That argument covers catalog tables only. A query that
/// also reaches a UDTF would mix governed rows with an ungoverned source, so under
/// ABAC such a query must keep declining rather than be admitted to the DataFusion
/// route.
///
/// Fail-closed by construction: anything that is not a plain
/// `TableFactor::Table { args: None }` — including set-ops and non-`SELECT` bodies,
/// via the wildcard arms — counts as carrying a table function.
/// Verify that every column referenced by a compiled ABAC `FilterExpression`
/// has a catalog [`ProximaType`] with exact, lossless Arrow/Parquet 3VL parity
/// against Volcano's `admits_with_security`.
///
/// Types such as `Json`/`Jsonb` (which encode as JSON-serialized UTF-8 strings in
/// Parquet but unwrap to structured `serde_json::Value` in Volcano), floats
/// (`NaN`/`±Inf` → JSON `Null` in Volcano vs IEEE `total_cmp` in Arrow),
/// temporal/binary/complex types, and case-only column mismatches return `false`
/// (fail closed → Volcano). Truly absent fields return `true` so synthetic
/// unsatisfiable sentinels remain lowerable.
#[cfg(all(feature = "datafusion-integration", any(feature = "abac-policy", test)))]
fn abac_filter_catalog_types_exact_parity(
    expr: &proximadb_filter_expression::FilterExpression,
    catalog_schema: &proximadb_catalog::CatalogTableSchema,
) -> bool {
    use proximadb_data_model::ProximaType;
    use proximadb_filter_expression::FilterExpression;

    match expr {
        FilterExpression::And(parts) | FilterExpression::Or(parts) => {
            !parts.is_empty()
                && parts
                    .iter()
                    .all(|p| abac_filter_catalog_types_exact_parity(p, catalog_schema))
        }
        FilterExpression::Not(inner) => {
            abac_filter_catalog_types_exact_parity(inner, catalog_schema)
        }
        FilterExpression::Comparison { field, .. } => {
            if let Some(col) = catalog_schema
                .columns
                .iter()
                .find(|c| !c.is_deleted && c.name == *field)
            {
                matches!(
                    col.data_type,
                    ProximaType::Boolean
                        | ProximaType::Int8
                        | ProximaType::Int16
                        | ProximaType::Int32
                        | ProximaType::Int64
                        | ProximaType::UInt8
                        | ProximaType::UInt16
                        | ProximaType::UInt32
                        | ProximaType::UInt64
                        | ProximaType::String
                        | ProximaType::Symbol
                )
            } else if catalog_schema
                .columns
                .iter()
                .any(|c| !c.is_deleted && c.name.eq_ignore_ascii_case(field))
            {
                // Case-only mismatch: fail closed to Volcano.
                false
            } else {
                // Truly absent column: handled identically as absent/UNKNOWN by lowering.
                true
            }
        }
    }
}

#[cfg_attr(not(feature = "datafusion-integration"), allow(dead_code))]
fn query_has_table_function(query: &SqlQuery) -> bool {
    use std::ops::ControlFlow;

    use sqlparser::ast::{Visit, Visitor};

    struct TableFunctionDetector;
    impl Visitor for TableFunctionDetector {
        type Break = ();

        fn pre_visit_query(&mut self, query: &SqlQuery) -> ControlFlow<()> {
            if !query.pipe_operators.is_empty() {
                return ControlFlow::Break(());
            }
            match query.body.as_ref() {
                SetExpr::Select(select) if select.into.is_none() => ControlFlow::Continue(()),
                SetExpr::Query(_) | SetExpr::Values(_) => ControlFlow::Continue(()),
                // Set operations and exotic bodies are not decomposed here; fail closed.
                _ => ControlFlow::Break(()),
            }
        }

        fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
            match factor {
                TableFactor::Table { args: None, .. }
                | TableFactor::Derived { .. }
                | TableFactor::NestedJoin { .. } => ControlFlow::Continue(()),
                // Any table-valued function (`Table { args: Some(_), .. }`) or
                // non-standard table factor anywhere in the AST (including scalar,
                // EXISTS, IN, HAVING, QUALIFY, JOIN ON, ORDER BY subqueries) fails closed.
                _ => ControlFlow::Break(()),
            }
        }
    }

    query.visit(&mut TableFunctionDetector).is_break()
}

/// The pinned external route admits set operators and subqueries only when all
/// their sources can be bound as catalog tables or scoped CTE references.
fn query_reads_only_bound_relations(query: &SqlQuery) -> bool {
    use std::ops::ControlFlow;

    use sqlparser::ast::{Visit, Visitor};

    struct BoundRelations;
    impl Visitor for BoundRelations {
        type Break = ();

        fn pre_visit_query(&mut self, query: &SqlQuery) -> ControlFlow<()> {
            if !query.pipe_operators.is_empty() {
                return ControlFlow::Break(());
            }
            let mut bodies = vec![query.body.as_ref()];
            while let Some(body) = bodies.pop() {
                match body {
                    SetExpr::Select(select) if select.into.is_none() => {}
                    SetExpr::Query(_) | SetExpr::Values(_) => {}
                    SetExpr::SetOperation { left, right, .. } => {
                        bodies.extend([left.as_ref(), right.as_ref()]);
                    }
                    _ => return ControlFlow::Break(()),
                }
            }
            ControlFlow::Continue(())
        }

        fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
            match factor {
                TableFactor::Table { args: None, .. }
                | TableFactor::Derived { .. }
                | TableFactor::NestedJoin { .. } => ControlFlow::Continue(()),
                _ => ControlFlow::Break(()),
            }
        }
    }

    query.visit(&mut BoundRelations).is_continue()
}

/// ADR-097 P3.2: does `query` read table functions the DataFusion floor
/// registers — and nothing else a table-less query could name? Unlike the
/// fail-closed [`query_has_table_function`] guard, this answers `true` only
/// for what it recognizes: every FROM item is one of the registered functions,
/// a CTE reference (the query names no catalog table), or a subquery / join of
/// those, and at least one function is read.
#[cfg_attr(not(feature = "datafusion-integration"), allow(dead_code))]
fn query_reads_only_table_functions(query: &SqlQuery) -> bool {
    fn factor(f: &TableFactor, found: &mut bool) -> bool {
        match f {
            TableFactor::Table {
                name,
                args: Some(_),
                ..
            } => {
                let registered = name.0.len() == 1
                    && REGISTERED_TABLE_FUNCTIONS
                        .iter()
                        .any(|r| name.to_string().eq_ignore_ascii_case(r));
                *found |= registered;
                registered
            }
            TableFactor::Table { args: None, .. } => true,
            TableFactor::Derived { subquery, .. } => query_reads(subquery, found),
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => twj(table_with_joins, found),
            _ => false,
        }
    }
    fn twj(t: &TableWithJoins, found: &mut bool) -> bool {
        factor(&t.relation, found) && t.joins.iter().all(|j| factor(&j.relation, found))
    }
    fn body(b: &SetExpr, found: &mut bool) -> bool {
        match b {
            SetExpr::Select(select) => select.from.iter().all(|t| twj(t, found)),
            SetExpr::Query(q) => query_reads(q, found),
            SetExpr::SetOperation { left, right, .. } => body(left, found) && body(right, found),
            _ => false,
        }
    }
    fn query_reads(q: &SqlQuery, found: &mut bool) -> bool {
        q.with
            .as_ref()
            .is_none_or(|w| w.cte_tables.iter().all(|c| query_reads(&c.query, found)))
            && body(&q.body, found)
    }
    let mut found = false;
    query_reads(query, &mut found) && found
}

fn query_join_bearing(query: &SqlQuery) -> bool {
    // Generic expression traversal covers scalar/IN/EXISTS subqueries in
    // projection, WHERE, HAVING, GROUP BY, ORDER BY, and other query clauses.
    // Each such subquery is hoisted or lowered to a join-shaped plan.
    if ast_has_subquery(query) {
        return true;
    }
    // A CTE can carry the join the outer body then scans.
    if let Some(with) = &query.with
        && with
            .cte_tables
            .iter()
            .any(|cte| query_join_bearing(&cte.query))
    {
        return true;
    }
    set_expr_join_bearing(query.body.as_ref())
}

fn ast_has_subquery<V: sqlparser::ast::Visit>(node: &V) -> bool {
    use std::ops::ControlFlow;

    matches!(
        sqlparser::ast::visit_expressions(node, |expr| {
            if matches!(
                expr,
                SqlExpr::InSubquery { .. } | SqlExpr::Exists { .. } | SqlExpr::Subquery(_)
            ) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }),
        ControlFlow::Break(())
    )
}

fn set_expr_join_bearing(body: &SetExpr) -> bool {
    match body {
        SetExpr::Query(q) => query_join_bearing(q),
        SetExpr::Select(select) => {
            // Top-level: multi-table FROM (comma join) or explicit JOINs.
            if select.from.len() > 1 || select.from.iter().any(|t| !t.joins.is_empty()) {
                return true;
            }
            // A single FROM factor can still hide a join: a derived table
            // (`FROM (SELECT … JOIN …) t`) or a nested join (`FROM (a JOIN b)`).
            if select
                .from
                .iter()
                .any(|t| table_factor_join_bearing(&t.relation))
            {
                return true;
            }
            // WHERE `IN`/`EXISTS` subqueries lower to Semi/Anti joins, and a
            // projection scalar subquery is hoisted into a LEFT JOIN (PATH B) —
            // join-bearing plans regardless of the FROM clause.
            select.selection.as_ref().is_some_and(where_has_subquery)
                || select.projection.iter().any(select_item_has_subquery)
        }
        // Set-ops / anything else: fail closed.
        _ => true,
    }
}

fn table_factor_join_bearing(relation: &TableFactor) -> bool {
    match relation {
        TableFactor::Derived { subquery, .. } => query_join_bearing(subquery),
        TableFactor::NestedJoin { .. } => true,
        _ => false,
    }
}

/// Does the predicate use a string-matching construct (`LIKE`/`ILIKE`/`SIMILAR TO`
/// or a `regexp_*` function)? Recursive over boolean structure.
fn expr_is_string_heavy(expr: &SqlExpr) -> bool {
    match expr {
        SqlExpr::Like { .. } | SqlExpr::ILike { .. } | SqlExpr::SimilarTo { .. } => true,
        SqlExpr::Function(f) => {
            let n = f.name.to_string().to_ascii_lowercase();
            matches!(
                n.rsplit('.').next().unwrap_or(&n),
                "regexp_replace" | "regexp_match" | "regexp_matches" | "regexp_like"
            )
        }
        SqlExpr::BinaryOp { left, right, .. } => {
            expr_is_string_heavy(left) || expr_is_string_heavy(right)
        }
        SqlExpr::UnaryOp { expr, .. } | SqlExpr::Nested(expr) | SqlExpr::Cast { expr, .. } => {
            expr_is_string_heavy(expr)
        }
        _ => false,
    }
}

/// Aggregate function names a FILTER clause may follow: PostgreSQL's general
/// and statistical aggregates, the engines' extras, and every aggregate in the
/// shared function registry. A name outside the set is refused with a FILTER;
/// an aggregate missing here is refused loudly, never answered unfiltered.
fn is_aggregate_function_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "count"
            | "sum"
            | "avg"
            | "min"
            | "max"
            | "array_agg"
            | "string_agg"
            | "bool_and"
            | "bool_or"
            | "every"
            | "bit_and"
            | "bit_or"
            | "bit_xor"
            | "json_agg"
            | "jsonb_agg"
            | "json_object_agg"
            | "jsonb_object_agg"
            | "range_agg"
            | "range_intersect_agg"
            | "xmlagg"
            | "any_value"
            | "stddev"
            | "stddev_pop"
            | "stddev_samp"
            | "variance"
            | "var_pop"
            | "var_samp"
            | "corr"
            | "covar_pop"
            | "covar_samp"
            | "regr_avgx"
            | "regr_avgy"
            | "regr_count"
            | "regr_intercept"
            | "regr_r2"
            | "regr_slope"
            | "regr_sxx"
            | "regr_sxy"
            | "regr_syy"
            | "mode"
            | "percentile_cont"
            | "percentile_disc"
            | "median"
            | "approx_distinct"
            | "approx_median"
            | "approx_percentile_cont"
    ) || builtins().lookup_aggregate(&lower).is_some()
}

/// PostgreSQL's 42809 for `f(x) FILTER (WHERE p)` where `f` is not an
/// aggregate, or `None`. Only statements that mention FILTER are parsed.
fn filter_on_non_aggregate_error(sql: &str) -> Option<String> {
    if !sql.to_ascii_lowercase().contains("filter") {
        return None;
    }
    let statements = Parser::parse_sql(&PostgreSqlDialect {}, sql)
        .or_else(|_| Parser::parse_sql(&GenericDialect {}, sql))
        .ok()?;
    let mut refused = None;
    let _ = sqlparser::ast::visit_expressions(&statements, |expr| {
        if let SqlExpr::Function(function) = expr
            && function.filter.is_some()
        {
            let name = match function.name.0.last() {
                Some(sqlparser::ast::ObjectNamePart::Identifier(id)) => id.value.clone(),
                _ => function.name.to_string(),
            };
            if !is_aggregate_function_name(&name) {
                refused = Some(coded_error(
                    "42809",
                    format!(
                        "FILTER specified, but {} is not an aggregate function",
                        name.to_ascii_lowercase()
                    ),
                ));
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    });
    refused
}

/// Is this projection item a `COUNT`/`MIN`/`MAX` aggregate (footer-elidable, unlike
/// `SUM`/`AVG` which need column data)?
fn select_item_is_elidable_aggregate(item: &SelectItem) -> bool {
    let expr = match item {
        SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
        _ => return false,
    };
    if let SqlExpr::Function(f) = expr {
        // A FILTER clause reads column data, so `count(*) FILTER (WHERE p)` is
        // not answerable from footer statistics.
        if f.filter.is_some() {
            return false;
        }
        let n = f.name.to_string().to_ascii_lowercase();
        matches!(n.rsplit('.').next().unwrap_or(&n), "count" | "min" | "max")
    } else {
        false
    }
}

/// A cheap, syntax-only cardinality hint from the parsed AST — the fallback
/// when the footer-warmed [`crate::query::route_cost_model::classify_table_shapes`]
/// stat is `Unknown` (native storage, or a cold Parquet table never yet scanned),
/// so the cost-model shape-class still discriminates instead of collapsing to
/// the coarse class. Returns [`CardinalityClass::Small`] only when the query
/// shape GUARANTEES a tiny result, else `Unknown` (never over-claims). Pure AST
/// walk — zero route-time I/O (co-design P5: I/O round-trips, not CPU, dominate;
/// the route path must not probe storage).
fn query_cardinality_hint(query: &SqlQuery) -> crate::query::compute_scheduler::CardinalityClass {
    use crate::query::compute_scheduler::CardinalityClass;
    // sqlparser 0.59 carries LIMIT on the Query as a `LimitClause` enum (standard
    // `LIMIT N [OFFSET]` vs MySQL `LIMIT offset, N`). A literal renders to a bare
    // number string; a placeholder / expression doesn't parse → stay Unknown
    // (never over-claim). Version-agnostic (no `Value::Number` probe).
    if let Some(rows) = query
        .limit_clause
        .as_ref()
        .and_then(limit_expr)
        .and_then(|e| e.to_string().parse::<u64>().ok())
    {
        return CardinalityClass::from_estimate(Some(rows));
    }
    cardinality_hint_body(&query.body)
}

/// The limit `Expr` from either `LimitClause` variant (`None` for `LIMIT ALL`).
fn limit_expr(clause: &sqlparser::ast::LimitClause) -> Option<&SqlExpr> {
    use sqlparser::ast::LimitClause;
    match clause {
        LimitClause::LimitOffset { limit, .. } => limit.as_ref(),
        LimitClause::OffsetCommaLimit { limit, .. } => Some(limit),
    }
}

fn cardinality_hint_body(body: &SetExpr) -> crate::query::compute_scheduler::CardinalityClass {
    use crate::query::compute_scheduler::CardinalityClass;
    match body {
        SetExpr::Select(select) => {
            // A scalar aggregate (aggregate projection, no GROUP BY / HAVING)
            // yields exactly one row.
            let has_agg = select.projection.iter().any(select_item_has_aggregate);
            let has_group_by = match &select.group_by {
                GroupByExpr::All(_) => true,
                GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
            };
            if has_agg && !has_group_by && select.having.is_none() {
                return CardinalityClass::Small;
            }
            CardinalityClass::Unknown
        }
        // A parenthesized subquery may carry its own LIMIT; a set-op branch's
        // LIMIT does not bound the whole result, so be conservative elsewhere.
        SetExpr::Query(q) => {
            if let Some(rows) = q
                .limit_clause
                .as_ref()
                .and_then(limit_expr)
                .and_then(|e| e.to_string().parse::<u64>().ok())
            {
                return CardinalityClass::from_estimate(Some(rows));
            }
            cardinality_hint_body(&q.body)
        }
        _ => CardinalityClass::Unknown,
    }
}

/// TD-EXEC-2 Slice 3: estimate the plan-geometry bands (depth × pipeline
/// breakers) from the AST — a pure syntax walk, zero route-time I/O (co-design
/// P5), computed BEFORE lowering because the route decision precedes the
/// physical plan. Key consistency is by construction: `finalize_route` stamps
/// the geometry-refined shape-class into the io_trace, so the consult key and
/// the EWMA fold key are the same string even when the estimate is imperfect.
/// The *measured* `plan_depth`/`plan_blocking` recorded per query by
/// `plan_instrumented` (TD-EXEC-2 Slice 1) sit beside the stamped class in the
/// ledger, exposing the prediction error for band refitting.
fn query_geometry_class(query: &SqlQuery) -> crate::query::compute_scheduler::GeometryClass {
    let (depth, blocking) = geometry_of_query(query);
    crate::query::compute_scheduler::GeometryClass::from_estimate(depth, blocking)
}

/// Estimated (longest root→leaf operator chain, pipeline-breaker count) for a
/// query. Mirrors what lowering emits: the body's plan plus `Sort` for ORDER BY
/// (a breaker, per `plan_geometry::OpKind::is_blocking`) and `Limit`.
fn geometry_of_query(query: &SqlQuery) -> (u32, u32) {
    let (mut depth, mut blocking) = geometry_of_body(&query.body);
    if query.order_by.is_some() {
        depth += 1; // Sort
        blocking += 1;
    }
    if query.limit_clause.is_some() {
        depth += 1; // Limit
    }
    (depth, blocking)
}

fn geometry_of_body(body: &SetExpr) -> (u32, u32) {
    match body {
        SetExpr::Select(select) => {
            // The deepest FROM chain feeds the plan's leaf slot; additional
            // comma-separated FROM items lower as cross joins above it.
            let mut depth = 1u32; // Scan/Values floor (also covers empty FROM)
            let mut blocking = 0u32;
            let mut first = true;
            for twj in &select.from {
                let (d, b) = geometry_of_table_with_joins(twj);
                blocking += b;
                if first {
                    depth = d;
                    first = false;
                } else {
                    depth = depth.max(d) + 1; // implicit cross join
                    blocking += 1;
                }
            }
            if select.selection.is_some() {
                depth += 1; // Filter
            }
            let has_group_by = match &select.group_by {
                GroupByExpr::All(_) => true,
                GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
            };
            let has_agg = select.projection.iter().any(select_item_has_aggregate);
            if has_group_by || has_agg {
                depth += 1; // Aggregate
                blocking += 1;
            }
            if select.having.is_some() {
                depth += 1; // post-aggregate Filter
            }
            // v2 (measured 2026-07-13): predicate/projection subqueries lower
            // to HOISTED join branches (semi/anti/left) — the deepest path may
            // run through the branch, and each hoist is a breaker. v1 ignored
            // them; TPC-H Q22 measured mxhi against an sxlo estimate.
            let mut subqueries: Vec<&SqlQuery> = Vec::new();
            if let Some(sel) = &select.selection {
                geometry_subqueries_of_expr(sel, &mut subqueries);
            }
            if let Some(having) = &select.having {
                geometry_subqueries_of_expr(having, &mut subqueries);
            }
            for item in &select.projection {
                if let SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } = item
                {
                    geometry_subqueries_of_expr(e, &mut subqueries);
                }
            }
            for sub in subqueries {
                let (sd, sb) = geometry_of_query(sub);
                depth = depth.max(sd) + 1; // hoisted Join above the deeper side
                blocking += sb + 1; // branch breakers + the join itself
            }
            // v2: a window function lowers to a Window node plus the sort it
            // implies — two extra levels (measured: win_rank/win_running
            // banded mxhi against an sxhi estimate; depth-only divergence, so
            // no breaker is added — mirrors `measure_logical_geometry`, which
            // labels window without counting it as blocking).
            if select.projection.iter().any(select_item_has_window) {
                depth += 2;
            }
            depth += 1; // Project
            if select.distinct.is_some() {
                depth += 1; // Distinct
            }
            (depth, blocking)
        }
        SetExpr::Query(q) => geometry_of_query(q),
        SetExpr::SetOperation {
            op, left, right, ..
        } => {
            let (dl, bl) = geometry_of_body(left);
            let (dr, br) = geometry_of_body(right);
            match op {
                // UNION streams through a concat node.
                SetOperator::Union => (dl.max(dr) + 1, bl + br),
                // v2: EXCEPT/INTERSECT lower to distinct-aggregates on BOTH
                // sides under an anti/semi join plus alias/projection wrappers
                // — not a single set node (measured: both banded mxhi against
                // an sxlo estimate; the DF lowering adds ~5 levels and 3
                // breakers: two side aggregates + the join).
                _ => (dl.max(dr) + 5, bl + br + 3),
            }
        }
        _ => (1, 0),
    }
}

/// One FROM item: the join chain lowers left-deep, so each JOIN adds one level
/// above its deeper input and counts as one pipeline breaker.
fn geometry_of_table_with_joins(twj: &TableWithJoins) -> (u32, u32) {
    let (mut depth, mut blocking) = geometry_of_table_factor(&twj.relation);
    for join in &twj.joins {
        let (d, b) = geometry_of_table_factor(&join.relation);
        depth = depth.max(d) + 1; // Join node above the deeper side
        blocking += b + 1; // the Join itself is a breaker
    }
    (depth, blocking)
}

fn geometry_of_table_factor(tf: &TableFactor) -> (u32, u32) {
    match tf {
        TableFactor::Derived { subquery, .. } => geometry_of_query(subquery),
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => geometry_of_table_with_joins(table_with_joins),
        _ => (1, 0), // named table → Scan leaf
    }
}

/// Collect the subqueries in an expression tree (scalar `(SELECT …)`,
/// `EXISTS`, `IN (SELECT …)`) — the shapes lowering hoists into join
/// branches. Traversal mirrors [`where_has_subquery`].
fn geometry_subqueries_of_expr<'a>(expr: &'a SqlExpr, out: &mut Vec<&'a SqlQuery>) {
    match expr {
        SqlExpr::Subquery(q) => out.push(q),
        SqlExpr::Exists { subquery, .. } => out.push(subquery),
        SqlExpr::InSubquery { subquery, .. } => out.push(subquery),
        SqlExpr::BinaryOp { left, right, .. } => {
            geometry_subqueries_of_expr(left, out);
            geometry_subqueries_of_expr(right, out);
        }
        SqlExpr::UnaryOp { expr, .. } | SqlExpr::Nested(expr) | SqlExpr::Cast { expr, .. } => {
            geometry_subqueries_of_expr(expr, out)
        }
        _ => {}
    }
}

/// True if a projection item applies a window function (`… OVER (…)`) at any
/// depth — `coalesce(lag(x) OVER (…), 0)` and `CASE WHEN rank() OVER (…) …`
/// count as much as a bare `lag(x) OVER (…)`.
fn select_item_has_window(item: &SelectItem) -> bool {
    first_window_function(item).is_some()
}

/// Name of the first window function (`… OVER (…)`) anywhere in `node`.
fn first_window_function<V: sqlparser::ast::Visit>(node: &V) -> Option<String> {
    use std::ops::ControlFlow;
    match sqlparser::ast::visit_expressions(node, |expr| match expr {
        SqlExpr::Function(f) if f.over.is_some() => ControlFlow::Break(f.name.to_string()),
        _ => ControlFlow::Continue(()),
    }) {
        ControlFlow::Break(name) => Some(name),
        ControlFlow::Continue(()) => None,
    }
}

/// TD-USUB-2: name of the first window function anywhere in the query — the
/// projection at any depth, ORDER BY, derived tables, CTEs and set operations.
/// The relational frontend declines every `OVER (…)` (TD-187), so such a query
/// is served correctly only by a DataFusion route; the legacy single-table path
/// would drop the window and return a silently wrong answer.
fn query_window_function_name(query: &SqlQuery) -> Option<String> {
    first_window_function(query)
}

/// TD-USUB-2: the pgwire decline for a windowed query no DataFusion route
/// serves. `MATERIALIZE` is offered only where it would help: the Parquet route
/// is closed to ABAC-governed sessions and to tables in the vector store.
fn window_decline(query: &SqlQuery, parquet_route_closed: bool) -> Option<String> {
    let name = query_window_function_name(query)?;
    let materialize = if parquet_route_closed {
        ""
    } else {
        " or ALTER TABLE ... MATERIALIZE"
    };
    Some(format!(
        "0A000: window function {name} OVER (...) is not supported on this table without \
         a DataFusion route; enable the native table provider \
         (PROXIMADB_NATIVE_TABLE_PROVIDER=1){materialize} so DataFusion serves it (TD-USUB-2)"
    ))
}

/// TD-USUB-2: the decline for a windowed query naming a relation that does not
/// resolve as a relational table — carrying the resolution error, since the
/// remedy is the name or the object, not a gate.
fn unresolved_window_decline(
    query: &SqlQuery,
    relation: &str,
    error: &anyhow::Error,
) -> Option<String> {
    let name = query_window_function_name(query)?;
    Some(format!(
        "0A000: window function {name} OVER (...) needs a relational table, and `{relation}` \
         did not resolve as one: {error} (TD-USUB-2)"
    ))
}

/// `pg_catalog.*` / `information_schema.*` — served by pgwire's introspection
/// stubs, never by the relational pipeline.
fn is_system_catalog_relation(relation: &str) -> bool {
    let lower = relation.trim().to_ascii_lowercase();
    lower.starts_with("pg_catalog.") || lower.starts_with("information_schema.")
}

fn set_expr_engages(body: &SetExpr) -> bool {
    match body {
        SetExpr::SetOperation { .. } => true,
        SetExpr::Query(q) => set_expr_engages(&q.body),
        SetExpr::Select(select) => {
            let has_join =
                select.from.len() > 1 || select.from.iter().any(|twj| !twj.joins.is_empty());
            let has_group_by = match &select.group_by {
                GroupByExpr::All(_) => true,
                GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
            };
            let has_aggregate = select.projection.iter().any(select_item_has_aggregate);
            // A WHERE subquery (IN/EXISTS) lowers to a Semi/Anti join — a shape the
            // legacy single-table path can't serve — so engage PATH B. If it turns out
            // unliftable (correlated/NOT IN), lowering declines and the caller falls
            // through to legacy anyway, so engaging on ANY subquery is safe.
            let has_where_subquery = select.selection.as_ref().is_some_and(where_has_subquery);
            // A scalar subquery in the projection list (e.g.
            // `SELECT a, (SELECT max(x) FROM t)`) is hoisted by PATH B into a LEFT
            // JOIN; the legacy single-table path can't serve it. Same safety as the
            // WHERE case — an unliftable shape declines back to legacy.
            let has_projection_subquery = select.projection.iter().any(select_item_has_subquery);
            // A derived table (subquery in FROM, e.g. `FROM (SELECT … row_number()
            // OVER …) t WHERE rn = 1`, the TSBS last-point shape) is not something
            // the legacy single-table path can serve — engage the relational/OLAP
            // route so it reaches DataFusion.
            let has_derived = select.from.iter().any(table_with_joins_has_derived);
            // TD-183: a JSON-path extraction (`->`/`->>`/`json_extract_path_text`,
            // lowered to `JSON_EXTRACT[_TEXT]` calls by the translator) in a plain
            // projection or WHERE must engage the relational/OLAP route. Otherwise the
            // non-engaging SELECT falls through to store-type dispatch, is misread as a
            // *document* query because the SQL text contains `JSON_EXTRACT`, and is
            // served by the document handler against an empty collection → 0 rows.
            // Aggregated forms (e.g. d09 GROUP BY) already engage via `has_group_by`.
            let has_json_extract = select.projection.iter().any(select_item_has_json_extract)
                || select.selection.as_ref().is_some_and(expr_has_json_extract);
            // TD-XMODAL-4 S1: a table-valued function in FROM (a `TableFactor::Table`
            // carrying `args`, e.g. `vector_search('c','[..]',k)` / `timeseries_range`
            // / `graph_traverse`) is a DataFusion UDTF — the legacy single-table path
            // can't serve it, so engage the relational/OLAP route to reach DataFusion
            // where the UDTFs are registered. This is what makes a STANDALONE
            // `SELECT * FROM vector_search(...)` resolve over pgwire (before, only a
            // JOIN engaged). Default-safe: a plain table has `args: None`.
            let has_table_function = select
                .from
                .iter()
                .any(|twj| matches!(&twj.relation, TableFactor::Table { args: Some(_), .. }));
            // TD-187: a bare window function (`LAG`/`LEAD`/`ROW_NUMBER`/`RANK`/etc.)
            // in the projection, with no GROUP BY/derived-table/aggregate-named
            // wrapper to accidentally trip one of the checks above, previously fell
            // through to the legacy single-table path. Engage the relational/OLAP route
            // so a windowed projection can reach DataFusion's window executor.
            let has_window = select.projection.iter().any(select_item_has_window);
            // TD-USUB-2: PostgreSQL `SELECT DISTINCT ON (...)` is beyond the legacy
            // single-table path (`legacy_select` declines it with 0A000). Engage
            // the relational/OLAP route so materialized tables and native tables
            // with `PROXIMADB_NATIVE_TABLE_PROVIDER=1` reach the DataFusion floor;
            // native tables with the gate OFF decline in lowering and keep the
            // same 0A000 decline.
            let has_distinct_on = matches!(select.distinct, Some(sqlparser::ast::Distinct::On(_)));
            has_join
                || has_group_by
                || select.having.is_some()
                || has_aggregate
                || has_where_subquery
                || has_projection_subquery
                || has_derived
                || has_json_extract
                || has_table_function
                || has_window
                || has_distinct_on
        }
        _ => false,
    }
}

/// True if a projected item applies a JSON-path extraction function. Mirrors
/// [`select_item_has_aggregate`]; used by the engagement gate (TD-183).
fn select_item_has_json_extract(item: &SelectItem) -> bool {
    match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
            expr_has_json_extract(expr)
        }
        _ => false,
    }
}

/// True if `expr` contains a `JSON_EXTRACT` / `JSON_EXTRACT_TEXT` /
/// `json_extract_path_text` call anywhere in its tree. The extraction is always the
/// outermost function or is wrapped in Cast/Nested/Unary/Binary (e.g.
/// `(JSON_EXTRACT_TEXT(doc,'price'))::int > 8`), so walking those node kinds — the
/// same set [`expr_has_aggregate`] walks — is sufficient.
fn expr_has_json_extract(expr: &SqlExpr) -> bool {
    match expr {
        SqlExpr::Function(f) => {
            let name = f.name.to_string().to_ascii_lowercase();
            matches!(
                name.rsplit('.').next().unwrap_or(&name),
                "json_extract" | "json_extract_text" | "json_extract_path_text"
            )
        }
        SqlExpr::Nested(inner) => expr_has_json_extract(inner),
        SqlExpr::UnaryOp { expr, .. } => expr_has_json_extract(expr),
        SqlExpr::BinaryOp { left, right, .. } => {
            expr_has_json_extract(left) || expr_has_json_extract(right)
        }
        SqlExpr::Cast { expr, .. } => expr_has_json_extract(expr),
        _ => false,
    }
}

/// True if a WHERE expression contains a subquery (`IN (…)`, `EXISTS`, or a scalar
/// subquery) anywhere in its tree — used by the engagement gate to route subquery
/// predicates onto the relational (Semi/Anti) path.
fn where_has_subquery(expr: &SqlExpr) -> bool {
    match expr {
        SqlExpr::InSubquery { .. } | SqlExpr::Exists { .. } | SqlExpr::Subquery(_) => true,
        SqlExpr::BinaryOp { left, right, .. } => {
            where_has_subquery(left) || where_has_subquery(right)
        }
        SqlExpr::UnaryOp { expr, .. } | SqlExpr::Nested(expr) => where_has_subquery(expr),
        _ => false,
    }
}

/// True if a projection item's expression contains a subquery (scalar `(SELECT …)`,
/// `EXISTS`, or `IN (SELECT …)`) anywhere in its tree — routes a SELECT whose output
/// list carries a subquery onto PATH B, which hoists it into a join. Reuses the
/// general subquery-detection of [`where_has_subquery`].
fn select_item_has_subquery(item: &SelectItem) -> bool {
    match item {
        SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
            where_has_subquery(e)
        }
        _ => false,
    }
}

fn select_item_has_aggregate(item: &SelectItem) -> bool {
    match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
            expr_has_aggregate(expr)
        }
        _ => false,
    }
}

fn expr_has_aggregate(expr: &SqlExpr) -> bool {
    match expr {
        SqlExpr::Function(f) => {
            let name = f.name.to_string().to_ascii_lowercase();
            matches!(
                name.rsplit('.').next().unwrap_or(&name),
                "count"
                    | "sum"
                    | "avg"
                    | "min"
                    | "max"
                    | "stddev"
                    | "stddev_pop"
                    | "stddev_samp"
                    | "variance"
                    | "var_pop"
                    | "var_samp"
            )
        }
        SqlExpr::Nested(inner) => expr_has_aggregate(inner),
        SqlExpr::UnaryOp { expr, .. } => expr_has_aggregate(expr),
        SqlExpr::BinaryOp { left, right, .. } => {
            expr_has_aggregate(left) || expr_has_aggregate(right)
        }
        SqlExpr::Cast { expr, .. } => expr_has_aggregate(expr),
        _ => false,
    }
}

/// Collect every catalog table referenced by `query`, returning the set of
/// CTE-local names declared by any (possibly nested) `WITH` clause.
///
/// TD-185a: base tables inside CTE bodies must resolve into the snapshot
/// (the executor/DATAFusion floor needs their schemas), while a FROM
/// reference to a CTE name must NOT be resolved as a catalog table — before
/// this, the CTE name was collected as a table, schema resolution failed,
/// and the whole WITH query silently bounced to the legacy single-table
/// path (the recursive-CTE empty-result bug).
fn collect_table_names(query: &SqlQuery, out: &mut Vec<String>) {
    crate::core::utils::collect_query_relations(query, out);
}

/// True if the FROM item (or any of its joins) is a derived table — a subquery in
/// FROM. Such a shape must engage the relational/OLAP route (the legacy single-table
/// path can't serve it).
fn table_with_joins_has_derived(twj: &TableWithJoins) -> bool {
    matches!(twj.relation, TableFactor::Derived { .. })
        || twj
            .joins
            .iter()
            .any(|j| matches!(j.relation, TableFactor::Derived { .. }))
}

// =========================================================================
// PgType / text encoding helpers
// =========================================================================

/// Map a [`ProximaType`] to the closest [`PgType`] for
/// `RowDescription` emission. Unknowns map to `Text` so clients
/// can still display values.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_on_a_non_aggregate_function_is_refused_with_42809() {
        for (sql, name) in [
            ("SELECT abs(grp) FILTER (WHERE grp > 15) FROM t", "abs"),
            (
                "SELECT grp, count(*) FROM t GROUP BY grp HAVING ABS(grp) FILTER (WHERE false) > 0",
                "abs",
            ),
            (
                "SELECT count(*) FROM t WHERE abs(grp) FILTER (WHERE false) > 15",
                "abs",
            ),
            (
                "SELECT * FROM (SELECT upper(n) FILTER (WHERE true) AS u FROM t) s",
                "upper",
            ),
        ] {
            assert_eq!(
                filter_on_non_aggregate_error(sql),
                Some(format!(
                    "42809: FILTER specified, but {name} is not an aggregate function"
                )),
                "`{sql}`"
            );
        }
        // Aggregates (built-in, PostgreSQL-only, registry) take a FILTER; a
        // statement without FILTER is not parsed at all.
        for sql in [
            "SELECT count(*) FILTER (WHERE flag), SUM(big) FILTER (WHERE flag) FROM t",
            "SELECT bool_or(flag) FILTER (WHERE grp = 30) FROM t",
            "SELECT product(big) FILTER (WHERE flag) FROM t",
            "SELECT abs(grp) FROM t",
            "SELECT filter_col FROM t",
        ] {
            assert_eq!(filter_on_non_aggregate_error(sql), None, "`{sql}`");
        }
    }

    #[test]
    fn a_filtered_count_is_not_footer_elidable() {
        let item = |sql: &str| {
            let statements = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
            let [Statement::Query(query)] = statements.as_slice() else {
                panic!("one query");
            };
            let SetExpr::Select(select) = query.body.as_ref() else {
                panic!("select");
            };
            select.projection[0].clone()
        };
        assert!(select_item_is_elidable_aggregate(&item(
            "SELECT count(*) FROM t"
        )));
        assert!(!select_item_is_elidable_aggregate(&item(
            "SELECT count(*) FILTER (WHERE flag) FROM t"
        )));
        assert!(!select_item_is_elidable_aggregate(&item(
            "SELECT max(v) FILTER (WHERE flag) FROM t"
        )));
    }

    #[test]
    fn statement_local_casts_only_refine_text_at_their_own_positions() {
        let schema = RelationalSchema::new(vec![
            ColumnInfo::new("varchar", ProximaType::String, true),
            ColumnInfo::new("a", ProximaType::String, true),
            ColumnInfo::new("b", ProximaType::Int32, true),
        ]);
        let oids = |shape: WireProjection| {
            shape
                .fields(&schema)
                .iter()
                .map(|field| field.type_oid)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            oids(WireProjection(vec![false, true, true])),
            [25, 1043, 23]
        );
        assert_eq!(oids(WireProjection::default()), [25, 25, 23]);
    }

    #[test]
    fn pgvector_operator_lowers_to_typed_vector_plan() {
        let plan = lower_pgvector_select(
            "SELECT id, payload FROM public.memories \
             WHERE payload->>'type' = 'fact' AND priority >= 3 \
             ORDER BY embedding <-> '[0.1, -0.2, 0.3]'::vector LIMIT 7",
        )
        .expect("vector SQL must parse")
        .expect("vector operator must engage");

        assert_eq!(plan.search.collection, "public.memories");
        assert_eq!(plan.search.vector_column.as_deref(), Some("embedding"));
        assert_eq!(plan.search.query_vector, vec![0.1, -0.2, 0.3]);
        assert_eq!(plan.search.top_k, 7);
        assert_eq!(
            plan.search.metric,
            proximadb_distance_types::DistanceMetric::L2
        );
        assert_eq!(
            plan.output,
            vec![
                PgVectorOutputColumn::Id("id".to_string()),
                PgVectorOutputColumn::Metadata {
                    source: "payload".to_string(),
                    output: "payload".to_string(),
                },
            ]
        );
        assert_eq!(
            plan.search.filter,
            Some(proximadb_filter_expression::FilterExpression::And(vec![
                proximadb_filter_expression::FilterExpression::Comparison {
                    field: "payload.type".to_string(),
                    operator: proximadb_filter_expression::ComparisonOperator::Equals,
                    value: serde_json::json!("fact"),
                },
                proximadb_filter_expression::FilterExpression::Comparison {
                    field: "priority".to_string(),
                    operator: proximadb_filter_expression::ComparisonOperator::GreaterThanOrEqual,
                    value: serde_json::json!(3),
                },
            ]))
        );
    }

    #[test]
    fn pgvector_operator_detection_uses_the_ast_not_literal_or_comment_text() {
        for sql in [
            "SELECT '<->' AS operator_name",
            "SELECT 1 /* <=> is documentation, not an expression */",
            "SELECT '<#>' AS operator_name ORDER BY operator_name",
        ] {
            assert_eq!(
                lower_pgvector_select(sql),
                Ok(None),
                "non-operator SQL must stay on the relational path: {sql}"
            );
            assert!(
                matches!(describe_pgvector_select(sql), Ok(None)),
                "describe must make the same AST-based routing decision: {sql}"
            );
        }
    }

    #[test]
    fn pgvector_filter_accepts_translator_normalized_json_path_ast() {
        let plan = lower_pgvector_select(
            "SELECT id FROM memories \
             WHERE JSON_EXTRACT_TEXT(payload, 'type') = 'fact' \
             ORDER BY embedding <-> '[0.1, 0.2]'::vector LIMIT 5",
        )
        .expect("normalized vector SQL must parse")
        .expect("vector operator must engage");

        assert_eq!(
            plan.search.filter,
            Some(proximadb_filter_expression::FilterExpression::Comparison {
                field: "payload.type".to_string(),
                operator: proximadb_filter_expression::ComparisonOperator::Equals,
                value: serde_json::json!("fact"),
            })
        );
    }

    #[test]
    fn pgvector_operator_preserves_each_metric() {
        for (operator, expected) in [
            ("<->", proximadb_distance_types::DistanceMetric::L2),
            ("<=>", proximadb_distance_types::DistanceMetric::Cosine),
            (
                "<#>",
                proximadb_distance_types::DistanceMetric::InnerProduct,
            ),
        ] {
            let sql = format!(
                "SELECT id FROM docs ORDER BY embedding {operator} '[1,2]'::vector LIMIT 2"
            );
            let plan = lower_pgvector_select(&sql)
                .expect("vector SQL must parse")
                .expect("vector operator must engage");
            assert_eq!(plan.search.metric, expected, "operator {operator}");
        }
    }

    #[test]
    fn pgvector_distance_uses_metric_tagged_distance_not_normalized_score() {
        let record = proximadb_search_types::results::OptimizedSearchRecord {
            id: "doc-1".to_string(),
            score: 0.9,
            semantic_similarity: Some(proximadb_distance_kernel::SimilarityResult::new(
                6.0,
                proximadb_distance_kernel::DistanceMetric::DotProduct,
            )),
            ..Default::default()
        };

        assert_eq!(
            pgvector_distance(
                &record,
                proximadb_distance_types::DistanceMetric::InnerProduct
            ),
            Ok(-6.0),
            "<#> exposes negative inner product, not normalized similarity"
        );
        assert!(
            pgvector_distance(&record, proximadb_distance_types::DistanceMetric::L2).is_err(),
            "a distance computed under another metric must fail closed"
        );
    }

    #[test]
    fn pgvector_projection_is_sql_shaped_and_rejects_metric_drift() {
        let plan = lower_pgvector_select(
            "SELECT id, embedding <=> '[1,2]'::vector AS cosine_distance, payload \
             FROM docs ORDER BY embedding <=> '[1,2]'::vector LIMIT 2",
        )
        .expect("vector SQL must parse")
        .expect("vector operator must engage");
        assert_eq!(
            plan.output,
            vec![
                PgVectorOutputColumn::Id("id".to_string()),
                PgVectorOutputColumn::Distance("cosine_distance".to_string()),
                PgVectorOutputColumn::Metadata {
                    source: "payload".to_string(),
                    output: "payload".to_string(),
                },
            ]
        );

        let error = lower_pgvector_select(
            "SELECT embedding <#> '[1,2]'::vector AS wrong FROM docs \
             ORDER BY embedding <=> '[1,2]'::vector LIMIT 2",
        )
        .expect_err("projection and ordering metrics must agree");
        assert!(error.contains("must use the ORDER BY metric"), "{error}");
    }

    #[test]
    fn pgvector_ordering_by_alias_or_position_is_the_operator_form() {
        let select = "SELECT id, embedding <-> '[1,0]'::vector AS distance FROM docs";
        let operator = format!("{select} ORDER BY embedding <-> '[1,0]' LIMIT 3");
        let expected = lower_pgvector_select(&operator)
            .expect("vector SQL must parse")
            .expect("vector operator must engage");
        assert_eq!(expected.search.query_vector, vec![1.0, 0.0]);
        for order in ["distance", "Distance", "\"distance\"", "2", "distance ASC"] {
            let sql = format!("{select} ORDER BY {order} LIMIT 3");
            assert_eq!(
                lower_pgvector_select(&sql),
                Ok(Some(expected.clone())),
                "{sql}"
            );
            assert_eq!(
                describe_pgvector_select(&sql).map(|fields| fields.map(|fields| fields.len())),
                Ok(Some(2)),
                "describe must make the same routing decision: {sql}"
            );
        }
        // Not the distance: another output, a quoted name that differs in case,
        // a position outside the list, a qualified name (a column, never an alias).
        for order in ["id", "1", "\"Distance\"", "3", "0", "docs.distance"] {
            let sql = format!("{select} ORDER BY {order} LIMIT 3");
            assert_eq!(lower_pgvector_select(&sql), Ok(None), "{sql}");
        }
        for order in ["distance DESC", "distance, id", "distance NULLS FIRST"] {
            let sql = format!("{select} ORDER BY {order} LIMIT 3");
            assert!(lower_pgvector_select(&sql).is_err(), "{sql}");
        }
        // The other two metrics, by alias.
        for (operator, metric) in [
            ("<=>", proximadb_distance_types::DistanceMetric::Cosine),
            (
                "<#>",
                proximadb_distance_types::DistanceMetric::InnerProduct,
            ),
        ] {
            let sql =
                format!("SELECT embedding {operator} '[1,0]' AS d FROM docs ORDER BY d LIMIT 3");
            let plan = lower_pgvector_select(&sql)
                .expect("parses")
                .expect("engages");
            assert_eq!(plan.search.metric, metric, "{sql}");
        }
    }

    #[test]
    fn pgvector_projected_distance_must_be_the_ordered_one() {
        for projected in ["embedding <-> '[0,1]'", "other <-> '[1,0]'"] {
            let sql = format!(
                "SELECT id, {projected} AS d FROM docs ORDER BY embedding <-> '[1,0]' LIMIT 3"
            );
            let error = lower_pgvector_select(&sql).expect_err("another distance");
            assert!(error.contains("the same column"), "{error}");
        }
        // The same vector written differently is the same distance, and an
        // unbound parameter is the same operand as itself.
        let spaced =
            "SELECT embedding <-> '[1, 0]' AS d FROM docs ORDER BY embedding <-> '[1,0]' LIMIT 3";
        assert!(matches!(lower_pgvector_select(spaced), Ok(Some(_))));
        let bound = "SELECT embedding <-> $1 AS d FROM docs ORDER BY d LIMIT 3";
        assert!(matches!(describe_pgvector_select(bound), Ok(Some(_))));
        // A column is the same however it is qualified or cased.
        for column in ["Embedding", "docs.embedding"] {
            let sql = format!(
                "SELECT {column} <-> '[1,0]' AS d FROM docs ORDER BY embedding <-> '[1,0]' LIMIT 3"
            );
            assert!(matches!(lower_pgvector_select(&sql), Ok(Some(_))), "{sql}");
        }
    }

    /// A driver that numbers each use of a vector separately sends `$1` and
    /// `$2`: they are compared when they have values, not when described.
    #[test]
    fn pgvector_operands_without_values_are_compared_when_the_statement_runs() {
        let sql = "SELECT embedding <-> $1 AS d FROM docs ORDER BY embedding <-> $2 LIMIT 3";
        assert!(matches!(describe_pgvector_select(sql), Ok(Some(_))));
        let bound = |projected: &str, ordered: &str| {
            lower_pgvector_select(&sql.replace("$1", projected).replace("$2", ordered))
        };
        assert!(matches!(bound("'[1,0]'", "'[1,0]'"), Ok(Some(_))));
        assert!(bound("'[0,1]'", "'[1,0]'").is_err());
        assert!(bound("$1", "'[1,0]'").is_err(), "no value when it runs");
        // The column is known before Bind.
        let other = "SELECT other <-> $1 AS d FROM docs ORDER BY embedding <-> $2 LIMIT 3";
        assert!(describe_pgvector_select(other).is_err());
    }

    /// The search would drop these clauses and answer another question.
    #[test]
    fn pgvector_search_refuses_the_clauses_it_would_drop() {
        let distance = "embedding <-> '[1,0]'";
        // {d}: the projection; {o}: the ordering, by name or by operator.
        for (clause, shape) in [
            (
                "does not support WITH",
                "WITH docs AS (SELECT * FROM docs WHERE id = 'a') \
                 SELECT {d} FROM docs ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support FETCH",
                "SELECT {d} FROM docs ORDER BY {o} FETCH FIRST 3 ROWS ONLY",
            ),
            (
                "does not support FOR UPDATE",
                "SELECT {d} FROM docs ORDER BY {o} LIMIT 3 FOR UPDATE",
            ),
            (
                "does not support DISTINCT",
                "SELECT DISTINCT {d} FROM docs ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support INTO",
                "SELECT {d} INTO nearest FROM docs ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support TABLESAMPLE",
                "SELECT {d} FROM docs TABLESAMPLE BERNOULLI (1) ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support column names in the table alias",
                "SELECT {d} FROM docs AS t(id, embedding) ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support GROUP BY",
                "SELECT {d} FROM docs GROUP BY id ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support HAVING",
                "SELECT {d} FROM docs HAVING true ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support WINDOW",
                "SELECT {d} FROM docs WINDOW w AS (ORDER BY id) ORDER BY {o} LIMIT 3",
            ),
            (
                "does not support NULLS FIRST",
                "SELECT {d} FROM docs ORDER BY {o} NULLS FIRST LIMIT 3",
            ),
            ("requires a LIMIT", "SELECT {d} FROM docs ORDER BY {o}"),
            (
                "requires a LIMIT",
                "SELECT {d} FROM docs ORDER BY {o} LIMIT ALL",
            ),
            (
                "without OFFSET",
                "SELECT {d} FROM docs ORDER BY {o} LIMIT 3 OFFSET 1",
            ),
        ] {
            for order in ["d", distance] {
                let sql = shape
                    .replace("{d}", &format!("{distance} AS d"))
                    .replace("{o}", order);
                for error in [
                    lower_pgvector_select(&sql).expect_err(&sql),
                    describe_pgvector_select(&sql).expect_err(&sql),
                ] {
                    assert!(
                        error.starts_with("0A000: ") && error.contains(clause),
                        "{sql}: {error}"
                    );
                }
                assert!(is_pgvector_knn_select(&sql), "{sql}");
            }
        }
    }

    #[test]
    fn pgvector_ordering_reads_names_and_casts_as_postgresql_does() {
        // Two outputs of one name, one of them the distance.
        for projection in [
            "embedding <-> '[1,0]' AS d, id AS d",
            "id AS d, embedding <-> '[1,0]' AS d",
        ] {
            let sql = format!("SELECT {projection} FROM docs ORDER BY d LIMIT 3");
            let error = lower_pgvector_select(&sql).expect_err(&sql);
            assert!(
                error.starts_with("42702: ") && error.contains("ambiguous"),
                "{sql}: {error}"
            );
        }
        let implicit = "SELECT id, embedding <-> '[1,0]' AS id FROM docs ORDER BY id LIMIT 3";
        assert!(lower_pgvector_select(implicit).is_err());
        // A floating-point cast keeps the order; text sorts differently.
        let cast = |ty: &str| {
            lower_pgvector_select(&format!(
                "SELECT (embedding <-> '[1,0]')::{ty} AS d FROM docs ORDER BY d LIMIT 3"
            ))
        };
        for ty in ["float8", "float4", "real", "double precision", "float"] {
            assert!(matches!(cast(ty), Ok(Some(_))), "{ty}");
        }
        for ty in ["text", "int"] {
            assert_eq!(cast(ty), Ok(None), "{ty}");
        }
    }

    #[test]
    fn pgvector_projection_alias_does_not_replace_its_catalog_source() {
        let plan = lower_pgvector_select(
            "SELECT payload AS body FROM docs \
             ORDER BY embedding <-> '[1,2]'::vector LIMIT 2",
        )
        .expect("vector SQL must parse")
        .expect("vector operator must engage");

        assert_eq!(
            plan.output,
            vec![PgVectorOutputColumn::Metadata {
                source: "payload".to_string(),
                output: "body".to_string(),
            }]
        );
    }

    #[test]
    fn pgvector_operator_rejects_predicates_it_cannot_push_down() {
        let error = lower_pgvector_select(
            "SELECT id FROM docs WHERE lower(category) = 'fact' \
             ORDER BY embedding <-> '[1,2]'::vector LIMIT 2",
        )
        .expect_err("unsupported filter must not widen to an unfiltered search");

        assert!(
            error.contains("unsupported vector-search filter"),
            "{error}"
        );
    }

    #[test]
    fn pgvector_limit_cannot_wrap_the_canonical_top_k() {
        let error = lower_pgvector_select(
            "SELECT id FROM docs ORDER BY embedding <-> '[1,2]'::vector LIMIT 4294967296",
        )
        .expect_err("LIMIT must not truncate while lowering into the canonical u32 top_k");
        assert!(error.contains("u32 result cardinality"), "{error}");
    }

    #[test]
    fn pgvector_query_vector_rejects_non_finite_components() {
        let error = lower_pgvector_select(
            "SELECT id FROM docs ORDER BY embedding <-> '[NaN,2]'::vector LIMIT 2",
        )
        .expect_err("non-finite components must not enter distance or heap ordering");
        assert!(error.contains("must be finite"), "{error}");
    }

    fn gate(sql: &str) -> bool {
        let statements = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
        match statements.as_slice() {
            [Statement::Query(query)] => query_engages_relational_engine(query),
            _ => panic!("expected a single SELECT statement"),
        }
    }

    /// TD-XMODAL-4 S1: a STANDALONE table-valued function in FROM (a DataFusion
    /// UDTF like `vector_search`/`timeseries_range`/`graph_traverse`) must engage the
    /// relational route so it reaches DataFusion where the UDTF is registered — this
    /// is what makes `SELECT * FROM vector_search(...)` resolve over pgwire (before,
    /// only a JOIN engaged; a lone UDTF FROM fell through to the legacy path).
    #[test]
    fn standalone_table_function_from_engages() {
        assert!(
            gate("SELECT * FROM vector_search('c', '[0.1,0.2,0.3]', 5)"),
            "lone vector_search UDTF must engage the relational route"
        );
        assert!(
            gate("SELECT id, score FROM vector_search('c', '[0.1]', 10) WHERE score > 0.5"),
            "UDTF FROM engages even without a join"
        );
        assert!(
            gate("SELECT * FROM timeseries_range('c', 0, 100)"),
            "other UDTFs engage the same way"
        );
        // Default-safe: a plain single-table SELECT does NOT engage via this signal
        // (it has `args: None`) — it stays on the hardened legacy OLTP path.
        assert!(!gate("SELECT id, name FROM users WHERE id = 1"));
    }

    /// TD-187: a bare window function in the projection — with no GROUP BY,
    /// derived-table wrapper, or aggregate-named function to accidentally trip
    /// one of the other checks — must engage the relational/OLAP route. Before
    /// this, `SELECT a, a - lag(a) OVER (...) AS delta FROM t` fell through to
    /// the legacy single-table path, whose projection extractor has no
    /// expression parser and silently mis-read the computed column as a second
    /// request for the bare column `a`, returning `delta == a` for every row
    /// (never NULL for the first row, never the true lagged difference).
    #[test]
    fn bare_window_function_engages() {
        assert!(
            gate(
                "SELECT hostname, usage_user, usage_user - lag(usage_user) OVER (PARTITION BY hostname ORDER BY ts) AS delta FROM cpu"
            ),
            "a bare LAG in an arithmetic projection must engage"
        );
        assert!(
            gate(
                "SELECT hostname, rank() OVER (PARTITION BY hostname ORDER BY usage_user DESC) AS r FROM cpu"
            ),
            "RANK (not an aggregate name) must engage too"
        );
        assert!(
            gate("SELECT hostname, lead(usage_user) OVER (ORDER BY ts) FROM cpu"),
            "LEAD must engage"
        );
        // A plain single-table SELECT with no window function still does not
        // engage via this signal (unchanged default-safe behavior).
        assert!(!gate("SELECT hostname, usage_user FROM cpu"));
    }

    /// TD-USUB-2: the legacy-path decline must find (and name) the window function
    /// inside a computed projection, and must not fire on a window-free query.
    #[test]
    fn window_function_name_is_found_for_the_legacy_decline() {
        let window_name = |sql: &str| match Parser::parse_sql(&GenericDialect {}, sql)
            .expect("parse")
            .pop()
        {
            Some(Statement::Query(query)) => query_window_function_name(&query),
            _ => panic!("expected a SELECT"),
        };
        assert_eq!(
            window_name("SELECT id, val - lag(val) OVER (ORDER BY id) AS delta FROM t").as_deref(),
            Some("lag")
        );
        assert_eq!(
            window_name("SELECT id, rank() OVER (ORDER BY val DESC) AS r FROM t").as_deref(),
            Some("rank")
        );
        assert_eq!(window_name("SELECT id, abs(val) FROM t"), None);
        assert_eq!(window_name("SELECT count(*) FROM t"), None);
        // Any depth and any position — every shape the legacy path would serve
        // wrongly must be found (review of #2128).
        for (sql, name) in [
            (
                "SELECT coalesce(lag(val) OVER (ORDER BY id), 0) FROM t",
                "lag",
            ),
            (
                "SELECT abs(val - lag(val) OVER (ORDER BY id)) FROM t",
                "lag",
            ),
            (
                "SELECT CASE WHEN lead(val) OVER (ORDER BY id) IS NULL THEN 1 END FROM t",
                "lead",
            ),
            (
                "SELECT id FROM t ORDER BY row_number() OVER (ORDER BY val)",
                "row_number",
            ),
            (
                "SELECT id FROM (SELECT id, rank() OVER (ORDER BY val) AS r FROM t) s",
                "rank",
            ),
            (
                "WITH w AS (SELECT ntile(2) OVER (ORDER BY id) AS b FROM t) SELECT b FROM w",
                "ntile",
            ),
            ("(SELECT id, lag(val) OVER (ORDER BY id) FROM t)", "lag"),
            (
                "SELECT id FROM t UNION SELECT dense_rank() OVER (ORDER BY id) FROM t",
                "dense_rank",
            ),
        ] {
            assert_eq!(window_name(sql).as_deref(), Some(name), "{sql}");
        }
        // Engagement follows the same rule, so none of these reaches the legacy path.
        let engages = |sql: &str| match Parser::parse_sql(&GenericDialect {}, sql)
            .expect("parse")
            .pop()
        {
            Some(Statement::Query(query)) => query_engages_relational_engine(&query),
            _ => panic!("expected a SELECT"),
        };
        for (sql, name) in [
            (
                "SELECT rank() OVER w FROM t WINDOW w AS (ORDER BY val)",
                "rank",
            ),
            (
                "SELECT id FROM t QUALIFY row_number() OVER (ORDER BY id) = 1",
                "row_number",
            ),
        ] {
            assert_eq!(window_name(sql).as_deref(), Some(name), "{sql}");
        }
        // The hint offers MATERIALIZE only where the Parquet route could serve.
        let query = match Parser::parse_sql(&GenericDialect {}, "SELECT lag(v) OVER () FROM t")
            .expect("parse")
            .pop()
        {
            Some(Statement::Query(query)) => query,
            _ => panic!("expected a SELECT"),
        };
        let open = window_decline(&query, false).expect("windowed");
        let governed = window_decline(&query, true).expect("windowed");
        assert!(
            open.starts_with("0A000: ") && open.contains("MATERIALIZE"),
            "{open}"
        );
        assert!(!governed.contains("MATERIALIZE"), "{governed}");
        // An unresolved relation says why, and system catalogs keep their stubs.
        let unresolved = unresolved_window_decline(
            &query,
            "nosuch",
            &anyhow::anyhow!("Table 'nosuch' does not exist"),
        )
        .expect("windowed");
        assert!(unresolved.contains("nosuch") && unresolved.contains("does not exist"));
        assert!(is_system_catalog_relation("PG_CATALOG.pg_proc"));
        assert!(is_system_catalog_relation("information_schema.columns"));
        assert!(!is_system_catalog_relation("public.t"));
        assert!(engages(
            "SELECT coalesce(lag(val) OVER (ORDER BY id), 0) FROM t"
        ));
        assert!(engages(
            "SELECT id FROM t ORDER BY row_number() OVER (ORDER BY val)"
        ));
        assert!(!engages("SELECT id, abs(val) FROM t"));
    }

    /// A copy published from the vector store is never read back: nothing tells
    /// the reader which rows changed after it. Parquet files the table was declared
    /// over are read whatever its columns are.
    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn a_published_copy_of_a_vector_store_table_is_not_a_read_route() {
        use proximadb_catalog::{
            CatalogAuthorityMode, CatalogPhysicalFormat, CatalogStorageLayout,
            CatalogStorageSpecialization, CatalogTableSchema,
        };
        let read_from = |name: &str, specialization| {
            let mut schema =
                CatalogTableSchema::new("t").with_storage_specialization(specialization);
            schema.storage_layouts = vec![CatalogStorageLayout {
                name: name.to_string(),
                authority: CatalogAuthorityMode::ProjectionPublication,
                physical_format: CatalogPhysicalFormat::Parquet,
                location: Some("file:///w/t/data".to_string()),
                ..Default::default()
            }];
            catalog_table_is_parquet_backed(&schema).is_some()
        };
        let vector = CatalogStorageSpecialization::VectorAnn;
        assert!(read_from(
            PUBLISHED_COPY,
            CatalogStorageSpecialization::default()
        ));
        assert!(!read_from(PUBLISHED_COPY, vector));
        assert!(read_from("open_table", vector));
    }

    /// The recorded (version, LSN) pair the OLAP merge trusts must come from the
    /// layout NAMED `parquet-snapshot` AT the location being opened — never
    /// from a decoy layout that happens to match on format and authority, and
    /// never from a `parquet-snapshot` at another location.
    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn recorded_publication_binds_to_the_opened_parquet_snapshot() {
        use proximadb_catalog::{
            CatalogAuthorityMode, CatalogPhysicalFormat, CatalogStorageLayout, CatalogTableSchema,
        };
        let layout = |name: &str, location: &str, version: &str, lsn: &str| CatalogStorageLayout {
            name: name.to_string(),
            authority: CatalogAuthorityMode::ProjectionPublication,
            physical_format: CatalogPhysicalFormat::Parquet,
            location: Some(location.to_string()),
            properties: std::collections::HashMap::from([
                ("snapshot_lsn".to_string(), lsn.to_string()),
                ("iceberg_metadata_version".to_string(), version.to_string()),
            ]),
            ..Default::default()
        };
        let mut s = CatalogTableSchema::new("t");
        s.storage_layouts = vec![
            // A decoy listed first, with a DIFFERENT version and LSN: neither
            // half of the pair may come from it.
            layout("open_table", "file:///w/t/data", "99", "77"),
            layout("parquet-snapshot", "file:///w/t/data", "4", "10"),
        ];
        assert_eq!(
            recorded_publication_at(&s, "file:///w/t/data"),
            Some((4, 10)),
            "both halves of the pair come from the parquet-snapshot layout"
        );
        // The merge parameters take BOTH halves from that layout too — the
        // decoy matches on format and authority and is listed first, so the
        // legacy LSN lookup alone would have answered 77.
        s.primary_key = vec!["k".to_string()];
        let params = olap_delta_table_params(&s, "file:///w/t/data").expect("eligible");
        assert_eq!(
            (params.recorded_metadata_version, params.snapshot_lsn),
            (Some(4), 10),
            "the merge must not pair one layout's version with another's LSN"
        );
        assert_eq!(
            recorded_publication_at(&s, "file:///elsewhere/data"),
            None,
            "a parquet-snapshot at another location must not lend its version"
        );
        s.storage_layouts.truncate(1);
        assert_eq!(
            recorded_publication_at(&s, "file:///w/t/data"),
            None,
            "only a layout named parquet-snapshot records a publication"
        );
    }

    /// ADR-058 D5 / §9.A: the stats-trust derivation is the load-bearing security
    /// mapping behind the native route's footer-elision gate — an authority that
    /// wrongly classifies external parquet as `Trusted` would re-open the
    /// wrong-`COUNT`/`MIN`/`MAX`-on-external-parquet hole #860 closed. This ratchet
    /// locks the mapping: external parquet authorities ⇒ `Untrusted`; everything
    /// ProximaDB authored ⇒ `Trusted`; and the gate is parquet-footer-specific (an
    /// external authority on a non-parquet layout is NOT a footer-trust concern).
    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn parquet_stats_trust_maps_external_authorities_to_untrusted() {
        use proximadb_catalog::{
            CatalogAuthorityMode, CatalogPhysicalFormat, CatalogStorageLayout, CatalogTableSchema,
        };
        let layout = |authority, physical_format| CatalogStorageLayout {
            authority,
            physical_format,
            ..Default::default()
        };
        let schema_with = |layouts: Vec<CatalogStorageLayout>| {
            let mut s = CatalogTableSchema::new("t");
            s.storage_layouts = layouts;
            s
        };

        // External / federated / imported PARQUET → Untrusted (footer not ours).
        for authority in [
            CatalogAuthorityMode::FederatedRead,
            CatalogAuthorityMode::ExternalAuthoritative,
            CatalogAuthorityMode::ImportedSnapshot,
        ] {
            let s = schema_with(vec![layout(authority, CatalogPhysicalFormat::Parquet)]);
            assert_eq!(
                parquet_stats_trust(&s),
                StatsTrust::Untrusted,
                "{authority:?} parquet must be Untrusted — its footer stats are not ProximaDB's"
            );
        }

        // ProximaDB-authored PARQUET (incl. the `MATERIALIZE` form) → Trusted.
        for authority in [
            CatalogAuthorityMode::ProjectionPublication,
            CatalogAuthorityMode::ExportedPublication,
        ] {
            let s = schema_with(vec![layout(authority, CatalogPhysicalFormat::Parquet)]);
            assert_eq!(
                parquet_stats_trust(&s),
                StatsTrust::Trusted,
                "{authority:?} parquet is ProximaDB-authored ⇒ footer stats are authoritative"
            );
        }

        // The gate is parquet-footer-specific: an external authority on a
        // NON-parquet layout must not taint trust (no parquet footer is trusted).
        let s = schema_with(vec![layout(
            CatalogAuthorityMode::FederatedRead,
            CatalogPhysicalFormat::ProximaBlock,
        )]);
        assert_eq!(
            parquet_stats_trust(&s),
            StatsTrust::Trusted,
            "an external authority on a non-parquet layout is not a footer-trust concern"
        );

        // No storage layouts at all ⇒ nothing external ⇒ Trusted (fail-open is safe
        // here: with no parquet layout the elision path is never reached).
        assert_eq!(
            parquet_stats_trust(&CatalogTableSchema::new("t")),
            StatsTrust::Trusted
        );
    }

    #[test]
    fn operation_class_classifies_olap_shapes() {
        use crate::query::compute_scheduler::OperationClass;
        let op = |sql: &str| {
            let s = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
            match s.as_slice() {
                [Statement::Query(q)] => query_operation_class(q),
                _ => panic!("one SELECT"),
            }
        };
        // Unfiltered COUNT(*) / MIN / MAX → footer-elidable (native wins).
        assert_eq!(
            op("SELECT COUNT(*) FROM hits"),
            OperationClass::MetadataElidable
        );
        assert_eq!(
            op("SELECT MIN(eventdate), MAX(eventdate) FROM hits"),
            OperationClass::MetadataElidable
        );
        // SUM/AVG need column data → scalar aggregate.
        assert_eq!(
            op("SELECT SUM(advengineid), AVG(resolutionwidth) FROM hits"),
            OperationClass::ScalarAggregate
        );
        // A plain (non-string) filter is still a scalar aggregate.
        assert_eq!(
            op("SELECT COUNT(*) FROM hits WHERE advengineid <> 0"),
            OperationClass::ScalarAggregate
        );
        // LIKE predicate → string-heavy (routes to DataFusion).
        assert_eq!(
            op("SELECT COUNT(*) FROM hits WHERE url LIKE '%google%'"),
            OperationClass::StringHeavy
        );
        // GROUP BY → grouped.
        assert_eq!(
            op("SELECT regionid, COUNT(*) FROM hits GROUP BY regionid"),
            OperationClass::Grouped
        );
    }

    #[test]
    fn geometry_class_bands_separate_scan_from_join_shapes() {
        use crate::query::compute_scheduler::{BlockingBand, DepthBand, GeometryClass};
        let geom = |sql: &str| {
            let s = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
            match s.as_slice() {
                [Statement::Query(q)] => query_geometry_class(q),
                _ => panic!("one SELECT"),
            }
        };
        // Plain filtered scan (scan→filter→project) — shallow, no breakers.
        assert_eq!(
            geom("SELECT id FROM t WHERE x = 1"),
            GeometryClass::Known {
                depth: DepthBand::Shallow,
                blocking: BlockingBand::Zero,
            }
        );
        // ClickBench posture: single-table aggregate — shallow, low breakers
        // (the shapes TD-OLAP-15 measured native winning).
        assert_eq!(
            geom("SELECT COUNT(*) FROM hits"),
            GeometryClass::Known {
                depth: DepthBand::Shallow,
                blocking: BlockingBand::Low,
            }
        );
        // TPC-H posture: join chain + GROUP BY + ORDER BY — high breakers
        // (the shapes TD-OLAP-15 measured DataFusion winning).
        let tpch_ish = geom(
            "SELECT c.name, SUM(o.total) FROM customer c \
             JOIN orders o ON c.id = o.cid \
             JOIN lineitem l ON o.id = l.oid \
             WHERE o.d > 5 GROUP BY c.name ORDER BY 2 DESC LIMIT 10",
        );
        assert_eq!(
            tpch_ish,
            GeometryClass::Known {
                depth: DepthBand::Mid,
                blocking: BlockingBand::High,
            }
        );
        // A derived-table subquery deepens the leaf; set-ops sum branch breakers.
        let nested = geom(
            "SELECT a FROM (SELECT a FROM u JOIN v ON u.i = v.i \
             GROUP BY a ORDER BY a) t WHERE a > 0 ORDER BY a",
        );
        assert!(
            matches!(
                nested,
                GeometryClass::Known {
                    depth: DepthBand::Mid | DepthBand::Deep,
                    blocking: BlockingBand::High,
                }
            ),
            "nested join+agg+two sorts must band mid/deep × high: {nested:?}"
        );
    }

    #[test]
    fn geometry_estimator_v2_covers_the_measured_gaps() {
        use crate::query::compute_scheduler::{BlockingBand, DepthBand, GeometryClass};
        let raw = |sql: &str| {
            let s = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
            match s.as_slice() {
                [Statement::Query(q)] => geometry_of_query(q),
                _ => panic!("one SELECT"),
            }
        };
        let geom = |sql: &str| {
            let (d, b) = raw(sql);
            GeometryClass::from_estimate(d, b)
        };
        // Gap 1 — predicate subqueries (TPC-H Q22 shape: v1 banded sxlo,
        // measured mxhi). Each subquery is a hoisted join branch.
        let q22ish = geom(
            "SELECT cntrycode, COUNT(*) FROM customer              WHERE c_acctbal > (SELECT AVG(c_acctbal) FROM customer WHERE c_acctbal > 0)              AND NOT EXISTS (SELECT * FROM orders WHERE o_custkey = c_custkey)              GROUP BY cntrycode ORDER BY cntrycode",
        );
        assert_eq!(
            q22ish,
            GeometryClass::Known {
                depth: DepthBand::Mid,
                blocking: BlockingBand::High,
            },
            "Q22 shape must band mxhi (measured 10x5)"
        );
        // Gap 2 — window functions add Window + implied-sort levels
        // (depth-only; window is not a breaker in the OpKind vocabulary).
        let (d_plain, b_plain) = raw("SELECT x FROM t");
        let (d_win, b_win) = raw("SELECT rank() OVER (ORDER BY x) FROM t");
        assert_eq!(d_win, d_plain + 2, "window adds two levels");
        assert_eq!(b_win, b_plain, "window adds no breaker");
        // Gap 3 — EXCEPT/INTERSECT lower to side-aggregates + join, unlike
        // UNION's streaming concat (measured: simple set-ops banded mxhi).
        let except = geom("SELECT a FROM t EXCEPT SELECT a FROM u");
        assert_eq!(
            except,
            GeometryClass::Known {
                depth: DepthBand::Mid,
                blocking: BlockingBand::High,
            },
            "EXCEPT must band mid x high"
        );
        let union = geom("SELECT a FROM t UNION ALL SELECT a FROM u");
        assert_eq!(
            union,
            GeometryClass::Known {
                depth: DepthBand::Shallow,
                blocking: BlockingBand::Zero,
            },
            "UNION ALL stays a streaming concat"
        );
    }

    #[cfg(feature = "datafusion-integration")]
    fn scan_fixture(cols: &[&str]) -> PhysicalPlan {
        PhysicalPlan::Scan {
            table: TableId::new("hits"),
            output_schema: RelationalSchema::new(
                cols.iter()
                    .map(|c| ColumnInfo::new(*c, ProximaType::Int64, false))
                    .collect(),
            ),
            projection: None,
            predicate: None,
            limit: None,
            access: proximadb_relational_planner::ScanAccess::FullScan,
        }
    }

    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn single_scan_columns_detects_sole_scan_and_rejects_multi_or_none() {
        // Bare scan → its projected column names.
        assert_eq!(
            single_scan_columns(&scan_fixture(&["k", "x"])),
            Some(vec!["k".to_string(), "x".to_string()])
        );
        // Recurses through an intermediate op (Limit) to the sole scan.
        let limited = PhysicalPlan::Limit {
            input: Box::new(scan_fixture(&["k", "x"])),
            limit: Some(10),
            offset: 0,
        };
        assert_eq!(
            single_scan_columns(&limited),
            Some(vec!["k".to_string(), "x".to_string()])
        );
        // Two scans (Union) → None: the native shadow is single-table only.
        let two = PhysicalPlan::Union {
            inputs: vec![scan_fixture(&["k"]), scan_fixture(&["x"])],
            all: true,
        };
        assert_eq!(single_scan_columns(&two), None);
        // No scan at all → None.
        let no_scan = PhysicalPlan::Values {
            rows: vec![],
            output_schema: RelationalSchema::new(vec![]),
        };
        assert_eq!(single_scan_columns(&no_scan), None);
    }

    #[test]
    fn gate_engages_for_join_groupby_aggregate_and_union() {
        // Queries the legacy single-table path can't serve → route to PATH B.
        assert!(gate(
            "SELECT emp.name FROM emp JOIN dept ON emp.dept_id = dept.id"
        ));
        assert!(gate("SELECT status, COUNT(*) FROM inv GROUP BY status"));
        assert!(gate("SELECT COUNT(*) AS n FROM inv"));
        assert!(gate(
            "SELECT status FROM inv GROUP BY status HAVING COUNT(*) > 1"
        ));
        assert!(gate("SELECT id FROM a UNION SELECT id FROM b"));
        assert!(gate("SELECT SUM(qty) AS s FROM inv"));
        // WHERE subqueries (IN/EXISTS) lower to Semi/Anti joins → engage PATH B,
        // even on a single FROM table (incl. when ANDed with a plain predicate).
        assert!(gate("SELECT id FROM inv WHERE id IN (SELECT id FROM dept)"));
        assert!(gate(
            "SELECT id FROM inv WHERE EXISTS (SELECT id FROM dept)"
        ));
        assert!(gate(
            "SELECT id FROM inv WHERE qty > 5 AND id IN (SELECT id FROM dept)"
        ));
    }

    #[test]
    fn gate_skips_simple_single_table_selects() {
        // These stay on the (hardened) legacy path — gate must NOT engage.
        assert!(!gate("SELECT * FROM inv"));
        assert!(!gate(
            "SELECT id FROM inv WHERE status = 'active' OR qty >= 30"
        ));
        assert!(!gate("SELECT id FROM inv ORDER BY qty LIMIT 5"));
        assert!(!gate("SELECT id, status FROM inv WHERE id = 'i1'"));
    }

    /// ADR-025 PR3: the OLAP read-merge is default-ON, with an explicit falsy
    /// `PROXIMADB_OLAP_DELTA_MERGE` token as the engine-wide kill-switch. Tests the
    /// pure policy directly so it never has to mutate the process environment.
    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn olap_delta_merge_default_on_with_explicit_killswitch() {
        // Default-ON: unset and any non-falsy value enable the merge.
        assert!(olap_delta_merge_on(None));
        for on in ["1", "true", "on", "yes", "anything", ""] {
            assert!(olap_delta_merge_on(Some(on)), "`{on}` must keep merge ON");
        }
        // Kill-switch: explicit falsy tokens (case-insensitive, trimmed) disable it.
        for off in ["0", "false", "off", "no", "OFF", " False ", "No"] {
            assert!(
                !olap_delta_merge_on(Some(off)),
                "`{off}` must disable merge"
            );
        }
    }

    fn card_hint(sql: &str) -> crate::query::compute_scheduler::CardinalityClass {
        let statements = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
        match statements.as_slice() {
            [Statement::Query(query)] => query_cardinality_hint(query),
            _ => panic!("expected a single SELECT statement"),
        }
    }

    #[test]
    fn cardinality_hint_small_for_limit_and_scalar_aggregate() {
        use crate::query::compute_scheduler::CardinalityClass;
        // LIMIT n bounds the result (a literal renders to a bare number string).
        assert_eq!(
            card_hint("SELECT * FROM inv LIMIT 10"),
            CardinalityClass::Small
        );
        // A large LIMIT still buckets via from_estimate (≤1M → Medium).
        assert_eq!(
            card_hint("SELECT * FROM inv LIMIT 100000"),
            CardinalityClass::Medium
        );
        // A scalar aggregate (no GROUP BY / HAVING) → exactly one row → Small.
        assert_eq!(
            card_hint("SELECT COUNT(*) FROM inv"),
            CardinalityClass::Small
        );
        assert_eq!(
            card_hint("SELECT SUM(qty), AVG(qty) FROM inv"),
            CardinalityClass::Small
        );
        // GROUP BY defeats the scalar-aggregate signal (could be many groups).
        assert_eq!(
            card_hint("SELECT status, COUNT(*) FROM inv GROUP BY status"),
            CardinalityClass::Unknown
        );
        // A plain unbounded scan → Unknown (never over-claim).
        assert_eq!(card_hint("SELECT * FROM inv"), CardinalityClass::Unknown);
        // A non-literal LIMIT expression doesn't parse to a count → Unknown.
        assert_eq!(
            card_hint("SELECT * FROM inv LIMIT 1 + 1"),
            CardinalityClass::Unknown
        );
    }

    #[test]
    fn collect_table_names_covers_join_and_normalizes() {
        let statements = Parser::parse_sql(
            &GenericDialect {},
            "SELECT * FROM Emp JOIN \"dept\" ON Emp.d = dept.id",
        )
        .expect("parse");
        let [Statement::Query(query)] = statements.as_slice() else {
            panic!("expected query");
        };
        let mut names = Vec::new();
        collect_table_names(query, &mut names);
        let keys: Vec<String> = names.iter().map(|n| normalize_table_key(n)).collect();
        assert!(keys.contains(&"emp".to_string()), "got {keys:?}");
        assert!(keys.contains(&"dept".to_string()), "got {keys:?}");
    }

    fn parse_query(sql: &str) -> SqlQuery {
        let statements = Parser::parse_sql(&GenericDialect {}, sql).expect("parse");
        let [Statement::Query(query)] = statements.as_slice() else {
            panic!("expected query");
        };
        (**query).clone()
    }

    /// TD-USUB-3: the UDTF guard is a **security** boundary — it is what keeps a
    /// governed (ABAC) session from being admitted to the DataFusion route when the
    /// query also reaches an ungoverned source. A false negative here leaks rows, so
    /// the guard must see a table function at every nesting level, and must fail
    /// closed on shapes it does not decompose.
    #[test]
    fn only_registered_table_functions_admit_a_table_less_query() {
        let reads = |sql: &str| query_reads_only_table_functions(&parse_query(sql));
        assert!(reads("SELECT count(*) FROM timeseries_range('m', 0, 9) t"));
        assert!(reads(
            "WITH v AS (SELECT * FROM vector_search('c', '[1]', 3)) \
             SELECT count(*) FROM v JOIN graph_traverse('g', 'a', 2) g ON v.id = g.node_id"
        ));
        assert!(reads(
            "SELECT * FROM (SELECT * FROM DOCUMENTS('d')) x \
             UNION ALL SELECT * FROM documents('e')"
        ));
        // No table function, an unknown one, or a FROM item it does not know.
        assert!(!reads("SELECT 1 UNION SELECT 2"));
        assert!(!reads("SELECT count(*) FROM (VALUES (1), (2)) v(x)"));
        assert!(!reads("SELECT * FROM generate_series(1, 3)"));
        assert!(!reads("SELECT * FROM s.vector_search('c', '[1]', 3)"));
        assert!(!reads("SELECT * FROM UNNEST(ARRAY[1, 2])"));
    }

    #[test]
    fn table_function_guard_sees_udtfs_at_every_nesting_level() {
        // Plain catalog tables: no UDTF, so a governed session may use the native route.
        assert!(!query_has_table_function(&parse_query(
            "SELECT id FROM users WHERE id = 1"
        )));
        assert!(!query_has_table_function(&parse_query(
            "SELECT u.id FROM users u JOIN orders o ON u.id = o.uid"
        )));
        assert!(!query_has_table_function(&parse_query(
            "WITH hot AS (SELECT id FROM users) SELECT id FROM hot"
        )));
        assert!(!query_has_table_function(&parse_query(
            "SELECT id, rank() OVER (ORDER BY id) FROM users"
        )));

        // Bare UDTF in FROM.
        assert!(query_has_table_function(&parse_query(
            "SELECT * FROM vector_search('c', '[0.1]', 5)"
        )));
        // UDTF on the right of a join — the mixed governed/ungoverned shape.
        assert!(query_has_table_function(&parse_query(
            "SELECT u.id FROM users u JOIN vector_search('c', '[0.1]', 5) v ON u.id = v.id"
        )));
        // UDTF inside a derived table.
        assert!(query_has_table_function(&parse_query(
            "SELECT * FROM (SELECT id FROM graph_traverse('g', 'n1', 'E', 2)) t"
        )));
        // UDTF hidden in a CTE body the outer query then scans — the case a
        // FROM-clause-only check would miss.
        assert!(query_has_table_function(&parse_query(
            "WITH v AS (SELECT * FROM timeseries_range('c', 0, 100)) SELECT * FROM v"
        )));

        // Fail-closed: a set-op body is not decomposed, so it counts as carrying one.
        assert!(query_has_table_function(&parse_query(
            "SELECT id FROM users UNION ALL SELECT id FROM orders"
        )));

        // Expression subqueries: projection, WHERE EXISTS, HAVING, JOIN ON, ORDER BY.
        assert!(query_has_table_function(&parse_query(
            "SELECT (SELECT props FROM documents('secret') LIMIT 1) FROM emp"
        )));
        assert!(query_has_table_function(&parse_query(
            "SELECT id FROM emp WHERE EXISTS (SELECT 1 FROM graph_traverse('g', 'r', 'e', 2))"
        )));
        assert!(query_has_table_function(&parse_query(
            "SELECT dept FROM emp GROUP BY dept HAVING COUNT(*) > (SELECT COUNT(*) FROM timeseries_range('m', 0, 10))"
        )));
        assert!(query_has_table_function(&parse_query(
            "SELECT a.id FROM a JOIN b ON a.id = b.id AND EXISTS (SELECT 1 FROM documents('d'))"
        )));
        assert!(query_has_table_function(&parse_query(
            "SELECT id FROM emp ORDER BY (SELECT COUNT(*) FROM documents('d'))"
        )));
    }

    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn abac_catalog_type_parity_whitelist_rejects_json_and_non_parity_types() {
        use proximadb_catalog::{CatalogColumn, CatalogTableSchema};
        use proximadb_data_model::{ProximaType, TimeUnit};
        use proximadb_filter_expression::{ComparisonOperator, FilterExpression};
        use serde_json::json;

        let mut schema = CatalogTableSchema::new("docs_tbl");
        schema.columns = vec![
            CatalogColumn::new(0, "id", ProximaType::Int64),
            CatalogColumn::new(1, "dept", ProximaType::String),
            CatalogColumn::new(2, "active", ProximaType::Boolean),
            CatalogColumn::new(3, "doc", ProximaType::Json),
            CatalogColumn::new(4, "docb", ProximaType::Jsonb),
            CatalogColumn::new(5, "score", ProximaType::Float64),
            CatalogColumn::new(
                6,
                "created_at",
                ProximaType::Timestamp(TimeUnit::Microsecond),
            ),
        ];

        // Exact-parity types allowed.
        for (field, op, val) in [
            ("id", ComparisonOperator::GreaterThan, json!(10)),
            ("dept", ComparisonOperator::Equals, json!("eng")),
            ("active", ComparisonOperator::Equals, json!(true)),
            // Truly absent sentinel column allowed.
            (
                "__proximadb_rls_unsatisfiable__",
                ComparisonOperator::IsNull,
                json!(null),
            ),
        ] {
            let expr = FilterExpression::Comparison {
                field: field.to_string(),
                operator: op,
                value: val,
            };
            assert!(
                abac_filter_catalog_types_exact_parity(&expr, &schema),
                "expected exact-parity column '{field}' to be admitted"
            );
        }

        // Json / Jsonb (both NotEquals and IsNotNull), Float64, Timestamp, and case-drift rejected.
        for (field, op, val) in [
            ("doc", ComparisonOperator::NotEquals, json!("secret")),
            ("doc", ComparisonOperator::IsNotNull, json!(null)),
            ("docb", ComparisonOperator::NotEquals, json!("secret")),
            ("docb", ComparisonOperator::IsNotNull, json!(null)),
            ("score", ComparisonOperator::GreaterThanOrEqual, json!(1.0)),
            ("created_at", ComparisonOperator::IsNotNull, json!(null)),
            ("DEPT", ComparisonOperator::IsNull, json!(null)),
        ] {
            let expr = FilterExpression::Comparison {
                field: field.to_string(),
                operator: op.clone(),
                value: val,
            };
            assert!(
                !abac_filter_catalog_types_exact_parity(&expr, &schema),
                "expected non-parity/case-drift column '{field}' ({op:?}) to be rejected fail-closed"
            );
        }
    }

    #[test]
    fn join_bearing_detects_joins_at_every_nesting_level() {
        // TD-ROUTE-1 follow-up (review of #923): the bit must see joins the
        // top-level FROM walk misses, or the override poisons Native's cost
        // cells (the DataFusion floor serves the query while the io_trace
        // stamps Native) and EXPLAIN ANALYZE diverges.
        let jb = |sql: &str| query_join_bearing(&parse_query(sql));

        // Top-level: explicit JOIN and comma join.
        assert!(jb("SELECT * FROM a JOIN b ON a.id = b.id"));
        assert!(jb("SELECT * FROM a, b WHERE a.id = b.id"));
        // Derived table hiding a join.
        assert!(jb(
            "SELECT count(*) FROM (SELECT a.id FROM a JOIN b ON a.id = b.id) t"
        ));
        // CTE carrying the join the body then scans.
        assert!(jb(
            "WITH x AS (SELECT a.id FROM a JOIN b ON a.id = b.id) SELECT * FROM x"
        ));
        // WHERE IN / EXISTS lower to semi/anti joins.
        assert!(jb("SELECT * FROM a WHERE id IN (SELECT id FROM b)"));
        assert!(jb(
            "SELECT * FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id)"
        ));
        // Projection scalar subquery hoists into a LEFT JOIN.
        assert!(jb("SELECT id, (SELECT max(x) FROM b) FROM a"));
        // Subqueries outside SELECT/WHERE are still hoisted into join-shaped
        // plans and must not remain eligible for Native cost overrides.
        assert!(jb(
            "SELECT a.id FROM a GROUP BY a.id, (SELECT max(id) FROM b)"
        ));
        assert!(jb("SELECT count(*) FROM a HAVING EXISTS (SELECT 1 FROM b)"));
        assert!(jb("SELECT id FROM a ORDER BY (SELECT max(id) FROM b)"));
        // Set-op body: fail closed.
        assert!(jb("SELECT id FROM a UNION ALL SELECT id FROM b"));

        // Join-free shapes stay eligible for a Native flip.
        assert!(!jb("SELECT * FROM a WHERE id = 1"));
        assert!(!jb("SELECT status, count(*) FROM a GROUP BY status"));
        assert!(!jb(
            "SELECT status, count(*) FROM a GROUP BY status HAVING count(*) > 1 ORDER BY status"
        ));
        assert!(!jb(
            "SELECT count(*) FROM (SELECT id FROM a WHERE id > 5) t"
        ));
        assert!(!jb("WITH x AS (SELECT id FROM a) SELECT * FROM x"));
    }

    #[test]
    fn equality_predicate_columns_extracts_and_chained_literals_only() {
        // AND-chained equalities → both columns; `t.col` → bare name; literal on
        // either side works.
        let q = parse_query("SELECT * FROM t WHERE status = 'open' AND 7 = t.priority");
        let mut cols = equality_predicate_columns(&q);
        cols.sort();
        assert_eq!(cols, vec!["priority".to_string(), "status".to_string()]);

        // No WHERE → empty.
        assert!(equality_predicate_columns(&parse_query("SELECT * FROM t")).is_empty());
        // Non-equality (range) and col=col (no literal) → ignored.
        assert!(
            equality_predicate_columns(&parse_query("SELECT * FROM t WHERE a > 1 AND b = c"))
                .is_empty()
        );
        // OR is not AND-chained equality → ignored (not estimable here).
        assert!(
            equality_predicate_columns(&parse_query("SELECT * FROM t WHERE a = 1 OR b = 2"))
                .is_empty()
        );
    }

    #[test]
    fn stats_filter_estimate_multiplies_and_estimates_rows() {
        let cols = vec!["a".to_string(), "b".to_string(), "unknown".to_string()];
        // a: 1/4, b: 1/5, unknown: no stat. product = 0.05; rows = ceil(1000*0.05)=50.
        let (sel, rows) = stats_filter_estimate(&cols, Some(1000), |f| match f {
            "a" => Some(0.25),
            "b" => Some(0.2),
            _ => None,
        })
        .expect("at least one field has a stat");
        assert!((sel - 0.05).abs() < 1e-9, "selectivity {sel}");
        assert_eq!(rows, Some(50));

        // No field has a stat → None (EXPLAIN left unchanged, never guessed).
        assert!(stats_filter_estimate(&cols, Some(1000), |_| None).is_none());
        // Stat but no record_count → selectivity present, rows None.
        let (sel2, rows2) =
            stats_filter_estimate(&["a".to_string()], None, |_| Some(0.1)).expect("has stat");
        assert!((sel2 - 0.1).abs() < 1e-9);
        assert_eq!(rows2, None);
    }

    #[test]
    fn collect_table_names_descends_into_where_subqueries() {
        let statements = Parser::parse_sql(
            &GenericDialect {},
            "SELECT ename FROM emp WHERE dept_id IN (SELECT id FROM dept WHERE dname = 'eng')",
        )
        .expect("parse");
        let [Statement::Query(query)] = statements.as_slice() else {
            panic!("expected query");
        };
        let mut names = Vec::new();
        collect_table_names(query, &mut names);
        let keys: Vec<String> = names.iter().map(|n| normalize_table_key(n)).collect();
        // Both the outer table AND the subquery table must be collected so the
        // snapshot prepares `dept` (else the Semi-join subquery can't lower).
        assert!(keys.contains(&"emp".to_string()), "got {keys:?}");
        assert!(keys.contains(&"dept".to_string()), "got {keys:?}");
    }

    #[test]
    fn pinned_reads_find_nested_sources_across_set_branches() {
        let query = parse_query(
            "SELECT CASE WHEN EXISTS (SELECT 1 FROM child) THEN 1 ELSE 0 END FROM parent \
             UNION ALL (WITH parent AS (SELECT id FROM sibling) SELECT id FROM parent)",
        );
        let mut names = Vec::new();
        collect_table_names(&query, &mut names);
        names.sort();
        assert_eq!(names, ["child", "parent", "sibling"]);
        assert!(query_reads_only_bound_relations(&query));
        assert!(!query_reads_only_bound_relations(&parse_query(
            "SELECT 1 WHERE EXISTS (SELECT 1 FROM timeseries_range('x', 0, 1))"
        )));
    }

    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn ordinary_qualified_names_keep_catalog_describe_without_a_published_host() {
        for sql in [
            "SELECT count(*) FROM sales.orders",
            "SELECT k FROM public.t",
            r#"SELECT * FROM "a.b""#,
        ] {
            assert!(pinned_query_table_names(sql).is_none(), "{sql}");
        }
        assert_eq!(pinned_query_table_names("SELECT k FROM t").unwrap(), ["t"]);
    }

    #[cfg(feature = "native-sql-tiles")]
    #[test]
    fn explicitly_public_references_respect_cte_scope_and_quoting() {
        let names =
            |sql: &str| crate::core::utils::collect_query_binding_names(&parse_query(sql)).1;
        let sql = r#"WITH t AS (SELECT * FROM public."Sales") SELECT * FROM t UNION ALL SELECT * FROM PUBLIC.t"#;
        let n = names(sql);
        assert_eq!(n, ["public.Sales", "public.t"]);
        assert_eq!(public_bare_names(&n).unwrap(), ["Sales", "t"]);
        for sql in [
            r#"SELECT * FROM "public.t""#,
            r#"SELECT * FROM "PUBLIC".t"#,
            "SELECT * FROM private.t",
            "SELECT * FROM db.public.t",
            "SELECT * FROM public.t JOIN private.t other ON true",
            r#"SELECT * FROM public."other.t""#,
            "SELECT * FROM t",
        ] {
            assert!(public_bare_names(&names(sql)).is_none(), "{sql}");
        }
    }

    #[test]
    fn published_inspection_and_select_share_admission() {
        let q = parse_query("SELECT k FROM public.t");
        let names = crate::core::utils::collect_query_binding_names(&q).0;
        let eligible = |ns, alias, mixed, blocked| {
            admit_pinned_query(&q, &names, Some(ns), alias, mixed, blocked).is_ok()
        };
        assert!(eligible("public", true, false, false));
        assert!(!eligible("private", true, false, false));
        assert!(!eligible("public", false, false, false));
        assert!(!eligible("public", true, true, false));
        assert!(!eligible("public", true, false, true));
        let into = parse_query("SELECT k INTO new_table FROM t");
        assert!(
            admit_pinned_query(&into, &["t".into()], Some("public"), false, false, false).is_err()
        );
    }

    #[test]
    fn collect_table_names_treats_cte_names_as_engine_local_not_catalog_tables() {
        // TD-185a: the CTE name must not be collected as a catalog table (that
        // resolution failure bounced WITH queries to the legacy path), while the
        // base tables INSIDE the CTE body must be collected for the snapshot.
        let query = parse_query(
            "WITH RECURSIVE reach(id) AS (SELECT 1 UNION SELECT k.k_person2 FROM knows k \
             JOIN reach r ON k.k_person1 = r.id) \
             SELECT count(distinct id) FROM reach",
        );
        let mut names = Vec::new();
        collect_table_names(&query, &mut names);
        let keys: Vec<String> = names.iter().map(|n| normalize_table_key(n)).collect();
        assert!(
            keys.contains(&"knows".to_string()),
            "CTE body base table must be collected, got {keys:?}"
        );
        assert!(
            !keys.iter().any(|k| k == "reach"),
            "CTE name must not be collected as a catalog table, got {keys:?}"
        );
    }

    #[test]
    fn with_header_always_engages_the_relational_engine() {
        // TD-185a: a WITH header is beyond the legacy single-table path even
        // when the outer body is a plain single-table scan over the CTE — the
        // legacy FROM-token walk can only misparse the CTE name.
        assert!(query_engages_relational_engine(&parse_query(
            "WITH x AS (SELECT id FROM t) SELECT id FROM x"
        )));
        assert!(query_engages_relational_engine(&parse_query(
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 9) \
             SELECT sum(n) FROM r"
        )));
    }

    #[test]
    fn distinct_on_engages_the_relational_engine() {
        // TD-USUB-2: DISTINCT ON cannot be served by the legacy single-table path
        // and must reach the DataFusion floor on both materialized and native
        // (gate-ON) tables, while plain OLTP point-lookups stay off the gate.
        assert!(query_engages_relational_engine(&parse_query(
            "SELECT DISTINCT ON (grp) grp, id, val FROM t ORDER BY grp, val DESC, id ASC"
        )));
        assert!(!query_engages_relational_engine(&parse_query(
            "SELECT DISTINCT grp FROM t"
        )));
        assert!(!query_engages_relational_engine(&parse_query(
            "SELECT id, val FROM t WHERE id = 2"
        )));
    }

    #[test]
    fn normalize_table_key_strips_qualifier_and_quotes() {
        assert_eq!(normalize_table_key("Inv"), "inv");
        assert_eq!(normalize_table_key("public.Orders"), "orders");
        assert_eq!(normalize_table_key("\"Mixed\""), "mixed");
    }

    #[test]
    fn snapshot_capabilities_advertises_single_col_pk_only() {
        let mut pk_by_table = HashMap::new();
        pk_by_table.insert("users".to_string(), vec![0]); // single-col PK at ordinal 0
        pk_by_table.insert("edges".to_string(), Vec::new()); // composite/no-PK → none
        let mut secondary_by_table = HashMap::new();
        secondary_by_table.insert("users".to_string(), vec!["name".to_string()]);
        let resolver = SnapshotCapabilities {
            pk_by_table,
            secondary_by_table,
        };

        // Single-col PK table → planner can pick PkLookup (name normalized).
        assert_eq!(resolver.primary_key(&TableId::new("users")), vec![0]);
        assert_eq!(resolver.primary_key(&TableId::new("USERS")), vec![0]);
        // Composite/no-PK and unknown tables → empty → planner keeps full scan.
        assert!(resolver.primary_key(&TableId::new("edges")).is_empty());
        assert!(resolver.primary_key(&TableId::new("unknown")).is_empty());
        // Pushdown capabilities unchanged (pk_lookup gated per-table by primary_key).
        assert!(resolver.capabilities(&TableId::new("users")).pk_lookup);
        // TD-128/TD-127: batch + secondary advertised (gated per-table below).
        assert!(
            resolver
                .capabilities(&TableId::new("users"))
                .pk_lookup_batch
        );
        assert!(
            resolver
                .capabilities(&TableId::new("users"))
                .secondary_lookup
        );
        // TD-127: secondary-indexed columns surfaced per-table (name-normalized);
        // unknown tables → empty → planner keeps a full scan.
        assert_eq!(
            resolver.secondary_index_columns(&TableId::new("USERS")),
            vec!["name".to_string()]
        );
        assert!(
            resolver
                .secondary_index_columns(&TableId::new("edges"))
                .is_empty()
        );
    }

    #[test]
    fn wire_text_renders_postgres_temporal_text() {
        use proximadb_data_model::TimeUnit;
        // 2024-01-02 = day 19724 since the Unix epoch.
        assert_eq!(
            wire_text(&ProximaValue::Date(19724)),
            Some("2024-01-02".into())
        );
        assert_eq!(
            wire_text(&ProximaValue::Date(-1)),
            Some("1969-12-31".into())
        );
        assert_eq!(
            wire_text(&ProximaValue::Timestamp(
                1_704_164_645_000,
                TimeUnit::Millisecond
            )),
            Some("2024-01-02 03:04:05".into())
        );
        assert_eq!(
            wire_text(&ProximaValue::Timestamp(
                1_704_164_645_123_456_789,
                TimeUnit::Nanosecond
            )),
            Some("2024-01-02 03:04:05.123456".into())
        );
        assert_eq!(
            wire_text(&ProximaValue::TimestampTz(1_704_164_645, TimeUnit::Second)),
            Some("2024-01-02 03:04:05+00".into())
        );
        assert_eq!(
            wire_text(&ProximaValue::Time(3_723_500_000, TimeUnit::Microsecond)),
            Some("01:02:03.5".into())
        );
        assert_eq!(
            wire_text(&ProximaValue::Float64(f64::INFINITY)),
            Some("Infinity".into())
        );
        assert_eq!(
            wire_text(&ProximaValue::Float32(f32::NEG_INFINITY)),
            Some("-Infinity".into())
        );
        assert_eq!(
            text_encode(&ProximaValue::Float64(f64::INFINITY)),
            Some("inf".into())
        );
        // Key encoding remains independent of client text formatting.
        assert_eq!(wire_text(&ProximaValue::Int64(7)), Some("7".into()));
        assert_eq!(wire_text(&ProximaValue::Null), None);
        assert_eq!(
            text_encode(&ProximaValue::Date(19724)),
            Some("19724".into())
        );
    }

    #[test]
    fn text_encode_null_is_none_and_exotic_types_render() {
        // SQL NULL → None (the caller emits the pgwire `-1` null sentinel).
        // This is the core of the pgwire NULL-rendering fix.
        assert_eq!(text_encode(&ProximaValue::Null), None);

        // Scalars render as before.
        assert_eq!(
            text_encode(&ProximaValue::String("alice".into())),
            Some("alice".to_string())
        );
        assert_eq!(
            text_encode(&ProximaValue::Boolean(false)),
            Some("f".to_string())
        );

        // Exotic types now render explicitly rather than as a Debug fallback.
        assert_eq!(
            text_encode(&ProximaValue::Array(vec![
                ProximaValue::Int32(1),
                ProximaValue::Int32(2),
            ])),
            Some("{1,2}".to_string())
        );
        // A NULL element inside an array uses the empty-field convention.
        assert_eq!(
            text_encode(&ProximaValue::Array(vec![
                ProximaValue::Int32(1),
                ProximaValue::Null,
            ])),
            Some("{1,}".to_string())
        );

        // UUID renders dashed (Postgres format), not raw hex.
        let uuid = ProximaValue::Uuid([
            0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44,
            0x00, 0x00,
        ]);
        let rendered = text_encode(&uuid).expect("uuid must encode");
        assert_eq!(rendered, "550e8400-e29b-41d4-a716-446655440000");
        assert!(
            rendered.contains('-'),
            "UUID must be dashed (Postgres format)"
        );
    }

    /// A FROM-less SELECT is the engine's to evaluate; one that names a
    /// relation is not, and keeps the path it had.
    #[test]
    fn constant_select_is_one_query_that_names_no_relation() {
        for sql in [
            "SELECT 1",
            "select 1 + 1 as two",
            "SELECT 'abc', NULL, 2 > 1 WHERE false ORDER BY 1 LIMIT 1",
            "SELECT abs(-1), now()",
            "SELECT $1 + 1",
            "SELECT 1 UNION SELECT 2 ORDER BY 1",
            "SELECT 1 UNION (SELECT 2)",
            "(SELECT 1) UNION SELECT 2",
            "(SELECT 1) LIMIT 1",
            "SELECT 1 UNION VALUES (2)",
            "SELECT nosuch_col",
            "SELECT 1;",
        ] {
            assert!(is_constant_select(sql), "constant select: {sql}");
        }
        for sql in [
            "SELECT * FROM t",
            "SELECT (SELECT max(id) FROM t)",
            "SELECT 1 WHERE EXISTS (SELECT 1 FROM t)",
            "SELECT 1 UNION SELECT id FROM t",
            "SELECT 1 UNION (SELECT id FROM t)",
            "(WITH c AS (SELECT 1) SELECT * FROM c) UNION SELECT 2",
            "SELECT 1 UNION (DELETE FROM t RETURNING 1)",
            // `TABLE t` reads a relation wherever it is an operand.
            "SELECT 1 UNION TABLE t",
            "SELECT 1 UNION ALL TABLE sch.t",
            "SELECT 1 UNION SELECT 2 UNION TABLE information_schema.tables",
            "WITH c AS (SELECT 1) SELECT 2",
            "SELECT t.col",
            "SELECT t.*",
            "SELECT *",
            "SELECT vector_search('c', '[1]', 5)",
            "SELECT 1 + graph_traverse('g', 'a', 'edge', 2)",
            "SELECT timeseries_range('c', 0, 1) + documents('c')",
            "VALUES (1)",
            "(VALUES (1)) LIMIT 1",
            "TABLE t",
            "INSERT INTO t VALUES (1)",
            "SELECT 1; SELECT 2",
            "SELECT * FROM t WHERE",
            "SELECT 'unterminated",
            "SHOW server_version",
            // A plain column list and an aggregate name the relation too.
            "SELECT id FROM t",
            "SELECT count(*) FROM t",
            // A subquery inside an expression is refused at any depth, although
            // none of these reads a relation: each keeps the path it had.
            "SELECT (SELECT 1)",
            "SELECT 1 WHERE EXISTS (SELECT 1)",
            "SELECT 1 IN (SELECT 1)",
            "SELECT 1 UNION VALUES ((SELECT id FROM t))",
            "SELECT * INTO out",
            // A pipe operator is the one clause of another dialect the
            // generic parser accepts on a FROM-less SELECT.
            "SELECT 1 |> WHERE 1 = 1",
        ] {
            assert!(!is_constant_select(sql), "not a constant select: {sql}");
        }
        // A FROM-less SELECT that is not valid SQL is the engine's to reject
        // (42601): `FROM` inside a literal is not a FROM clause.
        for sql in ["SELECT 1 +", "SELECT 1 WHERE", "SELECT ('a FROM b') ||"] {
            assert!(is_constant_select(sql), "constant select: {sql}");
        }
    }

    /// One statement that only reads, by its parse tree. The generic parser
    /// files a write behind a `WITH` as a query, so "is a query" took
    /// `WITH … DELETE` for a read; `SELECT … INTO` creates a table and is not a
    /// read either.
    #[test]
    fn a_read_with_from_is_decided_by_its_parse_tree() {
        for prefix in ["VALUES (1)", "(VALUES (1))"] {
            let sql = format!("{prefix}{}", " UNION ALL SELECT 2".repeat(256));
            assert_eq!(from_less_select(&sql), FromLessSelect::TooComplex);
        }
        for sql in [
            "SELECT * FROM pg_class",
            "SELECT * FROM /* introspect */ pg_catalog.pg_class",
            "SELECT * FROM information_schema.columns",
            "SELECT * FROM xcatalog.tables",
        ] {
            assert!(is_catalog_read(sql), "{sql:?}");
        }
        for sql in [
            "SELECT id FROM /* comment */ pg_catalog_backup",
            "SELECT id FROM t WHERE id IS DISTINCT FROM pg_catalog.version()",
            "SELECT * FROM pg_class, t",
            "WITH c AS (SELECT 1), d AS (SELECT 2) SELECT * FROM c, d",
            "SELECT 1 UNION SELECT id FROM t",
            "select * from t;",
            "SELECT 1",
            "WITH c AS (SELECT 1) SELECT 2",
            "SELECT 1 UNION VALUES (2)",
            "SELECT 'x' IS DISTINCT FROM pg_catalog.version()",
            "SELECT (SELECT count(*) FROM pg_catalog.pg_settings)",
            "WITH c AS (SELECT 1) DELETE FROM t",
            "WITH c AS (SELECT 1) INSERT INTO t VALUES (1)",
            "WITH c AS (SELECT 1) UPDATE t SET a = 1",
            "WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d",
            "SELECT * INTO new_tbl FROM information_schema.tables",
            "WITH c AS (SELECT 1) SELECT * INTO new_tbl FROM information_schema.tables",
            "INSERT INTO t VALUES (1)",
            "SELECT 1; SELECT 2",
            "",
        ] {
            assert!(!is_catalog_read(sql), "{sql:?}");
        }
    }

    /// Whether a statement has a `FROM` is the parse tree's to say. The text
    /// reader this replaces saw a newline after `SELECT` as another statement
    /// and the word `FROM` in a literal or a comment as a clause. A statement
    /// the parser does not accept is not decided here: the engine reports the
    /// syntax error.
    /// A SELECT without FROM deep enough to overflow a worker's stack is
    /// refused with 54001 before anything walks it; one at the bounds is
    /// answered. Each of these aborted the server (`thread 'tokio-rt-worker'
    /// has overflowed its stack`, exit 134): the relation check's walk
    /// overflowed on the set operation, the engine's planner on the operator
    /// chains. PostgreSQL 14.25 answers the 2,000-operand UNION with 2,000
    /// rows and the 20,000-term sum with 54001 (`stack depth limit
    /// exceeded`); this server refuses both, past bounds of its own.
    ///
    /// Each shape runs in a child process (this test, run again with the
    /// shape's name in `FROM_LESS_DEPTH_PROBE`), on a thread with the server's
    /// worker stack (32 MiB, `apps/proximadb-server`), through the detectors,
    /// the pipeline every SQL surface shares and Describe: a regression aborts
    /// the child and fails this test, instead of aborting the test runner.
    ///
    /// Two readers pgwire had ahead of the bounds are taken on the same
    /// statement. The names of a parameterised statement were read by a walk
    /// that recursed once per operand (`SELECT $1 UNION SELECT 1 …` with
    /// 20,000 operands aborted the server at Parse, after round 7 fixed
    /// Describe's names): past the bounds there are none, and nothing walks.
    /// A million-term sum is refused off its tokens: this classifier parsed
    /// every statement before it applied the bound, and dropping a tree that
    /// deep overflowed too.
    #[cfg(feature = "datafusion-integration")]
    #[test]
    fn a_from_less_select_too_deep_to_walk_is_refused_with_54001_and_never_aborts() {
        const PROBE: &str = "FROM_LESS_DEPTH_PROBE";
        const SERVER_WORKER_STACK: usize = 32 * 1024 * 1024;
        let at_bound_union = format!(
            "SELECT 1{}",
            " UNION ALL SELECT 1".repeat(FROM_LESS_MAX_OPERANDS - 1)
        );
        let at_bound_sum = format!("SELECT 1{}", " + 1".repeat(FROM_LESS_MAX_OPERATORS));
        // (name, statement, the SQLSTATE expected, or None for rows)
        let shapes: Vec<(&str, String, Option<&str>)> = vec![
            (
                "union",
                format!("SELECT 1{}", " UNION SELECT 1".repeat(1999)),
                Some("54001"),
            ),
            (
                "sum",
                format!("SELECT 1{}", " + 1".repeat(20_000)),
                Some("54001"),
            ),
            (
                "concat",
                format!("SELECT 'a'{}", " || 'a'".repeat(20_000)),
                Some("54001"),
            ),
            (
                "and",
                format!("SELECT 1 WHERE (1 = 1){}", " AND (1 = 1)".repeat(10_000)),
                Some("54001"),
            ),
            (
                "parentheses",
                format!("{}SELECT 1{}", "(".repeat(20_000), ")".repeat(20_000)),
                Some("54001"),
            ),
            (
                "parameter_union",
                format!("SELECT $1{}", " UNION SELECT 1".repeat(19_999)),
                Some("54001"),
            ),
            (
                "sum_million",
                format!("SELECT 1{}", " + 1".repeat(1_000_000)),
                Some("54001"),
            ),
            ("union_at_bound", at_bound_union, None),
            ("sum_at_bound", at_bound_sum, None),
        ];

        if let Ok(name) = std::env::var(PROBE) {
            let (_, sql, _) = shapes
                .into_iter()
                .find(|(shape, _, _)| *shape == name)
                .expect("a known shape");
            let answer = std::thread::Builder::new()
                .stack_size(SERVER_WORKER_STACK)
                .spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("runtime");
                    runtime.block_on(async {
                        let identity = proximadb_runtime::PortIdentity::for_tenant("probe");
                        let from_less = is_from_less_select(&sql) && is_constant_select(&sql);
                        let described = describe_constant_select(&sql, identity).await;
                        let ran = try_run_select(
                            &sql,
                            None,
                            None,
                            None,
                            identity,
                            ExecutionControls::default(),
                            true,
                            None,
                            None,
                        )
                        .await;
                        let code = |error: &str| {
                            split_coded_error(error)
                                .map_or("none".to_string(), |(c, _)| c.to_string())
                        };
                        let described = match described {
                            Ok(columns) => format!("columns:{}", columns.len()),
                            Err(error) => code(&error),
                        };
                        let ran = match ran {
                            Some(Ok(result)) => format!("rows:{}", result.rows.len()),
                            Some(Err(error)) => code(&error),
                            None => "declined".to_string(),
                        };
                        // The names of a parameterised statement, as pgwire
                        // reads them at Parse.
                        let names = match super::postgresql_column_names(&sql) {
                            Some(names) => format!("some:{}", names.len()),
                            None => "none".to_string(),
                        };
                        format!("{from_less} {described} {ran} names:{names}")
                    })
                })
                .expect("spawn")
                .join()
                .expect("the probe thread");
            println!("PROBE_ANSWER {answer}");
            return;
        }

        let test = "network::postgres::relational_pipeline::tests::\
                    a_from_less_select_too_deep_to_walk_is_refused_with_54001_and_never_aborts";
        for (name, _, expected) in &shapes {
            let started = std::time::Instant::now();
            let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
                .args([test, "--exact", "--nocapture", "--test-threads=1"])
                .env(PROBE, name)
                .output()
                .expect("run the child");
            let stdout = String::from_utf8_lossy(&child.stdout);
            let stderr = String::from_utf8_lossy(&child.stderr);
            assert!(
                child.status.success(),
                "{name}: the child died ({:?}): {}",
                child.status,
                stderr.lines().rev().take(5).collect::<Vec<_>>().join(" | ")
            );
            let answer = stdout
                .lines()
                .find_map(|line| line.split_once("PROBE_ANSWER ").map(|(_, answer)| answer))
                .unwrap_or_else(|| panic!("{name}: no answer in {stdout}"));
            // The names of a statement past the bounds are not read; one at
            // the bounds has one column.
            let want = match expected {
                Some(code) => format!("true {code} {code} names:none"),
                None if *name == "union_at_bound" => {
                    format!("true columns:1 rows:{FROM_LESS_MAX_OPERANDS} names:some:1")
                }
                None => "true columns:1 rows:1 names:some:1".to_string(),
            };
            assert_eq!(answer, want, "{name}");
            // Refused off its tokens, before any walk, so quickly; the
            // at-bound ones run.
            if expected.is_some() {
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(30),
                    "{name}: {:?}",
                    started.elapsed()
                );
            }
        }
    }

    #[test]
    fn bounds_distinguish_expression_froms_from_table_reads() {
        use sqlparser::tokenizer::Tokenizer;

        for (select, refused) in [
            ("SELECT 1 IS NOT DISTINCT /* comment */ FROM 1", true),
            ("SELECT EXTRACT(YEAR FROM DATE '2025-01-01')", true),
            ("(SELECT SUBSTRING('abc' FROM 2))", true),
            ("SELECT (SELECT x FROM t)", true),
            ("SELECT x FROM t", false),
            ("(SELECT x FROM t)", false),
            ("SELECT 1 UNION (SELECT x FROM t)", false),
            ("SELECT x IS DISTINCT FROM 1 FROM t", false),
        ] {
            let sql = format!(
                "{select}{}",
                " UNION SELECT 1".repeat(FROM_LESS_MAX_OPERANDS)
            );
            let tokens = Tokenizer::new(&GenericDialect {}, &sql).tokenize().unwrap();
            assert_eq!(too_complex_by_tokens(&tokens), refused, "{select}");
        }
    }

    #[test]
    fn a_from_less_select_is_decided_by_the_parse_tree() {
        for sql in [
            "SELECT *",
            "SELECT t.col",
            "SELECT (SELECT max(id) FROM t)",
            "SELECT 1 WHERE EXISTS (SELECT 1 FROM t)",
            "SELECT * -- FROM probe_t",
            "SELECT t.col || ' FROM '",
            "SELECT (SELECT 1) /* FROM */",
            "SELECT * INTO out",
            "SELECT\n*",
            "SELECT\t(SELECT 1)",
            "SELECT/**/(SELECT 1)",
            "SELECT 1 UNION (SELECT 2)",
            "SELECT 1 |> WHERE 1 = 1",
        ] {
            assert!(is_from_less_select(sql), "FROM-less: {sql:?}");
        }
        // A FROM the single-table reader cannot see in the text (no space
        // after the keyword) is a FROM all the same: these are not refused as
        // FROM-less. They reach the dispatcher's default, which is an error.
        for sql in [
            "SELECT id FROM(t)",
            "SELECT id FROM\tt",
            "SELECT id FROM/* c */t",
            "SELECT * FROM\nt WHERE id = 1",
        ] {
            assert!(!is_from_less_select(sql), "has a FROM: {sql:?}");
        }
        for sql in [
            "SELECT * FROM t",
            "SELECT 1 UNION SELECT id FROM t",
            "SELECT * FROM (VALUES (1)) v",
            "WITH c AS (SELECT 1) SELECT 2",
            "SELECT 1; SELECT (SELECT 2)",
            "VALUES (1)",
            "TABLE t",
            "INSERT INTO t VALUES (1)",
            "SELECT 1 FROM",
            "SELECT 1 FOR UPDATE",
            "SHOW server_version",
        ] {
            assert!(
                !is_from_less_select(sql),
                "has a FROM, is not one query, or does not parse: {sql:?}"
            );
        }
    }

    #[test]
    fn coded_errors_carry_their_sqlstate_in_front_of_the_message() {
        assert_eq!(
            split_coded_error("22012: division by zero"),
            Some(("22012", "division by zero"))
        );
        // The form the pipeline's own refusals already use, and an
        // unclassified engine failure.
        for (code, message) in [
            ("0A000", "pinned external read is unavailable"),
            ("XX000", "Internal error: something failed"),
        ] {
            assert_eq!(
                split_coded_error(&format!("{code}: {message}")),
                Some((code, message)),
                "{code}"
            );
        }
        for message in [
            "division by zero",
            "22012 division by zero",
            "22012:division by zero",
            "2201: too short",
            "2a012: lower case",
            "execution failed: Table 't' does not exist",
            // Five upper-case letters and a colon are not a SQLSTATE: the
            // class is not written like one.
            "ERROR: relation does not exist",
            "FALSE: not a code",
            "XA000: not the internal class",
            "A0000: letter first",
            "0a000: lower-case letter after zero",
        ] {
            assert_eq!(split_coded_error(message), None, "{message}");
        }
    }
}

#[cfg(all(test, feature = "datafusion-integration", feature = "abac-policy"))]
mod governed_parquet_abac_tests {
    use super::*;
    use crate::security::rls::AbacEnforcer;
    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use proximadb_abac::{
        AttributeBinding, InMemoryAttributeAuthority, InMemoryPolicyEpochs,
        InMemoryPredicateObjectStore,
    };
    use proximadb_catalog::fc_metamodel::{AttrValue, Effect, FieldMask, PolicyBinding, Scope};
    use proximadb_catalog::{
        CatalogAuthorityMode, CatalogColumn, CatalogManager, CatalogPhysicalFormat,
        CatalogStorageLayout, CatalogTableSchema,
    };
    use proximadb_data_model::ProximaType;
    use proximadb_filter_expression::{ComparisonOperator, FilterExpression};
    use serde_json::json;

    const TENANT_ID: &str = "tenant-abac-pq";
    const TENANT_STABLE_ID: u64 = 77;
    const NS_ID: u16 = 5;

    fn write_test_parquet() -> (tempfile::TempDir, String) {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("emp_pq.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("dept", DataType::Utf8, true),
            Field::new("salary", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1_i64, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    Some("eng"),
                    Some("hr"),
                    Some("eng"),
                    None,
                ])),
                Arc::new(Int64Array::from(vec![100_i64, 200, 300, 400])),
            ],
        )
        .unwrap();
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        (tmp, format!("file://{}", path.display()))
    }

    async fn setup_dml(
        tmp_dir: &std::path::Path,
        location: &str,
        predicate: Option<FilterExpression>,
        column_mask: Option<FieldMask>,
    ) -> Arc<DmlService> {
        let catalog_manager = Arc::new(CatalogManager::new());
        let cat_dir = tmp_dir.join(format!("cat_{}", uuid::Uuid::new_v4()));
        catalog_manager
            .create_native_catalog("native", cat_dir.to_string_lossy().as_ref())
            .await
            .unwrap();
        let mut table_schema = CatalogTableSchema::new("emp_pq");
        table_schema.columns = vec![
            CatalogColumn::new(0, "id", ProximaType::Int64),
            CatalogColumn::new(1, "dept", ProximaType::String),
            CatalogColumn::new(2, "salary", ProximaType::Int64),
        ];
        table_schema.stable_namespace_id = Some(NS_ID);
        // FederatedRead Parquet-only layout: Volcano's `ensure_native_select_layout`
        // rejects it, so a successful query PROVES execution ran on DataFusion.
        table_schema.storage_layouts = vec![CatalogStorageLayout {
            physical_format: CatalogPhysicalFormat::Parquet,
            authority: CatalogAuthorityMode::FederatedRead,
            location: Some(location.to_string()),
            snapshot_semantics: Some("latest".to_string()),
            ..CatalogStorageLayout::default()
        }];
        let (catalog, table_id) = catalog_manager
            .resolve_table_scoped("emp_pq", Some(TENANT_ID))
            .await
            .unwrap();
        let _ = catalog
            .create_namespace(&table_id.namespace, HashMap::new())
            .await;
        catalog.create_table(&table_id, table_schema).await.unwrap();
        let created = catalog.get_table(&table_id).await.unwrap();
        let table_obj_id = created.object_id.expect("assigned object_id") as u32;

        let mut authority = InMemoryAttributeAuthority::new();
        authority.upsert(
            AttributeBinding::new("alice", TENANT_STABLE_ID)
                .with_attr("dept", AttrValue::Str("eng".into())),
        );
        authority.upsert(AttributeBinding::new("mallory", TENANT_STABLE_ID));

        let mut store = InMemoryPredicateObjectStore::new();
        let pred_ref = predicate.map(|expr| {
            store.register(42, expr);
            42
        });

        let mut bindings = vec![PolicyBinding {
            object_id: 1,
            tenant_stable_id: TENANT_STABLE_ID,
            scope: Scope::Table(table_obj_id),
            effect: Effect::Permit,
            predicate_ref: pred_ref,
            field_mask: None,
        }];
        if let Some(mask) = column_mask {
            bindings.push(PolicyBinding {
                object_id: 2,
                tenant_stable_id: TENANT_STABLE_ID,
                scope: Scope::Column {
                    table: table_obj_id,
                    column: 2,
                },
                effect: Effect::Permit,
                predicate_ref: None,
                field_mask: Some(mask),
            });
        }

        let enforcer = AbacEnforcer::new(
            Arc::new(authority),
            Arc::new(store),
            Arc::new(InMemoryPolicyEpochs::new()),
        )
        .with_bindings(bindings);

        let wal_path = tmp_dir.join("abac_pq_test.wal");
        let record_store = Arc::new(
            crate::services::record_store::DirectWalTableRecordStore::new(
                Arc::new(crate::services::MemtableRecordStorage::new()),
                Arc::new(
                    crate::services::FramedTableWalAppender::open(&wal_path)
                        .await
                        .unwrap(),
                ),
            ),
        );
        let dml = DmlService::with_record_store_and_table_write_executor(
            catalog_manager,
            record_store,
            Arc::new(crate::query::table_write_executor::PlannedOnlyTableWriteExecutor::new()),
        )
        .with_abac_enforcer(Arc::new(enforcer));
        Arc::new(dml)
    }

    fn governed_identity(subject: &'static str) -> PortIdentity<'static> {
        PortIdentity {
            tenant_id: Some(TENANT_ID),
            subject: Some(subject),
            tenant_stable_id: Some(TENANT_STABLE_ID),
            auth_class: proximadb_tenant::AuthClass::Authenticated,
        }
    }

    #[tokio::test]
    async fn governed_parquet_query_runs_vectorized_on_datafusion_with_abac() {
        let (tmp, location) = write_test_parquet();
        let filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("$subject.dept"),
        };
        let dml = setup_dml(tmp.path(), &location, Some(filter), None).await;
        let alice = governed_identity("alice");

        // Positive + bypass attempt `OR 1 = 1` + aggregate omitting `dept`
        let res = try_run_select(
            "SELECT id, salary FROM emp_pq WHERE dept = 'hr' OR 1 = 1 ORDER BY id",
            Some(&dml),
            None,
            None,
            alice,
            ExecutionControls::default(),
            false,
            None,
            None,
        )
        .await
        .expect("pipeline must handle governed parquet query")
        .expect("governed parquet query must succeed on DataFusion");
        assert_eq!(res.rows.len(), 2);
        assert_eq!(res.rows[0][0], ProximaValue::Int64(1));
        assert_eq!(res.rows[1][0], ProximaValue::Int64(3));

        let agg = try_run_select(
            "SELECT COUNT(*), SUM(salary) FROM emp_pq",
            Some(&dml),
            None,
            None,
            alice,
            ExecutionControls::default(),
            true,
            None,
            None,
        )
        .await
        .expect("pipeline must handle aggregate")
        .expect("aggregate must succeed on DataFusion");
        assert_eq!(agg.rows[0][0], ProximaValue::Int64(2));
        assert_eq!(agg.rows[0][1], ProximaValue::Int64(400));

        // Subject without required `$subject.dept` attribute fails closed (0 rows).
        let mallory = governed_identity("mallory");
        let denied_res = try_run_select(
            "SELECT id FROM emp_pq",
            Some(&dml),
            None,
            None,
            mallory,
            ExecutionControls::default(),
            false,
            None,
            None,
        )
        .await
        .expect("pipeline must handle mallory")
        .expect("unsatisfiable subject predicate returns empty");
        assert!(denied_res.rows.is_empty());
    }

    #[tokio::test]
    async fn unlowerable_regex_and_column_mask_decline_datafusion_parquet_fail_closed() {
        let (tmp, location) = write_test_parquet();
        let alice = governed_identity("alice");

        // 1. Un-lowerable Regex ABAC predicate must decline DataFusion Parquet
        //    and fall back cleanly to Volcano (native store has 0 rows; Parquet
        //    has 4 rows — returning 0 proves DataFusion was declined and never
        //    returned unfiltered Parquet rows).
        let regex_filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Regex,
            value: json!("^eng.*"),
        };
        let dml_regex = setup_dml(tmp.path(), &location, Some(regex_filter), None).await;
        let regex_out = try_run_select(
            "SELECT COUNT(*) FROM emp_pq",
            Some(&dml_regex),
            None,
            None,
            alice,
            ExecutionControls::default(),
            true,
            None,
            None,
        )
        .await
        .expect("pipeline must handle regex query");
        match regex_out {
            Err(_) => {}
            Ok(res) => {
                assert_eq!(
                    res.rows,
                    vec![vec![ProximaValue::Int64(0)]],
                    "un-lowerable Regex predicate must fall back to Volcano (0 native rows), never leak Parquet rows"
                );
            }
        }

        // 2. Column-masked ABAC policy must decline DataFusion Parquet fail-closed.
        let eq_filter = FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: json!("eng"),
        };
        let dml_masked = setup_dml(
            tmp.path(),
            &location,
            Some(eq_filter),
            Some(FieldMask::Redact),
        )
        .await;
        let masked_schema = dml_masked
            .resolve_relational_schema("emp_pq", Some(TENANT_ID))
            .await
            .unwrap();
        assert!(
            dml_masked
                .resolve_parquet_abac_policy(alice, &masked_schema)
                .is_err(),
            "column-masked policy must decline DataFusion Parquet via Err(())"
        );
        let masked_out = try_run_select(
            "SELECT COUNT(*) FROM emp_pq",
            Some(&dml_masked),
            None,
            None,
            alice,
            ExecutionControls::default(),
            true,
            None,
            None,
        )
        .await
        .expect("pipeline must handle masked query");
        match masked_out {
            Err(_) => {}
            Ok(res) => {
                assert_eq!(
                    res.rows,
                    vec![vec![ProximaValue::Int64(0)]],
                    "column-masked ABAC policy must fall back to Volcano (0 native rows), never serve unmasked Parquet rows"
                );
            }
        }
    }

    #[tokio::test]
    async fn json_column_abac_predicate_declines_datafusion_parquet_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("json_pq.parquet");
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            // Parquet encodes Json/Jsonb as UTF-8 JSON text: "\"secret\"" and "null".
            Field::new("doc", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1_i64, 2])),
                Arc::new(StringArray::from(vec![Some("\"secret\""), Some("null")])),
            ],
        )
        .unwrap();
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut writer = ArrowWriter::try_new(file, arrow_schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let location = format!("file://{}", path.display());
        let alice = governed_identity("alice");

        for (op, val) in [
            (ComparisonOperator::NotEquals, json!("secret")),
            (ComparisonOperator::IsNotNull, json!(null)),
        ] {
            let catalog_manager = Arc::new(CatalogManager::new());
            let cat_dir = tmp.path().join(format!("cat_{}", uuid::Uuid::new_v4()));
            catalog_manager
                .create_native_catalog("native", cat_dir.to_string_lossy().as_ref())
                .await
                .unwrap();
            let mut table_schema = CatalogTableSchema::new("json_pq");
            table_schema.columns = vec![
                CatalogColumn::new(0, "id", ProximaType::Int64),
                CatalogColumn::new(1, "doc", ProximaType::Json),
            ];
            table_schema.stable_namespace_id = Some(NS_ID);
            table_schema.storage_layouts = vec![CatalogStorageLayout {
                physical_format: CatalogPhysicalFormat::Parquet,
                authority: CatalogAuthorityMode::FederatedRead,
                location: Some(location.clone()),
                snapshot_semantics: Some("latest".to_string()),
                ..CatalogStorageLayout::default()
            }];
            let (catalog, table_id) = catalog_manager
                .resolve_table_scoped("json_pq", Some(TENANT_ID))
                .await
                .unwrap();
            let _ = catalog
                .create_namespace(&table_id.namespace, HashMap::new())
                .await;
            catalog.create_table(&table_id, table_schema).await.unwrap();
            let created = catalog.get_table(&table_id).await.unwrap();
            let table_obj_id = created.object_id.expect("assigned object_id") as u32;

            let mut authority = InMemoryAttributeAuthority::new();
            authority.upsert(AttributeBinding::new("alice", TENANT_STABLE_ID));
            let mut store = InMemoryPredicateObjectStore::new();
            store.register(
                99,
                FilterExpression::Comparison {
                    field: "doc".to_string(),
                    operator: op.clone(),
                    value: val,
                },
            );
            let enforcer = AbacEnforcer::new(
                Arc::new(authority),
                Arc::new(store),
                Arc::new(InMemoryPolicyEpochs::new()),
            )
            .with_bindings(vec![PolicyBinding {
                object_id: 1,
                tenant_stable_id: TENANT_STABLE_ID,
                scope: Scope::Table(table_obj_id),
                effect: Effect::Permit,
                predicate_ref: Some(99),
                field_mask: None,
            }]);
            let wal_path = tmp.path().join(format!("wal_{}.wal", uuid::Uuid::new_v4()));
            let record_store = Arc::new(
                crate::services::record_store::DirectWalTableRecordStore::new(
                    Arc::new(crate::services::MemtableRecordStorage::new()),
                    Arc::new(
                        crate::services::FramedTableWalAppender::open(&wal_path)
                            .await
                            .unwrap(),
                    ),
                ),
            );
            let dml = Arc::new(
                DmlService::with_record_store_and_table_write_executor(
                    catalog_manager,
                    record_store,
                    Arc::new(
                        crate::query::table_write_executor::PlannedOnlyTableWriteExecutor::new(),
                    ),
                )
                .with_abac_enforcer(Arc::new(enforcer)),
            );

            let out = try_run_select(
                "SELECT COUNT(*) FROM json_pq",
                Some(&dml),
                None,
                None,
                alice,
                ExecutionControls::default(),
                true,
                None,
                None,
            )
            .await
            .expect("pipeline must handle json_pq query");
            match out {
                Err(_) => {}
                Ok(res) => {
                    assert_eq!(
                        res.rows,
                        vec![vec![ProximaValue::Int64(0)]],
                        "Json column ABAC predicate ({op:?}) must decline DataFusion Parquet and fall back to Volcano (0 native rows), never fail open on JSON-stringified Parquet cells"
                    );
                }
            }
        }
    }
}
