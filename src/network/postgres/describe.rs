//! TD-PGEXT-1: parse-only helpers for `Describe(statement)`.
//!
//! The extended query protocol makes Describe the authority for a statement's
//! result columns: Execute suppresses its own RowDescription once Describe has
//! spoken, so Describe must report exactly the columns Execute will stream —
//! a wrong non-empty description is worse than an empty one.
//!
//! `PostgresProtocolHandler::describe_select_shape` owns the routing (it reuses
//! the dispatcher's own predicates and the DML service's column resolution for
//! the legacy single-table reader). This module covers the one shape it can
//! describe from the SQL text alone: a relational-pipeline SELECT whose
//! projection is plain columns and the aggregates `count()`, `sum()`, `min()`,
//! `max()` and `avg()` over one column. It mirrors the relational frontend's
//! output-naming rules (`proximadb-relational-frontend`):
//!
//! * an alias wins;
//! * a column reference is named as written (`ident.value`, no case folding —
//!   the frontend does not fold either);
//! * an aggregate is named by its function name, lowercased (`count`).
//!
//! The caller types each aggregate as the engine's plan types it (never as a
//! guess of PostgreSQL's: a description that differs from what Execute streams
//! fails the shape check). `sum(id)` and `max(id)` used to be left undescribed,
//! and a driver decoding by Describe could not read the row Execute then sent.
//!
//! Anything else (literals, expressions, other aggregates, `*`, joins) is
//! `None`: the caller keeps the previous empty description rather than guess.

use sqlparser::ast::{
    Expr as SqlExpr, FunctionArg, FunctionArgExpr, FunctionArguments, ObjectNamePart, SelectItem,
    SetExpr, Statement, TableFactor,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;

use proximadb_pgwire_translator::types::PgType;

/// One output column of a describable relational-pipeline SELECT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PipelineColumn {
    /// A column of the FROM table: `name` is the output name the frontend
    /// emits, `source` the referenced column (its type comes from the table).
    Column { name: String, source: String },
    /// `count(*)` / `count(col)` / `count(DISTINCT col)`: always `int8`.
    Count { name: String },
    /// `sum(col)`, `min(col)`, `max(col)` or `avg(col)` over one column:
    /// `source` is the argument (its type, resolved from the table, decides
    /// the result's).
    Aggregate {
        name: String,
        function: Aggregate,
        source: String,
    },
}

/// An aggregate whose result type follows its argument's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Aggregate {
    Sum,
    Min,
    Max,
    Avg,
}

/// A describable relational-pipeline SELECT: its single FROM table and its
/// output columns, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PipelineProjection {
    pub(crate) table: String,
    pub(crate) columns: Vec<PipelineColumn>,
}

/// Resolve the output shape of a one-table SELECT whose projection is plain
/// columns and `count()`. Parses with the same dialect the relational pipeline
/// uses. `None` for every other shape.
pub(crate) fn pipeline_projection(sql: &str) -> Option<PipelineProjection> {
    let statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
    let [Statement::Query(query)] = statements.as_slice() else {
        return None;
    };
    if query.with.is_some() {
        return None;
    }
    let SetExpr::Select(select) = query.body.as_ref() else {
        return None;
    };
    let [from] = select.from.as_slice() else {
        return None;
    };
    if !from.joins.is_empty() {
        return None;
    }
    // A table-valued function (`FROM vector_search(...)`) has its own shape.
    let TableFactor::Table {
        name,
        alias,
        args: None,
        ..
    } = &from.relation
    else {
        return None;
    };
    // `AS x(n, id)` renames the table's columns by position.
    if alias
        .as_ref()
        .is_some_and(|alias| !alias.columns.is_empty())
    {
        return None;
    }
    let table = name
        .0
        .iter()
        .map(|part| match part {
            ObjectNamePart::Identifier(ident) => Some(ident.value.clone()),
            ObjectNamePart::Function(_) => None,
        })
        .collect::<Option<Vec<_>>>()?
        .join(".");

    let mut columns = Vec::with_capacity(select.projection.len());
    for item in &select.projection {
        let (expr, alias) = match item {
            SelectItem::UnnamedExpr(expr) => (expr, None),
            SelectItem::ExprWithAlias { expr, alias } => (expr, Some(alias.value.clone())),
            _ => return None,
        };
        columns.push(pipeline_column(expr, alias)?);
    }
    Some(PipelineProjection { table, columns })
}

fn pipeline_column(expr: &SqlExpr, alias: Option<String>) -> Option<PipelineColumn> {
    match expr {
        SqlExpr::Identifier(ident) => Some(PipelineColumn::Column {
            name: alias.unwrap_or_else(|| ident.value.clone()),
            source: ident.value.clone(),
        }),
        SqlExpr::CompoundIdentifier(parts) => {
            let source = parts.last()?.value.clone();
            Some(PipelineColumn::Column {
                name: alias.unwrap_or_else(|| source.clone()),
                source,
            })
        }
        SqlExpr::Function(function) => {
            let [ObjectNamePart::Identifier(fname)] = function.name.0.as_slice() else {
                return None;
            };
            if function.over.is_some()
                || function.filter.is_some()
                || !matches!(function.args, FunctionArguments::List(_))
            {
                return None;
            }
            let name = alias.unwrap_or_else(|| function.name.to_string().to_lowercase());
            let function_name = fname.value.as_str();
            if function_name.eq_ignore_ascii_case("count") {
                return Some(PipelineColumn::Count { name });
            }
            let aggregate = if function_name.eq_ignore_ascii_case("sum") {
                Aggregate::Sum
            } else if function_name.eq_ignore_ascii_case("min") {
                Aggregate::Min
            } else if function_name.eq_ignore_ascii_case("max") {
                Aggregate::Max
            } else if function_name.eq_ignore_ascii_case("avg") {
                Aggregate::Avg
            } else {
                return None;
            };
            // One plain column as the argument, with no DISTINCT and no ORDER BY.
            let FunctionArguments::List(list) = &function.args else {
                return None;
            };
            let [argument] = list.args.as_slice() else {
                return None;
            };
            if list.duplicate_treatment.is_some() || !list.clauses.is_empty() {
                return None;
            }
            let FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) = argument else {
                return None;
            };
            let source = match expr {
                SqlExpr::Identifier(ident) => ident.value.clone(),
                SqlExpr::CompoundIdentifier(parts) => parts.last()?.value.clone(),
                _ => return None,
            };
            Some(PipelineColumn::Aggregate {
                name,
                function: aggregate,
                source,
            })
        }
        _ => None,
    }
}

impl Aggregate {
    /// The type the engine's plan gives this aggregate of a column of type
    /// `argument` (`AggregateExpr::result_type`): `count` is int8; `sum`
    /// widens every integer to int8 and keeps a float or decimal; `min` and
    /// `max` are their argument's; `avg` is a double precision. `None` where
    /// the engine's routes part (`sum` of a real: double precision on the
    /// native engine, real on DataFusion), left undescribed rather than
    /// guessed.
    pub(crate) fn result_pg_type(self, argument: &PgType) -> Option<PgType> {
        Some(match (self, argument) {
            (Self::Sum, PgType::Int2 | PgType::Int4 | PgType::Int8) => PgType::Int8,
            (Self::Sum, PgType::Float8 | PgType::Numeric) => argument.clone(),
            (Self::Min | Self::Max, _) => argument.clone(),
            (Self::Avg, PgType::Int2 | PgType::Int4 | PgType::Int8 | PgType::Float8) => {
                PgType::Float8
            }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col(name: &str, source: &str) -> PipelineColumn {
        PipelineColumn::Column {
            name: name.to_string(),
            source: source.to_string(),
        }
    }

    fn count(name: &str) -> PipelineColumn {
        PipelineColumn::Count {
            name: name.to_string(),
        }
    }

    #[test]
    fn describes_columns_and_count_with_frontend_names() {
        let cases: Vec<(&str, Vec<PipelineColumn>)> = vec![
            ("SELECT count(*) FROM t", vec![count("count")]),
            ("SELECT COUNT(*) FROM t", vec![count("count")]),
            ("SELECT count(id) AS n FROM t", vec![count("n")]),
            ("SELECT count(DISTINCT id) FROM t", vec![count("count")]),
            (
                "SELECT name, count(*) FROM t GROUP BY name",
                vec![col("name", "name"), count("count")],
            ),
            (
                "SELECT t.name AS label, count(*) FROM t GROUP BY t.name",
                vec![col("label", "name"), count("count")],
            ),
            // The frontend names a column as written (no case folding).
            (
                "SELECT NAME, count(*) FROM t GROUP BY NAME",
                vec![col("NAME", "NAME"), count("count")],
            ),
        ];
        for (sql, expected) in cases {
            let described = pipeline_projection(sql).unwrap_or_else(|| panic!("{sql}"));
            assert_eq!(described.table, "t", "{sql}");
            assert_eq!(described.columns, expected, "{sql}");
        }
    }

    fn aggregate(name: &str, function: Aggregate, source: &str) -> PipelineColumn {
        PipelineColumn::Aggregate {
            name: name.to_string(),
            function,
            source: source.to_string(),
        }
    }

    #[test]
    fn describes_single_column_aggregates_with_frontend_names() {
        for (sql, expected) in [
            (
                "SELECT sum(id) FROM t",
                vec![aggregate("sum", Aggregate::Sum, "id")],
            ),
            (
                "SELECT SUM(id) FROM t",
                vec![aggregate("sum", Aggregate::Sum, "id")],
            ),
            (
                "SELECT min(id) AS lo FROM t",
                vec![aggregate("lo", Aggregate::Min, "id")],
            ),
            (
                "SELECT t.max_id, MAX(t.v) FROM t",
                vec![
                    col("max_id", "max_id"),
                    aggregate("max", Aggregate::Max, "v"),
                ],
            ),
            (
                "SELECT name, count(*), avg(age) FROM t GROUP BY name",
                vec![
                    col("name", "name"),
                    count("count"),
                    aggregate("avg", Aggregate::Avg, "age"),
                ],
            ),
        ] {
            let described = pipeline_projection(sql).unwrap_or_else(|| panic!("{sql}"));
            assert_eq!(described.columns, expected, "{sql}");
        }
        // The engine's result types, from the argument's.
        for (function, argument, result) in [
            (Aggregate::Sum, PgType::Int2, Some(PgType::Int8)),
            (Aggregate::Sum, PgType::Int4, Some(PgType::Int8)),
            (Aggregate::Sum, PgType::Int8, Some(PgType::Int8)),
            (Aggregate::Sum, PgType::Float8, Some(PgType::Float8)),
            (Aggregate::Sum, PgType::Numeric, Some(PgType::Numeric)),
            (Aggregate::Sum, PgType::Float4, None),
            (Aggregate::Avg, PgType::Int4, Some(PgType::Float8)),
            (Aggregate::Min, PgType::Date, Some(PgType::Date)),
            (Aggregate::Max, PgType::Text, Some(PgType::Text)),
        ] {
            assert_eq!(
                function.result_pg_type(&argument),
                result,
                "{function:?}({argument:?})"
            );
        }
    }

    #[test]
    fn leaves_shapes_it_cannot_know_undescribed() {
        for sql in [
            "SELECT * FROM t",
            "SELECT sum(id + 1) FROM t",
            "SELECT sum(DISTINCT id) FROM t",
            "SELECT sum(*) FROM t",
            "SELECT count(*) OVER () FROM t",
            "SELECT stddev(id) FROM t",
            "SELECT sum(id) FILTER (WHERE id > 1) FROM t",
            "SELECT 1 FROM t",
            "SELECT id + 1 FROM t",
            "SELECT a.id FROM t a JOIN u b ON a.id = b.id",
            "SELECT id FROM t UNION SELECT id FROM u",
            "WITH c AS (SELECT id FROM t) SELECT id FROM c",
            "SELECT id FROM (SELECT id FROM t) s",
            "SELECT count(*) FROM vector_search('t', '[1,2]', 5)",
            "INSERT INTO t VALUES (1)",
            "not sql",
        ] {
            assert_eq!(pipeline_projection(sql), None, "{sql}");
        }
    }
}
