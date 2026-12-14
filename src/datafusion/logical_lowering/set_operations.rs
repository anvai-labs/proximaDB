//! Correct multiset semantics at the DataFusion plan boundary.
//!
//! The pinned DataFusion builder turns INTERSECT ALL / EXCEPT ALL into
//! membership joins. A right row must instead match at most one left row.

use datafusion::common::{Column, JoinConstraint, NullEquality, tree_node::Transformed};
use datafusion::error::{DataFusionError, Result};
use datafusion::functions_window::expr_fn::row_number;
use datafusion::logical_expr::type_coercion::binary::comparison_coercion;
use datafusion::logical_expr::{
    Distinct, Expr, ExprFunctionExt, ExprSchemable, Join, JoinType, LogicalPlan, Projection, Window,
};
use datafusion::prelude::{DataFrame, SQLOptions, SessionContext};
use datafusion::sql::parser::Statement;
use datafusion::sql::sqlparser::ast::{
    self, LimitClause, Offset, OffsetRows, Query, SetExpr, SetOperator, SetQuantifier, VisitMut,
    VisitorMut,
};
use std::ops::ControlFlow;
use std::sync::Arc;

// DataFusion 7e7ae72 emits this exact null-safe, positional, all-column
// join for set operations. The DISTINCT form first deduplicates the left.
// Run this on unoptimized SQL plans only, before decorrelation or rewrites.
fn is_positional_set(join: &Join) -> bool {
    if !matches!(join.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
        || join.null_equality != NullEquality::NullEqualsNull
        || join.join_constraint != JoinConstraint::On
        || join.null_aware
        || join.filter.is_some()
        || join.on.is_empty()
        || join.on.len() != join.left.schema().fields().len()
        || join.on.len() != join.right.schema().fields().len()
    {
        return false;
    }
    join.on
        .iter()
        .zip(
            join.left
                .schema()
                .columns()
                .into_iter()
                .zip(join.right.schema().columns()),
        )
        .all(|((l, r), (a, b))| *l == Expr::Column(a) && *r == Expr::Column(b))
}

fn enumerate(input: Arc<LogicalPlan>, keys: Vec<Expr>, name: &str) -> Result<Arc<LogicalPlan>> {
    let ordinal = row_number().partition_by(keys).build()?.alias(name);
    Ok(Arc::new(LogicalPlan::Window(Window::try_new(
        vec![ordinal],
        input,
    )?)))
}

// Windows sort using Arrow total order, while joins coalesce signed zero.
// Normalize only the window key so a hidden number never resets within a
// match class. Leave the user-visible values and the SQL function registry alone.
fn partition_key(key: Expr, ty: &arrow_schema::DataType) -> Expr {
    use datafusion::common::float_semantics::{has_float_leaf, normalize_floats};
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    if !has_float_leaf(ty) {
        return key;
    }
    let group = create_udf(
        "__px_set_group_key",
        vec![ty.clone()],
        ty.clone(),
        Volatility::Immutable,
        Arc::new(|values| {
            Ok(match &values[0] {
                ColumnarValue::Scalar(scalar) => ColumnarValue::Scalar(scalar.clone().normalize()),
                ColumnarValue::Array(array) => ColumnarValue::Array(normalize_floats(array)),
            })
        }),
    );
    group.call(vec![key])
}

/// For a tuple with counts L and R, pair occurrences (row, 1), (row, 2),
/// etc. The semi join emits min(L, R) and the anti join emits max(L-R, 0).
/// Every row in a partition compares equal after join coercion. No tie
/// ordering is needed. Remove both private columns before exposing the result.
fn match_occurrences(mut join: Join) -> Result<LogicalPlan> {
    let visible = Arc::clone(&join.schema);
    let mut left = Vec::with_capacity(join.on.len());
    let mut right = Vec::with_capacity(join.on.len());
    for (l, r) in &join.on {
        let lt = l.get_type(join.left.schema())?;
        let rt = r.get_type(join.right.schema())?;
        let ty = comparison_coercion(&lt, &rt).ok_or_else(|| {
            DataFusionError::Plan(format!(
                "set operands have incompatible types {lt} and {rt}"
            ))
        })?;
        left.push(partition_key(
            l.clone().cast_to(&ty, join.left.schema())?,
            &ty,
        ));
        right.push(partition_key(
            r.clone().cast_to(&ty, join.right.schema())?,
            &ty,
        ));
    }
    let names: std::collections::HashSet<_> = join
        .left
        .schema()
        .fields()
        .iter()
        .chain(join.right.schema().fields())
        .map(|field| field.name().as_str())
        .collect();
    let mut index = 0;
    let mut next_name = || loop {
        let name = format!("__px_occurrence_{index}");
        index += 1;
        if !names.contains(name.as_str()) {
            break name;
        }
    };
    let a = next_name();
    let b = next_name();
    join.left = enumerate(join.left, left, &a)?;
    join.right = enumerate(join.right, right, &b)?;
    join.on.push((
        Expr::Column(Column::from_name(a)),
        Expr::Column(Column::from_name(b)),
    ));
    let matched = LogicalPlan::Join(join).recompute_schema()?;
    let fields = visible.columns().into_iter().map(Expr::Column).collect();
    Ok(LogicalPlan::Projection(Projection::try_new_with_schema(
        fields,
        Arc::new(matched),
        visible,
    )?))
}

/// The algebra frontend already identified the operation. Require the
/// known builder shape here to make a change in the dependency visible.
pub(super) fn lower_all(plan: LogicalPlan) -> Result<LogicalPlan> {
    match plan {
        LogicalPlan::Join(join) if is_positional_set(&join) => match_occurrences(join),
        _ => Err(DataFusionError::Plan(
            "unexpected DataFusion ALL set operation".into(),
        )),
    }
}

// Both (SELECT DISTINCT ...) EXCEPT ALL ... and SELECT ... EXCEPT ...
// otherwise become exactly the same join over Distinct. Keep a query
// boundary on the ALL operand until the plan is lowered. OFFSET 0 is
// an identity and the optimizer removes it. This matters when comparison
// coercion maps two previously distinct rows to the same key.
fn distinct_input(mut expr: &SetExpr) -> bool {
    while let SetExpr::Query(q) = expr {
        expr = q.body.as_ref();
    }
    match expr {
        SetExpr::Select(s) => s.distinct.is_some(),
        SetExpr::SetOperation {
            op: SetOperator::Union,
            set_quantifier,
            ..
        } => !matches!(
            set_quantifier,
            SetQuantifier::All | SetQuantifier::AllByName
        ),
        _ => false,
    }
}

fn preserve_input(input: &mut Box<SetExpr>) -> &mut SetExpr {
    // Move the subtree into a query without cloning potentially nested sets.
    let mut q = Box::new(Query {
        body: Box::new(SetExpr::Table(Box::new(ast::Table {
            table_name: None,
            schema_name: None,
        }))),
        limit_clause: Some(LimitClause::LimitOffset {
            limit: None,
            offset: Some(Offset {
                value: ast::Expr::Value(ast::Value::Number("0".into(), false).into()),
                rows: OffsetRows::None,
            }),
            limit_by: vec![],
        }),
        with: None,
        order_by: None,
        fetch: None,
        locks: vec![],
        for_clause: None,
        settings: None,
        format_clause: None,
        pipe_operators: vec![],
    });
    std::mem::swap(&mut q.body, input);
    **input = SetExpr::Query(q);
    let SetExpr::Query(q) = input.as_mut() else {
        unreachable!()
    };
    q.body.as_mut()
}

#[derive(Default)]
struct AllSets {
    found: bool,
}
impl VisitorMut for AllSets {
    type Break = ();

    fn post_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        // Parenthesized queries have already been visited. Walk the operators
        // at this level, including chains without parentheses.
        let mut pending = vec![query.body.as_mut()];
        while let Some(expr) = pending.pop() {
            let SetExpr::SetOperation {
                op,
                set_quantifier,
                left,
                right,
            } = expr
            else {
                continue;
            };
            pending.push(right);
            if matches!(op, SetOperator::Intersect | SetOperator::Except)
                && *set_quantifier == SetQuantifier::All
            {
                self.found = true;
                if distinct_input(left) {
                    pending.push(preserve_input(left));
                    continue;
                }
            }
            pending.push(left);
        }
        ControlFlow::Continue(())
    }
}

/// Preserve the session dialect, planning checks and execution path used
/// by SessionContext::sql, with one parse for prepared and fallback SQL.
pub(crate) async fn engine_sql(ctx: &SessionContext, sql: &str) -> Result<DataFrame> {
    // Negative fast path only. A quoted name, string or comment may pass
    // this check. Only the parsed set quantifier can enable the rewrite.
    let mentions = |keyword: &[u8]| {
        sql.as_bytes()
            .windows(keyword.len())
            .any(|part| part.eq_ignore_ascii_case(keyword))
    };
    if !mentions(b"ALL") || !(mentions(b"INTERSECT") || mentions(b"EXCEPT")) {
        return ctx.sql(sql).await;
    }

    ctx.execute_logical_plan(parse_plan(ctx, sql, false).await?)
        .await
}

/// Prepare a query without invoking DDL, DML, COPY or another physical engine.
#[cfg(feature = "native-sql-tiles")]
pub(crate) async fn read_only_plan(ctx: &SessionContext, sql: &str) -> Result<LogicalPlan> {
    parse_plan(ctx, sql, true).await
}

// This check belongs before AST lowering. A plan alone cannot distinguish
// a lock or sample from an ordinary scan if the SQL planner discarded it.
#[cfg(feature = "native-sql-tiles")]
struct PublishedClauses;

#[cfg(feature = "native-sql-tiles")]
impl VisitorMut for PublishedClauses {
    type Break = &'static str;

    fn post_visit_expr(&mut self, expr: &mut ast::Expr) -> ControlFlow<Self::Break> {
        // The generic SQL parser starts all integer constants at Int64.
        // PostgreSQL starts integral CASE arms at INT4 when they fit.
        // Normalize the syntax before the common branch type is chosen:
        // SUM(INT4) is BIGINT, whereas SUM(BIGINT) is NUMERIC. Rewriting
        // an already bound i64 would incorrectly narrow explicit casts.
        fn arm(value: &mut ast::Expr) {
            let integral = match value {
                ast::Expr::Value(v) => {
                    matches!(&v.value,ast::Value::Number(s,false) if s.parse::<i32>().is_ok())
                }
                ast::Expr::UnaryOp {
                    op: ast::UnaryOperator::Minus,
                    expr,
                } => matches!(expr.as_ref(),ast::Expr::Value(v)
                    if matches!(&v.value,ast::Value::Number(s,false) if s.parse::<u32>().is_ok_and(|n|n<=i32::MIN.unsigned_abs()))),
                _ => false,
            };
            if integral {
                *value = ast::Expr::Cast {
                    kind: ast::CastKind::Cast,
                    expr: Box::new(value.clone()),
                    data_type: ast::DataType::Integer(None),
                    format: None,
                };
            }
        }
        if let ast::Expr::Case {
            conditions,
            else_result,
            ..
        } = expr
        {
            for branch in conditions {
                arm(&mut branch.result);
            }
            if let Some(value) = else_result {
                arm(value);
            }
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<Self::Break> {
        if !query.locks.is_empty() || query.for_clause.is_some() {
            return ControlFlow::Break("locking and FOR clauses");
        }
        if !query.pipe_operators.is_empty()
            || query.settings.is_some()
            || query.format_clause.is_some()
        {
            return ControlFlow::Break("query modifiers");
        }
        if query
            .fetch
            .as_ref()
            .is_some_and(|f| f.with_ties || f.percent)
        {
            return ControlFlow::Break("FETCH WITH TIES or PERCENT");
        }
        ControlFlow::Continue(())
    }
    fn pre_visit_table_factor(&mut self, table: &mut ast::TableFactor) -> ControlFlow<Self::Break> {
        match table {
            ast::TableFactor::Table {
                sample: Some(_), ..
            }
            | ast::TableFactor::Derived {
                sample: Some(_), ..
            } => ControlFlow::Break("TABLESAMPLE"),
            ast::TableFactor::Table {
                args,
                version,
                partitions,
                with_ordinality,
                json_path,
                with_hints,
                index_hints,
                ..
            } if args.is_some()
                || version.is_some()
                || !partitions.is_empty()
                || *with_ordinality
                || json_path.is_some()
                || !with_hints.is_empty()
                || !index_hints.is_empty() =>
            {
                ControlFlow::Break("external table modifiers")
            }
            _ => ControlFlow::Continue(()),
        }
    }
}

async fn parse_plan(ctx: &SessionContext, sql: &str, query_only: bool) -> Result<LogicalPlan> {
    let state = ctx.state();
    let dialect = state.config().options().sql_parser.dialect;
    let mut statement = state.sql_to_statement(sql, &dialect)?;
    if query_only
        && !matches!(&statement, Statement::Statement(s) if matches!(s.as_ref(), ast::Statement::Query(_)))
    {
        return Err(DataFusionError::Plan(
            "expected a single read-only query".into(),
        ));
    }
    let mut sets = AllSets::default();
    let mut inner = &mut statement;
    while let Statement::Explain(explain) = inner {
        inner = &mut explain.statement;
    }
    if let Statement::Statement(stmt) = inner {
        #[cfg(feature = "native-sql-tiles")]
        if query_only && let ControlFlow::Break(reason) = stmt.visit(&mut PublishedClauses) {
            return Err(DataFusionError::NotImplemented(format!(
                "published SQL does not implement {reason}"
            )));
        }
        let _ = stmt.visit(&mut sets);
    }
    let plan = state.statement_to_plan(statement).await?;
    SQLOptions::new()
        .with_allow_ddl(!query_only)
        .with_allow_dml(!query_only)
        .with_allow_copy(!query_only)
        .with_allow_statements(!query_only)
        .verify_plan(&plan)?;
    Ok(if sets.found {
        multiset_plan(plan)?
    } else {
        plan
    })
}

fn multiset_plan(plan: LogicalPlan) -> Result<LogicalPlan> {
    Ok(plan
        .transform_up_with_subqueries(|node| match node {
            LogicalPlan::Join(join)
                if is_positional_set(&join)
                    && !matches!(join.left.as_ref(), LogicalPlan::Distinct(Distinct::All(_))) =>
            {
                Ok(Transformed::yes(match_occurrences(join)?))
            }
            other => Ok(Transformed::no(other)),
        })?
        .data)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn count(ctx: &SessionContext, sql: &str) -> usize {
        let frame = engine_sql(ctx, sql).await.unwrap();
        assert_eq!(frame.schema().fields().len(), 1, "{sql}");
        frame
            .collect()
            .await
            .unwrap()
            .iter()
            .map(|b| b.num_rows())
            .sum()
    }

    #[tokio::test]
    async fn all_set_operations_explain_the_same_plan_the_engine_uses() {
        let ctx = SessionContext::new();
        for prefix in ["EXPLAIN", "EXPLAIN ANALYZE"] {
            for (op, numbered) in [("eXcEpT /* gap */ aLl", true), ("EXCEPT /* ALL */", false)] {
                let sql = format!(
                    "{prefix} WITH t(x) AS (VALUES(1),(1),(1)) SELECT x FROM t {op} SELECT 1 AS y"
                );
                let output = engine_sql(&ctx, &sql)
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                let found = output.iter().any(|batch| {
                    (0..batch.num_rows()).any(|i| {
                        datafusion::common::ScalarValue::try_from_array(batch.column(1), i)
                            .unwrap()
                            .to_string()
                            .contains("__px_occurrence_")
                    })
                });
                assert_eq!(found, numbered, "{sql}");
            }
        }
    }

    #[tokio::test]
    async fn all_set_operations_share_join_equivalence_for_window_keys() {
        let ctx = SessionContext::new();
        for (left, right, expected) in [
            (
                "SELECT CAST(x AS DOUBLE) AS x FROM (VALUES ('-0'),('0')) a(x)",
                "SELECT CAST('0' AS DOUBLE)",
                [1, 1],
            ),
            // Two distinct i64 values compare equal after conversion to binary64.
            (
                "SELECT * FROM (VALUES (9007199254740992),(9007199254740993)) a(x)",
                "SELECT CAST(9007199254740992 AS DOUBLE)",
                [1, 1],
            ),
            // Input DISTINCT runs before the set operator's comparison casts.
            (
                "SELECT DISTINCT * FROM (VALUES(9007199254740992),(9007199254740993)) a(x)",
                "SELECT CAST(9007199254740992 AS DOUBLE) AS other",
                [1, 1],
            ),
            (
                "(SELECT 9007199254740992 AS x UNION SELECT 9007199254740993 AS x)",
                "SELECT CAST(9007199254740992 AS DOUBLE) AS other",
                [1, 1],
            ),
            (
                "SELECT NULL FROM (VALUES (1),(2),(3))",
                "SELECT NULL",
                [1, 2],
            ),
            ("SELECT 1 WHERE false", "SELECT 1", [0, 0]),
            ("SELECT 1", "SELECT 1 WHERE false", [0, 1]),
        ] {
            for (op, n) in ["INTERSECT ALL", "EXCEPT ALL"].into_iter().zip(expected) {
                let sql = format!("{left} {op} {right}");
                assert_eq!(count(&ctx, &sql).await, n, "{sql}");
            }
        }
    }

    #[tokio::test]
    async fn all_set_operations_handle_nested_scopes_and_leave_membership_alone() {
        let ctx = SessionContext::new();
        let source = "WITH t(k) AS (VALUES(1),(1),(2)), b(k) AS (VALUES(1))";
        for (body, n) in [
            (
                "SELECT 9007199254740992 AS x UNION SELECT 9007199254740993 AS x EXCEPT ALL SELECT CAST(9007199254740992 AS DOUBLE) AS other",
                1,
            ),
            (
                "SELECT k FROM t EXCEPT SELECT k FROM b UNION ALL SELECT k FROM t EXCEPT ALL SELECT k FROM b",
                3,
            ),
            (
                "SELECT * FROM t EXCEPT ALL (SELECT * FROM t EXCEPT ALL SELECT * FROM b)",
                1,
            ),
            (
                "SELECT * FROM t WHERE k = (SELECT k FROM t INTERSECT ALL SELECT k FROM b)",
                2,
            ),
            (
                "SELECT * FROM t WHERE k NOT IN (SELECT k FROM t EXCEPT ALL SELECT k FROM b)",
                0,
            ),
            (
                "SELECT * FROM t LEFT SEMI JOIN b ON t.k IS NOT DISTINCT FROM b.k",
                2,
            ),
            (
                "SELECT * FROM t LEFT ANTI JOIN b ON t.k IS NOT DISTINCT FROM b.k",
                1,
            ),
            ("SELECT * FROM t WHERE k IN (SELECT k FROM b)", 2),
            ("SELECT * FROM t WHERE k NOT IN (SELECT k FROM b)", 1),
            ("SELECT * FROM t UNION ALL SELECT * FROM b", 4),
        ] {
            let sql = format!("{source} {body}");
            assert_eq!(count(&ctx, &sql).await, n, "{sql}");
            // Exercise the same predicates while a sibling really activates
            // the ALL rewrite. Otherwise a fast path can mask join rewrites.
            let paired = format!(
                "{source} ({body}) UNION ALL (SELECT k FROM t INTERSECT ALL SELECT k FROM b)"
            );
            assert_eq!(count(&ctx, &paired).await, n + 1, "{paired}");
        }
    }
}
