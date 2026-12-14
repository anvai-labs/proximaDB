//! Preflight and type rules for the opt-in PostgreSQL published-table dialect.
//! Keep syntax checks ahead of SQL lowering and normalize typed comparison
//! keys ahead of optimization. Both protocol paths use this same entry point.
use super::result_labels::Labels;
use super::set_operations::{parse_plan, partition_key};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::error::Result;
use datafusion::logical_expr::{Expr, ExprSchemable, LogicalPlan};
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::{self, Query, VisitorMut};
use std::ops::ControlFlow;

/// Prepare a query without invoking DDL, DML, COPY or another physical engine.
pub(crate) async fn read_only_plan(
    ctx: &SessionContext,
    sql: &str,
) -> Result<(LogicalPlan, Labels)> {
    let mut labels = Labels::default();
    let plan = parse_plan(ctx, sql, true, |stmt| labels.capture(stmt, sql)).await?;
    Ok((normalize_order(plan)?, labels))
}

// NULLIF returns the original input on a non-match. Canonicalize
// comparison keys only, including a simple CASE's WHEN operands.
pub(crate) fn normalize_float_comparisons(
    expr: &mut Expr,
    schema: &datafusion::common::DFSchema,
) -> Result<bool> {
    use datafusion::logical_expr::expr_fn::when;
    let mut changed = false;
    let mut normalize = |key: &mut Expr| -> Result<()> {
        if let Ok(ty) = key.get_type(schema)
            && ty.is_floating()
        {
            *key = partition_key(key.clone(), &ty);
            changed = true;
        }
        Ok(())
    };
    match expr {
        Expr::Case(c) if c.expr.is_some() => {
            if let Some(key) = c.expr.as_mut() {
                normalize(key)?;
            }
            for (key, _) in &mut c.when_then_expr {
                normalize(key)?;
            }
        }
        Expr::ScalarFunction(f) if f.name() == "nullif" && f.args.len() == 2 => {
            let original = f.args[0].clone();
            for key in &mut f.args {
                normalize(key)?;
            }
            if changed {
                if original.exists(|e| Ok(matches!(e, Expr::ScalarSubquery(_))))? {
                    return Err(datafusion::error::DataFusionError::NotImplemented(
                        "scalar subquery in floating NULLIF".into(),
                    ));
                }
                let equal = f.args[0].clone().eq(f.args[1].clone());
                let null = Expr::Literal(datafusion::common::ScalarValue::Null, None);
                *expr = when(equal, null).otherwise(original)?;
            }
        }
        _ => {}
    }
    Ok(changed)
}

// An Arrow total-order key distinguishes +0 from -0. SQL orders these as
// peers. Canonicalize only comparison keys, before the optimizer infers
// equivalent orderings. The public payload, frame argument and field name
// must survive, including through a dependent projection or subquery.
fn normalize_order(plan: LogicalPlan) -> Result<LogicalPlan> {
    use datafusion::common::{DFSchema, float_semantics::has_float_leaf};
    fn normalize(key: &mut Expr, schema: &DFSchema) -> Result<bool> {
        let ty = key.get_type(schema)?;
        if has_float_leaf(&ty)
            && !matches!(key, Expr::ScalarFunction(f) if f.name()=="__px_set_group_key")
        {
            *key = partition_key(key.clone(), &ty);
            return Ok(true);
        }
        Ok(false)
    }
    let result = plan.transform_up_with_subqueries(|mut plan| {
        let mut changed = false;
        match &mut plan {
            LogicalPlan::Sort(sort) => {
                for key in &mut sort.expr {
                    changed |= normalize(&mut key.expr, sort.input.schema())?;
                }
            }
            LogicalPlan::Aggregate(aggregate) => {
                for expr in &mut aggregate.aggr_expr {
                    let original = expr.name_for_alias()?;
                    let mut raw = &mut *expr;
                    while let Expr::Alias(alias) = raw {
                        raw = &mut alias.expr;
                    }
                    if let Expr::AggregateFunction(fun) = raw
                        && fun.params.distinct
                    {
                        let mut updated = false;
                        for key in &mut fun.params.args {
                            updated |= normalize(key, aggregate.input.schema())?;
                        }
                        if updated {
                            *expr = expr.clone().alias_if_changed(original)?;
                            changed = true;
                        }
                    }
                }
            }
            LogicalPlan::Window(window) => {
                for expr in &mut window.window_expr {
                    let original = expr.name_for_alias()?;
                    let mut raw = &mut *expr;
                    while let Expr::Alias(alias) = raw {
                        raw = &mut alias.expr;
                    }
                    let Expr::WindowFunction(fun) = raw else {
                        continue;
                    };
                    let mut updated = false;
                    if fun.params.distinct {
                        for key in &mut fun.params.args {
                            updated |= normalize(key, window.input.schema())?;
                        }
                    }
                    // A window evaluator materializes its arguments before a
                    // FILTER bitmap. For strict unary aggregates the guarded
                    // argument is equivalent and excludes failing expressions
                    // from evaluation without changing peer or frame rows.
                    if let Some(predicate) = fun.params.filter.take() {
                        use datafusion::logical_expr::{WindowFunctionDefinition, expr_fn::when};
                        if !matches!(fun.fun, WindowFunctionDefinition::AggregateUDF(_))
                            || fun.params.args.len() != 1
                        {
                            return Err(datafusion::error::DataFusionError::NotImplemented(
                                "FILTER requires a unary window aggregate".into(),
                            ));
                        }
                        let arg = &mut fun.params.args[0];
                        #[allow(deprecated)]
                        let value =
                            if matches!(arg, Expr::Wildcard { .. }) && fun.fun.name() == "count" {
                                datafusion::prelude::lit(1i64)
                            } else {
                                arg.clone()
                            };
                        *arg = when(*predicate, value).end()?;
                        updated = true;
                    }
                    for key in &mut fun.params.partition_by {
                        updated |= normalize(key, window.input.schema())?;
                    }
                    for key in &mut fun.params.order_by {
                        updated |= normalize(&mut key.expr, window.input.schema())?;
                    }
                    if updated {
                        *expr = expr.clone().alias_if_changed(original)?;
                        changed = true;
                    }
                }
            }
            _ => {}
        }
        Ok(if changed {
            Transformed::yes(plan)
        } else {
            Transformed::no(plan)
        })
    })?;
    Ok(result.data)
}

// This check belongs before AST lowering. A plan alone cannot distinguish
// a lock or sample from an ordinary scan if the SQL planner discarded it.
pub(super) struct PublishedClauses;

// PostgreSQL starts integer constants at INT4 when they fit.
// Normalize value positions before finding a common type. Leave
// explicit casts, ORDER/GROUP ordinals, LIMIT and frame bounds
// alone. SUM(INT4) is BIGINT whereas SUM(BIGINT) is NUMERIC.
fn integer_literal(value: &mut ast::Expr) {
    let mut raw = &*value;
    let mut negative = false;
    loop {
        match raw {
            ast::Expr::Nested(inner)
            | ast::Expr::UnaryOp {
                op: ast::UnaryOperator::Plus,
                expr: inner,
            } => raw = inner,
            ast::Expr::UnaryOp {
                op: ast::UnaryOperator::Minus,
                expr: inner,
            } => {
                negative = !negative;
                raw = inner;
            }
            _ => break,
        }
    }
    let integral = matches!(raw,ast::Expr::Value(v)
       if matches!(&v.value,ast::Value::Number(s,false)
            if s.parse::<u32>().is_ok_and(|n|n<=i32::MAX as u32+u32::from(negative))));
    if integral {
        *value = ast::Expr::Cast {
            kind: ast::CastKind::Cast,
            expr: Box::new(value.clone()),
            data_type: ast::DataType::Integer(None),
            format: None,
        };
    }
}

impl VisitorMut for PublishedClauses {
    type Break = &'static str;

    fn post_visit_select(&mut self, select: &mut ast::Select) -> ControlFlow<Self::Break> {
        for item in &mut select.projection {
            if let ast::SelectItem::UnnamedExpr(value)
            | ast::SelectItem::ExprWithAlias { expr: value, .. } = item
            {
                integer_literal(value);
            }
        }
        ControlFlow::Continue(())
    }
    fn pre_visit_select(&mut self, select: &mut ast::Select) -> ControlFlow<Self::Break> {
        use ast::{GroupByExpr, JoinConstraint, JoinOperator as J};
        let (GroupByExpr::All(modifiers) | GroupByExpr::Expressions(_, modifiers)) =
            &select.group_by;
        if select.prewhere.is_some()
            || !select.connect_by.is_empty()
            || !modifiers.is_empty()
            || !select.lateral_views.is_empty()
            || !select.cluster_by.is_empty()
            || !select.distribute_by.is_empty()
            || !select.sort_by.is_empty()
            || select.into.is_some()
            || select.select_modifiers.is_some()
            || select.value_table_mode.is_some()
        {
            return ControlFlow::Break("SELECT modifiers");
        }
        // The common planner drops right-only values of a USING key on
        // null-extended rows. Require explicit ON and projection until a
        // merged key plus PostgreSQL's star ordering can be represented.
        for join in select.from.iter().flat_map(|t| &t.joins) {
            let constraint = match &join.join_operator {
                J::Join(c)
                | J::Inner(c)
                | J::Left(c)
                | J::LeftOuter(c)
                | J::Right(c)
                | J::RightOuter(c)
                | J::FullOuter(c)
                | J::CrossJoin(c)
                | J::Semi(c)
                | J::LeftSemi(c)
                | J::RightSemi(c)
                | J::Anti(c)
                | J::LeftAnti(c)
                | J::RightAnti(c) => c,
                _ => return ControlFlow::Break("specialized join"),
            };
            if matches!(
                constraint,
                JoinConstraint::Using(_) | JoinConstraint::Natural
            ) {
                return ControlFlow::Break("USING or NATURAL join");
            }
        }
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &mut ast::Expr) -> ControlFlow<Self::Break> {
        fn special(name: &str, value: ast::Expr) -> ast::Expr {
            ast::Expr::Function(ast::Function {
                name: ast::ObjectName::from(vec![ast::Ident::new(name)]),
                uses_odbc_syntax: false,
                parameters: ast::FunctionArguments::None,
                args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                    duplicate_treatment: None,
                    args: vec![ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(value))],
                    clauses: vec![],
                }),
                within_group: vec![],
                filter: None,
                null_treatment: None,
                over: None,
            })
        }
        use ast::{DataType as T, ExactNumberInfo as E};
        let target = match &*expr {
            ast::Expr::Cast { data_type, .. } => Some(data_type),
            ast::Expr::TypedString(t) => Some(&t.data_type),
            _ => None,
        };
        // Arrow retains nanoseconds while PostgreSQL rounds the whole
        // interval to microseconds before extracting individual fields.
        // Decline finer input until a full interval typmod is available.
        if matches!(expr, ast::Expr::Interval(_)) || matches!(target, Some(T::Interval { .. })) {
            let literal = match &*expr {
                ast::Expr::Interval(i) => i.value.as_ref(),
                ast::Expr::Cast { expr, .. } => expr.as_ref(),
                _ => return ControlFlow::Break("unsupported interval source"),
            };
            let ast::Expr::Value(v) = literal else {
                return ControlFlow::Break("nonliteral interval precision");
            };
            let ast::Value::SingleQuotedString(s) = &v.value else {
                return ControlFlow::Break("nonliteral interval precision");
            };
            if s.split('.').skip(1).any(|s| {
                let n = s.bytes().take_while(u8::is_ascii_digit).count();
                let unit = s[n..].trim_start().to_ascii_lowercase();
                let max = if unit.starts_with("micro")
                    || unit.starts_with("us")
                    || unit.starts_with("µs")
                {
                    0
                } else if unit.starts_with("milli") || unit.starts_with("ms") {
                    3
                } else {
                    6
                };
                n > max
            }) {
                return ControlFlow::Break("sub-microsecond interval precision");
            }
        }
        match target {
            Some(
                T::Char(_)
                | T::Character(_)
                | T::Varchar(Some(_))
                | T::Nvarchar(Some(_))
                | T::CharVarying(Some(_))
                | T::CharacterVarying(Some(_)),
            ) => {
                return ControlFlow::Break(
                    "fixed or length-constrained strings require PostgreSQL typmods",
                );
            }
            Some(T::Timestamp(..)) => {
                return ControlFlow::Break(
                    "explicit timestamp precision requires PostgreSQL rounding",
                );
            }
            Some(T::Decimal(n) | T::Dec(n) | T::Numeric(n))
                if matches!(n,E::PrecisionAndScale(p,s) if !(0..=24).contains(s) || *p>38 || s.unsigned_abs()>*p)
                    || matches!(n,E::Precision(p) if *p>38) =>
            {
                return ControlFlow::Break("decimal outside the exact execution envelope");
            }
            _ => {}
        }
        match expr {
            ast::Expr::Cast {
                data_type: T::Varchar(None) | T::CharacterVarying(None) | T::CharVarying(None),
                ..
            } => {
                *expr = special("__px_varchar", expr.clone());
            }
            ast::Expr::Function(fun) if matches!(fun.name.0.last(),Some(ast::ObjectNamePart::Identifier(id)) if id.value.eq_ignore_ascii_case("__px_varchar")) =>
            {
                return ControlFlow::Break("internal VARCHAR marker");
            }
            ast::Expr::Cast {
                expr: value,
                data_type: T::Numeric(E::None) | T::Decimal(E::None) | T::Dec(E::None),
                kind: ast::CastKind::Cast | ast::CastKind::DoubleColon,
                ..
            } => {
                *expr = special("__px_unbounded_numeric", value.as_ref().clone());
            }
            ast::Expr::Cast {
                expr: value,
                data_type:
                    T::Integer(_)
                    | T::Int(_)
                    | T::Int4(_)
                    | T::Int2(_)
                    | T::Int8(_)
                    | T::SmallInt(_)
                    | T::BigInt(_),
                kind: ast::CastKind::Cast | ast::CastKind::DoubleColon,
                ..
            } => {
                // Integer literals and typed bind strings already have a
                // lossless conversion. Keep their original display names.
                if !matches!(value.as_ref(), ast::Expr::Value(v) if !matches!(&v.value,ast::Value::Number(n,_) if n.parse::<i64>().is_err()))
                {
                    **value = special("__px_round_integer", value.as_ref().clone());
                }
            }
            ast::Expr::Extract { field, .. } => {
                use ast::DateTimeField as F;
                if !matches!(
                    field,
                    F::Year | F::Month | F::Day | F::Hour | F::Minute | F::Quarter | F::Week(_)
                ) {
                    return ControlFlow::Break("EXTRACT field without exact NUMERIC lowering");
                }
                *expr = ast::Expr::Cast {
                    kind: ast::CastKind::Cast,
                    expr: Box::new(expr.clone()),
                    data_type: T::Decimal(E::PrecisionAndScale(20, 0)),
                    format: None,
                };
            }
            _ => {}
        }
        match expr {
            ast::Expr::Case {
                conditions,
                else_result,
                ..
            } => {
                for branch in conditions {
                    integer_literal(&mut branch.result);
                }
                if let Some(value) = else_result {
                    integer_literal(value);
                }
            }
            ast::Expr::Function(fun) => {
                if fun.over.is_some()
                    && let Some(ast::ObjectNamePart::Identifier(id)) = fun.name.0.last()
                    && matches!(
                        id.value.to_ascii_lowercase().as_str(),
                        "lead" | "lag" | "first_value" | "last_value"
                    )
                    && let ast::FunctionArguments::List(list) = &fun.args
                    && let Some(ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(
                        ast::Expr::Value(v),
                    ))) = list.args.first()
                    && matches!(
                        v.value,
                        ast::Value::SingleQuotedString(_) | ast::Value::Null
                    )
                {
                    return ControlFlow::Break(
                        "polymorphic window function needs a typed argument",
                    );
                }
                if matches!(fun.name.0.last(), Some(ast::ObjectNamePart::Identifier(id))
                    if id.value.eq_ignore_ascii_case("date_part"))
                {
                    // Arrow Second and Millisecond discard lower units.
                    // Read the full PostgreSQL microsecond field once and
                    // divide in double precision only after the extraction.
                    let ast::FunctionArguments::List(list) = &mut fun.args else {
                        return ControlFlow::Break("DATE_PART needs a literal unit");
                    };
                    let [
                        ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(ast::Expr::Value(
                            unit,
                        ))),
                        _,
                    ] = list.args.as_mut_slice()
                    else {
                        return ControlFlow::Break("DATE_PART needs a literal unit");
                    };
                    let ast::Value::SingleQuotedString(unit) = &mut unit.value else {
                        return ControlFlow::Break("DATE_PART needs a literal unit");
                    };
                    let divisor = match unit.to_ascii_lowercase().as_str() {
                        "second" | "seconds" | "sec" | "secs" | "s" => 1_000_000,
                        "millisecond" | "milliseconds" | "ms" => 1_000,
                        "microsecond" | "microseconds" | "us" => 1,
                        "year" | "month" | "day" | "hour" | "minute" | "week" | "quarter" => 0,
                        _ => {
                            return ControlFlow::Break(
                                "DATE_PART unit without a PostgreSQL lowering",
                            );
                        }
                    };
                    if divisor != 0 {
                        *unit = "microsecond".into();
                    }
                    let seconds = ast::Expr::Cast {
                        kind: ast::CastKind::Cast,
                        expr: Box::new(expr.clone()),
                        data_type: T::DoublePrecision,
                        format: None,
                    };
                    *expr = if divisor > 1 {
                        ast::Expr::BinaryOp {
                            left: Box::new(seconds),
                            op: ast::BinaryOperator::Divide,
                            right: Box::new(ast::Expr::Value(
                                ast::Value::Number(divisor.to_string(), false).into(),
                            )),
                        }
                    } else {
                        seconds
                    };
                    return ControlFlow::Continue(());
                }
                if let ast::FunctionArguments::List(list) = &mut fun.args {
                    for arg in &mut list.args {
                        if let ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(value)) = arg {
                            integer_literal(value);
                        }
                    }
                }
            }
            ast::Expr::BinaryOp {
                op: ast::BinaryOperator::BitwiseXor | ast::BinaryOperator::PGExp,
                ..
            } => return ControlFlow::Break("PostgreSQL exponentiation is not a bitwise operation"),
            ast::Expr::BinaryOp {
                left,
                op:
                    ast::BinaryOperator::Plus
                    | ast::BinaryOperator::Minus
                    | ast::BinaryOperator::Multiply
                    | ast::BinaryOperator::Divide
                    | ast::BinaryOperator::Modulo,
                right,
            } => {
                integer_literal(left);
                integer_literal(right);
            }
            _ => {}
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
            ast::TableFactor::NestedJoin { .. } => ControlFlow::Break("parenthesized join groups"),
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
