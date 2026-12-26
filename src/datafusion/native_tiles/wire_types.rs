//! Retain PostgreSQL VARCHAR identity until the public result is bound.
//! Arrow stores both text types alike. Resolve column references by
//! ordinal before optimizers erase identity casts and aliases.
use arrow_schema::DataType;
use datafusion::common::DFSchema;
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::{Expr, LogicalPlan, ScalarUDF, Volatility, create_udf};
use std::sync::Arc;

pub(super) fn marker() -> ScalarUDF {
    create_udf(
        "__px_varchar",
        vec![DataType::Utf8],
        DataType::Utf8,
        Volatility::Immutable,
        Arc::new(|args| Ok(args[0].clone())),
    )
}

// Only an actual resolved cast can require the extra lineage pass.
// Comments, column names and literals cannot change type resolution.
pub(super) fn has_marker(plan: &LogicalPlan) -> Result<bool> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    let mut marker = false;
    plan.apply_with_subqueries(|node| {
        for e in node.expressions() {
            if e.exists(|part| {
                Ok(matches!(part,Expr::ScalarFunction(f) if f.name()=="__px_varchar"))
            })? {
                marker = true;
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(marker)
}

fn uncertain() -> DataFusionError {
    DataFusionError::NotImplemented("ambiguous VARCHAR result type".into())
}

fn agree(mut types: impl Iterator<Item = Result<bool>>) -> Result<bool> {
    let first = types.next().transpose()?.unwrap_or(false);
    for ty in types {
        if ty? != first {
            return Err(uncertain());
        }
    }
    Ok(first)
}

fn value(e: &Expr, schema: &DFSchema, columns: &[bool]) -> Result<bool> {
    let resolve = |v: &Expr| value(v, schema, columns);
    match e {
        Expr::Column(c) => columns
            .get(schema.index_of_column(c)?)
            .copied()
            .ok_or_else(uncertain),
        Expr::Alias(a) => resolve(&a.expr),
        Expr::ScalarFunction(f) if f.name() == "__px_varchar" => Ok(true),
        Expr::ScalarFunction(f) if matches!(f.name(), "coalesce" | "greatest" | "least") => {
            agree(f.args.iter().map(resolve))
        }
        Expr::WindowFunction(f)
            if matches!(f.fun.name(), "lead" | "lag" | "first_value" | "last_value") =>
        {
            let arg = f.params.args.first().ok_or_else(uncertain)?;
            if let Some(default) = f.params.args.get(2) {
                agree([resolve(arg), resolve(default)].into_iter())
            } else {
                resolve(arg)
            }
        }
        // NULLIF on VARCHAR resolves through the TEXT equality operator.
        Expr::Case(c) => agree(
            c.when_then_expr
                .iter()
                .map(|(_, v)| v.as_ref())
                .chain(c.else_expr.as_deref())
                .map(resolve),
        ),
        Expr::ScalarSubquery(s) => columns_of(&s.subquery)?
            .first()
            .copied()
            .ok_or_else(uncertain),
        _ => Ok(false),
    }
}

pub(super) fn columns_of(plan: &LogicalPlan) -> Result<Vec<bool>> {
    use LogicalPlan as P;
    let width = plan.schema().fields().len();
    let answer = match plan {
        P::Projection(p) => {
            let input = columns_of(&p.input)?;
            p.expr
                .iter()
                .map(|e| value(e, p.input.schema(), &input))
                .collect::<Result<Vec<_>>>()?
        }
        P::Aggregate(a) => {
            let input = columns_of(&a.input)?;
            a.group_expr
                .iter()
                .chain(&a.aggr_expr)
                .map(|e| value(e, a.input.schema(), &input))
                .collect::<Result<Vec<_>>>()?
        }
        P::Union(u) => {
            let arms = u
                .inputs
                .iter()
                .map(|p| columns_of(p))
                .collect::<Result<Vec<_>>>()?;
            (0..width)
                .map(|i| {
                    agree(
                        arms.iter()
                            .map(|arm| arm.get(i).copied().ok_or_else(uncertain)),
                    )
                })
                .collect::<Result<Vec<_>>>()?
        }
        P::Window(w) => {
            let mut input = columns_of(&w.input)?;
            for e in &w.window_expr {
                input.push(value(e, w.input.schema(), &input)?);
            }
            input
        }
        P::Join(j) => {
            use datafusion::logical_expr::JoinType as J;
            match j.join_type {
                J::LeftSemi | J::LeftAnti => columns_of(&j.left)?,
                J::RightSemi | J::RightAnti => columns_of(&j.right)?,
                _ => {
                    let mut a = columns_of(&j.left)?;
                    a.extend(columns_of(&j.right)?);
                    a
                }
            }
        }
        _ => match plan.inputs().as_slice() {
            [child] => columns_of(child)?,
            [] => vec![false; width],
            _ => return Err(uncertain()),
        },
    };
    if answer.len() != width {
        return Err(uncertain());
    }
    Ok(answer)
}
