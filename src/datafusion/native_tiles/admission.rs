//! Classify the bound expressions before folding constants. The scheduler
//! can stream fixed-state kernels and bounded scalar outputs. Expansion,
//! retained input arrays and unsupported aggregate states need other tiles.

use datafusion::{
    common::tree_node::{TreeNode, TreeNodeRecursion},
    error::{DataFusionError, Result},
    logical_expr::{Expr, LogicalPlan},
};

fn aggregate(name: &str, distinct: bool) -> bool {
    match name {
        "avg" | "mean" | "stddev_samp" | "stddev_pop" | "stddev" | "var_pop" | "var_samp"
        | "variance" => !distinct,
        "min" | "max" | "sum" | "count" | "grouping" | "bool_and" | "bool_or" => true,
        _ => false,
    }
}

fn scalar(name: &str) -> bool {
    if name.starts_with("__px_decimal_") || name.starts_with("__px_checked_") {
        return true;
    }
    matches!(
        name,
        "__px_set_group_key"
            | "__px_canonical_float"
            | "__px_varchar"
            | "__px_round_integer"
            | "__px_unbounded_numeric"
            | "__px_numeric_divide"
            | "__px_scale_integer"
            | "abs"
            | "ceil"
            | "floor"
            | "signum"
            | "round"
            | "trunc"
            | "sqrt"
            | "coalesce"
            | "nullif"
            | "greatest"
            | "least"
            | "substr"
            | "substring"
            | "upper"
            | "lower"
            | "length"
            | "character_length"
            | "char_length"
            | "concat"
            | "concat_ws"
            | "btrim"
            | "ltrim"
            | "rtrim"
            | "left"
            | "right"
            | "starts_with"
            | "date_part"
            | "date_trunc"
            | "to_date"
            | "current_date"
    )
}

pub(super) fn validate(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        for expression in node.expressions() {
            expression.apply(|part| {
                let unsupported = match part {
                    Expr::ScalarFunction(f) if !scalar(f.name()) => Some(f.name()),
                    Expr::AggregateFunction(f) if !aggregate(f.func.name(), f.params.distinct) => {
                        Some(f.func.name())
                    }
                    Expr::WindowFunction(f) if f.params.distinct => Some(f.fun.name()),
                    // The compiled evaluator hides a LEAD/LAG default from
                    // its argument list. A wide default can fill the entire
                    // partition. Decline it until it has a reservation.
                    Expr::WindowFunction(f)
                        if matches!(f.fun.name(), "lead" | "lag")
                            && f.params.args.len() > 2 && matches!(node, LogicalPlan::Window(w)
                                if datafusion::logical_expr::ExprSchemable::get_type(part, w.input.schema())
                                    .ok().is_none_or(|ty| super::budget::variable(&ty))) =>
                    {
                        Some(f.fun.name())
                    }
                    Expr::WindowFunction(f)
                        if !aggregate(f.fun.name(), f.params.distinct)
                            && !matches!(
                                f.fun.name(),
                                "rank"
                                    | "row_number"
                                    | "dense_rank"
                                    | "percent_rank"
                                    | "cume_dist"
                                    | "lag"
                                    | "lead"
                                    | "first_value"
                                    | "last_value"
                            ) =>
                    {
                        Some(f.fun.name())
                    }
                    _ => None,
                };
                if let Some(name) = unsupported {
                    return Err(DataFusionError::NotImplemented(format!(
                        "no bounded native implementation for {name} with these modifiers"
                    )));
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}
