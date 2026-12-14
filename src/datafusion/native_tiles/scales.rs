//! Propagate SQL display scales only when a consumer needs them.
//! A public Arrow decimal always has a fixed scale. Before optimization,
//! a derived AVG or statistic that feeds another decimal calculation can
//! instead finalize one accumulator as (value, display scale). Immediately
//! unpack it, drop private columns at the last consumer and preserve all
//! original names. No scale is inferred from trailing zeros.
use super::{
    average::Average,
    moments::Statistic,
    numeric::{self, OUTPUT, SCALE, pad},
};
use arrow_array::{ArrayRef, Decimal128Array, StructArray};
use arrow_schema::{DataType, Field, Fields};
use datafusion::{
    common::{
        Column, DFSchema, ScalarValue,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    error::{DataFusionError, Result},
    functions::core::expr_fn::get_field,
    logical_expr::{
        Aggregate, AggregateUDF, Expr, LogicalPlan, Projection, function::AccumulatorArgs,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub(super) const DISPLAY: DataType = DataType::Decimal128(2, 0);
type Exact = Option<(i128, i8)>;
#[derive(Debug, Hash, Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    Value,
    Pair,
}

fn fields() -> Fields {
    Fields::from(vec![
        Field::new("value", OUTPUT, true),
        Field::new("scale", DISPLAY, true),
    ])
}

impl Format {
    pub(super) fn output(self) -> DataType {
        match self {
            Self::Value => OUTPUT,
            Self::Pair => DataType::Struct(fields()),
        }
    }
    pub(super) fn plain(self, args: &mut AccumulatorArgs) {
        if self == Self::Pair {
            args.return_field = Arc::new(args.return_field.as_ref().clone().with_data_type(OUTPUT));
        }
    }
    pub(super) fn array(
        self,
        rows: impl ExactSizeIterator<Item = Result<Exact>>,
    ) -> Result<ArrayRef> {
        let mut values = Decimal128Array::builder(rows.len()).with_data_type(OUTPUT);
        let mut scales = (self == Self::Pair)
            .then(|| Decimal128Array::builder(rows.len()).with_data_type(DISPLAY));
        for row in rows {
            let row = row?;
            values.append_option(row.map(pad).transpose()?);
            if let Some(s) = &mut scales {
                s.append_option(row.map(|(_, v)| i128::from(v)));
            }
        }
        let values = Arc::new(values.finish());
        if let Some(mut s) = scales {
            Ok(Arc::new(StructArray::try_new(
                fields(),
                vec![values, Arc::new(s.finish())],
                None,
            )?))
        } else {
            Ok(values)
        }
    }
    pub(super) fn scalar(self, row: Exact) -> Result<ScalarValue> {
        match self {
            Self::Value => Ok(ScalarValue::Decimal128(
                row.map(pad).transpose()?,
                38,
                SCALE,
            )),
            Self::Pair => ScalarValue::try_from_array(&self.array(std::iter::once(Ok(row)))?, 0),
        }
    }
}

type Need = BTreeSet<usize>;
type Provided = BTreeMap<usize, usize>;

fn column(schema: &DFSchema, i: usize) -> Expr {
    let (qualifier, field) = schema.qualified_field(i);
    Expr::Column(Column::new(qualifier.cloned(), field.name().clone()))
}
fn index(mut e: &Expr, schema: &DFSchema) -> Option<usize> {
    while let Expr::Alias(a) = e {
        e = a.expr.as_ref();
    }
    let Expr::Column(c) = e else { return None };
    let i = schema.index_of_column(c).ok()?;
    (schema.field(i).data_type() == &OUTPUT).then_some(i)
}

struct Names(BTreeSet<String>);
impl Names {
    fn next(&mut self) -> String {
        let mut id = self.0.len();
        loop {
            let s = format!("__px_private_scale_{id}");
            if self.0.insert(s.clone()) {
                return s;
            }
            id += 1;
        }
    }
}

fn project(input: LogicalPlan, exprs: Vec<Expr>) -> Result<LogicalPlan> {
    Projection::try_new(exprs, Arc::new(input)).map(LogicalPlan::Projection)
}

fn pack(mut agg: Aggregate, wanted: &Need, names: &mut Names) -> Result<(LogicalPlan, Provided)> {
    let mut extra = Provided::new();
    let width = agg.schema.fields().len();
    let off = width - agg.aggr_expr.len();
    let mut output = (0..width)
        .map(|i| column(&agg.schema, i))
        .collect::<Vec<_>>();
    for &i in wanted {
        if i < off || agg.schema.field(i).data_type() != &OUTPUT {
            continue;
        }
        let mut e = &mut agg.aggr_expr[i - off];
        while let Expr::Alias(a) = e {
            e = &mut a.expr;
        }
        let Expr::AggregateFunction(f) = e else {
            continue;
        };
        if f.func.inner().is::<Average>() {
            let mut avg = Average::new();
            avg.2 = Format::Pair;
            f.func = Arc::new(AggregateUDF::from(avg));
        } else if let Some(old) = f.func.inner().downcast_ref::<Statistic>() {
            let mut stat = old.clone();
            stat.format = Format::Pair;
            f.func = Arc::new(AggregateUDF::from(stat));
        } else {
            continue;
        }
        let (q, field) = agg.schema.qualified_field(i);
        let source = output[i].clone();
        output[i] =
            get_field(source.clone(), "value").alias_qualified(q.cloned(), field.name().clone());
        extra.insert(i, output.len());
        output.push(get_field(source, "scale").alias(names.next()));
    }
    if extra.is_empty() {
        return Ok((LogicalPlan::Aggregate(agg), extra));
    }
    let rebuilt = Aggregate::try_new(agg.input, agg.group_expr, agg.aggr_expr)?;
    Ok((project(LogicalPlan::Aggregate(rebuilt), output)?, extra))
}

// Only a direct value dependency carries scale through a projection.
// A cast to DECIMAL(p,s) owns its declared scale. Never add a private
// field to a grouping, DISTINCT, set comparison or join key.
fn lower(plan: LogicalPlan, wanted: &Need, names: &mut Names) -> Result<(LogicalPlan, Provided)> {
    use LogicalPlan as P;
    let plan = plan
        .map_subqueries(|p| Ok(Transformed::yes(lower(p, &Need::new(), names)?.0)))?
        .data;
    if !matches!(
        &plan,
        P::Projection(_) | P::SubqueryAlias(_) | P::Filter(_) | P::Sort(_) | P::Limit(_)
    ) {
        let p = plan
            .map_children(|p| Ok(Transformed::yes(lower(p, &Need::new(), names)?.0)))?
            .data;
        if let P::Aggregate(a) = p {
            return pack(a, wanted, names);
        }
        return Ok((p, Provided::new()));
    }
    let input = plan.inputs()[0];
    let schema = input.schema().clone();
    let mut needs = Need::new();
    if let P::Projection(p) = &plan {
        for &i in wanted {
            if let Some(j) = index(&p.expr[i].clone().unalias(), &schema) {
                needs.insert(j);
            }
        }
    } else {
        needs.extend(wanted);
    }
    let exprs = plan.expressions();
    for e in &exprs {
        e.apply(|part| {
            if let Some(args) = numeric::operands(part) {
                needs.extend(args.iter().filter_map(|v| index(v, &schema)));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    let (child, provided) = lower(input.clone(), &needs, names)?;
    if provided.is_empty() {
        return Ok((plan.with_new_exprs(exprs, vec![child])?, provided));
    }
    let extended = child.schema();
    let lookup = |e: &Expr| {
        index(e, &schema)
            .and_then(|i| provided.get(&i))
            .map(|&j| column(extended, j))
    };
    let mut rewritten = Vec::new();
    let projection = matches!(plan, P::Projection(_));
    for expr in exprs {
        let name = projection.then(|| expr.name_for_alias()).transpose()?;
        let update = expr.transform_up(|e| {
            if let Some(bound) = numeric::rebind(&e, extended, lookup, false)? {
                Ok(Transformed::yes(bound))
            } else {
                Ok(Transformed::no(e))
            }
        })?;
        let mut e = update.data;
        if update.transformed
            && let Some(name) = name
        {
            e = e.alias_if_changed(name)?;
        }
        rewritten.push(e);
    }
    let mut extra = Provided::new();
    if projection {
        for &i in wanted {
            let raw = rewritten[i].clone().unalias();
            let scale = if let Some(s) = lookup(&raw) {
                Some(s)
            } else {
                numeric::rebind(&raw, extended, lookup, true)?
            };
            if let Some(e) = scale {
                extra.insert(i, rewritten.len());
                rewritten.push(e.alias(names.next()));
            }
        }
        return Ok((project(child, rewritten)?, extra));
    }
    let width = plan.schema().fields().len();
    let p = plan.with_new_exprs(rewritten, vec![child])?;
    if provided.keys().all(|i| wanted.contains(i)) {
        return Ok((p, provided));
    }
    let mut exprs = (0..width)
        .map(|i| column(p.schema(), i))
        .collect::<Vec<_>>();
    for (&i, &j) in &provided {
        if wanted.contains(&i) {
            extra.insert(i, exprs.len());
            exprs.push(column(p.schema(), j));
        }
    }
    Ok((project(p, exprs)?, extra))
}

pub(super) fn bind(plan: LogicalPlan) -> Result<LogicalPlan> {
    let mut names = Names(BTreeSet::new());
    let mut needed = false;
    plan.apply_with_subqueries(|p| {
        names
            .0
            .extend(p.schema().fields().iter().map(|f| f.name().clone()));
        for expr in p.expressions() {
            expr.apply(|e| {
                if let Some(args) = numeric::operands(e)
                    && args
                        .iter()
                        .any(|a| matches!(a, Expr::Column(_) | Expr::Alias(_)))
                {
                    needed = true;
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if !needed {
        return Ok(plan);
    }
    let schema = plan.schema().clone();
    let (plan, extra) = lower(plan, &Need::new(), &mut names)?;
    if !extra.is_empty() || schema.as_arrow() != plan.schema().as_arrow() {
        return Err(DataFusionError::Internal(
            "display scale changed output schema".into(),
        ));
    }
    Ok(plan)
}
