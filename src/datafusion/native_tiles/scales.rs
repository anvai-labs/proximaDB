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
use datafusion::logical_expr::ExprSchemable;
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
pub(super) type Provided = BTreeMap<usize, usize>;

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
    (matches!(schema.field(i).data_type(), DataType::Decimal128(..))).then_some(i)
}

struct Names(BTreeSet<String>, bool);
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

// Aggregation and windows have the same SQL display-scale rules. A
// statistical accumulator provides its pair in one pass. SUM carries the
// maximum input scale over its actual non-null rows, using an identical
// group or frame and FILTER. The private scale is never a grouping key.
enum Companion {
    Pair,
    Maximum(Box<Expr>),
}

fn unalias_mut(mut e: &mut Expr) -> &mut Expr {
    while let Expr::Alias(a) = e {
        e = &mut a.expr;
    }
    e
}

fn mean_argument(mut e: &Expr) -> Option<&Expr> {
    while let Expr::Alias(a) = e {
        e = &a.expr;
    }
    let args = match e {
        Expr::AggregateFunction(f) if f.func.inner().is::<Average>() => &f.params.args,
        Expr::WindowFunction(f) if matches!(&f.fun,datafusion::logical_expr::WindowFunctionDefinition::AggregateUDF(fun) if fun.inner().is::<Average>()) => {
            &f.params.args
        }
        _ => return None,
    };
    args.first()
}

fn companion(e: &mut Expr, sources: &Sources<'_>) -> Result<Option<Companion>> {
    use datafusion::logical_expr::{WindowFunctionDefinition as W, expr_fn::when};
    let (func, args, distinct) = match unalias_mut(e) {
        Expr::AggregateFunction(f) => (&mut f.func, &f.params.args, f.params.distinct),
        Expr::WindowFunction(f) => {
            let W::AggregateUDF(func) = &mut f.fun else {
                return Err(unknown_scale());
            };
            (func, &f.params.args, f.params.distinct)
        }
        _ => return Ok(None),
    };
    if func.inner().is::<Average>() {
        let mut avg = Average::new();
        avg.2 = Format::Pair;
        *func = Arc::new(AggregateUDF::from(avg));
    } else if let Some(old) = func.inner().downcast_ref::<Statistic>() {
        let mut stat = old.clone();
        stat.format = Format::Pair;
        *func = Arc::new(AggregateUDF::from(stat));
    } else if let [arg] = args.as_slice()
        && func.name() == "sum"
        && let Some(s) = sources.scale(arg)?
    {
        if distinct {
            return Err(DataFusionError::NotImplemented(
                "display scale of distinct derived decimals".into(),
            ));
        }
        let scale = when(arg.clone().is_not_null(), s).end()?;
        let mut maximum = unalias_mut(e).clone();
        let max = datafusion::functions_aggregate::min_max::max_udaf();
        match &mut maximum {
            Expr::AggregateFunction(f) => {
                f.func = max;
                f.params.args = vec![scale];
            }
            Expr::WindowFunction(f) => {
                f.fun = W::AggregateUDF(max);
                f.params.args = vec![scale];
            }
            _ => unreachable!(),
        }
        return Ok(Some(Companion::Maximum(Box::new(maximum))));
    } else if matches!(func.name(), "min" | "max") {
        // An extremum must retain the winning value's scale. MAX(scale)
        // would choose an unrelated row when input scales differ.
        return Err(unknown_scale());
    } else {
        return Ok(None);
    }
    Ok(Some(Companion::Pair))
}

fn unknown_scale() -> DataFusionError {
    DataFusionError::NotImplemented(
        "cannot prove the selected decimal display scale before arithmetic".into(),
    )
}

// The two node types differ only in which columns precede the new
// expressions. Windows preserve their input, groups expose their keys.
enum Reduction {
    Group(Aggregate),
    Window(datafusion::logical_expr::Window),
}

fn pack(
    mut reduction: Reduction,
    wanted: &Need,
    names: &mut Names,
) -> Result<(LogicalPlan, Provided)> {
    let (input, exprs, groups, schema, window) = match &mut reduction {
        Reduction::Group(g) => (
            &mut g.input,
            &mut g.aggr_expr,
            g.group_expr.as_mut_slice(),
            &g.schema,
            false,
        ),
        Reduction::Window(w) => (
            &mut w.input,
            &mut w.window_expr,
            &mut [][..],
            &w.schema,
            true,
        ),
    };
    let width = schema.fields().len();
    let off = width - exprs.len();
    let mut needs = Need::new();
    for &i in wanted {
        if i >= off {
            dependencies(&exprs[i - off], input.schema(), &mut needs)?;
        } else if window {
            needs.insert(i);
        }
    }
    let mut arithmetic = false;
    for e in exprs.iter().chain(groups.iter()) {
        arithmetic |= arithmetic_inputs(e, input.schema(), &mut needs)?;
        if let Some(arg) = mean_argument(e) {
            dependencies(arg, input.schema(), &mut needs)?;
        }
    }
    let (child, provided) = lower((**input).clone(), &needs, names)?;
    *input = Arc::new(child);
    let sources = Sources {
        schema: input.schema(),
        provided: &provided,
    };
    let mut output = (0..width).map(|i| column(schema, i)).collect::<Vec<_>>();
    let mut extra = Provided::new();
    if arithmetic {
        for e in exprs.iter_mut().chain(groups.iter_mut()) {
            let update = rewrite(e.clone(), &sources, names)?;
            if update.transformed {
                *e = update.data.alias_if_changed(e.name_for_alias()?)?;
            }
        }
    }
    // Aggregate values can have a fixed Arrow scale and a smaller SQL
    // display scale. Use the existing reducers to retain the maximum
    // non-null scale alongside the sum and count, without a second scan.
    let mut means = BTreeMap::new();
    for i in off..width {
        if schema.field(i).data_type() != &OUTPUT || mean_argument(&exprs[i - off]).is_none() {
            continue;
        }
        let Some([mut sum, count]) = numeric::mean_parts(unalias_mut(&mut exprs[i - off])) else {
            continue;
        };
        let Some(Companion::Maximum(scale)) = companion(&mut sum, &sources)? else {
            continue;
        };
        let ids = [names.next(), names.next(), names.next()];
        exprs[i - off] = sum.alias(ids[0].clone());
        exprs.push(count.alias(ids[1].clone()));
        exprs.push(scale.alias(ids[2].clone()));
        means.insert(i, ids);
    }
    for &i in wanted {
        if means.contains_key(&i) {
            continue;
        }
        if schema.field(i).data_type() != &OUTPUT {
            continue;
        }
        let display = if i < off {
            if !window {
                return Err(unknown_scale());
            }
            let Some(&j) = provided.get(&i) else { continue };
            column(input.schema(), j)
        } else {
            match companion(&mut exprs[i - off], &sources)? {
                Some(Companion::Pair) => {
                    let (q, field) = schema.qualified_field(i);
                    let source = output[i].clone();
                    output[i] = get_field(source.clone(), "value")
                        .alias_qualified(q.cloned(), field.name().clone());
                    get_field(source, "scale")
                }
                Some(Companion::Maximum(max)) => {
                    let name = names.next();
                    exprs.push(max.alias(name.clone()));
                    Expr::Column(Column::new_unqualified(name))
                }
                None => continue,
            }
        };
        extra.insert(i, output.len());
        output.push(display.alias(names.next()));
    }
    let needs_projection =
        !means.is_empty() || !extra.is_empty() || (window && !provided.is_empty());
    let original = schema.clone();
    let plan = match reduction {
        Reduction::Group(a) => {
            LogicalPlan::Aggregate(Aggregate::try_new(a.input, a.group_expr, a.aggr_expr)?)
        }
        Reduction::Window(w) => LogicalPlan::Window(datafusion::logical_expr::Window::try_new(
            w.window_expr,
            w.input,
        )?),
    };
    for (i, ids) in means {
        let [sum, count, scale] = ids.map(|s| Expr::Column(Column::new_unqualified(s)));
        let value = numeric::scaled_mean(plan.schema(), sum, scale, count)?;
        if wanted.contains(&i) {
            let display = numeric::rebind(&value, plan.schema(), |_| Ok(None), true)?
                .ok_or_else(unknown_scale)?;
            extra.insert(i, output.len());
            output.push(display.alias(names.next()));
        }
        let (q, field) = original.qualified_field(i);
        output[i] = value.alias_qualified(q.cloned(), field.name().clone());
    }
    if needs_projection {
        Ok((project(plan, output)?, extra))
    } else {
        Ok((plan, extra))
    }
}

pub(super) enum Display {
    Scale(Expr),
    Pair(Expr),
}

fn dependencies(e: &Expr, schema: &DFSchema, out: &mut Need) -> Result<()> {
    e.apply(|part| {
        if let Some(i) = index(part, schema) {
            out.insert(i);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

// SQL's CASE and COALESCE return the selected value with its own
// display scale. Keep the discriminator identical, including NULL.
struct Sources<'a> {
    schema: &'a DFSchema,
    provided: &'a Provided,
}

impl Sources<'_> {
    fn branch(&self, e: &Expr) -> Result<Expr> {
        if let Some(s) = self.scale(e)? {
            return Ok(s);
        }
        let s = match e.get_type(self.schema)? {
            DataType::Decimal128(_, s) if (0..=SCALE).contains(&s) => s,
            DataType::Null => 0,
            ty if ty.is_integer() => 0,
            _ => {
                return Err(DataFusionError::NotImplemented(
                    "no bounded display scale for branch".into(),
                ));
            }
        };
        Ok(Expr::Literal(
            ScalarValue::Decimal128(Some(i128::from(s)), 2, 0),
            None,
        ))
    }
    fn scale(&self, e: &Expr) -> Result<Option<Expr>> {
        // A bare scalar is paired by bind(). A wrapper cannot safely
        // repeat that scalar for its scale in a second subplan.
        if let Expr::ScalarSubquery(sq) = e
            && sq.subquery.schema().field(0).data_type() == &OUTPUT
        {
            return Err(unknown_scale());
        }
        if let Some(i) = index(e, self.schema) {
            return Ok(self.provided.get(&i).map(|&j| column(self.schema, j)));
        }
        if let Expr::Alias(a) = e {
            return self.scale(&a.expr);
        }
        if let Expr::Negative(value) = e {
            return self.scale(value);
        }
        if numeric::operands(e).is_some() {
            return numeric::rebind(e, self.schema, |_| Ok(None), true);
        }
        if !matches!(e, Expr::Case(_) | Expr::ScalarFunction(_))
            || !matches!(e.get_type(self.schema)?, DataType::Decimal128(..))
        {
            return Ok(None);
        }
        use datafusion::logical_expr::expr::Case;
        match e {
            Expr::Case(c) => {
                let mut scaled = c.clone();
                for (_, r) in &mut scaled.when_then_expr {
                    **r = self.branch(r)?;
                }
                if let Some(r) = &mut scaled.else_expr {
                    **r = self.branch(r)?;
                }
                Ok(Some(Expr::Case(scaled)))
            }
            Expr::ScalarFunction(f) if f.name() == "coalesce" => {
                let alternatives = f
                    .args
                    .iter()
                    .map(|arg| {
                        Ok((
                            Box::new(arg.clone().is_not_null()),
                            Box::new(self.branch(arg)?),
                        ))
                    })
                    .collect::<Result<_>>()?;
                Ok(Some(Expr::Case(Case::new(None, alternatives, None))))
            }
            Expr::ScalarFunction(f)
                if matches!(f.name(), "abs" | "nullif" | "__px_unbounded_numeric")
                    && !f.args.is_empty() =>
            {
                self.scale(&f.args[0])
            }
            _ => Ok(None),
        }
    }
    fn bind(&self, e: &Expr, names: &mut Names) -> Result<Option<Display>> {
        // A conditional selecting paired scalar producers must select
        // the pair once. A scale-only second subquery would duplicate reads.
        if let Expr::Case(c) = e
            && c.when_then_expr
                .iter()
                .map(|(_, v)| v.as_ref())
                .chain(c.else_expr.as_deref())
                .all(|v| matches!(v, Expr::ScalarSubquery(_)))
            && e.get_type(self.schema)? == OUTPUT
        {
            let mut paired = c.clone();
            for v in paired
                .when_then_expr
                .iter_mut()
                .map(|(_, v)| v.as_mut())
                .chain(paired.else_expr.as_deref_mut())
            {
                let Some(Display::Pair(p)) = self.bind(v, names)? else {
                    return Err(unknown_scale());
                };
                *v = p;
            }
            return Ok(Some(Display::Pair(Expr::Case(paired))));
        }
        if let Expr::ScalarSubquery(sq) = e
            && sq.subquery.schema().fields().len() == 1
            && sq.subquery.schema().field(0).data_type() == &OUTPUT
        {
            let (child, extra) = lower((*sq.subquery).clone(), &Need::from([0]), names)?;
            let Some(&i) = extra.get(&0) else {
                return Ok(None);
            };
            let mut sq = sq.clone();
            let pair = datafusion::functions::core::named_struct()
                .call(vec![
                    datafusion::prelude::lit("value"),
                    column(child.schema(), 0),
                    datafusion::prelude::lit("scale"),
                    column(child.schema(), i),
                ])
                .alias(names.next());
            sq.subquery = Arc::new(project(child, vec![pair])?);
            return Ok(Some(Display::Pair(Expr::ScalarSubquery(sq))));
        }
        self.scale(e).map(|s| s.map(Display::Scale))
    }
}

// A producer's private fields go at the end. A join or window appends
// public columns *after* those fields. Restore the exact public ordinal
// order and expose only what the parent requested, outside join predicates.
fn restore(
    plan: LogicalPlan,
    positions: Vec<usize>,
    values: Provided,
    wanted: &Need,
) -> Result<(LogicalPlan, Provided)> {
    let mut fields = positions
        .into_iter()
        .map(|i| column(plan.schema(), i))
        .collect::<Vec<_>>();
    let mut extra = Provided::new();
    for (i, j) in values {
        if wanted.contains(&i) {
            extra.insert(i, fields.len());
            fields.push(column(plan.schema(), j));
        }
    }
    Ok((project(plan, fields)?, extra))
}

fn join(
    mut join: datafusion::logical_expr::Join,
    wanted: &Need,
    names: &mut Names,
) -> Result<(LogicalPlan, Provided)> {
    let n = join.left.schema().fields().len();
    let m = join.right.schema().fields().len();
    let mut needs = wanted.clone();
    let mut predicates = false;
    for expr in join
        .on
        .iter()
        .flat_map(|(a, b)| [a, b])
        .chain(join.filter.iter())
    {
        predicates |= arithmetic_inputs(expr, &join.schema, &mut needs)?;
    }
    let for_left = needs.iter().filter(|i| **i < n).copied().collect();
    let for_right = needs.iter().filter_map(|i| i.checked_sub(n)).collect();
    let (left, l) = lower((*join.left).clone(), &for_left, names)?;
    let (right, r) = lower((*join.right).clone(), &for_right, names)?;
    let offset = left.schema().fields().len();
    join.left = Arc::new(left);
    join.right = Arc::new(right);
    let mut plan = LogicalPlan::Join(join).recompute_schema()?;
    if predicates {
        let mut available = l.clone();
        for (&i, &j) in &r {
            available.insert(i + offset, j + offset);
        }
        let schema = plan.schema().clone();
        let inputs = Sources {
            schema: &schema,
            provided: &available,
        };
        plan = plan.map_expressions(|e| rewrite(e, &inputs, names))?.data;
    }
    if l.is_empty() && r.is_empty() {
        return Ok((plan, Provided::new()));
    }
    let mut sidecars = l;
    for (i, j) in r {
        sidecars.insert(i + n, j + offset);
    }
    restore(
        plan,
        (0..n).chain(offset..offset + m).collect(),
        sidecars,
        wanted,
    )
}

fn arithmetic_inputs(e: &Expr, schema: &DFSchema, needs: &mut Need) -> Result<bool> {
    let mut arithmetic = false;
    e.apply(|part| {
        if let Some(args) = numeric::operands(part) {
            arithmetic = true;
            for v in args {
                dependencies(v, schema, needs)?;
            }
        }
        if let Expr::Cast(c) = part
            && c.field.data_type().is_string()
        {
            arithmetic = true;
            dependencies(&c.expr, schema, needs)?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(arithmetic)
}

// UNION ALL preserves branch identity. Append scales in the same ordinal
// order on every input before common-type coercion. A DISTINCT parent
// must reject a scale consumer instead of including private fields in its
// duplicate key. Different representations of the same value can compare
// equal and still round differently in subsequent arithmetic.
fn union_all(
    union: datafusion::logical_expr::Union,
    wanted: &Need,
    names: &mut Names,
) -> Result<(LogicalPlan, Provided)> {
    let width = union.schema.fields().len();
    let extra: Provided = wanted
        .iter()
        .enumerate()
        .map(|(j, &i)| (i, width + j))
        .collect();
    let mut arms = Vec::with_capacity(union.inputs.len());
    for input in union.inputs {
        if input.schema().fields().len() != width {
            return Err(unknown_scale());
        }
        let (plan, provided) = lower((*input).clone(), wanted, names)?;
        let schema = plan.schema();
        let sources = Sources {
            schema,
            provided: &provided,
        };
        let mut fields = (0..width).map(|i| column(schema, i)).collect::<Vec<_>>();
        for &i in wanted {
            fields.push(sources.branch(&fields[i])?.alias(names.next()));
        }
        arms.push(Arc::new(project(plan, fields)?));
    }
    Ok((
        LogicalPlan::Union(datafusion::logical_expr::Union::try_new_with_loose_types(
            arms,
        )?),
        extra,
    ))
}

fn rewrite(e: Expr, sources: &Sources<'_>, names: &mut Names) -> Result<Transformed<Expr>> {
    e.transform_up(|mut e| {
        if let Expr::Cast(c) = &mut e
            && c.field.data_type().is_string()
            && matches!(c.expr.get_type(sources.schema)?, DataType::Decimal128(..))
            && let Some(display) = sources.bind(&c.expr, names)?
        {
            *c.expr = super::display_text::format(
                *c.expr.clone(),
                c.expr.get_type(sources.schema)?,
                display,
            );
            return Ok(Transformed::yes(e));
        }
        if let Some(bound) = numeric::rebind(&e, sources.schema, |v| sources.bind(v, names), false)?
        {
            Ok(Transformed::yes(bound))
        } else {
            Ok(Transformed::no(e))
        }
    })
}

// Only a direct value dependency carries scale through a projection.
// A cast to DECIMAL(p,s) owns its declared scale. Never add a private
// field to a grouping, DISTINCT, set comparison or join key.
fn lower(plan: LogicalPlan, wanted: &Need, names: &mut Names) -> Result<(LogicalPlan, Provided)> {
    use LogicalPlan as P;
    let plan = plan
        .map_subqueries(|p| Ok(Transformed::yes(lower(p, &Need::new(), names)?.0)))?
        .data;
    use datafusion::logical_expr::JoinType as J;
    let plan = match plan {
        P::Join(j) if matches!(j.join_type, J::Inner | J::Left | J::Right | J::Full) => {
            return join(j, wanted, names);
        }
        P::Window(w) => return pack(Reduction::Window(w), wanted, names),
        P::Aggregate(a) => return pack(Reduction::Group(a), wanted, names),
        P::Union(u) if !wanted.is_empty() => return union_all(u, wanted, names),
        // Only the final client rendering may choose a representative
        // scale for equal numeric rows. Keep all private scales out of the
        // DISTINCT key. A preceding validation pass rules out any use in
        // further arithmetic or predicates where that choice could matter.
        P::Distinct(datafusion::logical_expr::Distinct::All(input))
            if !wanted.is_empty() && names.1 =>
        {
            let width = input.schema().fields().len();
            let (child, provided) = lower((*input).clone(), wanted, names)?;
            let keys = (0..width).map(|i| column(child.schema(), i)).collect();
            let mut extra = Provided::new();
            let mut aggs = Vec::new();
            for (&i, &j) in &provided {
                extra.insert(i, width + aggs.len());
                aggs.push(
                    datafusion::functions_aggregate::expr_fn::max(column(child.schema(), j))
                        .alias(names.next()),
                );
            }
            let group = Aggregate::try_new(Arc::new(child), keys, aggs)?;
            return Ok((P::Aggregate(group), extra));
        }
        P::Distinct(_) | P::Join(_) if !wanted.is_empty() => {
            return Err(unknown_scale());
        }
        other => other,
    };
    if !matches!(
        &plan,
        P::Projection(_) | P::SubqueryAlias(_) | P::Filter(_) | P::Sort(_) | P::Limit(_)
    ) {
        let p = plan
            .map_children(|p| Ok(Transformed::yes(lower(p, &Need::new(), names)?.0)))?
            .data;
        return Ok((p, Provided::new()));
    }
    let input = plan.inputs()[0];
    let schema = input.schema().clone();
    let mut needs = Need::new();
    if let P::Projection(p) = &plan {
        for &i in wanted {
            dependencies(&p.expr[i], &schema, &mut needs)?;
        }
    } else {
        needs.extend(wanted);
    }
    let exprs = plan.expressions();
    let mut arithmetic = false;
    for e in &exprs {
        arithmetic |= arithmetic_inputs(e, &schema, &mut needs)?;
    }
    let (child, provided) = lower(input.clone(), &needs, names)?;
    if provided.is_empty() && !arithmetic && wanted.is_empty() {
        return Ok((plan.with_new_exprs(exprs, vec![child])?, provided));
    }
    let extended = child.schema();
    let sources = Sources {
        schema: extended,
        provided: &provided,
    };
    let mut rewritten = Vec::new();
    let projection = matches!(plan, P::Projection(_));
    for expr in exprs {
        let name = projection.then(|| expr.name_for_alias()).transpose()?;
        let update = rewrite(expr, &sources, names)?;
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
            let scale = match sources.bind(&raw, names)? {
                Some(Display::Scale(s)) => s,
                Some(Display::Pair(p)) => {
                    let original = rewritten[i].name_for_alias()?;
                    rewritten[i] = get_field(p.clone(), "value").alias_if_changed(original)?;
                    get_field(p, "scale")
                }
                None => continue,
            };
            extra.insert(i, rewritten.len());
            rewritten.push(scale.alias(names.next()));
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

pub(super) fn bind(plan: LogicalPlan, wire: bool) -> Result<(LogicalPlan, Provided)> {
    if wire
        && plan.schema().fields().iter().any(|f| {
            matches!(
                f.data_type(),
                DataType::Time32(_)
                    | DataType::Time64(_)
                    | DataType::Interval(_)
                    | DataType::Timestamp(_, Some(_))
            )
        })
    {
        return Err(DataFusionError::NotImplemented(
            "unavailable temporal wire representation".into(),
        ));
    }
    let mut names = Names(BTreeSet::new(), false);
    let mut needed = false;
    let mut distinct = false;
    plan.apply_with_subqueries(|p| {
        distinct |= matches!(p, LogicalPlan::Distinct(_));
        names
            .0
            .extend(p.schema().fields().iter().map(|f| f.name().clone()));
        for expr in p.expressions() {
            expr.apply(|e| {
                if numeric::operands(e).is_some()
                    || mean_argument(e).is_some()
                    || matches!(e,Expr::Cast(c) if c.field.data_type().is_string())
                {
                    needed = true;
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let schema = plan.schema().clone();
    let wanted = if wire {
        schema
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(i, f)| matches!(f.data_type(), DataType::Decimal128(..)).then_some(i))
            .collect()
    } else {
        Need::new()
    };
    if !needed && wanted.is_empty() {
        return Ok((plan, Provided::new()));
    }
    if distinct && !wanted.is_empty() {
        lower(plan.clone(), &Need::new(), &mut names)?;
        names.1 = true;
    }
    let (plan, extra) = lower(plan, &wanted, &mut names)?;
    if schema.fields().len() + extra.len() != plan.schema().fields().len()
        || schema
            .fields()
            .iter()
            .zip(plan.schema().fields())
            .any(|(a, b)| {
                // GROUPING can become provably non-null when resolved.
                a != b
                    && !(a.is_nullable()
                        && !b.is_nullable()
                        && a.as_ref().clone().with_nullable(false) == *b.as_ref())
            })
    {
        return Err(DataFusionError::Internal(
            "display scale changed output schema".into(),
        ));
    }
    Ok((plan, extra))
}
