//! Reassociate a bounded inner equijoin graph before creating hash tables.
//!
//! If two large inputs share a key and each joins a smaller dimension
//! whose attributes must also match, resolve those attributes first. The
//! large join can then probe a composite key. Statistics only choose order.
//! Never infer uniqueness, elide a predicate, or commute a preserved side.

use super::scan::Provider;
use arrow_schema::DataType;
use datafusion::{
    catalog::default_table_source::source_as_provider,
    common::{Column, DFSchema, JoinConstraint, NullEquality, tree_node::Transformed},
    error::Result,
    logical_expr::{
        Expr, ExprSchemable, Join, JoinType, LogicalPlan as Plan, Operator, Projection,
    },
};
use std::sync::Arc;

type Set = u16;
const MAX_INPUTS: usize = Set::BITS as usize;

struct Leaf {
    plan: Arc<Plan>,
    rows: usize,
    filtered: bool,
}

fn leaf_stats(node: &Plan) -> Option<(usize, bool)> {
    match node {
        Plan::SubqueryAlias(a) => leaf_stats(&a.input),
        Plan::Projection(p) if p.expr.iter().all(|e| matches!(e, Expr::Column(_))) => {
            leaf_stats(&p.input)
        }
        Plan::Filter(f) if !f.predicate.is_volatile() => {
            leaf_stats(&f.input).map(|(n, _)| (n, true))
        }
        Plan::TableScan(s) if s.fetch.is_none() && s.filters.iter().all(|e| !e.is_volatile()) => {
            let p = source_as_provider(&s.source).ok()?;
            Some((
                p.downcast_ref::<Provider>()?.0.estimated_rows()?,
                !s.filters.is_empty(),
            ))
        }
        _ => None,
    }
}

// Moving a fallible or volatile expression across a join could expose
// errors it never evaluated. Accept bare keys and lossless widening only.
fn safe_key(expr: &Expr, schema: &DFSchema) -> bool {
    match expr {
        Expr::Column(c) => c.relation.is_some(),
        Expr::Cast(c) => {
            c.field.data_type() == &DataType::Int64
                && matches!(c.expr.as_ref(),Expr::Column(k) if k.relation.is_some())
                && matches!(c.expr.get_type(schema), Ok(DataType::Int32))
        }
        _ => false,
    }
}

#[derive(Default)]
struct Graph {
    leaves: Vec<Leaf>,
    keys: Vec<(Expr, Expr)>,
    filters: Vec<Expr>,
}

impl Graph {
    fn collect(&mut self, p: &Plan) -> Option<()> {
        match p {
            Plan::Join(j) => {
                if j.join_type != JoinType::Inner
                    || j.null_aware
                    || j.on.is_empty()
                    || j.join_constraint != JoinConstraint::On
                    || j.null_equality != NullEquality::NullEqualsNothing
                {
                    return None;
                }
                if let Some(f) = &j.filter {
                    let Expr::BinaryExpr(b) = f else {
                        return None;
                    };
                    if !matches!(
                        b.op,
                        Operator::Lt
                            | Operator::LtEq
                            | Operator::Gt
                            | Operator::GtEq
                            | Operator::NotEq
                    ) || !safe_key(&b.left, &j.schema)
                        || !safe_key(&b.right, &j.schema)
                    {
                        return None;
                    }
                    self.filters.push(f.clone());
                }
                for (left, right) in &j.on {
                    if !safe_key(left, j.left.schema()) || !safe_key(right, j.right.schema()) {
                        return None;
                    }
                    self.keys.push((left.clone(), right.clone()));
                }
                self.collect(&j.left)?;
                self.collect(&j.right)
            }
            Plan::Projection(x)
                if matches!(x.input.as_ref(), Plan::Join(_))
                    && x.expr
                        .iter()
                        .all(|e| matches!(e,Expr::Column(c) if c.relation.is_some())) =>
            {
                self.collect(&x.input)
            }
            _ => {
                if self.leaves.len() >= MAX_INPUTS {
                    return None;
                }
                let (rows, filtered) = leaf_stats(p)?;
                self.leaves.push(Leaf {
                    plan: Arc::new(p.clone()),
                    rows,
                    filtered,
                });
                Some(())
            }
        }
    }

    fn owner(&self, c: &Column) -> Option<Set> {
        let mut sources = self
            .leaves
            .iter()
            .enumerate()
            .filter(|(_, s)| s.plan.schema().has_column(c));
        let (i, _) = sources.next()?;
        sources.next().is_none().then_some(1 << i)
    }

    fn sources(&self, expr: &Expr) -> Option<Set> {
        expr.column_refs()
            .into_iter()
            .try_fold(0, |acc, c| self.owner(c).map(|bit| acc | bit))
    }

    fn neighbors(&self) -> Option<[Set; MAX_INPUTS]> {
        let mut edges = [0; MAX_INPUTS];
        for (l, r) in &self.keys {
            let a = self.sources(l)?;
            let b = self.sources(r)?;
            if a == b || !a.is_power_of_two() || !b.is_power_of_two() {
                return None;
            }
            edges[a.trailing_zeros() as usize] |= b;
            edges[b.trailing_zeros() as usize] |= a;
        }
        Some(edges)
    }

    fn combine(&self, l: Component, r: Component) -> Option<Component> {
        let crosses = |a: Set, b: Set| a & l.bits != 0 && b & r.bits != 0;
        let mut on = vec![];
        for (x, y) in &self.keys {
            let a = self.sources(x)?;
            let b = self.sources(y)?;
            if crosses(a, b) {
                on.push((x.clone(), y.clone()));
            }
            if crosses(b, a) {
                on.push((y.clone(), x.clone()));
            }
        }
        if on.is_empty() {
            return None;
        }
        let mut predicates = vec![];
        for f in &self.filters {
            let both = self.sources(f)?;
            if both.count_ones() != 2 {
                return None;
            }
            if crosses(both, both) {
                predicates.push(f.clone());
            }
        }
        let j = Join::try_new(
            l.plan,
            r.plan,
            on,
            predicates.into_iter().reduce(Expr::and),
            JoinType::Inner,
            JoinConstraint::On,
            NullEquality::NullEqualsNothing,
            false,
        )
        .ok()?;
        Some(Component {
            bits: l.bits | r.bits,
            plan: Arc::new(Plan::Join(j)),
        })
    }

    fn arrange(&self, original: &Plan) -> Option<Plan> {
        let n = self.leaves.len();
        if n < 4 || self.keys.len() < n {
            return None;
        }
        let adj = self.neighbors()?;
        let vertex = |i: usize| Component {
            bits: 1 << i,
            plan: self.leaves[i].plan.clone(),
        };
        let mut picked = None;
        let mut best = 1;
        // Adjacency masks bound work by the number of edges in a small
        // join component. Pick a cycle with a clear size asymmetry.
        for a in 0..n {
            for b in indices(adj[a]).filter(|&i| i > a) {
                let large = self.leaves[a].rows.min(self.leaves[b].rows);
                for x in indices(adj[a]).filter(|&i| i != b) {
                    for y in indices(adj[b] & adj[x]).filter(|&i| i != a) {
                        let small = self.leaves[x].rows.max(self.leaves[y].rows).max(1);
                        let ratio = large / small;
                        if ratio > best {
                            picked = Some((a, b, x, y));
                            best = ratio;
                        }
                    }
                }
            }
        }
        let (a, b, x, y) = picked?;
        let mut lhs = self.combine(vertex(a), vertex(x))?;
        let mut rhs = self.combine(vertex(b), vertex(y))?;
        let other = (0..n)
            .filter(|i| (lhs.bits | rhs.bits) & (1 << i) == 0)
            .collect::<Vec<_>>();
        // Reject additional cycles. Attach selective leaves before probing
        // the composite key and postpone payload-only lookups until after.
        let mut later = Vec::new();
        for i in other {
            if !adj[i].is_power_of_two() {
                return None;
            }
            if self.leaves[i].filtered && adj[i] & lhs.bits != 0 {
                lhs = self.combine(lhs, vertex(i))?;
            } else if self.leaves[i].filtered && adj[i] & rhs.bits != 0 {
                rhs = self.combine(rhs, vertex(i))?;
            } else {
                later.push(i);
            }
        }
        let mut out = self.combine(lhs, rhs)?;
        for i in later {
            out = self.combine(out, vertex(i))?;
        }
        let expr = original
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect();
        let projection = Projection::try_new(expr, out.plan).ok()?;
        if projection.schema.iter().ne(original.schema().iter()) {
            return None;
        }
        Some(Plan::Projection(projection))
    }
}

struct Component {
    bits: Set,
    plan: Arc<Plan>,
}

fn indices(mut bits: Set) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        Some(i)
    })
}

pub(super) fn reorder(plan: Plan) -> Result<Transformed<Plan>> {
    plan.transform_up_with_subqueries(|node| {
        if matches!(&node,Plan::Join(j) if j.on.len()>=2 && j.join_type==JoinType::Inner) {
            let mut graph = Graph::default();
            if graph.collect(&node).is_some()
                && let Some(plan) = graph.arrange(&node)
            {
                return Ok(Transformed::yes(plan));
            }
        }
        Ok(Transformed::no(node))
    })
}
