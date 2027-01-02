//! A plan whose rows carry two columns of one name, as a `USING` or a `NATURAL` join makes
//! them. The shared plan tells them apart by position and DataFusion by name, so inside
//! such a plan every column gets a name of its own, and the result its public names back.

use datafusion::error::Result as DFResult;
use datafusion::logical_expr::{Expr, LogicalPlan, LogicalPlanBuilder};
use proximadb_relational_algebra::{AggregateExpr, LogicalNode, NamedAggregate, NamedExpr};
use proximadb_relational_frontend::map_expr_children;
use proximadb_relational_types::{ColumnInfo, ColumnRef, Expr as RExpr, RelationalSchema};

use super::unsupported;

/// Whether a join's row below `node` has two columns of one name.
pub(super) fn needed(node: &LogicalNode) -> bool {
    if let LogicalNode::Project { input, outputs } = node
        && matches!(input.as_ref(), LogicalNode::Join { .. })
        && (1..outputs.len()).any(|i| outputs[..i].iter().any(|o| o.name == outputs[i].name))
    {
        return true;
    }
    match node {
        LogicalNode::Scan { .. } | LogicalNode::Values { .. } | LogicalNode::CteRef { .. } => false,
        LogicalNode::Filter { input, .. }
        | LogicalNode::Project { input, .. }
        | LogicalNode::Aggregate { input, .. }
        | LogicalNode::Sort { input, .. }
        | LogicalNode::Limit { input, .. }
        | LogicalNode::Distinct { input }
        | LogicalNode::AssertMaxOneRow { input } => needed(input),
        LogicalNode::Join { left, right, .. } | LogicalNode::SetOp { left, right, .. } => {
            needed(left) || needed(right)
        }
        LogicalNode::Union { inputs, .. } => inputs.iter().any(needed),
        LogicalNode::CteBind { body, usages, .. } => needed(body) || needed(usages),
    }
}

/// `plan`, lowered from [`Names::rename`]'s answer, with the columns named as in `public`.
/// A qualifier for each keeps two of one name apart; a result shows only the name.
pub(super) fn restore(plan: LogicalPlan, public: &RelationalSchema) -> DFResult<LogicalPlan> {
    let columns: Vec<Expr> = plan
        .schema()
        .columns()
        .into_iter()
        .zip(&public.columns)
        .enumerate()
        .map(|(i, (inner, shown))| {
            Expr::Column(inner).alias_qualified(Some(format!("__c{i}")), &shown.name)
        })
        .collect();
    LogicalPlanBuilder::from(plan).project(columns)?.build()
}

#[derive(Default)]
pub(super) struct Names(usize);

impl Names {
    fn fresh(&mut self) -> String {
        self.0 += 1;
        format!("__p{}", self.0)
    }

    /// The same plan, each scanned or computed column under a name of its own.
    pub(super) fn rename(&mut self, node: &LogicalNode) -> DFResult<LogicalNode> {
        Ok(match node {
            LogicalNode::Scan { .. } => self.name_scan(node.clone()),
            LogicalNode::Values {
                rows,
                output_schema,
            } => {
                let mut output_schema = output_schema.clone();
                for column in &mut output_schema.columns {
                    column.name = self.fresh();
                }
                LogicalNode::Values {
                    rows: rows.clone(),
                    output_schema,
                }
            }
            LogicalNode::Filter { input, predicate } => {
                let input = self.rename(input)?;
                let predicate = bind(predicate, &input.output_schema().columns);
                LogicalNode::Filter {
                    input: Box::new(input),
                    predicate,
                }
            }
            LogicalNode::Project { input, outputs } => {
                let input = self.rename(input)?;
                let row = input.output_schema().columns;
                LogicalNode::Project {
                    input: Box::new(input),
                    outputs: outputs
                        .iter()
                        .map(|o| NamedExpr::new(self.fresh(), bind(&o.expr, &row)))
                        .collect(),
                }
            }
            LogicalNode::Join {
                left,
                right,
                kind,
                on,
                strategy,
            } => {
                let (left, right) = (self.rename(left)?, self.rename(right)?);
                // The condition reads both sides, whatever the join returns.
                let mut row = left.output_schema().columns;
                row.extend(right.output_schema().columns);
                LogicalNode::Join {
                    left: Box::new(left),
                    right: Box::new(right),
                    kind: *kind,
                    on: on.as_ref().map(|on| bind(on, &row)),
                    strategy: *strategy,
                }
            }
            LogicalNode::Aggregate {
                input,
                group_by,
                aggregates,
                having,
            } => {
                let input = self.rename(input)?;
                let row = input.output_schema().columns;
                // DataFusion names a group by its expression: computed below, it is a column.
                let keys: Vec<NamedExpr> = group_by
                    .iter()
                    .map(|key| NamedExpr::new(self.fresh(), bind(&key.expr, &row)))
                    .collect();
                let groups = keys
                    .iter()
                    .enumerate()
                    .map(|(i, key)| {
                        let column = ColumnRef {
                            name: key.name.clone(),
                            ordinal: row.len() + i,
                            ty: key.expr.result_type(),
                            nullable: true,
                        };
                        NamedExpr::new(key.name.clone(), RExpr::Column(column))
                    })
                    .collect();
                let passed = row.iter().enumerate().map(|(i, column)| {
                    NamedExpr::new(column.name.clone(), RExpr::Column(reference(i, column)))
                });
                let mut renamed = LogicalNode::Aggregate {
                    input: Box::new(LogicalNode::Project {
                        input: Box::new(input),
                        outputs: passed.chain(keys).collect(),
                    }),
                    group_by: groups,
                    aggregates: aggregates
                        .iter()
                        .map(|a| NamedAggregate::new(self.fresh(), bind_aggregate(&a.agg, &row)))
                        .collect(),
                    having: None,
                };
                let out = renamed.output_schema().columns;
                if let LogicalNode::Aggregate { having: slot, .. } = &mut renamed {
                    *slot = having.as_ref().map(|having| bind(having, &out));
                }
                renamed
            }
            LogicalNode::Sort { input, keys } => {
                let input = self.rename(input)?;
                let row = input.output_schema().columns;
                let mut keys = keys.clone();
                for key in &mut keys {
                    key.expr = bind(&key.expr, &row);
                }
                LogicalNode::Sort {
                    input: Box::new(input),
                    keys,
                }
            }
            LogicalNode::Limit {
                input,
                limit,
                offset,
            } => LogicalNode::Limit {
                input: Box::new(self.rename(input)?),
                limit: *limit,
                offset: *offset,
            },
            LogicalNode::Distinct { input } => LogicalNode::Distinct {
                input: Box::new(self.rename(input)?),
            },
            LogicalNode::AssertMaxOneRow { input } => LogicalNode::AssertMaxOneRow {
                input: Box::new(self.rename(input)?),
            },
            LogicalNode::Union { inputs, all } => LogicalNode::Union {
                inputs: inputs
                    .iter()
                    .map(|input| self.rename(input))
                    .collect::<DFResult<_>>()?,
                all: *all,
            },
            LogicalNode::SetOp {
                op,
                left,
                right,
                all,
            } => LogicalNode::SetOp {
                op: *op,
                left: Box::new(self.rename(left)?),
                right: Box::new(self.rename(right)?),
                all: *all,
            },
            LogicalNode::CteBind { .. } | LogicalNode::CteRef { .. } => {
                return Err(unsupported("a CTE that was not inlined"));
            }
        })
    }

    fn name_scan(&mut self, scan: LogicalNode) -> LogicalNode {
        let outputs = scan
            .output_schema()
            .columns
            .iter()
            .enumerate()
            .map(|(i, column)| NamedExpr::new(self.fresh(), RExpr::Column(reference(i, column))))
            .collect();
        LogicalNode::Project {
            input: Box::new(scan),
            outputs,
        }
    }
}

fn reference(ordinal: usize, column: &ColumnInfo) -> ColumnRef {
    ColumnRef {
        name: column.name.clone(),
        ordinal,
        ty: column.ty.clone(),
        nullable: column.nullable,
    }
}

/// `expr` with each column under the name that `row` has at its position. A position that
/// `row` does not have keeps its name, which no column of such a plan carries.
fn bind(expr: &RExpr, row: &[ColumnInfo]) -> RExpr {
    match expr {
        RExpr::Column(column) => {
            let mut column = column.clone();
            if let Some(source) = row.get(column.ordinal) {
                column.name.clone_from(&source.name);
            }
            RExpr::Column(column)
        }
        other => map_expr_children(other.clone(), &mut |child| bind(&child, row)),
    }
}

fn bind_aggregate(aggregate: &AggregateExpr, row: &[ColumnInfo]) -> AggregateExpr {
    let mut aggregate = aggregate.clone();
    match &mut aggregate {
        AggregateExpr::Count { arg: None, .. } => {}
        AggregateExpr::Count { arg: Some(arg), .. }
        | AggregateExpr::Sum { arg, .. }
        | AggregateExpr::Avg { arg, .. }
        | AggregateExpr::Min { arg }
        | AggregateExpr::Max { arg }
        | AggregateExpr::StringAgg { arg, .. } => *arg = bind(arg, row),
        AggregateExpr::Custom { args, .. } => {
            args.iter_mut().for_each(|arg| *arg = bind(arg, row));
        }
    }
    aggregate
}
