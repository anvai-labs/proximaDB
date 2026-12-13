//! Physical planner for ProximaDB's relational query path
//! (ADR-019 L3 / S2). Consumes [`LogicalNode`] from the algebra
//! crate plus [`ReaderCapabilities`] from the reader crate, and
//! produces a [`PhysicalPlan`] with concrete physical strategies
//! and pushed-down operations on leaf `Scan` nodes.
//!
//! The planner runs three passes:
//!
//! 1. **Logical rewrites** (work on `LogicalNode`):
//!    - Constant folding (`Literal + Literal` → `Literal`).
//!    - Filter merge (adjacent `Filter` nodes combine into one
//!      with AND-ed predicate).
//!
//! 2. **Lower to physical** (`LogicalNode` → `PhysicalPlan`):
//!    - Strategy selection — picks `JoinStrategy`,
//!      `AggregateStrategy`, `SortStrategy`, `DistinctStrategy`.
//!    - Defaults for MVP: HashJoin for equi-joins,
//!      NestedLoop fallback; HashAggregate when GROUP BY,
//!      StreamingAggregate otherwise; InMemorySort always;
//!      HashDistinct always.
//!
//! 3. **Physical rewrites**:
//!    - Predicate pushdown into `Scan` (only when the adapter
//!      declares `push_predicate = true` via the capability
//!      resolver).
//!    - Projection pushdown into `Scan` (only when the adapter
//!      declares `project_columns = true`).
//!    - PK-lookup access selection: `Filter(Scan)` where the
//!      filter is a PK equality conjunction becomes
//!      `Scan { access: PkLookup, … }` (when the adapter
//!      declares `pk_lookup = true`).
//!
//! Cost-based optimisation is intentionally out of scope at MVP.
//! Every choice is rule-driven; the `JoinStrategy::Hash` build
//! side is picked statically (right side builds — adjust later
//! when we have row-count statistics).
//!
//! The planner is pure: no I/O. The capability resolver is the
//! only side-channel; it's injected as a closure so tests can
//! pin capabilities deterministically.

use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_relational_algebra::{
    AggregateExpr, AlgebraError, JoinKind, JoinSide, JoinStrategy, LogicalNode, NamedAggregate,
    NamedExpr, SetOpKind, SortKey, TableId,
};
use proximadb_relational_reader::ReaderCapabilities;
use proximadb_relational_types::{
    BinaryOp, ColumnRef, Expr, ExprError, NoFunctions, RelationalSchema, UnaryOp,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Plan geometry — a cheap, pre-execution geometric summary of a [`PhysicalPlan`]
/// (TD-EXEC-2 Slice 1). Observe-only: it makes no decision and changes no behavior.
pub mod plan_geometry;
pub mod stack_probe;
pub use plan_geometry::{OpKind, PlanGeometry, measure_geometry};

// =========================================================================
// Errors
// =========================================================================

#[derive(Debug, Error, Clone, PartialEq)]
pub enum PlanError {
    #[error("algebra error: {0}")]
    Algebra(#[from] AlgebraError),

    #[error("expression error: {0}")]
    Expr(#[from] ExprError),

    #[error("internal planner error: {0}")]
    Internal(String),
}

// =========================================================================
// Physical strategy enums
// =========================================================================

/// How a `Scan` reads rows. The default is `FullScan`; the
/// PK-lookup rule rewrites to `PkLookup` when a `Filter` over the
/// scan is an equality conjunction matching the full primary key
/// AND the adapter declares `pk_lookup = true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ScanAccess {
    FullScan,
    PkLookup {
        /// Expressions that evaluate to the primary-key components
        /// at execution time. Same ordinal layout as the table's
        /// declared primary key.
        key: Vec<Expr>,
    },
    /// Discrete multi-key point lookup (TD-128): `PK IN (...)` or a
    /// pure `PK = a OR PK = b OR …` disjunction. Each inner `Vec`
    /// is one full primary-key tuple (single-component in v1). The
    /// predicate is fully captured by these keys, so the planner
    /// DROPS it (like single-key `PkLookup`). Gated on
    /// [`ReaderCapabilities::pk_lookup_batch`] + a declared PK.
    PkLookupBatch {
        keys: Vec<Vec<Expr>>,
    },
    /// OLTP secondary-index lookup (TD-127): an equality / `IN`-list
    /// on a non-PK column that the table declares as a single-column
    /// secondary index. `values` are the constant probe expressions
    /// (one for `=`, many for `IN`). Unlike PK access this only
    /// NARROWS, so the planner KEEPS the residual `Filter` above the
    /// scan, and the executor falls back to a full scan when the
    /// reader answers `Ok(None)` (index unbuilt / disabled). Gated
    /// on [`ReaderCapabilities::secondary_lookup`] +
    /// [`CapabilityResolver::secondary_index_columns`].
    SecondaryLookup {
        column: String,
        values: Vec<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AggregateStrategy {
    /// `GROUP BY` present — build a hash table keyed on group_by.
    Hash,
    /// No `GROUP BY` — single accumulator across all rows.
    Streaming,
    /// Input is already sorted on the group_by keys; stream
    /// groups incrementally. Reserved for Phase 3 once sort
    /// ordering propagation lands.
    Sorted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SortStrategy {
    /// All rows held in memory, sorted at EOF.
    InMemory,
    /// External k-way merge with spilling. Phase 3.
    External,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DistinctStrategy {
    /// Hash-based de-duplication.
    Hash,
    /// Sort-based — useful when input is already sorted on the
    /// distinct columns. Phase 3.
    Sort,
}

// =========================================================================
// PhysicalPlan
// =========================================================================

/// Physical plan — produced by [`Planner::plan`]. Mirrors
/// [`LogicalNode`] but every operator has a concrete strategy and
/// leaf `Scan`s carry pushed-down hints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PhysicalPlan {
    Scan {
        table: TableId,
        /// Schema the scan emits AFTER projection pushdown.
        output_schema: RelationalSchema,
        /// Pushed-down projection (column names). `None` = emit
        /// every column in the table's natural order.
        projection: Option<Vec<String>>,
        /// Pushed-down predicate. The adapter MAY use it for
        /// block skipping; the executor always re-applies per row.
        predicate: Option<Expr>,
        /// Pushed-down limit hint (the executor enforces the
        /// final limit defensively).
        limit: Option<u64>,
        access: ScanAccess,
    },
    Filter {
        input: Box<PhysicalPlan>,
        predicate: Expr,
    },
    Project {
        input: Box<PhysicalPlan>,
        outputs: Vec<NamedExpr>,
    },
    Join {
        left: Box<PhysicalPlan>,
        right: Box<PhysicalPlan>,
        kind: JoinKind,
        on: Option<Expr>,
        /// Concrete strategy — never `Auto` after planning.
        strategy: JoinStrategy,
    },
    Aggregate {
        input: Box<PhysicalPlan>,
        group_by: Vec<NamedExpr>,
        aggregates: Vec<NamedAggregate>,
        having: Option<Expr>,
        strategy: AggregateStrategy,
    },
    Sort {
        input: Box<PhysicalPlan>,
        keys: Vec<SortKey>,
        strategy: SortStrategy,
    },
    Limit {
        input: Box<PhysicalPlan>,
        limit: Option<u64>,
        offset: u64,
    },
    Distinct {
        input: Box<PhysicalPlan>,
        strategy: DistinctStrategy,
    },
    /// Cardinality guard for an uncorrelated scalar subquery: passes its input
    /// through unchanged, erroring at execution if the input yields >1 row.
    /// One input, same output schema.
    AssertMaxOneRow { input: Box<PhysicalPlan> },
    Union {
        inputs: Vec<PhysicalPlan>,
        all: bool,
    },
    /// `INTERSECT [ALL]` / `EXCEPT [ALL]`. Output schema = left's.
    SetOp {
        op: SetOpKind,
        left: Box<PhysicalPlan>,
        right: Box<PhysicalPlan>,
        all: bool,
    },
    Values {
        rows: Vec<Vec<Expr>>,
        output_schema: RelationalSchema,
    },
}

impl PhysicalPlan {
    /// Output schema of this node. Mirrors the algebra crate's
    /// `LogicalNode::output_schema` because the planner is
    /// non-destructive: rewrites preserve every node's output
    /// shape.
    pub fn output_schema(&self) -> RelationalSchema {
        match self {
            PhysicalPlan::Scan { output_schema, .. } => output_schema.clone(),
            PhysicalPlan::Filter { input, .. } => input.output_schema(),
            PhysicalPlan::Project { outputs, .. } => RelationalSchema::new(
                outputs
                    .iter()
                    .map(|o| proximadb_relational_types::ColumnInfo {
                        name: o.name.clone(),
                        ty: o.expr.result_type(),
                        nullable: true,
                    })
                    .collect(),
            ),
            PhysicalPlan::Join {
                left, right, kind, ..
            } => kind.output_schema(left.output_schema(), || right.output_schema()),
            PhysicalPlan::Aggregate {
                group_by,
                aggregates,
                ..
            } => {
                let mut cols: Vec<proximadb_relational_types::ColumnInfo> = group_by
                    .iter()
                    .map(|g| proximadb_relational_types::ColumnInfo {
                        name: g.name.clone(),
                        ty: g.expr.result_type(),
                        nullable: true,
                    })
                    .collect();
                for a in aggregates {
                    cols.push(proximadb_relational_types::ColumnInfo {
                        name: a.name.clone(),
                        ty: a.agg.result_type(),
                        nullable: !matches!(a.agg, AggregateExpr::Count { .. }),
                    });
                }
                RelationalSchema::new(cols)
            }
            PhysicalPlan::Sort { input, .. }
            | PhysicalPlan::Limit { input, .. }
            | PhysicalPlan::Distinct { input, .. }
            | PhysicalPlan::AssertMaxOneRow { input } => input.output_schema(),
            PhysicalPlan::Union { inputs, .. } => inputs
                .first()
                .map(|i| i.output_schema())
                .unwrap_or_default(),
            PhysicalPlan::SetOp { left, .. } => left.output_schema(),
            PhysicalPlan::Values { output_schema, .. } => output_schema.clone(),
        }
    }
}

// =========================================================================
// EXPLAIN rendering
// =========================================================================

/// Render a planned [`PhysicalPlan`] tree as indented text, one line per
/// operator, for `EXPLAIN SELECT` disclosure (ADR-004 unified EXPLAIN; the
/// pgwire read path surfaces these alongside the route decision).
///
/// STRUCTURAL only: each line names the operator and its planning-decided
/// attributes — scan access method (`FullScan`/`PkLookup`), which pushdowns
/// landed (predicate/projection/limit), and the concrete join/aggregate/sort/
/// distinct strategy. It deliberately emits NO cost/row estimates: the planner
/// is rule-based with no CBO yet, and invented numbers would be dishonest.
pub fn explain_physical(plan: &PhysicalPlan) -> Vec<String> {
    let mut lines = Vec::new();
    render_explain_node(plan, 0, &mut lines);
    lines
}

fn render_explain_node(plan: &PhysicalPlan, depth: usize, lines: &mut Vec<String>) {
    let indent = "  ".repeat(depth);
    match plan {
        PhysicalPlan::Scan {
            table,
            projection,
            predicate,
            limit,
            access,
            ..
        } => {
            let access = match access {
                ScanAccess::FullScan => "FullScan",
                ScanAccess::PkLookup { .. } => "PkLookup",
                ScanAccess::PkLookupBatch { .. } => "PkLookupBatch",
                ScanAccess::SecondaryLookup { .. } => "SecondaryLookup",
            };
            let predicate = if predicate.is_some() { "yes" } else { "no" };
            let projection = match projection {
                Some(cols) => format!("{} cols", cols.len()),
                None => "all".to_string(),
            };
            let limit = match limit {
                Some(n) => n.to_string(),
                None => "none".to_string(),
            };
            lines.push(format!(
                "{indent}Scan table={} access={access} predicate={predicate} projection={projection} limit={limit}",
                table.name
            ));
        }
        PhysicalPlan::Filter { input, .. } => {
            lines.push(format!("{indent}Filter"));
            render_explain_node(input, depth + 1, lines);
        }
        PhysicalPlan::Project { input, outputs } => {
            lines.push(format!("{indent}Project outputs={}", outputs.len()));
            render_explain_node(input, depth + 1, lines);
        }
        PhysicalPlan::Join {
            left,
            right,
            kind,
            on,
            strategy,
        } => {
            let strategy = match strategy {
                JoinStrategy::Hash { build_side } => {
                    let side = match build_side {
                        JoinSide::Left => "Left",
                        JoinSide::Right => "Right",
                    };
                    format!("Hash(build={side})")
                }
                JoinStrategy::NestedLoop => "NestedLoop".to_string(),
                JoinStrategy::SortMerge => "SortMerge".to_string(),
                JoinStrategy::Auto => "Auto".to_string(),
            };
            let on = if on.is_some() { "yes" } else { "no" };
            lines.push(format!(
                "{indent}Join kind={} strategy={strategy} on={on}",
                kind.as_str()
            ));
            render_explain_node(left, depth + 1, lines);
            render_explain_node(right, depth + 1, lines);
        }
        PhysicalPlan::Aggregate {
            input,
            group_by,
            aggregates,
            having,
            strategy,
        } => {
            let having = if having.is_some() { "yes" } else { "no" };
            lines.push(format!(
                "{indent}Aggregate groups={} aggs={} strategy={strategy:?} having={having}",
                group_by.len(),
                aggregates.len()
            ));
            render_explain_node(input, depth + 1, lines);
        }
        PhysicalPlan::Sort {
            input,
            keys,
            strategy,
        } => {
            lines.push(format!(
                "{indent}Sort keys={} strategy={strategy:?}",
                keys.len()
            ));
            render_explain_node(input, depth + 1, lines);
        }
        PhysicalPlan::Limit {
            input,
            limit,
            offset,
        } => {
            let limit = match limit {
                Some(n) => n.to_string(),
                None => "none".to_string(),
            };
            lines.push(format!("{indent}Limit limit={limit} offset={offset}"));
            render_explain_node(input, depth + 1, lines);
        }
        PhysicalPlan::Distinct { input, strategy } => {
            lines.push(format!("{indent}Distinct strategy={strategy:?}"));
            render_explain_node(input, depth + 1, lines);
        }
        PhysicalPlan::AssertMaxOneRow { input } => {
            lines.push(format!("{indent}AssertMaxOneRow"));
            render_explain_node(input, depth + 1, lines);
        }
        PhysicalPlan::Union { inputs, all } => {
            lines.push(format!("{indent}Union all={all}"));
            for input in inputs {
                render_explain_node(input, depth + 1, lines);
            }
        }
        PhysicalPlan::SetOp {
            op,
            left,
            right,
            all,
        } => {
            lines.push(format!("{indent}SetOp op={op:?} all={all}"));
            render_explain_node(left, depth + 1, lines);
            render_explain_node(right, depth + 1, lines);
        }
        PhysicalPlan::Values { rows, .. } => {
            lines.push(format!("{indent}Values rows={}", rows.len()));
        }
    }
}

// =========================================================================
// Planner
// =========================================================================

/// Capability lookup: given a table, what can the adapter do?
/// Production callers wire this to a registry; tests pass a
/// closure with deterministic capabilities.
pub trait CapabilityResolver: Send + Sync {
    fn capabilities(&self, table: &TableId) -> ReaderCapabilities;

    /// Primary key column ordinals for `table`. Used by the
    /// PK-lookup rewrite. Empty Vec means no PK (or unknown);
    /// PK-lookup rewriting is skipped.
    fn primary_key(&self, table: &TableId) -> Vec<usize> {
        let _ = table;
        Vec::new()
    }

    /// Names of `table`'s single-column non-PK secondary indexes
    /// (TD-127). Used by the `SecondaryLookup` rewrite to gate which
    /// columns an equality / `IN`-list may probe. Empty (the
    /// default) means no secondary index is known, so the rewrite is
    /// skipped and the predicate stays a scan + filter.
    fn secondary_index_columns(&self, table: &TableId) -> Vec<String> {
        let _ = table;
        Vec::new()
    }
}

/// Reference resolver that always returns the same capabilities
/// and PK. Used in tests; production wires a real registry.
pub struct StaticCapabilities {
    pub caps: ReaderCapabilities,
    pub pk_columns: Vec<usize>,
    /// Names of the table's non-PK secondary-indexed columns
    /// (TD-127). Empty = none.
    pub secondary_columns: Vec<String>,
}

impl CapabilityResolver for StaticCapabilities {
    fn capabilities(&self, _table: &TableId) -> ReaderCapabilities {
        self.caps
    }
    fn primary_key(&self, _table: &TableId) -> Vec<usize> {
        self.pk_columns.clone()
    }
    fn secondary_index_columns(&self, _table: &TableId) -> Vec<String> {
        self.secondary_columns.clone()
    }
}

/// The planner. Holds a [`CapabilityResolver`] for adapter
/// pushdown decisions.
pub struct Planner<R: CapabilityResolver> {
    resolver: R,
}

impl<R: CapabilityResolver> Planner<R> {
    pub fn new(resolver: R) -> Self {
        Self { resolver }
    }

    /// Run the full planning pipeline: logical rewrites → lower
    /// → physical rewrites. Validates the input plan first.
    pub fn plan(&self, logical: LogicalNode) -> Result<PhysicalPlan, PlanError> {
        logical.validate()?;
        // 1. Logical rewrites.
        let logical = rewrite_logical(logical);
        // 2. Lower to physical.
        let physical = lower_to_physical(logical);
        // 3. Physical rewrites: predicate pushdown (with the
        //    PK-lookup rewrite as a sub-case), then projection
        //    pushdown (which narrows each Scan's output and
        //    rebinds upstream column ordinals).
        let physical = push_predicates(physical, &self.resolver);
        let physical = push_projections(physical)?;
        Ok(physical)
    }
}

// =========================================================================
// Pass 1: Logical rewrites
// =========================================================================

pub fn rewrite_logical(node: LogicalNode) -> LogicalNode {
    proximadb_relational_algebra::transform(node, |n| {
        let n = merge_filters(n);
        constant_fold_expressions(n)
    })
}

/// `Filter(Filter(input, a), b)` → `Filter(input, a AND b)`.
/// Reduces tree depth and lets predicate-pushdown collapse the
/// combined predicate into the scan in one pass.
pub fn merge_filters(node: LogicalNode) -> LogicalNode {
    match node {
        LogicalNode::Filter {
            input,
            predicate: outer,
        } => {
            if let LogicalNode::Filter {
                input: inner,
                predicate: inner_pred,
            } = *input
            {
                LogicalNode::Filter {
                    input: inner,
                    predicate: Expr::BinaryOp {
                        op: BinaryOp::And,
                        left: Box::new(inner_pred),
                        right: Box::new(outer),
                    },
                }
            } else {
                LogicalNode::Filter {
                    input: Box::new(*input),
                    predicate: outer,
                }
            }
        }
        other => other,
    }
}

/// Constant folding on expressions inside a node. The
/// `transform` visitor calls this bottom-up; only the
/// expressions in the current node are folded (children are
/// already visited).
pub fn constant_fold_expressions(node: LogicalNode) -> LogicalNode {
    match node {
        LogicalNode::Filter { input, predicate } => LogicalNode::Filter {
            input,
            predicate: fold_expr(predicate),
        },
        LogicalNode::Project { input, outputs } => LogicalNode::Project {
            input,
            outputs: outputs
                .into_iter()
                .map(|o| NamedExpr {
                    name: o.name,
                    expr: fold_expr(o.expr),
                })
                .collect(),
        },
        LogicalNode::Sort { input, keys } => LogicalNode::Sort {
            input,
            keys: keys
                .into_iter()
                .map(|k| SortKey {
                    expr: fold_expr(k.expr),
                    descending: k.descending,
                    nulls_first: k.nulls_first,
                })
                .collect(),
        },
        LogicalNode::Join {
            left,
            right,
            kind,
            on,
            strategy,
        } => LogicalNode::Join {
            left,
            right,
            kind,
            on: on.map(fold_expr),
            strategy,
        },
        LogicalNode::Aggregate {
            input,
            group_by,
            aggregates,
            having,
        } => LogicalNode::Aggregate {
            input,
            group_by: group_by
                .into_iter()
                .map(|g| NamedExpr {
                    name: g.name,
                    expr: fold_expr(g.expr),
                })
                .collect(),
            aggregates,
            having: having.map(fold_expr),
        },
        other => other,
    }
}

/// Single-pass constant fold over an expression. Pure literals
/// short-circuit; column refs and other non-literal subtrees pass
/// through untouched.
pub fn fold_expr(expr: Expr) -> Expr {
    match expr {
        Expr::BinaryOp { op, left, right } => {
            let left = fold_expr(*left);
            let right = fold_expr(*right);
            // If BOTH sides are literals, evaluate.
            if let (Expr::Literal { .. }, Expr::Literal { .. }) = (&left, &right)
                && let Ok(v) = (Expr::BinaryOp {
                    op,
                    left: Box::new(left.clone()),
                    right: Box::new(right.clone()),
                })
                .eval(&Vec::new(), &NoFunctions)
            {
                return Expr::literal(v);
            }
            Expr::BinaryOp {
                op,
                left: Box::new(left),
                right: Box::new(right),
            }
        }
        Expr::UnaryOp { op, expr } => {
            let inner = fold_expr(*expr);
            if let Expr::Literal { .. } = &inner
                && let Ok(v) = (Expr::UnaryOp {
                    op,
                    expr: Box::new(inner.clone()),
                })
                .eval(&Vec::new(), &NoFunctions)
            {
                return Expr::literal(v);
            }
            Expr::UnaryOp {
                op,
                expr: Box::new(inner),
            }
        }
        Expr::Cast { expr, ty } => Expr::Cast {
            expr: Box::new(fold_expr(*expr)),
            ty,
        },
        Expr::IsNull { expr, not } => Expr::IsNull {
            expr: Box::new(fold_expr(*expr)),
            not,
        },
        Expr::Between {
            expr,
            low,
            high,
            not,
        } => Expr::Between {
            expr: Box::new(fold_expr(*expr)),
            low: Box::new(fold_expr(*low)),
            high: Box::new(fold_expr(*high)),
            not,
        },
        Expr::In { expr, list, not } => Expr::In {
            expr: Box::new(fold_expr(*expr)),
            list: list.into_iter().map(fold_expr).collect(),
            not,
        },
        Expr::Like {
            expr,
            pattern,
            not,
            case_insensitive,
        } => Expr::Like {
            expr: Box::new(fold_expr(*expr)),
            pattern: Box::new(fold_expr(*pattern)),
            not,
            case_insensitive,
        },
        Expr::Case {
            branches,
            otherwise,
        } => Expr::Case {
            branches: branches
                .into_iter()
                .map(|(c, t)| (fold_expr(c), fold_expr(t)))
                .collect(),
            otherwise: otherwise.map(|o| Box::new(fold_expr(*o))),
        },
        Expr::Coalesce(args) => Expr::Coalesce(args.into_iter().map(fold_expr).collect()),
        Expr::NullIf { left, right } => Expr::NullIf {
            left: Box::new(fold_expr(*left)),
            right: Box::new(fold_expr(*right)),
        },
        Expr::FuncCall {
            name,
            args,
            return_ty,
        } => Expr::FuncCall {
            name,
            args: args.into_iter().map(fold_expr).collect(),
            return_ty,
        },
        other => other,
    }
}

// =========================================================================
// Pass 2: Lower to physical
// =========================================================================

/// Stack red-zone / growth for the plan-tree lowering recursion (TD-EXEC-2 §1.a).
/// Deliberately generous pending Slice-1 frame-cost calibration: the per-frame
/// check is a TLS read + pointer compare (~ns) and a fresh segment is allocated
/// only when the descent actually nears the limit — so any plan depth lowers
/// correctly on any worker stack, retiring the flat-8 MB dependence.
const LOWER_RED_ZONE: usize = 256 * 1024;
const LOWER_STACK_GROW: usize = 4 * 1024 * 1024;

/// Lower a logical plan to a physical plan.
///
/// Guards every recursion level with [`stacker::maybe_grow`] so a deeply nested
/// plan (deep join / correlated-subquery trees, e.g. TPC-H Q2/Q7) grows the stack
/// on demand instead of overflowing the worker thread (TD-EXEC-2 §1.a). The
/// recursive descent goes back through this public entry, so each level checks its
/// own headroom.
pub fn lower_to_physical(node: LogicalNode) -> PhysicalPlan {
    stacker::maybe_grow(LOWER_RED_ZONE, LOWER_STACK_GROW, || {
        // TD-EXEC-2 Slice 1: sample the recursion's stack low-water mark when a
        // probe is armed (a TLS read + branch otherwise — same order as the
        // maybe_grow check above).
        stack_probe::note();
        lower_to_physical_inner(node)
    })
}

fn lower_to_physical_inner(node: LogicalNode) -> PhysicalPlan {
    match node {
        LogicalNode::Scan {
            table,
            table_schema,
            projected_columns,
            predicate,
        } => PhysicalPlan::Scan {
            table,
            output_schema: match &projected_columns {
                Some(cols) => table_schema.project(cols),
                None => table_schema.clone(),
            },
            projection: projected_columns
                .as_ref()
                .map(|cols| cols.iter().map(|c| c.name.clone()).collect()),
            predicate,
            limit: None,
            access: ScanAccess::FullScan,
        },
        LogicalNode::Filter { input, predicate } => PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(*input)),
            predicate,
        },
        LogicalNode::Project { input, outputs } => PhysicalPlan::Project {
            input: Box::new(lower_to_physical(*input)),
            outputs,
        },
        LogicalNode::Join {
            left,
            right,
            kind,
            on,
            strategy: _,
        } => {
            let strategy = pick_join_strategy(kind, on.as_ref());
            PhysicalPlan::Join {
                left: Box::new(lower_to_physical(*left)),
                right: Box::new(lower_to_physical(*right)),
                kind,
                on,
                strategy,
            }
        }
        LogicalNode::Aggregate {
            input,
            group_by,
            aggregates,
            having,
        } => {
            let strategy = if group_by.is_empty() {
                AggregateStrategy::Streaming
            } else {
                AggregateStrategy::Hash
            };
            PhysicalPlan::Aggregate {
                input: Box::new(lower_to_physical(*input)),
                group_by,
                aggregates,
                having,
                strategy,
            }
        }
        LogicalNode::Sort { input, keys } => PhysicalPlan::Sort {
            input: Box::new(lower_to_physical(*input)),
            keys,
            strategy: SortStrategy::InMemory,
        },
        LogicalNode::Limit {
            input,
            limit,
            offset,
        } => PhysicalPlan::Limit {
            input: Box::new(lower_to_physical(*input)),
            limit,
            offset,
        },
        LogicalNode::Distinct { input } => PhysicalPlan::Distinct {
            input: Box::new(lower_to_physical(*input)),
            strategy: DistinctStrategy::Hash,
        },
        LogicalNode::AssertMaxOneRow { input } => PhysicalPlan::AssertMaxOneRow {
            input: Box::new(lower_to_physical(*input)),
        },
        LogicalNode::Union { inputs, all } => PhysicalPlan::Union {
            inputs: inputs.into_iter().map(lower_to_physical).collect(),
            all,
        },
        LogicalNode::Values {
            rows,
            output_schema,
        } => PhysicalPlan::Values {
            rows,
            output_schema,
        },
        LogicalNode::CteBind { usages, .. } => {
            // MVP: inline single-use CTEs by lowering `usages`
            // directly. Multi-use materialisation is Phase 3.
            lower_to_physical(*usages)
        }
        LogicalNode::CteRef { .. } => {
            // Unbound at MVP — should have been resolved by a
            // pre-pass. For now we lower to an empty Values node
            // with the declared schema so downstream operators
            // don't crash; the planner's validate() catches the
            // case before we get here.
            PhysicalPlan::Values {
                rows: Vec::new(),
                output_schema: RelationalSchema::default(),
            }
        }
        LogicalNode::SetOp {
            op,
            left,
            right,
            all,
        } => PhysicalPlan::SetOp {
            op,
            left: Box::new(lower_to_physical(*left)),
            right: Box::new(lower_to_physical(*right)),
            all,
        },
    }
}

/// Default join-strategy picker for MVP. Cost-aware selection
/// (build-side choice via cardinality estimate) is Phase 3.
pub fn pick_join_strategy(kind: JoinKind, on: Option<&Expr>) -> JoinStrategy {
    match kind {
        // CROSS has no ON — nested loop is the only correct strategy.
        JoinKind::Cross => JoinStrategy::NestedLoop,
        // Null-aware anti join needs SQL three-valued ON evaluation per right row
        // (only implemented in the NestedLoop executor; HashJoin's equi-key match
        // can't express the NULL/UNKNOWN cases). Hash NAAJ is a perf follow-up.
        JoinKind::AntiNullAware => JoinStrategy::NestedLoop,
        // RIGHT/FULL are correct on BOTH paths now: HashJoin drains unmatched
        // build rows, NestedLoop handles the non-equi case — so they follow the
        // normal equi→Hash / else→NestedLoop choice.
        _ => match on {
            Some(predicate) if is_equi_join_predicate(predicate) => JoinStrategy::Hash {
                build_side: JoinSide::Right,
            },
            _ => JoinStrategy::NestedLoop,
        },
    }
}

/// True if the predicate is purely equality conjunctions
/// (`col_l = col_r [AND col_l = col_r]…`). Hash join wants this
/// shape; anything more complex falls back to nested loop.
fn is_equi_join_predicate(expr: &Expr) -> bool {
    // Row hash joins encode all integer widths as i128. Preserve exact
    // integer equality even above the 53-bit precision of f64.
    fn integer(ty: &ProximaType) -> bool {
        use ProximaType::*;
        matches!(
            ty,
            Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64
        )
    }

    match expr {
        Expr::BinaryOp {
            op: BinaryOp::Eq,
            left,
            right,
        } => matches!(
            (left.as_ref(), right.as_ref()),
            (Expr::Column(l), Expr::Column(r))
                if l.ty == r.ty || (integer(&l.ty) && integer(&r.ty))
        ),
        Expr::BinaryOp {
            op: BinaryOp::And,
            left,
            right,
        } => is_equi_join_predicate(left) && is_equi_join_predicate(right),
        _ => false,
    }
}

// =========================================================================
// Pass 3: Physical rewrites
// =========================================================================

/// Predicate pushdown — `Filter(Scan)` becomes
/// `Scan{predicate}` when the adapter declares
/// `push_predicate = true`. Walks the tree bottom-up.
pub fn push_predicates<R: CapabilityResolver>(plan: PhysicalPlan, resolver: &R) -> PhysicalPlan {
    match plan {
        PhysicalPlan::Filter { input, predicate } => {
            let input = push_predicates(*input, resolver);
            // Only push into a bare Scan node — don't reach past
            // intermediate operators (those would need rewriting).
            match input {
                PhysicalPlan::Scan {
                    table,
                    output_schema,
                    projection,
                    predicate: existing,
                    limit,
                    access,
                } => {
                    let caps = resolver.capabilities(&table);
                    // Try PK-lookup rewrite first when applicable.
                    let pk_cols = resolver.primary_key(&table);
                    let pk_lookup_supported = caps.pk_lookup;
                    let combined = combine_predicates(existing.clone(), Some(predicate.clone()));
                    if pk_lookup_supported
                        && !pk_cols.is_empty()
                        && matches!(access, ScanAccess::FullScan)
                        && let Some(key) = try_pk_lookup(&combined, &pk_cols, &output_schema)
                    {
                        return PhysicalPlan::Scan {
                            table,
                            output_schema,
                            projection,
                            // PK lookup acts as the predicate; we
                            // can drop the predicate from the scan
                            // since the adapter resolves the single
                            // matching row directly.
                            predicate: None,
                            limit,
                            access: ScanAccess::PkLookup { key },
                        };
                    }
                    // TD-128: discrete multi-key batch — `PK IN (...)`
                    // or a pure `PK = a OR PK = b …`. Fully captured by
                    // the keys, so (like single-key PkLookup) DROP the
                    // predicate.
                    if caps.pk_lookup_batch
                        && !pk_cols.is_empty()
                        && matches!(access, ScanAccess::FullScan)
                        && let Some(keys) = try_pk_lookup_batch(&combined, &pk_cols)
                    {
                        return PhysicalPlan::Scan {
                            table,
                            output_schema,
                            projection,
                            predicate: None,
                            limit,
                            access: ScanAccess::PkLookupBatch { keys },
                        };
                    }
                    // TD-127: secondary-index lookup — an equality / IN
                    // on a non-PK secondary-indexed column. The index
                    // only NARROWS, so KEEP the predicate as a residual
                    // Filter above the scan (the executor re-checks every
                    // candidate, and falls back to a full scan when the
                    // reader has no built index).
                    let secondary_cols = resolver.secondary_index_columns(&table);
                    if caps.secondary_lookup
                        && !secondary_cols.is_empty()
                        && matches!(access, ScanAccess::FullScan)
                        && let Some((column, values)) =
                            try_secondary_lookup(&combined, &secondary_cols, &output_schema)
                    {
                        // Push the combined predicate into the scan too
                        // (used only on the full-scan fallback) when the
                        // adapter pushes predicates; the residual Filter
                        // is the row-exact authority on both paths.
                        let scan_predicate = if caps.push_predicate {
                            combined.clone()
                        } else {
                            None
                        };
                        let scan = PhysicalPlan::Scan {
                            table,
                            output_schema,
                            projection,
                            predicate: scan_predicate,
                            limit,
                            access: ScanAccess::SecondaryLookup { column, values },
                        };
                        return match combined {
                            Some(p) => PhysicalPlan::Filter {
                                input: Box::new(scan),
                                predicate: p,
                            },
                            None => scan,
                        };
                    }
                    if caps.push_predicate {
                        PhysicalPlan::Scan {
                            table,
                            output_schema,
                            projection,
                            predicate: combined,
                            limit,
                            access,
                        }
                    } else {
                        // Adapter doesn't push predicates;
                        // restore the Filter above the Scan.
                        PhysicalPlan::Filter {
                            input: Box::new(PhysicalPlan::Scan {
                                table,
                                output_schema,
                                projection,
                                predicate: existing,
                                limit,
                                access,
                            }),
                            predicate,
                        }
                    }
                }
                // Join-predicate pushdown: split the filter's AND-conjuncts by
                // which join side they reference and push each into the matching
                // PRESERVED-side child (so it reaches the scan — enabling
                // predicate pushdown AND PkLookup on the dimension side). Mixed
                // / non-pushable conjuncts stay as a residual Filter above the
                // join (the join output schema is still left++right, so their
                // ordinals are unchanged). The `on` clause is untouched.
                PhysicalPlan::Join {
                    left,
                    right,
                    kind,
                    on,
                    strategy,
                } => {
                    let left_width = left.output_schema().columns.len();
                    let mut left_bucket: Vec<Expr> = Vec::new();
                    let mut right_bucket: Vec<Expr> = Vec::new();
                    let mut implicit_join_bucket: Vec<Expr> = Vec::new();
                    let mut residual: Vec<Expr> = Vec::new();
                    for conj in flatten_and(&predicate).into_iter().cloned() {
                        if kind == JoinKind::Cross && is_cross_side_equality(&conj, left_width) {
                            implicit_join_bucket.push(conj);
                            continue;
                        }
                        // Factor a cross-side equi-key shared by EVERY branch of a
                        // top-level disjunction out of the OR, so a comma-join whose
                        // join key only appears inside an `OR` of range predicates
                        // (TPC-H Q19) still normalizes to an equi-join instead of a
                        // raw cross product. `(A=B ∧ p1) ∨ (A=B ∧ p2)` ≡
                        // `A=B ∧ (p1 ∨ p2)`: A=B becomes the join key, the reduced
                        // disjunction the residual filter.
                        if kind == JoinKind::Cross
                            && let Some((commons, reduced)) =
                                factor_common_cross_equalities(&conj, left_width)
                        {
                            implicit_join_bucket.extend(commons);
                            if let Some(r) = reduced {
                                residual.push(r);
                            }
                            continue;
                        }
                        let mut ords = Vec::new();
                        collect_column_ordinals(&conj, &mut ords);
                        if ords.is_empty() {
                            residual.push(conj);
                        } else if ords.iter().all(|o| *o < left_width) && can_push_to_left(kind) {
                            left_bucket.push(conj);
                        } else if ords.iter().all(|o| *o >= left_width) && can_push_to_right(kind) {
                            // Rebase right-side ordinals onto the right child.
                            right_bucket.push(shift_column_ordinals(conj, left_width));
                        } else {
                            residual.push(conj);
                        }
                    }
                    let new_left = match combine_all(left_bucket) {
                        Some(p) => Box::new(push_predicates(
                            PhysicalPlan::Filter {
                                input: left,
                                predicate: p,
                            },
                            resolver,
                        )),
                        None => left,
                    };
                    let new_right = match combine_all(right_bucket) {
                        Some(p) => Box::new(push_predicates(
                            PhysicalPlan::Filter {
                                input: right,
                                predicate: p,
                            },
                            resolver,
                        )),
                        None => right,
                    };
                    let (kind, on, strategy) =
                        if kind == JoinKind::Cross && !implicit_join_bucket.is_empty() {
                            let on = combine_all(implicit_join_bucket);
                            (
                                JoinKind::Inner,
                                on.clone(),
                                pick_join_strategy(JoinKind::Inner, on.as_ref()),
                            )
                        } else {
                            (kind, on, strategy)
                        };
                    let joined = PhysicalPlan::Join {
                        left: new_left,
                        right: new_right,
                        kind,
                        on,
                        strategy,
                    };
                    match combine_all(residual) {
                        Some(p) => PhysicalPlan::Filter {
                            input: Box::new(joined),
                            predicate: p,
                        },
                        None => joined,
                    }
                }
                other => PhysicalPlan::Filter {
                    input: Box::new(other),
                    predicate,
                },
            }
        }
        PhysicalPlan::Project { input, outputs } => PhysicalPlan::Project {
            input: Box::new(push_predicates(*input, resolver)),
            outputs,
        },
        PhysicalPlan::Sort {
            input,
            keys,
            strategy,
        } => PhysicalPlan::Sort {
            input: Box::new(push_predicates(*input, resolver)),
            keys,
            strategy,
        },
        PhysicalPlan::Limit {
            input,
            limit,
            offset,
        } => PhysicalPlan::Limit {
            input: Box::new(push_predicates(*input, resolver)),
            limit,
            offset,
        },
        PhysicalPlan::Distinct { input, strategy } => PhysicalPlan::Distinct {
            input: Box::new(push_predicates(*input, resolver)),
            strategy,
        },
        PhysicalPlan::AssertMaxOneRow { input } => PhysicalPlan::AssertMaxOneRow {
            input: Box::new(push_predicates(*input, resolver)),
        },
        PhysicalPlan::Aggregate {
            input,
            group_by,
            aggregates,
            having,
            strategy,
        } => PhysicalPlan::Aggregate {
            input: Box::new(push_predicates(*input, resolver)),
            group_by,
            aggregates,
            having,
            strategy,
        },
        PhysicalPlan::Join {
            left,
            right,
            kind,
            on,
            strategy,
        } => {
            let left = push_predicates(*left, resolver);
            let right = push_predicates(*right, resolver);
            // ON-predicate pushdown: split the join condition's AND-conjuncts and
            // push each single-side conjunct into the matching child scan. Unlike
            // WHERE (which pushes to the PRESERVED side), an ON filter applies
            // DURING the join, so a single-side conjunct on the NULL-SUPPLYING side
            // can be pre-applied (matched rows unchanged; unmatched preserved rows
            // still null-extend). Scoped to INNER (either side) + LEFT (right side)
            // — RIGHT/FULL join execution is incomplete. Cross-side / unpushable
            // conjuncts stay as the residual `on`; the strategy is recomputed from
            // it (a non-equi residual can't ride on a Hash join, and dropping a
            // non-equi single-side conjunct can upgrade NestedLoop → Hash).
            let Some(on_pred) = on else {
                return PhysicalPlan::Join {
                    left: Box::new(left),
                    right: Box::new(right),
                    kind,
                    on: None,
                    strategy,
                };
            };
            let left_width = left.output_schema().columns.len();
            let mut left_bucket: Vec<Expr> = Vec::new();
            let mut right_bucket: Vec<Expr> = Vec::new();
            let mut residual: Vec<Expr> = Vec::new();
            for conj in flatten_and(&on_pred).into_iter().cloned() {
                let mut ords = Vec::new();
                collect_column_ordinals(&conj, &mut ords);
                if ords.is_empty() {
                    residual.push(conj);
                } else if ords.iter().all(|o| *o < left_width) && on_can_push_to_left(kind) {
                    left_bucket.push(conj);
                } else if ords.iter().all(|o| *o >= left_width) && on_can_push_to_right(kind) {
                    right_bucket.push(shift_column_ordinals(conj, left_width));
                } else {
                    residual.push(conj);
                }
            }
            let new_left = match combine_all(left_bucket) {
                Some(p) => push_predicates(
                    PhysicalPlan::Filter {
                        input: Box::new(left),
                        predicate: p,
                    },
                    resolver,
                ),
                None => left,
            };
            let new_right = match combine_all(right_bucket) {
                Some(p) => push_predicates(
                    PhysicalPlan::Filter {
                        input: Box::new(right),
                        predicate: p,
                    },
                    resolver,
                ),
                None => right,
            };
            let residual_on = combine_all(residual);
            // HashJoin ignores `on` at runtime (equi-key match only); recompute the
            // strategy from the residual so a non-equi residual routes to NestedLoop
            // (and a now-pure-equi residual can upgrade to Hash).
            let strategy = pick_join_strategy(kind, residual_on.as_ref());
            PhysicalPlan::Join {
                left: Box::new(new_left),
                right: Box::new(new_right),
                kind,
                on: residual_on,
                strategy,
            }
        }
        PhysicalPlan::Union { inputs, all } => PhysicalPlan::Union {
            inputs: inputs
                .into_iter()
                .map(|i| push_predicates(i, resolver))
                .collect(),
            all,
        },
        PhysicalPlan::SetOp {
            op,
            left,
            right,
            all,
        } => PhysicalPlan::SetOp {
            op,
            left: Box::new(push_predicates(*left, resolver)),
            right: Box::new(push_predicates(*right, resolver)),
            all,
        },
        leaf @ (PhysicalPlan::Scan { .. } | PhysicalPlan::Values { .. }) => leaf,
    }
}

fn combine_predicates(a: Option<Expr>, b: Option<Expr>) -> Option<Expr> {
    match (a, b) {
        (None, None) => None,
        (Some(p), None) | (None, Some(p)) => Some(p),
        (Some(l), Some(r)) => Some(Expr::BinaryOp {
            op: BinaryOp::And,
            left: Box::new(l),
            right: Box::new(r),
        }),
    }
}

/// Attempt to extract a PK lookup from a predicate. Returns
/// `Some(key_exprs)` when the predicate is an AND-chain of
/// equalities covering every PK column with a literal-or-bound
/// expression on the right-hand side.
fn try_pk_lookup(
    predicate: &Option<Expr>,
    pk_cols: &[usize],
    _output_schema: &RelationalSchema,
) -> Option<Vec<Expr>> {
    let p = predicate.as_ref()?;
    let conjuncts = flatten_and(p);
    let mut key: Vec<Option<Expr>> = vec![None; pk_cols.len()];
    for conj in &conjuncts {
        let Expr::BinaryOp {
            op: BinaryOp::Eq,
            left,
            right,
        } = conj
        else {
            return None;
        };
        // Find which side is the column ref and which is the
        // value. PK lookup wants `pk_col = <literal-or-bound>`.
        let (col, value) = match (left.as_ref(), right.as_ref()) {
            (Expr::Column(c), v) => (c, v),
            (v, Expr::Column(c)) => (c, v),
            _ => return None,
        };
        // Find which PK slot the column matches.
        let slot = pk_cols.iter().position(|p| *p == col.ordinal)?;
        // Value must not itself reference a column (we need a
        // constant expression to probe with).
        if expression_references_columns(value) {
            return None;
        }
        if key[slot].is_some() {
            // Duplicate predicate on the same PK column —
            // conservative: don't rewrite.
            return None;
        }
        key[slot] = Some(value.clone());
    }
    // All PK slots must be covered.
    key.into_iter().collect()
}

/// TD-128: extract a discrete multi-key batch from a predicate that is
/// ENTIRELY a single-column `PK IN (v1, v2, …)` or a pure
/// `PK = a OR PK = b OR …` disjunction. Returns one key tuple per
/// value (single-component in v1). Returns `None` when the predicate
/// has any other shape (an ANDed residual, a non-PK column, a
/// column-referencing value, or `NOT IN`) so the caller leaves the
/// predicate intact. Only fires for single-column PKs.
fn try_pk_lookup_batch(predicate: &Option<Expr>, pk_cols: &[usize]) -> Option<Vec<Vec<Expr>>> {
    // v1: single-column PK only.
    let [pk] = pk_cols else {
        return None;
    };
    let pk = *pk;
    let p = predicate.as_ref()?;
    match p {
        // `PK IN (v1, v2, …)` (not negated).
        Expr::In {
            expr,
            list,
            not: false,
        } => {
            let Expr::Column(c) = expr.as_ref() else {
                return None;
            };
            if c.ordinal != pk || list.is_empty() {
                return None;
            }
            if list.iter().any(expression_references_columns) {
                return None;
            }
            Some(list.iter().map(|v| vec![v.clone()]).collect())
        }
        // `PK = a OR PK = b OR …` — every disjunct must be a PK
        // equality against a constant.
        Expr::BinaryOp {
            op: BinaryOp::Or, ..
        } => {
            let mut keys = Vec::new();
            collect_pk_eq_disjuncts(p, pk, &mut keys)?;
            if keys.is_empty() { None } else { Some(keys) }
        }
        _ => None,
    }
}

/// Walk an OR-tree, collecting one `[value]` key per `PK = const`
/// leaf. Returns `None` if any leaf is not a PK equality against a
/// constant.
fn collect_pk_eq_disjuncts(expr: &Expr, pk: usize, out: &mut Vec<Vec<Expr>>) -> Option<()> {
    match expr {
        Expr::BinaryOp {
            op: BinaryOp::Or,
            left,
            right,
        } => {
            collect_pk_eq_disjuncts(left, pk, out)?;
            collect_pk_eq_disjuncts(right, pk, out)?;
            Some(())
        }
        Expr::BinaryOp {
            op: BinaryOp::Eq,
            left,
            right,
        } => {
            let (col, value) = match (left.as_ref(), right.as_ref()) {
                (Expr::Column(c), v) => (c, v),
                (v, Expr::Column(c)) => (c, v),
                _ => return None,
            };
            if col.ordinal != pk || expression_references_columns(value) {
                return None;
            }
            out.push(vec![value.clone()]);
            Some(())
        }
        _ => None,
    }
}

/// TD-127: find one secondary-index probe in a predicate — an
/// equality (`col = const`) or `IN`-list (`col IN (…)`, not negated)
/// on a column the table declares as a single-column secondary index.
/// Returns `(column_name, probe_values)` for the FIRST matching
/// conjunct. The remaining conjuncts stay in the residual Filter (the
/// index only narrows), so this scans the AND-conjuncts and does NOT
/// require the whole predicate to be the probe.
fn try_secondary_lookup(
    predicate: &Option<Expr>,
    secondary_cols: &[String],
    output_schema: &RelationalSchema,
) -> Option<(String, Vec<Expr>)> {
    let p = predicate.as_ref()?;
    // Resolve indexed column NAMES to ordinals in the (still full at
    // this pass) scan schema, matching how PK lookup matches on ordinal.
    let indexed: Vec<(usize, String)> = secondary_cols
        .iter()
        .filter_map(|name| {
            output_schema
                .column_by_name(name)
                .map(|(idx, info)| (idx, info.name.clone()))
        })
        .collect();
    if indexed.is_empty() {
        return None;
    }
    for conj in flatten_and(p) {
        match conj {
            Expr::BinaryOp {
                op: BinaryOp::Eq,
                left,
                right,
            } => {
                let (col, value) = match (left.as_ref(), right.as_ref()) {
                    (Expr::Column(c), v) => (c, v),
                    (v, Expr::Column(c)) => (c, v),
                    _ => continue,
                };
                if expression_references_columns(value) {
                    continue;
                }
                if let Some((_, name)) = indexed.iter().find(|(idx, _)| *idx == col.ordinal) {
                    return Some((name.clone(), vec![value.clone()]));
                }
            }
            Expr::In {
                expr,
                list,
                not: false,
            } => {
                let Expr::Column(c) = expr.as_ref() else {
                    continue;
                };
                if list.is_empty() || list.iter().any(expression_references_columns) {
                    continue;
                }
                if let Some((_, name)) = indexed.iter().find(|(idx, _)| *idx == c.ordinal) {
                    return Some((name.clone(), list.clone()));
                }
            }
            _ => continue,
        }
    }
    None
}

fn flatten_and(expr: &Expr) -> Vec<&Expr> {
    let mut out = Vec::new();
    flatten_and_into(expr, &mut out);
    out
}

fn flatten_and_into<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    match expr {
        Expr::BinaryOp {
            op: BinaryOp::And,
            left,
            right,
        } => {
            flatten_and_into(left, out);
            flatten_and_into(right, out);
        }
        other => out.push(other),
    }
}

/// Whether `expr` is a column equality spanning the two inputs of a
/// left++right combined schema. These are the safe join keys that normalize
/// ANSI comma joins from `Cross + Filter` to an inner equi-join.
fn is_cross_side_equality(expr: &Expr, left_width: usize) -> bool {
    let Expr::BinaryOp {
        op: BinaryOp::Eq,
        left,
        right,
    } = expr
    else {
        return false;
    };
    let (Expr::Column(left), Expr::Column(right)) = (left.as_ref(), right.as_ref()) else {
        return false;
    };
    (left.ordinal < left_width) != (right.ordinal < left_width)
}

/// Flatten a top-level disjunction into its OR-branches (descending only through
/// `Or` nodes, mirroring [`flatten_and`]). A non-`Or` expression yields one branch.
fn flatten_or(expr: &Expr) -> Vec<&Expr> {
    let mut out = Vec::new();
    flatten_or_into(expr, &mut out);
    out
}

fn flatten_or_into<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    match expr {
        Expr::BinaryOp {
            op: BinaryOp::Or,
            left,
            right,
        } => {
            flatten_or_into(left, out);
            flatten_or_into(right, out);
        }
        other => out.push(other),
    }
}

/// Combine predicates with `OR` (the disjunctive mirror of [`combine_all`]).
fn combine_any(preds: Vec<Expr>) -> Option<Expr> {
    preds.into_iter().fold(None, |acc, p| match acc {
        None => Some(p),
        Some(l) => Some(Expr::BinaryOp {
            op: BinaryOp::Or,
            left: Box::new(l),
            right: Box::new(p),
        }),
    })
}

/// Factor cross-side equi-join keys shared by EVERY branch of a top-level
/// disjunction out of that disjunction. `(A=B ∧ p1) ∨ (A=B ∧ p2) ∨ …` is
/// logically `A=B ∧ (p1 ∨ p2 ∨ …)` — A=B distributes over the OR because it
/// appears in every branch — so a comma-join whose join key only lives inside an
/// `OR` of range predicates (TPC-H Q19) still normalizes to an equi-join rather
/// than a raw cross product.
///
/// Returns the extracted equi-terms plus the reduced disjunction (the residual to
/// keep as a `Filter`), or `None` if `conj` is not a real (≥2-branch) disjunction
/// or shares no cross-side equality across all branches. If stripping the common
/// terms empties any branch — that branch was exactly `A=B`, so the disjunction
/// collapses to `A=B` by absorption — the residual is `None`.
fn factor_common_cross_equalities(
    conj: &Expr,
    left_width: usize,
) -> Option<(Vec<Expr>, Option<Expr>)> {
    let branches = flatten_or(conj);
    if branches.len() < 2 {
        return None;
    }
    let branch_terms: Vec<Vec<&Expr>> = branches.iter().map(|b| flatten_and(b)).collect();
    // Common cross-side equalities = those in the first branch present (structurally)
    // in every branch.
    let mut commons: Vec<Expr> = Vec::new();
    for t in &branch_terms[0] {
        if is_cross_side_equality(t, left_width)
            && !commons.contains(*t)
            && branch_terms.iter().all(|terms| terms.contains(t))
        {
            commons.push((*t).clone());
        }
    }
    if commons.is_empty() {
        return None;
    }
    // Rebuild each branch without the common terms; an emptied branch means the
    // whole disjunction reduces to the common terms (no residual filter).
    let mut reduced_branches: Vec<Expr> = Vec::with_capacity(branch_terms.len());
    for terms in &branch_terms {
        let remaining: Vec<Expr> = terms
            .iter()
            .filter(|t| !commons.contains(**t))
            .map(|t| (*t).clone())
            .collect();
        if remaining.is_empty() {
            return Some((commons, None));
        }
        if let Some(b) = combine_all(remaining) {
            reduced_branches.push(b);
        }
    }
    let reduced = combine_any(reduced_branches);
    Some((commons, reduced))
}

fn expression_references_columns(expr: &Expr) -> bool {
    match expr {
        Expr::Column(_) => true,
        Expr::Literal { .. } => false,
        Expr::Cast { expr, .. } | Expr::UnaryOp { expr, .. } | Expr::IsNull { expr, .. } => {
            expression_references_columns(expr)
        }
        Expr::BinaryOp { left, right, .. } => {
            expression_references_columns(left) || expression_references_columns(right)
        }
        Expr::Between {
            expr, low, high, ..
        } => {
            expression_references_columns(expr)
                || expression_references_columns(low)
                || expression_references_columns(high)
        }
        Expr::In { expr, list, .. } => {
            expression_references_columns(expr) || list.iter().any(expression_references_columns)
        }
        Expr::Like { expr, pattern, .. } => {
            expression_references_columns(expr) || expression_references_columns(pattern)
        }
        Expr::Case {
            branches,
            otherwise,
        } => {
            branches
                .iter()
                .any(|(c, t)| expression_references_columns(c) || expression_references_columns(t))
                || otherwise
                    .as_ref()
                    .is_some_and(|o| expression_references_columns(o))
        }
        Expr::Coalesce(args) => args.iter().any(expression_references_columns),
        Expr::NullIf { left, right } => {
            expression_references_columns(left) || expression_references_columns(right)
        }
        Expr::FuncCall { args, .. } => args.iter().any(expression_references_columns),
    }
}

/// Collect every `Expr::Column` ordinal referenced by `expr`. Used by
/// join-predicate pushdown to decide which join side a conjunct touches.
fn collect_column_ordinals(expr: &Expr, out: &mut Vec<usize>) {
    match expr {
        Expr::Column(c) => out.push(c.ordinal),
        Expr::Literal { .. } => {}
        Expr::Cast { expr, .. } | Expr::UnaryOp { expr, .. } | Expr::IsNull { expr, .. } => {
            collect_column_ordinals(expr, out)
        }
        Expr::BinaryOp { left, right, .. } | Expr::NullIf { left, right } => {
            collect_column_ordinals(left, out);
            collect_column_ordinals(right, out);
        }
        Expr::Between {
            expr, low, high, ..
        } => {
            collect_column_ordinals(expr, out);
            collect_column_ordinals(low, out);
            collect_column_ordinals(high, out);
        }
        Expr::In { expr, list, .. } => {
            collect_column_ordinals(expr, out);
            for e in list {
                collect_column_ordinals(e, out);
            }
        }
        Expr::Like { expr, pattern, .. } => {
            collect_column_ordinals(expr, out);
            collect_column_ordinals(pattern, out);
        }
        Expr::Case {
            branches,
            otherwise,
        } => {
            for (c, t) in branches {
                collect_column_ordinals(c, out);
                collect_column_ordinals(t, out);
            }
            if let Some(o) = otherwise {
                collect_column_ordinals(o, out);
            }
        }
        Expr::Coalesce(args) => {
            for e in args {
                collect_column_ordinals(e, out);
            }
        }
        Expr::FuncCall { args, .. } => {
            for e in args {
                collect_column_ordinals(e, out);
            }
        }
    }
}

/// Subtract `offset` from every `Expr::Column` ordinal. Used to rebase a
/// right-side join conjunct (whose ordinals are in the combined `left++right`
/// space, `left_width..`) onto the right child's own `0..` schema.
fn shift_column_ordinals(expr: Expr, offset: usize) -> Expr {
    match expr {
        Expr::Column(mut c) => {
            c.ordinal -= offset;
            Expr::Column(c)
        }
        lit @ Expr::Literal { .. } => lit,
        Expr::Cast { expr, ty } => Expr::Cast {
            expr: Box::new(shift_column_ordinals(*expr, offset)),
            ty,
        },
        Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
            op,
            left: Box::new(shift_column_ordinals(*left, offset)),
            right: Box::new(shift_column_ordinals(*right, offset)),
        },
        Expr::UnaryOp { op, expr } => Expr::UnaryOp {
            op,
            expr: Box::new(shift_column_ordinals(*expr, offset)),
        },
        Expr::IsNull { expr, not } => Expr::IsNull {
            expr: Box::new(shift_column_ordinals(*expr, offset)),
            not,
        },
        Expr::Between {
            expr,
            low,
            high,
            not,
        } => Expr::Between {
            expr: Box::new(shift_column_ordinals(*expr, offset)),
            low: Box::new(shift_column_ordinals(*low, offset)),
            high: Box::new(shift_column_ordinals(*high, offset)),
            not,
        },
        Expr::In { expr, list, not } => Expr::In {
            expr: Box::new(shift_column_ordinals(*expr, offset)),
            list: list
                .into_iter()
                .map(|e| shift_column_ordinals(e, offset))
                .collect(),
            not,
        },
        Expr::Like {
            expr,
            pattern,
            not,
            case_insensitive,
        } => Expr::Like {
            expr: Box::new(shift_column_ordinals(*expr, offset)),
            pattern: Box::new(shift_column_ordinals(*pattern, offset)),
            not,
            case_insensitive,
        },
        Expr::Case {
            branches,
            otherwise,
        } => Expr::Case {
            branches: branches
                .into_iter()
                .map(|(c, t)| {
                    (
                        shift_column_ordinals(c, offset),
                        shift_column_ordinals(t, offset),
                    )
                })
                .collect(),
            otherwise: otherwise.map(|o| Box::new(shift_column_ordinals(*o, offset))),
        },
        Expr::Coalesce(args) => Expr::Coalesce(
            args.into_iter()
                .map(|e| shift_column_ordinals(e, offset))
                .collect(),
        ),
        Expr::NullIf { left, right } => Expr::NullIf {
            left: Box::new(shift_column_ordinals(*left, offset)),
            right: Box::new(shift_column_ordinals(*right, offset)),
        },
        Expr::FuncCall {
            name,
            args,
            return_ty,
        } => Expr::FuncCall {
            name,
            args: args
                .into_iter()
                .map(|e| shift_column_ordinals(e, offset))
                .collect(),
            return_ty,
        },
    }
}

/// A WHERE predicate may only be pushed to a join's PRESERVED side; pushing it
/// to the null-supplying side would re-admit null-extended rows the post-join
/// filter removes. Left preserved in Inner/Cross/Left. Semi/Anti emit a SUBSET of
/// left rows (right columns aren't in the output), so a left-column WHERE above
/// the join filters the same rows whether applied before or after the match test —
/// safe to push to the left child for both.
fn can_push_to_left(kind: JoinKind) -> bool {
    matches!(
        kind,
        JoinKind::Inner
            | JoinKind::Cross
            | JoinKind::Left
            | JoinKind::Semi
            | JoinKind::Anti
            | JoinKind::AntiNullAware
    )
}

/// Right preserved in Inner/Cross/Right (see [`can_push_to_left`]). Full pushes to
/// neither side. Semi/Anti output no right columns, so a post-join WHERE never
/// references the right side — nothing to push there (conservative).
fn can_push_to_right(kind: JoinKind) -> bool {
    matches!(kind, JoinKind::Inner | JoinKind::Cross | JoinKind::Right)
}

/// Side-pushability for an ON conjunct — the OPPOSITE direction from WHERE
/// ([`can_push_to_left`]/[`can_push_to_right`]): an ON filter applies during the
/// join, so a single-side conjunct on the NULL-SUPPLYING side may be pushed
/// (matched rows unchanged; unmatched PRESERVED rows still null-extend).
/// Left is null-supplying in INNER (ON ≡ WHERE) + RIGHT, so a left-only conjunct
/// pushes for those. FULL (both sides preserved) and Semi/Anti are skipped.
fn on_can_push_to_left(kind: JoinKind) -> bool {
    matches!(kind, JoinKind::Inner | JoinKind::Right)
}

fn on_can_push_to_right(kind: JoinKind) -> bool {
    matches!(kind, JoinKind::Inner | JoinKind::Left)
}

/// Fold a conjunct list back into a single AND-ed predicate (`None` if empty).
fn combine_all(preds: Vec<Expr>) -> Option<Expr> {
    preds
        .into_iter()
        .fold(None, |acc, p| combine_predicates(acc, Some(p)))
}

/// Projection pushdown — narrow each Scan to only the columns
/// referenced upstream, then walk back up the tree rebinding
/// every `Expr::Column` ordinal against the narrowed schema so
/// runtime evaluators don't index into the wrong slot.
///
/// Bottom-up name collection (top-down pass) figures out which
/// columns each Scan must emit; the recursion then narrows the
/// Scan and threads each operator's expressions through
/// [`rebind_columns`] against its (possibly narrowed) input
/// schema. Join subtrees are skipped: rebinding across a
/// two-input combined schema needs name disambiguation that the
/// current `ColumnRef` shape doesn't carry. Phase 3 follow-up
/// will lift that restriction.
pub fn push_projections(plan: PhysicalPlan) -> Result<PhysicalPlan, PlanError> {
    let required: Vec<String> = plan
        .output_schema()
        .columns
        .iter()
        .map(|c| c.name.clone())
        .collect();
    push_projections_inner(plan, &required)
}

/// Walk an expression and rebind every `Expr::Column.ordinal`
/// against `schema` by looking up the column name. Used by the
/// projection-pushdown rebind pass: when a Scan is narrowed, its
/// rows have different ordinal positions, so the parent
/// operator's expressions need their ordinals reshuffled.
fn rebind_columns(expr: Expr, schema: &RelationalSchema) -> Result<Expr, PlanError> {
    match expr {
        Expr::Column(c) => {
            // Preserve the existing ordinal when it still names this column —
            // i.e. projection-pushdown did NOT narrow/shift this slot. Required
            // for SELF-JOINS: the join output carries DUPLICATE column names
            // (both aliases of the same table), and a blind `column_by_name`
            // returns the FIRST match, collapsing every reference onto one
            // alias's ordinal (TD-REL-EXEC-1 — a silent wrong result). The
            // column's own ordinal is the authoritative reference; the name
            // only re-derives it when narrowing actually moved the column, in
            // which case the by-name fallback below applies.
            if c.ordinal < schema.columns.len() && schema.columns[c.ordinal].name == c.name {
                let info = &schema.columns[c.ordinal];
                return Ok(Expr::Column(ColumnRef {
                    ordinal: c.ordinal,
                    ty: info.ty.clone(),
                    nullable: info.nullable,
                    name: c.name,
                }));
            }
            let (idx, info) = schema.column_by_name(&c.name).ok_or_else(|| {
                PlanError::Internal(format!(
                    "rebind_columns: column `{}` not in narrowed schema",
                    c.name
                ))
            })?;
            Ok(Expr::Column(ColumnRef {
                name: c.name,
                ordinal: idx,
                ty: info.ty.clone(),
                nullable: info.nullable,
            }))
        }
        Expr::Literal { .. } => Ok(expr),
        Expr::Cast { expr, ty } => Ok(Expr::Cast {
            expr: Box::new(rebind_columns(*expr, schema)?),
            ty,
        }),
        Expr::UnaryOp { op, expr } => Ok(Expr::UnaryOp {
            op,
            expr: Box::new(rebind_columns(*expr, schema)?),
        }),
        Expr::BinaryOp { op, left, right } => Ok(Expr::BinaryOp {
            op,
            left: Box::new(rebind_columns(*left, schema)?),
            right: Box::new(rebind_columns(*right, schema)?),
        }),
        Expr::IsNull { expr, not } => Ok(Expr::IsNull {
            expr: Box::new(rebind_columns(*expr, schema)?),
            not,
        }),
        Expr::Between {
            expr,
            low,
            high,
            not,
        } => Ok(Expr::Between {
            expr: Box::new(rebind_columns(*expr, schema)?),
            low: Box::new(rebind_columns(*low, schema)?),
            high: Box::new(rebind_columns(*high, schema)?),
            not,
        }),
        Expr::In { expr, list, not } => Ok(Expr::In {
            expr: Box::new(rebind_columns(*expr, schema)?),
            list: list
                .into_iter()
                .map(|e| rebind_columns(e, schema))
                .collect::<Result<_, _>>()?,
            not,
        }),
        Expr::Like {
            expr,
            pattern,
            not,
            case_insensitive,
        } => Ok(Expr::Like {
            expr: Box::new(rebind_columns(*expr, schema)?),
            pattern: Box::new(rebind_columns(*pattern, schema)?),
            not,
            case_insensitive,
        }),
        Expr::Case {
            branches,
            otherwise,
        } => Ok(Expr::Case {
            branches: branches
                .into_iter()
                .map(|(c, t)| -> Result<_, PlanError> {
                    Ok((rebind_columns(c, schema)?, rebind_columns(t, schema)?))
                })
                .collect::<Result<_, _>>()?,
            otherwise: match otherwise {
                Some(o) => Some(Box::new(rebind_columns(*o, schema)?)),
                None => None,
            },
        }),
        Expr::Coalesce(args) => Ok(Expr::Coalesce(
            args.into_iter()
                .map(|e| rebind_columns(e, schema))
                .collect::<Result<_, _>>()?,
        )),
        Expr::NullIf { left, right } => Ok(Expr::NullIf {
            left: Box::new(rebind_columns(*left, schema)?),
            right: Box::new(rebind_columns(*right, schema)?),
        }),
        Expr::FuncCall {
            name,
            args,
            return_ty,
        } => Ok(Expr::FuncCall {
            name,
            args: args
                .into_iter()
                .map(|e| rebind_columns(e, schema))
                .collect::<Result<_, _>>()?,
            return_ty,
        }),
    }
}

/// Same as [`rebind_columns`] but for an [`AggregateExpr`]'s
/// argument expressions (which reference the Aggregate node's
/// INPUT schema, not the output schema). Mirrors the shape of
/// [`aggregate_input_exprs`].
fn rebind_aggregate(
    agg: AggregateExpr,
    schema: &RelationalSchema,
) -> Result<AggregateExpr, PlanError> {
    Ok(match agg {
        AggregateExpr::Count { arg, distinct } => AggregateExpr::Count {
            arg: match arg {
                Some(e) => Some(rebind_columns(e, schema)?),
                None => None,
            },
            distinct,
        },
        AggregateExpr::Sum { arg, distinct } => AggregateExpr::Sum {
            arg: rebind_columns(arg, schema)?,
            distinct,
        },
        AggregateExpr::Avg { arg, distinct } => AggregateExpr::Avg {
            arg: rebind_columns(arg, schema)?,
            distinct,
        },
        AggregateExpr::Min { arg } => AggregateExpr::Min {
            arg: rebind_columns(arg, schema)?,
        },
        AggregateExpr::Max { arg } => AggregateExpr::Max {
            arg: rebind_columns(arg, schema)?,
        },
        AggregateExpr::StringAgg {
            arg,
            separator,
            distinct,
        } => AggregateExpr::StringAgg {
            arg: rebind_columns(arg, schema)?,
            separator,
            distinct,
        },
        AggregateExpr::Custom {
            name,
            args,
            distinct,
            return_ty,
        } => AggregateExpr::Custom {
            name,
            args: args
                .into_iter()
                .map(|e| rebind_columns(e, schema))
                .collect::<Result<_, _>>()?,
            distinct,
            return_ty,
        },
    })
}

fn push_projections_inner(
    plan: PhysicalPlan,
    required: &[String],
) -> Result<PhysicalPlan, PlanError> {
    match plan {
        PhysicalPlan::Scan {
            table,
            output_schema,
            projection,
            predicate,
            limit,
            access,
        } => {
            // PK-lookup scans now honour projection: ScanExec
            // narrows the row returned by `lookup_pk` against
            // `self.projection` using the reader's full schema, so
            // we fall through to the same name-based pushdown that
            // FullScan uses.
            // If the scan already has an explicit projection,
            // honour it. Otherwise propagate the upstream
            // requirement when it's a strict subset of the
            // table's columns.
            let new_projection = match projection {
                Some(p) => Some(p),
                None => {
                    let table_cols: Vec<String> = output_schema
                        .columns
                        .iter()
                        .map(|c| c.name.clone())
                        .collect();
                    let needed: Vec<String> = required
                        .iter()
                        .filter(|n| table_cols.iter().any(|c| c == *n))
                        .cloned()
                        .collect();
                    // Pushing also requires any columns referenced
                    // by the pushed-down predicate. Conservative
                    // path: include every column the predicate
                    // touches.
                    let pred_cols = predicate
                        .as_ref()
                        .map(collect_column_refs)
                        .unwrap_or_default();
                    let mut combined: Vec<String> = needed;
                    for c in &pred_cols {
                        if !combined.contains(c) {
                            combined.push(c.clone());
                        }
                    }
                    if combined.is_empty() || combined.len() == output_schema.len() {
                        // No narrowing possible.
                        None
                    } else {
                        Some(combined)
                    }
                }
            };
            // Recompute output_schema if we narrowed.
            let projected_schema = match &new_projection {
                Some(cols) => RelationalSchema::new(
                    cols.iter()
                        .filter_map(|n| {
                            output_schema.columns.iter().find(|c| &c.name == n).cloned()
                        })
                        .collect(),
                ),
                None => output_schema,
            };
            // The Scan's own pushed-down predicate is part of
            // the reader's contract — it's evaluated against the
            // FULL row before projection, so its column ordinals
            // must continue to reference the full-table schema
            // (NOT the narrowed one). Operators ABOVE the Scan
            // see the narrowed schema and are rebound separately.
            Ok(PhysicalPlan::Scan {
                table,
                output_schema: projected_schema,
                projection: new_projection,
                predicate,
                limit,
                access,
            })
        }
        PhysicalPlan::Filter { input, predicate } => {
            let mut needed: Vec<String> = required.to_vec();
            for c in collect_column_refs(&predicate) {
                if !needed.contains(&c) {
                    needed.push(c);
                }
            }
            let new_input = push_projections_inner(*input, &needed)?;
            let schema = new_input.output_schema();
            let new_predicate = rebind_columns(predicate, &schema)?;
            Ok(PhysicalPlan::Filter {
                input: Box::new(new_input),
                predicate: new_predicate,
            })
        }
        PhysicalPlan::Project { input, outputs } => {
            let mut needed: Vec<String> = Vec::new();
            for out in &outputs {
                for c in collect_column_refs(&out.expr) {
                    if !needed.contains(&c) {
                        needed.push(c);
                    }
                }
            }
            let new_input = push_projections_inner(*input, &needed)?;
            let schema = new_input.output_schema();
            let new_outputs: Vec<NamedExpr> = outputs
                .into_iter()
                .map(|o| -> Result<_, PlanError> {
                    Ok(NamedExpr {
                        name: o.name,
                        expr: rebind_columns(o.expr, &schema)?,
                    })
                })
                .collect::<Result<_, _>>()?;
            Ok(PhysicalPlan::Project {
                input: Box::new(new_input),
                outputs: new_outputs,
            })
        }
        PhysicalPlan::Sort {
            input,
            keys,
            strategy,
        } => {
            let mut needed: Vec<String> = required.to_vec();
            for k in &keys {
                for c in collect_column_refs(&k.expr) {
                    if !needed.contains(&c) {
                        needed.push(c);
                    }
                }
            }
            let new_input = push_projections_inner(*input, &needed)?;
            let schema = new_input.output_schema();
            let new_keys: Vec<SortKey> = keys
                .into_iter()
                .map(|k| -> Result<_, PlanError> {
                    Ok(SortKey {
                        expr: rebind_columns(k.expr, &schema)?,
                        descending: k.descending,
                        nulls_first: k.nulls_first,
                    })
                })
                .collect::<Result<_, _>>()?;
            Ok(PhysicalPlan::Sort {
                input: Box::new(new_input),
                keys: new_keys,
                strategy,
            })
        }
        PhysicalPlan::Limit {
            input,
            limit,
            offset,
        } => Ok(PhysicalPlan::Limit {
            input: Box::new(push_projections_inner(*input, required)?),
            limit,
            offset,
        }),
        PhysicalPlan::Distinct { input, strategy } => Ok(PhysicalPlan::Distinct {
            input: Box::new(push_projections_inner(*input, required)?),
            strategy,
        }),
        PhysicalPlan::AssertMaxOneRow { input } => {
            // The wrapped scalar subquery is self-contained — its columns are
            // independent of the outer query's `required` set. Recurse with its
            // OWN full schema so no outer-driven narrowing leaks in.
            let full: Vec<String> = input
                .output_schema()
                .columns
                .iter()
                .map(|c| c.name.clone())
                .collect();
            Ok(PhysicalPlan::AssertMaxOneRow {
                input: Box::new(push_projections_inner(*input, &full)?),
            })
        }
        PhysicalPlan::Aggregate {
            input,
            group_by,
            aggregates,
            having,
            strategy,
        } => {
            let mut needed: Vec<String> = Vec::new();
            for g in &group_by {
                for c in collect_column_refs(&g.expr) {
                    if !needed.contains(&c) {
                        needed.push(c);
                    }
                }
            }
            for a in &aggregates {
                for e in aggregate_input_exprs(&a.agg) {
                    for c in collect_column_refs(e) {
                        if !needed.contains(&c) {
                            needed.push(c);
                        }
                    }
                }
            }
            // HAVING references the POST-aggregate schema, not the
            // input schema, so don't add its columns to `needed`.
            let new_input = push_projections_inner(*input, &needed)?;
            let input_schema = new_input.output_schema();
            let new_group_by: Vec<NamedExpr> = group_by
                .into_iter()
                .map(|g| -> Result<_, PlanError> {
                    Ok(NamedExpr {
                        name: g.name,
                        expr: rebind_columns(g.expr, &input_schema)?,
                    })
                })
                .collect::<Result<_, _>>()?;
            let new_aggregates: Vec<NamedAggregate> = aggregates
                .into_iter()
                .map(|a| -> Result<_, PlanError> {
                    Ok(NamedAggregate {
                        name: a.name,
                        agg: rebind_aggregate(a.agg, &input_schema)?,
                    })
                })
                .collect::<Result<_, _>>()?;
            // HAVING runs against the post-aggregate schema —
            // don't rebind against input_schema. Phase 3 will
            // build a proper post-aggregate scope for HAVING.
            Ok(PhysicalPlan::Aggregate {
                input: Box::new(new_input),
                group_by: new_group_by,
                aggregates: new_aggregates,
                having,
                strategy,
            })
        }
        PhysicalPlan::Join {
            left,
            right,
            kind,
            on,
            strategy,
        } => {
            // Skip projection pushdown across joins: rebinding
            // across a combined left+right schema needs name
            // disambiguation that ColumnRef doesn't yet carry.
            // Recurse with each side's full schema so no
            // narrowing happens, and pass `on` through unchanged.
            let left_full: Vec<String> = left
                .output_schema()
                .columns
                .iter()
                .map(|c| c.name.clone())
                .collect();
            let right_full: Vec<String> = right
                .output_schema()
                .columns
                .iter()
                .map(|c| c.name.clone())
                .collect();
            Ok(PhysicalPlan::Join {
                left: Box::new(push_projections_inner(*left, &left_full)?),
                right: Box::new(push_projections_inner(*right, &right_full)?),
                kind,
                on,
                strategy,
            })
        }
        PhysicalPlan::Union { inputs, all } => {
            let new_inputs: Vec<PhysicalPlan> = inputs
                .into_iter()
                .map(|i| push_projections_inner(i, required))
                .collect::<Result<_, _>>()?;
            Ok(PhysicalPlan::Union {
                inputs: new_inputs,
                all,
            })
        }
        PhysicalPlan::SetOp {
            op,
            left,
            right,
            all,
        } => {
            // Set ops compare ALL columns for membership, so they're a projection
            // barrier: each child keeps its full column set (narrowing would change
            // which rows count as equal). Any narrowing stays above the SetOp.
            let left_cols: Vec<String> = left
                .output_schema()
                .columns
                .iter()
                .map(|c| c.name.clone())
                .collect();
            let right_cols: Vec<String> = right
                .output_schema()
                .columns
                .iter()
                .map(|c| c.name.clone())
                .collect();
            Ok(PhysicalPlan::SetOp {
                op,
                left: Box::new(push_projections_inner(*left, &left_cols)?),
                right: Box::new(push_projections_inner(*right, &right_cols)?),
                all,
            })
        }
        leaf @ PhysicalPlan::Values { .. } => Ok(leaf),
    }
}

fn collect_column_refs(expr: &Expr) -> Vec<String> {
    let mut out = Vec::new();
    collect_into(expr, &mut out);
    out
}

fn collect_into(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Column(c) => {
            if !out.contains(&c.name) {
                out.push(c.name.clone());
            }
        }
        Expr::Literal { .. } => {}
        Expr::Cast { expr, .. } | Expr::UnaryOp { expr, .. } | Expr::IsNull { expr, .. } => {
            collect_into(expr, out)
        }
        Expr::BinaryOp { left, right, .. } => {
            collect_into(left, out);
            collect_into(right, out);
        }
        Expr::Between {
            expr, low, high, ..
        } => {
            collect_into(expr, out);
            collect_into(low, out);
            collect_into(high, out);
        }
        Expr::In { expr, list, .. } => {
            collect_into(expr, out);
            for e in list {
                collect_into(e, out);
            }
        }
        Expr::Like { expr, pattern, .. } => {
            collect_into(expr, out);
            collect_into(pattern, out);
        }
        Expr::Case {
            branches,
            otherwise,
        } => {
            for (c, t) in branches {
                collect_into(c, out);
                collect_into(t, out);
            }
            if let Some(o) = otherwise {
                collect_into(o, out);
            }
        }
        Expr::Coalesce(args) => {
            for a in args {
                collect_into(a, out);
            }
        }
        Expr::NullIf { left, right } => {
            collect_into(left, out);
            collect_into(right, out);
        }
        Expr::FuncCall { args, .. } => {
            for a in args {
                collect_into(a, out);
            }
        }
    }
}

fn aggregate_input_exprs(agg: &AggregateExpr) -> Vec<&Expr> {
    match agg {
        AggregateExpr::Count { arg, .. } => arg.iter().collect(),
        AggregateExpr::Sum { arg, .. }
        | AggregateExpr::Avg { arg, .. }
        | AggregateExpr::Min { arg }
        | AggregateExpr::Max { arg }
        | AggregateExpr::StringAgg { arg, .. } => vec![arg],
        AggregateExpr::Custom { args, .. } => args.iter().collect(),
    }
}

// Keep UnaryOp/ProximaType referenced so the compiler doesn't whine if rules
// later get reorganised; they're part of the supported surface.
#[allow(dead_code)]
fn _supported_surface(t: ProximaType, _v: ProximaValue, _c: ColumnRef, _u: UnaryOp) -> ProximaType {
    t
}

// =========================================================================
// Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_relational_algebra::AggregateExpr as AggExpr;
    use proximadb_relational_types::{ColumnInfo, ColumnRef};

    fn users_schema() -> RelationalSchema {
        RelationalSchema::new(vec![
            ColumnInfo::new("id", ProximaType::Int64, false),
            ColumnInfo::new("name", ProximaType::String, true),
            ColumnInfo::new("age", ProximaType::Int32, true),
        ])
    }

    fn orders_schema() -> RelationalSchema {
        RelationalSchema::new(vec![
            ColumnInfo::new("id", ProximaType::Int64, false),
            ColumnInfo::new("user_id", ProximaType::Int64, false),
            ColumnInfo::new("total", ProximaType::Float64, false),
        ])
    }

    fn users_scan() -> LogicalNode {
        LogicalNode::Scan {
            table: TableId::new("users"),
            table_schema: users_schema(),
            projected_columns: None,
            predicate: None,
        }
    }

    fn orders_scan() -> LogicalNode {
        LogicalNode::Scan {
            table: TableId::new("orders"),
            table_schema: orders_schema(),
            projected_columns: None,
            predicate: None,
        }
    }

    fn cap_full(pk: Vec<usize>) -> StaticCapabilities {
        StaticCapabilities {
            caps: ReaderCapabilities::full(),
            pk_columns: pk,
            secondary_columns: Vec::new(),
        }
    }

    fn cap_no_pushdown() -> StaticCapabilities {
        StaticCapabilities {
            caps: ReaderCapabilities::none(),
            pk_columns: Vec::new(),
            secondary_columns: Vec::new(),
        }
    }

    /// `cap_full` plus a set of secondary-indexed column names (TD-127).
    fn cap_full_with_secondary(pk: Vec<usize>, secondary: Vec<&str>) -> StaticCapabilities {
        StaticCapabilities {
            caps: ReaderCapabilities::full(),
            pk_columns: pk,
            secondary_columns: secondary.into_iter().map(String::from).collect(),
        }
    }

    // --- Stack safety (TD-EXEC-2 §1.a) --------------------------------

    /// By-construction gate: a pathologically deep plan lowers without a stack
    /// overflow. `lower_to_physical` recurses once per plan level; on a small
    /// worker stack a deep enough plan overflows unless `stacker::maybe_grow`
    /// grows the stack on demand. We run the lowering on a deliberately tiny
    /// 512 KiB thread stack and a depth far beyond what that stack holds by
    /// recursion — so a regression that drops the `maybe_grow` guard aborts the
    /// process (SIGSEGV/SIGABRT → test fails) instead of passing by luck on the
    /// large default stack. This is the correctness half of TD-EXEC-2's stack
    /// model, independent of any calibrated estimate.
    #[test]
    fn deep_plan_lowers_without_stack_overflow() {
        // ~20 k levels: a 512 KiB stack holds only ~1 k lowering frames, so this
        // FORCES `maybe_grow` to fire many times.
        const DEPTH: usize = 20_000;
        // Build iteratively (no build-time recursion) so only the LOWERING
        // recursion is exercised.
        let mut node = users_scan();
        for _ in 0..DEPTH {
            node = LogicalNode::Filter {
                input: Box::new(node),
                predicate: Expr::literal(ProximaValue::Int64(1)),
            };
        }
        let handle = std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(move || {
                let physical = lower_to_physical(node);
                // The unit under test (deep lowering) has already succeeded; avoid a
                // recursive Drop of the deep result overflowing this small stack.
                std::mem::forget(physical);
            })
            .expect("spawn small-stack thread");
        handle
            .join()
            .expect("deep lowering must not overflow the 512 KiB stack (maybe_grow)");
    }

    /// Lowering stack high-water for a `depth`-level filter chain, measured on a
    /// dedicated large-stack thread so `maybe_grow` never switches segments and
    /// the probe reading is exact (see `stack_probe` module docs).
    fn lowering_stack_hwm(depth: usize) -> u64 {
        std::thread::Builder::new()
            // Large enough that even TD-EXEC-1's 200 KB/frame upper guess for
            // ~1.1k frames fits without segment growth.
            .stack_size(256 * 1024 * 1024)
            .spawn(move || {
                let mut node = users_scan();
                for _ in 0..depth {
                    node = LogicalNode::Filter {
                        input: Box::new(node),
                        predicate: Expr::literal(ProximaValue::Int64(1)),
                    };
                }
                let (physical, hwm) = stack_probe::probe(|| lower_to_physical(node));
                // Avoid a deep recursive Drop; only the measurement matters.
                std::mem::forget(physical);
                hwm
            })
            .expect("spawn large-stack calibration thread")
            .join()
            .expect("calibration lowering must not fail")
    }

    /// TD-EXEC-2 Slice 1 calibration: measure the real per-frame stack cost of
    /// the lowering recursion, resolving the ~100× `frame_bytes` unknown
    /// (TD-EXEC-1 estimated 100–200 KB/frame; a code probe suggested ~1 KB).
    /// The delta between two chain depths divides out the fixed arm-to-entry
    /// overhead, leaving bytes-per-frame. The upper bound is a regression
    /// ratchet: a change that bloats lowering frames past 32 KiB fails here
    /// long before it re-approaches the TD-EXEC-1 guess.
    #[test]
    fn calibrate_lowering_frame_cost() {
        let shallow = lowering_stack_hwm(100);
        let deep = lowering_stack_hwm(1100);
        if shallow == 0 && deep == 0 {
            // Platform cannot report remaining stack; nothing to calibrate.
            return;
        }
        assert!(
            deep > shallow,
            "1100-deep lowering must consume more stack than 100-deep: \
             shallow={shallow} deep={deep}"
        );
        let per_frame = (deep - shallow) / 1000;
        eprintln!(
            "TD-EXEC-2 Slice-1 calibration: lowering frame cost ≈ {per_frame} B/frame \
             (hwm {shallow} B @ depth 100 → {deep} B @ depth 1100)"
        );
        assert!(
            per_frame <= 32 * 1024,
            "lowering frame cost regressed past 32 KiB/frame: measured {per_frame} B/frame"
        );
    }

    // --- Constant folding ---------------------------------------------

    #[test]
    fn fold_literal_arithmetic() {
        // 2 + 3 → 5
        let e = Expr::bin(
            BinaryOp::Plus,
            Expr::literal(ProximaValue::Int64(2)),
            Expr::literal(ProximaValue::Int64(3)),
        );
        let folded = fold_expr(e);
        assert!(matches!(
            folded,
            Expr::Literal {
                value: ProximaValue::Int64(5),
                ..
            }
        ));
    }

    #[test]
    fn fold_does_not_fold_column_refs() {
        // col + 1 stays as binary op (col is non-literal)
        let col = ColumnRef {
            name: "x".into(),
            ordinal: 0,
            ty: ProximaType::Int64,
            nullable: false,
        };
        let e = Expr::bin(
            BinaryOp::Plus,
            Expr::column(col),
            Expr::literal(ProximaValue::Int64(1)),
        );
        let folded = fold_expr(e);
        assert!(matches!(folded, Expr::BinaryOp { .. }));
    }

    #[test]
    fn fold_unary_neg() {
        let e = Expr::unary(UnaryOp::Neg, Expr::literal(ProximaValue::Int64(7)));
        let folded = fold_expr(e);
        assert!(matches!(
            folded,
            Expr::Literal {
                value: ProximaValue::Int64(-7),
                ..
            }
        ));
    }

    // --- Filter merge -------------------------------------------------

    #[test]
    fn merge_adjacent_filters_into_and() {
        // Filter(Filter(scan, p1), p2) → Filter(scan, p1 AND p2)
        let id = users_schema().resolve_column("id").unwrap();
        let p1 = Expr::bin(
            BinaryOp::Gt,
            Expr::column(id.clone()),
            Expr::literal(ProximaValue::Int64(5)),
        );
        let p2 = Expr::bin(
            BinaryOp::Lt,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(100)),
        );
        let logical = LogicalNode::Filter {
            input: Box::new(LogicalNode::Filter {
                input: Box::new(users_scan()),
                predicate: p1,
            }),
            predicate: p2,
        };
        let merged = merge_filters(logical);
        match merged {
            LogicalNode::Filter {
                predicate:
                    Expr::BinaryOp {
                        op: BinaryOp::And, ..
                    },
                ..
            } => {}
            other => panic!("expected Filter(AND(...)), got {other:?}"),
        }
    }

    // --- Lowering -----------------------------------------------------

    #[test]
    fn lower_scan_default_is_full_scan() {
        let physical = lower_to_physical(users_scan());
        match physical {
            PhysicalPlan::Scan { access, .. } => assert_eq!(access, ScanAccess::FullScan),
            _ => panic!(),
        }
    }

    fn check_join_schema(kind: JoinKind) {
        let plan = LogicalNode::Join {
            left: Box::new(users_scan()),
            right: Box::new(orders_scan()),
            kind,
            on: (kind != JoinKind::Cross).then(|| {
                Expr::bin(
                    BinaryOp::Eq,
                    col_at(0, "id", ProximaType::Int64),
                    col_at(4, "user_id", ProximaType::Int64),
                )
            }),
            strategy: JoinStrategy::Auto,
        };
        let expected = plan.output_schema();
        let flags = match kind {
            JoinKind::Semi | JoinKind::Anti | JoinKind::AntiNullAware => vec![false, true, true],
            JoinKind::Inner | JoinKind::Cross => vec![false, true, true, false, false, false],
            JoinKind::Left => vec![false, true, true, true, true, true],
            JoinKind::Right => vec![true, true, true, false, false, false],
            JoinKind::Full => vec![true; 6],
        };
        assert_eq!(
            expected
                .columns
                .iter()
                .map(|c| c.nullable)
                .collect::<Vec<_>>(),
            flags,
            "{kind:?}"
        );
        assert_eq!(
            lower_to_physical(plan).output_schema(),
            expected,
            "{kind:?}"
        );
    }

    #[test]
    fn join_schema_left_only_matches_algebra() {
        for kind in [JoinKind::Semi, JoinKind::Anti, JoinKind::AntiNullAware] {
            check_join_schema(kind);
        }
    }

    #[test]
    fn join_schema_both_sides_matches_algebra() {
        for kind in [
            JoinKind::Inner,
            JoinKind::Cross,
            JoinKind::Left,
            JoinKind::Right,
            JoinKind::Full,
        ] {
            check_join_schema(kind);
        }
    }

    #[test]
    fn lower_join_picks_hash_for_equi_join() {
        let users = users_scan();
        let orders = orders_scan();
        let combined = {
            let mut c = users_schema().columns;
            c.extend(orders_schema().columns);
            RelationalSchema::new(c)
        };
        let u_id = combined.resolve_column("id").unwrap();
        // orders.user_id is at ordinal 4 in the combined schema.
        let o_uid = ColumnRef {
            name: "user_id".into(),
            ordinal: 4,
            ty: ProximaType::Int64,
            nullable: false,
        };
        let logical = LogicalNode::Join {
            left: Box::new(users),
            right: Box::new(orders),
            kind: JoinKind::Inner,
            on: Some(Expr::bin(
                BinaryOp::Eq,
                Expr::column(u_id),
                Expr::column(o_uid),
            )),
            strategy: JoinStrategy::Auto,
        };
        let physical = lower_to_physical(logical);
        match physical {
            PhysicalPlan::Join { strategy, .. } => {
                assert!(matches!(strategy, JoinStrategy::Hash { .. }));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn lower_join_picks_nested_loop_for_non_equi() {
        let logical = LogicalNode::Join {
            left: Box::new(users_scan()),
            right: Box::new(orders_scan()),
            kind: JoinKind::Inner,
            on: Some(Expr::literal(ProximaValue::Boolean(true))), // not equi
            strategy: JoinStrategy::Auto,
        };
        let physical = lower_to_physical(logical);
        match physical {
            PhysicalPlan::Join { strategy, .. } => {
                assert_eq!(strategy, JoinStrategy::NestedLoop);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn right_and_full_equi_joins_use_hash_else_nested_loop() {
        // HashJoin now drains unmatched build rows, so equi RIGHT/FULL use Hash;
        // non-equi RIGHT/FULL fall back to NestedLoop (which handles them too).
        let equi = Expr::bin(
            BinaryOp::Eq,
            col_at(0, "id", ProximaType::Int64),
            col_at(4, "user_id", ProximaType::Int64),
        );
        let non_equi = Expr::literal(ProximaValue::Boolean(true));
        for kind in [JoinKind::Right, JoinKind::Full, JoinKind::Inner] {
            assert!(
                matches!(
                    pick_join_strategy(kind, Some(&equi)),
                    JoinStrategy::Hash { .. }
                ),
                "{kind:?} equi join uses Hash"
            );
            assert_eq!(
                pick_join_strategy(kind, Some(&non_equi)),
                JoinStrategy::NestedLoop,
                "{kind:?} non-equi join uses NestedLoop"
            );
        }
    }

    #[test]
    fn lower_aggregate_no_group_by_is_streaming() {
        let logical = LogicalNode::Aggregate {
            input: Box::new(users_scan()),
            group_by: vec![],
            aggregates: vec![NamedAggregate::new(
                "n",
                AggExpr::Count {
                    arg: None,
                    distinct: false,
                },
            )],
            having: None,
        };
        let physical = lower_to_physical(logical);
        match physical {
            PhysicalPlan::Aggregate { strategy, .. } => {
                assert_eq!(strategy, AggregateStrategy::Streaming);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn lower_aggregate_with_group_by_is_hash() {
        let age = users_schema().resolve_column("age").unwrap();
        let logical = LogicalNode::Aggregate {
            input: Box::new(users_scan()),
            group_by: vec![NamedExpr::new("age", Expr::column(age))],
            aggregates: vec![NamedAggregate::new(
                "n",
                AggExpr::Count {
                    arg: None,
                    distinct: false,
                },
            )],
            having: None,
        };
        let physical = lower_to_physical(logical);
        match physical {
            PhysicalPlan::Aggregate { strategy, .. } => {
                assert_eq!(strategy, AggregateStrategy::Hash);
            }
            _ => panic!(),
        }
    }

    // --- Predicate pushdown ------------------------------------------

    #[test]
    fn push_predicate_into_scan_when_capable() {
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::bin(
            BinaryOp::Gt,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(5)),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred.clone(),
        };
        let result = push_predicates(physical, &cap_full(Vec::new()));
        // Filter is gone; predicate moved to Scan.
        match result {
            PhysicalPlan::Scan { predicate, .. } => {
                assert_eq!(predicate, Some(pred));
            }
            other => panic!("expected Scan, got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_preserved_when_adapter_lacks_capability() {
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::bin(
            BinaryOp::Gt,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(5)),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        let result = push_predicates(physical, &cap_no_pushdown());
        // Filter stays above the Scan because adapter doesn't push.
        assert!(matches!(result, PhysicalPlan::Filter { .. }));
    }

    // --- PK lookup rewrite -------------------------------------------

    #[test]
    fn push_predicate_pk_eq_literal_becomes_pk_lookup() {
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(42)),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        let result = push_predicates(physical, &cap_full(vec![0])); // id is PK
        match result {
            PhysicalPlan::Scan {
                access: ScanAccess::PkLookup { key },
                predicate,
                ..
            } => {
                assert_eq!(key.len(), 1);
                // Predicate dropped because PK lookup is exact.
                assert_eq!(predicate, None);
            }
            other => panic!("expected PkLookup scan, got {other:?}"),
        }
    }

    // --- TD-128: PK batch (IN-list / eq-OR) ---------------------------

    #[test]
    fn push_predicate_pk_in_list_becomes_pk_lookup_batch() {
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::In {
            expr: Box::new(Expr::column(id)),
            list: vec![
                Expr::literal(ProximaValue::Int64(1)),
                Expr::literal(ProximaValue::Int64(2)),
                Expr::literal(ProximaValue::Int64(3)),
            ],
            not: false,
        };
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        match push_predicates(physical, &cap_full(vec![0])) {
            PhysicalPlan::Scan {
                access: ScanAccess::PkLookupBatch { keys },
                predicate,
                ..
            } => {
                assert_eq!(keys.len(), 3, "one key per IN value");
                assert!(keys.iter().all(|k| k.len() == 1), "single-column PK");
                // Fully captured → predicate dropped.
                assert_eq!(predicate, None);
            }
            other => panic!("expected PkLookupBatch scan, got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_pk_eq_or_becomes_pk_lookup_batch() {
        // id = 1 OR id = 2
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::BinaryOp {
            op: BinaryOp::Or,
            left: Box::new(Expr::bin(
                BinaryOp::Eq,
                Expr::column(id.clone()),
                Expr::literal(ProximaValue::Int64(1)),
            )),
            right: Box::new(Expr::bin(
                BinaryOp::Eq,
                Expr::column(id),
                Expr::literal(ProximaValue::Int64(2)),
            )),
        };
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        match push_predicates(physical, &cap_full(vec![0])) {
            PhysicalPlan::Scan {
                access: ScanAccess::PkLookupBatch { keys },
                predicate,
                ..
            } => {
                assert_eq!(keys.len(), 2);
                assert_eq!(predicate, None);
            }
            other => panic!("expected PkLookupBatch scan, got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_pk_in_list_skipped_without_capability() {
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::In {
            expr: Box::new(Expr::column(id)),
            list: vec![
                Expr::literal(ProximaValue::Int64(1)),
                Expr::literal(ProximaValue::Int64(2)),
            ],
            not: false,
        };
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        // pk_lookup (single) on, but batch capability off → stays a scan+predicate.
        let caps = StaticCapabilities {
            caps: ReaderCapabilities::full().with_pk_lookup_batch(false),
            pk_columns: vec![0],
            secondary_columns: Vec::new(),
        };
        match push_predicates(physical, &caps) {
            PhysicalPlan::Scan {
                access: ScanAccess::FullScan,
                predicate: Some(_),
                ..
            } => {}
            other => panic!("expected FullScan with predicate, got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_not_in_list_not_batched() {
        // `id NOT IN (...)` is not a discrete-key batch.
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::In {
            expr: Box::new(Expr::column(id)),
            list: vec![Expr::literal(ProximaValue::Int64(1))],
            not: true,
        };
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        match push_predicates(physical, &cap_full(vec![0])) {
            PhysicalPlan::Scan {
                access: ScanAccess::FullScan,
                ..
            } => {}
            other => panic!("expected FullScan, got {other:?}"),
        }
    }

    // --- TD-127: secondary-index lookup -------------------------------

    #[test]
    fn push_predicate_secondary_eq_becomes_secondary_lookup_keeps_filter() {
        // WHERE name = 'bob' with a secondary index on `name`.
        let name = users_schema().resolve_column("name").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(name),
            Expr::literal(ProximaValue::String("bob".into())),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        let result = push_predicates(physical, &cap_full_with_secondary(vec![0], vec!["name"]));
        // The index only narrows → planner KEEPS the residual Filter above the scan.
        match result {
            PhysicalPlan::Filter { input, predicate } => {
                assert!(
                    matches!(predicate, Expr::BinaryOp { .. }),
                    "residual filter kept"
                );
                match *input {
                    PhysicalPlan::Scan {
                        access: ScanAccess::SecondaryLookup { column, values },
                        ..
                    } => {
                        assert_eq!(column, "name");
                        assert_eq!(values.len(), 1);
                    }
                    other => panic!("expected SecondaryLookup scan, got {other:?}"),
                }
            }
            other => panic!("expected Filter(SecondaryLookup), got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_secondary_in_list_becomes_secondary_lookup() {
        let name = users_schema().resolve_column("name").unwrap();
        let pred = Expr::In {
            expr: Box::new(Expr::column(name)),
            list: vec![
                Expr::literal(ProximaValue::String("alice".into())),
                Expr::literal(ProximaValue::String("carol".into())),
            ],
            not: false,
        };
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        let result = push_predicates(physical, &cap_full_with_secondary(vec![0], vec!["name"]));
        match result {
            PhysicalPlan::Filter { input, .. } => match *input {
                PhysicalPlan::Scan {
                    access: ScanAccess::SecondaryLookup { column, values },
                    ..
                } => {
                    assert_eq!(column, "name");
                    assert_eq!(values.len(), 2);
                }
                other => panic!("expected SecondaryLookup scan, got {other:?}"),
            },
            other => panic!("expected Filter(SecondaryLookup), got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_secondary_skipped_when_column_unindexed() {
        // `age` is not declared as a secondary index → normal scan+predicate.
        let age = users_schema().resolve_column("age").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(age),
            Expr::literal(ProximaValue::Int32(30)),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        let result = push_predicates(physical, &cap_full_with_secondary(vec![0], vec!["name"]));
        match result {
            PhysicalPlan::Scan {
                access: ScanAccess::FullScan,
                predicate: Some(_),
                ..
            } => {}
            other => panic!("expected FullScan with predicate, got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_secondary_skipped_without_declared_index() {
        // Same predicate but NO secondary index declared → not a SecondaryLookup.
        let name = users_schema().resolve_column("name").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(name),
            Expr::literal(ProximaValue::String("bob".into())),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        match push_predicates(physical, &cap_full(vec![0])) {
            PhysicalPlan::Scan {
                access: ScanAccess::FullScan,
                predicate: Some(_),
                ..
            } => {}
            other => panic!("expected FullScan with predicate, got {other:?}"),
        }
    }

    // --- EXPLAIN rendering --------------------------------------------

    #[test]
    fn explain_physical_renders_scan_access_and_pushdowns() {
        // A bare FullScan: access + no-pushdown disclosure.
        let full = lower_to_physical(users_scan());
        let lines = explain_physical(&full);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("Scan table=users")
                && lines[0].contains("access=FullScan")
                && lines[0].contains("predicate=no"),
            "full scan line: {}",
            lines[0]
        );

        // A PK-equality filter is rewritten to a PkLookup scan → access=PkLookup.
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(42)),
        );
        let pk = push_predicates(
            PhysicalPlan::Filter {
                input: Box::new(lower_to_physical(users_scan())),
                predicate: pred,
            },
            &cap_full(vec![0]),
        );
        let lines = explain_physical(&pk);
        assert!(
            lines.iter().any(|l| l.contains("access=PkLookup")),
            "expected a PkLookup line: {lines:?}"
        );
    }

    #[test]
    fn explain_physical_renders_join_strategy_and_indents_children() {
        // An equi INNER join lowers to Hash; both child scans render indented.
        let equi = Expr::bin(
            BinaryOp::Eq,
            col_at(0, "id", ProximaType::Int64),
            col_at(4, "user_id", ProximaType::Int64),
        );
        let join = lower_to_physical(LogicalNode::Join {
            left: Box::new(users_scan()),
            right: Box::new(orders_scan()),
            kind: JoinKind::Inner,
            on: Some(equi),
            strategy: JoinStrategy::Auto,
        });
        let lines = explain_physical(&join);
        assert!(
            lines[0].contains("Join kind=INNER")
                && lines[0].contains("strategy=Hash")
                && lines[0].contains("on=yes"),
            "join line: {}",
            lines[0]
        );
        // Two child scans, indented one level under the join.
        let scan_lines: Vec<&String> = lines
            .iter()
            .filter(|l| l.trim_start().starts_with("Scan"))
            .collect();
        assert_eq!(scan_lines.len(), 2, "two scans: {lines:?}");
        assert!(
            scan_lines.iter().all(|l| l.starts_with("  ")),
            "child scans indented: {lines:?}"
        );

        // A non-equi join renders NestedLoop.
        let nl = lower_to_physical(LogicalNode::Join {
            left: Box::new(users_scan()),
            right: Box::new(orders_scan()),
            kind: JoinKind::Inner,
            on: Some(Expr::literal(ProximaValue::Boolean(true))),
            strategy: JoinStrategy::Auto,
        });
        assert!(
            explain_physical(&nl)[0].contains("strategy=NestedLoop"),
            "non-equi join uses NestedLoop"
        );
    }

    #[test]
    fn push_predicate_non_pk_eq_does_not_become_pk_lookup() {
        let age = users_schema().resolve_column("age").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(age),
            Expr::literal(ProximaValue::Int32(30)),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        let result = push_predicates(physical, &cap_full(vec![0])); // id is PK
        match result {
            PhysicalPlan::Scan {
                access: ScanAccess::FullScan,
                predicate: Some(_),
                ..
            } => {}
            other => panic!("expected FullScan with predicate, got {other:?}"),
        }
    }

    #[test]
    fn push_predicate_pk_skipped_when_adapter_lacks_pk_lookup() {
        let id = users_schema().resolve_column("id").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(42)),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(lower_to_physical(users_scan())),
            predicate: pred,
        };
        // Caps: push_predicate but NOT pk_lookup.
        let caps = StaticCapabilities {
            caps: ReaderCapabilities::full()
                .with_pk_lookup(false)
                .with_pk_lookup_batch(false),
            pk_columns: vec![0],
            secondary_columns: Vec::new(),
        };
        let result = push_predicates(physical, &caps);
        // Falls back to predicate pushdown (FullScan + predicate).
        match result {
            PhysicalPlan::Scan {
                access: ScanAccess::FullScan,
                predicate: Some(_),
                ..
            } => {}
            other => panic!("expected FullScan, got {other:?}"),
        }
    }

    // --- Join predicate pushdown -------------------------------------

    /// A column ref at a specific (combined-schema) ordinal.
    fn col_at(ordinal: usize, name: &str, ty: ProximaType) -> Expr {
        Expr::column(ColumnRef {
            name: name.to_string(),
            ordinal,
            ty,
            nullable: true,
        })
    }

    /// users(id@0,name@1,age@2) ++ orders(id@3,user_id@4,total@5).
    fn filter_over_join(kind: JoinKind, predicate: Expr) -> PhysicalPlan {
        PhysicalPlan::Filter {
            input: Box::new(PhysicalPlan::Join {
                left: Box::new(lower_to_physical(users_scan())),
                right: Box::new(lower_to_physical(orders_scan())),
                kind,
                on: Some(Expr::bin(
                    BinaryOp::Eq,
                    col_at(0, "id", ProximaType::Int64),
                    col_at(4, "user_id", ProximaType::Int64),
                )),
                strategy: JoinStrategy::Auto,
            }),
            predicate,
        }
    }

    #[test]
    fn join_pushdown_inner_splits_both_sides() {
        // age(left,2)=30 AND total(right,5)>99 → pushed to each child; no Filter.
        let pred = Expr::bin(
            BinaryOp::And,
            Expr::bin(
                BinaryOp::Eq,
                col_at(2, "age", ProximaType::Int32),
                Expr::literal(ProximaValue::Int32(30)),
            ),
            Expr::bin(
                BinaryOp::Gt,
                col_at(5, "total", ProximaType::Float64),
                Expr::literal(ProximaValue::Float64(99.0)),
            ),
        );
        let result = push_predicates(
            filter_over_join(JoinKind::Inner, pred),
            &cap_full(Vec::new()),
        );
        let PhysicalPlan::Join { left, right, .. } = result else {
            panic!("expected Join with filter fully pushed");
        };
        assert!(
            matches!(
                *left,
                PhysicalPlan::Scan {
                    predicate: Some(_),
                    ..
                }
            ),
            "left scan gets the age predicate"
        );
        // Right scan gets `total`, rebased from combined ordinal 5 → right-local 2.
        match *right {
            PhysicalPlan::Scan {
                predicate: Some(Expr::BinaryOp { left, .. }),
                ..
            } => match *left {
                Expr::Column(c) => assert_eq!(c.ordinal, 2, "right ordinal rebased"),
                other => panic!("expected column, got {other:?}"),
            },
            other => panic!("right scan should carry the rebased total predicate: {other:?}"),
        }
    }

    #[test]
    fn where_pushdown_semi_anti_pushes_left_predicate_to_left_child() {
        // A left-column WHERE above a Semi/Anti join pushes into the LEFT scan:
        // Semi/Anti emit a SUBSET of left rows, so pre-filtering left is equivalent
        // to filtering the join output. The join kind is preserved.
        for kind in [JoinKind::Semi, JoinKind::Anti] {
            let pred = Expr::bin(
                BinaryOp::Eq,
                col_at(2, "age", ProximaType::Int32),
                Expr::literal(ProximaValue::Int32(30)),
            );
            let result = push_predicates(filter_over_join(kind, pred), &cap_full(Vec::new()));
            let PhysicalPlan::Join {
                left, kind: got, ..
            } = result
            else {
                panic!("expected Join (left predicate pushed) for {kind:?}");
            };
            assert_eq!(got, kind, "join kind preserved");
            assert!(
                matches!(
                    *left,
                    PhysicalPlan::Scan {
                        predicate: Some(_),
                        ..
                    }
                ),
                "left scan gets the age predicate for {kind:?}"
            );
        }
    }

    #[test]
    fn join_pushdown_left_join_preserves_right_filter_above() {
        // LEFT join: a right-side filter must NOT be pushed (changes semantics);
        // it stays as a Filter above the join.
        let pred = Expr::bin(
            BinaryOp::Eq,
            col_at(5, "total", ProximaType::Float64),
            Expr::literal(ProximaValue::Float64(99.0)),
        );
        let result = push_predicates(
            filter_over_join(JoinKind::Left, pred),
            &cap_full(Vec::new()),
        );
        match result {
            PhysicalPlan::Filter { input, .. } => {
                assert!(matches!(*input, PhysicalPlan::Join { .. }));
            }
            other => panic!("right-side filter on LEFT join must stay above: {other:?}"),
        }
    }

    #[test]
    fn join_pushdown_mixed_conjunct_stays_above() {
        // age(left,2) = total(right,5) references both sides → residual above.
        let pred = Expr::bin(
            BinaryOp::Eq,
            col_at(2, "age", ProximaType::Int32),
            col_at(5, "total", ProximaType::Float64),
        );
        let result = push_predicates(
            filter_over_join(JoinKind::Inner, pred),
            &cap_full(Vec::new()),
        );
        assert!(
            matches!(result, PhysicalPlan::Filter { .. }),
            "cross-side conjunct cannot be pushed to one child"
        );
    }

    #[test]
    fn comma_join_filter_normalizes_to_hash_join_with_residual() {
        let join_key = Expr::bin(
            BinaryOp::Eq,
            col_at(0, "id", ProximaType::Int64),
            col_at(4, "user_id", ProximaType::Int64),
        );
        let residual = Expr::bin(
            BinaryOp::Gt,
            col_at(5, "total", ProximaType::Float64),
            Expr::literal(ProximaValue::Float64(10.0)),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(PhysicalPlan::Join {
                left: Box::new(lower_to_physical(users_scan())),
                right: Box::new(lower_to_physical(orders_scan())),
                kind: JoinKind::Cross,
                on: None,
                strategy: JoinStrategy::NestedLoop,
            }),
            predicate: Expr::bin(BinaryOp::And, join_key, residual),
        };

        let result = push_predicates(physical, &cap_full(Vec::new()));
        let PhysicalPlan::Join {
            kind,
            on,
            strategy,
            right,
            ..
        } = result
        else {
            panic!("expected normalized join with right residual pushed");
        };
        assert_eq!(kind, JoinKind::Inner);
        assert!(on.is_some(), "cross-side equality becomes the ON key");
        assert!(matches!(strategy, JoinStrategy::Hash { .. }));
        assert!(matches!(
            *right,
            PhysicalPlan::Scan {
                predicate: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn comma_join_disjunction_factors_shared_equi_key() {
        // TD-REL-LOWER-6 (Q19 shape): the join key `id = user_id` appears inside
        // EVERY branch of a top-level OR of range predicates. It must be factored
        // out to an equi-join, leaving the disjunction of residuals as a Filter
        // above the join — not left as a raw cross product.
        let join_key = || {
            Expr::bin(
                BinaryOp::Eq,
                col_at(0, "id", ProximaType::Int64),
                col_at(4, "user_id", ProximaType::Int64),
            )
        };
        let hi = Expr::bin(
            BinaryOp::Gt,
            col_at(5, "total", ProximaType::Float64),
            Expr::literal(ProximaValue::Float64(100.0)),
        );
        let lo = Expr::bin(
            BinaryOp::Lt,
            col_at(5, "total", ProximaType::Float64),
            Expr::literal(ProximaValue::Float64(5.0)),
        );
        let predicate = Expr::bin(
            BinaryOp::Or,
            Expr::bin(BinaryOp::And, join_key(), hi),
            Expr::bin(BinaryOp::And, join_key(), lo),
        );
        let physical = PhysicalPlan::Filter {
            input: Box::new(PhysicalPlan::Join {
                left: Box::new(lower_to_physical(users_scan())),
                right: Box::new(lower_to_physical(orders_scan())),
                kind: JoinKind::Cross,
                on: None,
                strategy: JoinStrategy::NestedLoop,
            }),
            predicate,
        };

        let result = push_predicates(physical, &cap_full(Vec::new()));
        // Residual disjunction sits as a Filter above the normalized equi-join.
        let PhysicalPlan::Filter {
            input,
            predicate: resid,
        } = result
        else {
            panic!("expected residual Filter over the normalized join");
        };
        assert!(
            matches!(
                resid,
                Expr::BinaryOp {
                    op: BinaryOp::Or,
                    ..
                }
            ),
            "residual is the reduced disjunction (total>100 OR total<5)"
        );
        let PhysicalPlan::Join {
            kind, on, strategy, ..
        } = *input
        else {
            panic!("expected a normalized equi-join under the residual filter");
        };
        assert_eq!(kind, JoinKind::Inner, "shared equi-key normalizes to Inner");
        assert!(
            on.is_some(),
            "the shared cross-side equality becomes the ON key"
        );
        assert!(matches!(strategy, JoinStrategy::Hash { .. }));
    }

    #[test]
    fn cross_join_without_equality_is_not_misrewritten() {
        let physical = PhysicalPlan::Filter {
            input: Box::new(PhysicalPlan::Join {
                left: Box::new(lower_to_physical(users_scan())),
                right: Box::new(lower_to_physical(orders_scan())),
                kind: JoinKind::Cross,
                on: None,
                strategy: JoinStrategy::NestedLoop,
            }),
            predicate: Expr::bin(
                BinaryOp::Gt,
                col_at(0, "id", ProximaType::Int64),
                col_at(4, "user_id", ProximaType::Int64),
            ),
        };

        let result = push_predicates(physical, &cap_full(Vec::new()));
        let PhysicalPlan::Filter { input, .. } = result else {
            panic!("non-equi predicate must remain residual");
        };
        assert!(matches!(
            *input,
            PhysicalPlan::Join {
                kind: JoinKind::Cross,
                ..
            }
        ));
    }

    #[test]
    fn join_pushdown_enables_pk_lookup_on_right() {
        // orders.id(right,3) = 42 → pushed to the orders scan AND rewritten to
        // PkLookup (orders.id is the PK at right-local ordinal 0).
        let pred = Expr::bin(
            BinaryOp::Eq,
            col_at(3, "id", ProximaType::Int64),
            Expr::literal(ProximaValue::Int64(42)),
        );
        let result = push_predicates(filter_over_join(JoinKind::Inner, pred), &cap_full(vec![0]));
        let PhysicalPlan::Join { right, .. } = result else {
            panic!("expected Join (filter pushed)");
        };
        assert!(
            matches!(
                *right,
                PhysicalPlan::Scan {
                    access: ScanAccess::PkLookup { .. },
                    ..
                }
            ),
            "right (dimension) scan should become a Pk lookup"
        );
    }

    // --- Join ON-predicate pushdown ----------------------------------

    /// A join with an ON predicate and no Filter above it.
    fn join_with_on(kind: JoinKind, on: Expr) -> PhysicalPlan {
        PhysicalPlan::Join {
            left: Box::new(lower_to_physical(users_scan())),
            right: Box::new(lower_to_physical(orders_scan())),
            kind,
            on: Some(on),
            strategy: JoinStrategy::Auto,
        }
    }

    /// The cross-side equi conjunct users.id(0) = orders.user_id(4).
    fn equi_on() -> Expr {
        Expr::bin(
            BinaryOp::Eq,
            col_at(0, "id", ProximaType::Int64),
            col_at(4, "user_id", ProximaType::Int64),
        )
    }

    #[test]
    fn on_pushdown_inner_splits_both_sides_and_upgrades_to_hash() {
        // ON id=user_id AND age(left,2)=1 AND total(right,5)=9 → age→left scan,
        // total→right scan (rebased to 2); residual ON = id=user_id (pure equi),
        // so the strategy upgrades NestedLoop → Hash.
        let on = Expr::bin(
            BinaryOp::And,
            Expr::bin(
                BinaryOp::And,
                equi_on(),
                Expr::bin(
                    BinaryOp::Eq,
                    col_at(2, "age", ProximaType::Int32),
                    Expr::literal(ProximaValue::Int32(1)),
                ),
            ),
            Expr::bin(
                BinaryOp::Eq,
                col_at(5, "total", ProximaType::Float64),
                Expr::literal(ProximaValue::Float64(9.0)),
            ),
        );
        let result = push_predicates(join_with_on(JoinKind::Inner, on), &cap_full(Vec::new()));
        let PhysicalPlan::Join {
            left,
            right,
            on,
            strategy,
            ..
        } = result
        else {
            panic!("expected Join");
        };
        assert!(matches!(
            *left,
            PhysicalPlan::Scan {
                predicate: Some(_),
                ..
            }
        ));
        match *right {
            PhysicalPlan::Scan {
                predicate: Some(Expr::BinaryOp { left, .. }),
                ..
            } => match *left {
                Expr::Column(c) => assert_eq!(c.ordinal, 2, "total rebased to right-local"),
                other => panic!("expected column, got {other:?}"),
            },
            other => panic!("right scan should carry total: {other:?}"),
        }
        assert!(on.is_some(), "residual equi ON retained");
        assert!(
            matches!(strategy, JoinStrategy::Hash { .. }),
            "pure-equi residual upgrades to Hash"
        );
    }

    #[test]
    fn on_pushdown_left_pushes_right_null_supplying_not_left_preserved() {
        // LEFT: a right-side ON conjunct (null-supplying) IS pushed.
        let on = Expr::bin(
            BinaryOp::And,
            equi_on(),
            Expr::bin(
                BinaryOp::Eq,
                col_at(5, "total", ProximaType::Float64),
                Expr::literal(ProximaValue::Float64(9.0)),
            ),
        );
        let result = push_predicates(join_with_on(JoinKind::Left, on), &cap_full(Vec::new()));
        let PhysicalPlan::Join { left, right, .. } = result else {
            panic!("expected Join");
        };
        assert!(
            matches!(
                *left,
                PhysicalPlan::Scan {
                    predicate: None,
                    ..
                }
            ),
            "preserved (left) scan untouched"
        );
        assert!(
            matches!(
                *right,
                PhysicalPlan::Scan {
                    predicate: Some(_),
                    ..
                }
            ),
            "null-supplying (right) scan pre-filtered"
        );

        // LEFT: a left-side (preserved) ON conjunct must NOT be pushed.
        let on2 = Expr::bin(
            BinaryOp::And,
            equi_on(),
            Expr::bin(
                BinaryOp::Eq,
                col_at(2, "age", ProximaType::Int32),
                Expr::literal(ProximaValue::Int32(1)),
            ),
        );
        let result2 = push_predicates(join_with_on(JoinKind::Left, on2), &cap_full(Vec::new()));
        let PhysicalPlan::Join { left, on, .. } = result2 else {
            panic!("expected Join");
        };
        assert!(
            matches!(
                *left,
                PhysicalPlan::Scan {
                    predicate: None,
                    ..
                }
            ),
            "preserved-side ON conjunct left in place, not pushed"
        );
        assert!(on.is_some(), "preserved-side conjunct stays in residual ON");
    }

    #[test]
    fn on_pushdown_right_pushes_left_null_supplying_not_right_preserved() {
        // RIGHT is the mirror of LEFT: the LEFT input is null-supplying, so a
        // left-side ON conjunct IS pushed; the RIGHT input is preserved, so a
        // right-side ON conjunct is NOT.
        let on = Expr::bin(
            BinaryOp::And,
            equi_on(),
            Expr::bin(
                BinaryOp::Eq,
                col_at(2, "age", ProximaType::Int32),
                Expr::literal(ProximaValue::Int32(1)),
            ),
        );
        let result = push_predicates(join_with_on(JoinKind::Right, on), &cap_full(Vec::new()));
        let PhysicalPlan::Join { left, right, .. } = result else {
            panic!("expected Join");
        };
        assert!(
            matches!(
                *left,
                PhysicalPlan::Scan {
                    predicate: Some(_),
                    ..
                }
            ),
            "null-supplying (left) scan pre-filtered"
        );
        assert!(
            matches!(
                *right,
                PhysicalPlan::Scan {
                    predicate: None,
                    ..
                }
            ),
            "preserved (right) scan untouched"
        );

        // RIGHT: a right-side (preserved) ON conjunct must NOT be pushed.
        let on2 = Expr::bin(
            BinaryOp::And,
            equi_on(),
            Expr::bin(
                BinaryOp::Eq,
                col_at(5, "total", ProximaType::Float64),
                Expr::literal(ProximaValue::Float64(9.0)),
            ),
        );
        let result2 = push_predicates(join_with_on(JoinKind::Right, on2), &cap_full(Vec::new()));
        let PhysicalPlan::Join { right, on, .. } = result2 else {
            panic!("expected Join");
        };
        assert!(
            matches!(
                *right,
                PhysicalPlan::Scan {
                    predicate: None,
                    ..
                }
            ),
            "preserved-side ON conjunct left in place, not pushed"
        );
        assert!(on.is_some(), "preserved-side conjunct stays in residual ON");
    }

    #[test]
    fn on_pushdown_skips_full_joins() {
        // FULL preserves BOTH sides → pre-filtering either side would drop rows
        // that must null-extend; ON-pushdown is a no-op on either side.
        for col in [
            (2, "age", ProximaType::Int32, ProximaValue::Int32(1)),
            (5, "total", ProximaType::Float64, ProximaValue::Float64(9.0)),
        ] {
            let (ord, name, ty, lit) = col;
            let on = Expr::bin(
                BinaryOp::And,
                equi_on(),
                Expr::bin(BinaryOp::Eq, col_at(ord, name, ty), Expr::literal(lit)),
            );
            let result = push_predicates(join_with_on(JoinKind::Full, on), &cap_full(Vec::new()));
            let PhysicalPlan::Join { left, right, .. } = result else {
                panic!("expected Join for FULL with {name}");
            };
            assert!(
                matches!(
                    *left,
                    PhysicalPlan::Scan {
                        predicate: None,
                        ..
                    }
                ) && matches!(
                    *right,
                    PhysicalPlan::Scan {
                        predicate: None,
                        ..
                    }
                ),
                "no ON pushdown for FULL with {name}"
            );
        }
    }

    // --- Projection pushdown -----------------------------------------

    #[test]
    fn push_projection_narrows_scan_to_referenced_columns() {
        // SELECT id FROM users
        let id = users_schema().resolve_column("id").unwrap();
        let physical = PhysicalPlan::Project {
            input: Box::new(lower_to_physical(users_scan())),
            outputs: vec![NamedExpr::new("id", Expr::column(id))],
        };
        let result = push_projections(physical).unwrap();
        match result {
            PhysicalPlan::Project { input, outputs } => {
                // After rebind, the Project's column ref points
                // at ordinal 0 (id is the only column in the
                // narrowed scan).
                match &outputs[0].expr {
                    Expr::Column(c) => {
                        assert_eq!(c.name, "id");
                        assert_eq!(c.ordinal, 0);
                    }
                    other => panic!("expected Column, got {other:?}"),
                }
                match *input {
                    PhysicalPlan::Scan {
                        projection,
                        output_schema,
                        ..
                    } => {
                        assert_eq!(projection, Some(vec!["id".to_string()]));
                        assert_eq!(output_schema.columns[0].name, "id");
                    }
                    other => panic!("expected Scan inside Project, got {other:?}"),
                }
            }
            other => panic!("expected Project, got {other:?}"),
        }
    }

    #[test]
    fn push_projection_includes_predicate_columns() {
        // SELECT id FROM users WHERE age > 25
        let id = users_schema().resolve_column("id").unwrap();
        let age = users_schema().resolve_column("age").unwrap();
        let pred = Expr::bin(
            BinaryOp::Gt,
            Expr::column(age),
            Expr::literal(ProximaValue::Int32(25)),
        );
        let scan = lower_to_physical(LogicalNode::Scan {
            table: TableId::new("users"),
            table_schema: users_schema(),
            projected_columns: None,
            predicate: Some(pred),
        });
        let physical = PhysicalPlan::Project {
            input: Box::new(scan),
            outputs: vec![NamedExpr::new("id", Expr::column(id))],
        };
        let result = push_projections(physical).unwrap();
        match result {
            PhysicalPlan::Project { input, outputs } => {
                // The Project's `id` ref should now point at the
                // narrowed schema's index of `id` (0 if id is
                // first; could be 1 if predicate column comes
                // first — depends on order).
                let col = match &outputs[0].expr {
                    Expr::Column(c) => c,
                    other => panic!("expected Column, got {other:?}"),
                };
                assert_eq!(col.name, "id");
                match *input {
                    PhysicalPlan::Scan {
                        projection,
                        predicate,
                        output_schema,
                        ..
                    } => {
                        let p = projection.unwrap();
                        assert!(p.contains(&"id".to_string()));
                        // age must also be projected because the
                        // pushed-down predicate references it.
                        assert!(p.contains(&"age".to_string()));
                        // The Scan's predicate lives inside the
                        // reader contract — it's evaluated against
                        // the FULL row before projection, so its
                        // ordinals stay pointing at the full-table
                        // schema (age = ordinal 2). The rebind
                        // pass intentionally leaves it untouched.
                        match predicate.as_ref().unwrap() {
                            Expr::BinaryOp { left, .. } => match left.as_ref() {
                                Expr::Column(c) => {
                                    assert_eq!(c.name, "age");
                                    assert_eq!(c.ordinal, 2); // full-schema ordinal
                                }
                                other => panic!("expected Column on left, got {other:?}"),
                            },
                            other => panic!("expected BinaryOp, got {other:?}"),
                        }
                        // The Project's `id` ordinal IS rebound
                        // against the narrowed scan output_schema.
                        let id_idx = output_schema
                            .columns
                            .iter()
                            .position(|c| c.name == "id")
                            .unwrap();
                        assert_eq!(col.ordinal, id_idx);
                    }
                    other => panic!("expected Scan, got {other:?}"),
                }
            }
            _ => panic!(),
        }
    }

    // --- End-to-end --------------------------------------------------

    #[test]
    fn full_pipeline_realistic_query() {
        // SELECT name FROM users WHERE id = 42 AND age > 25
        let id = users_schema().resolve_column("id").unwrap();
        let age = users_schema().resolve_column("age").unwrap();
        let name = users_schema().resolve_column("name").unwrap();
        let pred = Expr::bin(
            BinaryOp::And,
            Expr::bin(
                BinaryOp::Eq,
                Expr::column(id),
                Expr::literal(ProximaValue::Int64(42)),
            ),
            Expr::bin(
                BinaryOp::Gt,
                Expr::column(age),
                Expr::literal(ProximaValue::Int32(25)),
            ),
        );
        let logical = LogicalNode::Project {
            input: Box::new(LogicalNode::Filter {
                input: Box::new(users_scan()),
                predicate: pred,
            }),
            outputs: vec![NamedExpr::new("name", Expr::column(name))],
        };
        let planner = Planner::new(cap_full(vec![0]));
        let physical = planner.plan(logical).unwrap();
        // Expected: Project(Scan{...}) with the predicate pushed
        // into the Scan AND the projection narrowed.
        // PK lookup requires the FULL conjunction to be a PK
        // equality — but `id=42 AND age>25` has an extra
        // non-PK conjunct, so PK lookup is skipped and we fall
        // back to FullScan + predicate.
        // All 3 table columns are needed (`name` for projection,
        // `id` + `age` for the pushed-down predicate), so the
        // planner correctly leaves `projection: None` — narrowing
        // is impossible when the requirement set equals the full
        // table.
        match physical {
            PhysicalPlan::Project { input, .. } => match *input {
                PhysicalPlan::Scan {
                    access: ScanAccess::FullScan,
                    predicate: Some(_),
                    projection: None,
                    output_schema,
                    ..
                } => {
                    assert_eq!(output_schema.len(), 3);
                }
                other => panic!("expected Scan with pushed predicate, got {other:?}"),
            },
            other => panic!("expected Project, got {other:?}"),
        }
    }

    #[test]
    fn full_pipeline_pk_lookup_only() {
        // SELECT name FROM users WHERE id = 42
        let id = users_schema().resolve_column("id").unwrap();
        let name = users_schema().resolve_column("name").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(42)),
        );
        let logical = LogicalNode::Project {
            input: Box::new(LogicalNode::Filter {
                input: Box::new(users_scan()),
                predicate: pred,
            }),
            outputs: vec![NamedExpr::new("name", Expr::column(name))],
        };
        let planner = Planner::new(cap_full(vec![0]));
        let physical = planner.plan(logical).unwrap();
        match physical {
            PhysicalPlan::Project { input, .. } => match *input {
                PhysicalPlan::Scan {
                    access: ScanAccess::PkLookup { key },
                    ..
                } => {
                    assert_eq!(key.len(), 1);
                }
                other => panic!("expected PkLookup, got {other:?}"),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn push_projection_narrows_pk_lookup_scan() {
        // SELECT name FROM users WHERE id = 42 — now that ScanExec
        // applies projection on the PkLookup path, projection
        // pushdown must narrow the scan AND rebind the Project's
        // column ref ordinal against the narrowed schema.
        let id = users_schema().resolve_column("id").unwrap();
        let name = users_schema().resolve_column("name").unwrap();
        let pred = Expr::bin(
            BinaryOp::Eq,
            Expr::column(id),
            Expr::literal(ProximaValue::Int64(42)),
        );
        let logical = LogicalNode::Project {
            input: Box::new(LogicalNode::Filter {
                input: Box::new(users_scan()),
                predicate: pred,
            }),
            outputs: vec![NamedExpr::new("name", Expr::column(name))],
        };
        let planner = Planner::new(cap_full(vec![0]));
        let physical = planner.plan(logical).unwrap();
        match physical {
            PhysicalPlan::Project { input, outputs } => {
                // The Project's `name` column ref must be rebound
                // to ordinal 0 because the underlying scan now emits
                // a single column (the narrowed schema).
                assert_eq!(outputs.len(), 1);
                match &outputs[0].expr {
                    Expr::Column(c) => {
                        assert_eq!(c.name, "name");
                        assert_eq!(
                            c.ordinal, 0,
                            "Project's column ref must be rebound \
                             against the narrowed scan schema"
                        );
                    }
                    other => panic!("expected column ref, got {other:?}"),
                }
                match *input {
                    PhysicalPlan::Scan {
                        access: ScanAccess::PkLookup { key },
                        projection,
                        output_schema,
                        ..
                    } => {
                        assert_eq!(key.len(), 1);
                        assert_eq!(
                            projection,
                            Some(vec!["name".to_string()]),
                            "PkLookup scan must declare projection=[name]"
                        );
                        assert_eq!(
                            output_schema.len(),
                            1,
                            "scan output schema must be narrowed to 1 column"
                        );
                        assert_eq!(output_schema.columns[0].name, "name");
                    }
                    other => panic!("expected PkLookup scan, got {other:?}"),
                }
            }
            other => panic!("expected Project, got {other:?}"),
        }
    }
}
