//! A template leaf is deliberately non-executable by the shared planner.
//! Only the native scheduler can turn an enrolled scan request into a stream.

use super::{BoundInput, ScanRequest};
use arrow_schema::{DataType, Schema, SchemaRef};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown, TableType};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    ReplaceChildrenOptions, SendableRecordBatchStream,
};
use datafusion::scalar::ScalarValue;
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_relational_types::{BinaryOp, ColumnRef, Expr as Hint};
use std::{fmt, sync::Arc};

#[derive(Debug)]
pub(super) struct Provider(pub Arc<dyn BoundInput>);

/// Convert only total, lossless integer predicates. Rebind ordinals to the
/// transport schema. The reader verifies the actual pinned field ID.
fn hint(e: &Expr, schema: &Schema) -> Option<Hint> {
    fn leaf(e: &Expr, schema: &Schema) -> Option<Hint> {
        match e {
            Expr::Column(c) => {
                let (ordinal, field) = schema.column_with_name(&c.name)?;
                let ty = match field.data_type() {
                    DataType::Int32 => ProximaType::Int32,
                    DataType::Int64 => ProximaType::Int64,
                    _ => return None,
                };
                Some(Hint::Column(ColumnRef {
                    ordinal,
                    name: c.name.clone(),
                    ty,
                    nullable: field.is_nullable(),
                }))
            }
            Expr::Literal(ScalarValue::Int64(Some(v)), _) => Some(Hint::Literal {
                value: ProximaValue::Int64(*v),
                ty: ProximaType::Int64,
            }),
            Expr::Literal(ScalarValue::Int32(Some(v)), _) => Some(Hint::Literal {
                value: ProximaValue::Int32(*v),
                ty: ProximaType::Int32,
            }),
            _ => None,
        }
    }
    match e {
        Expr::BinaryExpr(b) => {
            let op = match b.op {
                Operator::Eq => BinaryOp::Eq,
                Operator::Lt => BinaryOp::Lt,
                Operator::LtEq => BinaryOp::LtEq,
                Operator::Gt => BinaryOp::Gt,
                Operator::GtEq => BinaryOp::GtEq,
                _ => return None,
            };
            let left = leaf(&b.left, schema)?;
            let right = leaf(&b.right, schema)?;
            match (&left, &right) {
                (Hint::Column(c), Hint::Literal { ty, .. })
                | (Hint::Literal { ty, .. }, Hint::Column(c))
                    if &c.ty == ty =>
                {
                    Some(Hint::BinaryOp {
                        left: Box::new(left),
                        op,
                        right: Box::new(right),
                    })
                }
                _ => None,
            }
        }
        Expr::InList(list) if !list.negated && (1..=64).contains(&list.list.len()) => {
            let Hint::Column(c) = leaf(&list.expr, schema)? else {
                return None;
            };
            let list = list.list.iter().map(|v| match leaf(v,schema)? {
                value @ Hint::Literal{..} if matches!(&value, Hint::Literal{ty,..} if ty == &c.ty) => Some(value),
                _=>None
            }).collect::<Option<Vec<_>>>()?;
            Some(Hint::In {
                expr: Box::new(Hint::Column(c)),
                list,
                not: false,
            })
        }
        _ => None,
    }
}

/// One complete transport offer. DataFusion retains every original predicate
/// as a residual, including unsupported terms and terms beyond this budget.
fn scan_restriction(filters: &[Expr], transport: &Schema) -> Option<Hint> {
    filters
        .iter()
        .filter_map(|f| hint(f, transport))
        .take(16)
        .reduce(|l, r| Hint::BinaryOp {
            left: Box::new(l),
            op: BinaryOp::And,
            right: Box::new(r),
        })
}

#[async_trait::async_trait]
impl TableProvider for Provider {
    fn schema(&self) -> SchemaRef {
        self.0.schema()
    }
    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        let schema = self.schema();
        Ok(filters
            .iter()
            .map(|f| {
                if hint(f, &schema).is_some() {
                    TableProviderFilterPushDown::Inexact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        _: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        _: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let full = self.schema();
        let mut projection =
            projection.map_or_else(|| (0..full.fields().len()).collect(), |v| v.to_vec());
        let output = Arc::new(full.project(&projection)?);
        if projection.is_empty() {
            let field = self.0.count_field().ok_or_else(|| {
                DataFusionError::NotImplemented(
                    "row count needs an authorized transport field".into(),
                )
            })?;
            projection.push(field);
        }
        let transport = Arc::new(full.project(&projection)?);
        let pruning = scan_restriction(filters, &transport);
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(output),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Arc::new(NativeScanTile {
            input: self.0.clone(),
            request: ScanRequest {
                projection,
                pruning,
                transport,
            },
            properties,
        }))
    }
}

pub(super) struct NativeScanTile {
    pub input: Arc<dyn BoundInput>,
    pub request: ScanRequest,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for NativeScanTile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PublishedScan")
    }
}

impl DisplayAs for NativeScanTile {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PublishedScan fields={} pruning={}",
            self.request.projection.len(),
            self.request.pruning.is_some()
        )
    }
}

impl ExecutionPlan for NativeScanTile {
    fn name(&self) -> &'static str {
        "PublishedScan"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(
                datafusion::physical_plan::ChildrenPropertiesMode::Recompute,
            ),
        )
    }
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Plan("a scan has no children".into()));
        }
        Ok(self)
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn execute(&self, _: usize, _: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        Err(DataFusionError::Execution(
            "native scan cannot run through another executor".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Field;
    use datafusion::prelude::{col, lit};

    #[test]
    fn restriction_budgets_apply_to_accepted_terms_and_whole_lists() {
        let schema = Schema::new(vec![Field::new("k", DataType::Int64, true)]);
        let list = |n: i64, negated| col("k").in_list((0..n).map(lit).collect(), negated);
        for (size, accepted) in [(0, false), (1, true), (64, true), (65, false)] {
            assert_eq!(hint(&list(size, false), &schema).is_some(), accepted);
            assert!(hint(&list(size, true), &schema).is_none());
        }
        let mixed = col("k").in_list(vec![lit(1_i64), lit(2_i32)], false);
        assert!(hint(&mixed, &schema).is_none());

        let terms = (0..17_i64).map(|k| col("k").gt(lit(k))).collect::<Vec<_>>();
        let accepted = scan_restriction(&terms[..16], &schema).unwrap();
        assert_eq!(scan_restriction(&terms, &schema).unwrap(), accepted);
        assert_ne!(scan_restriction(&terms[..15], &schema).unwrap(), accepted);
        let mut with_unsupported = vec![mixed];
        with_unsupported.extend(terms);
        assert_eq!(
            scan_restriction(&with_unsupported, &schema).unwrap(),
            accepted
        );
    }
}
