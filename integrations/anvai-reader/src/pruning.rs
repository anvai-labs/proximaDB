//! Translate only a complete, already-bound scan restriction. The native
//! operator above this source still evaluates the original expression.
use arrow_schema::{DataType, Schema};
use pgdatalake_core::published_reader::{IntegerComparison as Op, IntegerPredicate};
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_relational_types::{BinaryOp, Expr};

pub(super) fn field_id(field: &arrow_schema::Field) -> Option<i32> {
    field
        .metadata()
        .get("PARQUET:field_id")?
        .parse::<i32>()
        .ok()
        .filter(|id| *id > 0)
}

pub(super) fn bind(schema: &Schema, filter: &Expr) -> Option<Vec<IntegerPredicate>> {
    let mut pending = vec![filter];
    let mut terms = Vec::new();
    while let Some(expr) = pending.pop() {
        let Expr::BinaryOp { op, left, right } = expr else {
            return None;
        };
        if *op == BinaryOp::And {
            // Bound both output and traversal of deeply nested expressions.
            if pending.len() + terms.len() + 2 > 64 {
                return None;
            }
            pending.push(right);
            pending.push(left);
            continue;
        }
        let comparison = match op {
            BinaryOp::Eq => Op::Eq,
            BinaryOp::Lt => Op::Lt,
            BinaryOp::LtEq => Op::Le,
            BinaryOp::Gt => Op::Gt,
            BinaryOp::GtEq => Op::Ge,
            _ => return None,
        };
        let (Expr::Column(col), Expr::Literal { value, ty }) = (&**left, &**right) else {
            return None;
        };
        let field = schema.fields().get(col.ordinal)?;
        if field.name() != &col.name || field.is_nullable() != col.nullable || ty != &col.ty {
            return None;
        }
        let value = match (field.data_type(), ty, value) {
            (DataType::Int32, ProximaType::Int32, ProximaValue::Int32(v)) => i64::from(*v),
            (DataType::Int64, ProximaType::Int64, ProximaValue::Int64(v)) => *v,
            _ => return None,
        };
        terms.push(IntegerPredicate {
            field_id: i64::from(field_id(field)?),
            comparison,
            value,
        });
    }
    Some(terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Field;
    use proximadb_relational_types::ColumnRef;

    fn schema(id: &str) -> Schema {
        Schema::new(vec![Field::new("x", DataType::Int32, false).with_metadata(
            std::collections::HashMap::from([("PARQUET:field_id".into(), id.into())]),
        )])
    }
    fn binary(op: BinaryOp, left: Expr, right: Expr) -> Expr {
        Expr::BinaryOp {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }
    fn column() -> ColumnRef {
        ColumnRef {
            name: "x".into(),
            ordinal: 0,
            ty: ProximaType::Int32,
            nullable: false,
        }
    }
    fn literal() -> Expr {
        Expr::Literal {
            value: ProximaValue::Int32(-42),
            ty: ProximaType::Int32,
        }
    }
    fn leaf(op: BinaryOp) -> Expr {
        binary(op, Expr::Column(column()), literal())
    }

    #[test]
    fn binds_only_strict_integer_conjunctions_in_transport_order() {
        let s = schema("17");
        for (op, comparison) in [
            (BinaryOp::Eq, Op::Eq),
            (BinaryOp::Lt, Op::Lt),
            (BinaryOp::LtEq, Op::Le),
            (BinaryOp::Gt, Op::Gt),
            (BinaryOp::GtEq, Op::Ge),
        ] {
            assert_eq!(
                bind(&s, &leaf(op)),
                Some(vec![IntegerPredicate {
                    field_id: 17,
                    comparison,
                    value: -42
                }])
            );
        }
        let term = leaf(BinaryOp::Lt);
        let many = (1..64).fold(term.clone(), |tree, _| {
            binary(BinaryOp::And, tree, term.clone())
        });
        assert_eq!(bind(&s, &many).unwrap().len(), 64);
        assert!(bind(&s, &binary(BinaryOp::And, many, term)).is_none());
    }

    #[test]
    fn incompatible_expression_declines_the_entire_hint() {
        let s = schema("17");
        let term = leaf(BinaryOp::Eq);
        for id in ["-1", "0", "missing", "2147483648"] {
            assert!(bind(&schema(id), &term).is_none());
        }
        for col in [
            ColumnRef {
                ordinal: 1,
                ..column()
            },
            ColumnRef {
                name: "alias".into(),
                ..column()
            },
            ColumnRef {
                nullable: true,
                ..column()
            },
            ColumnRef {
                ty: ProximaType::Int64,
                ..column()
            },
        ] {
            assert!(bind(&s, &binary(BinaryOp::Lt, Expr::Column(col), literal())).is_none());
        }
        for bad in [
            leaf(BinaryOp::NotEq),
            leaf(BinaryOp::Plus),
            binary(BinaryOp::Or, term.clone(), term.clone()),
            binary(BinaryOp::Lt, literal(), Expr::Column(column())),
            binary(
                BinaryOp::Gt,
                Expr::Column(column()),
                Expr::Literal {
                    value: ProximaValue::Int64(1),
                    ty: ProximaType::Int32,
                },
            ),
            binary(
                BinaryOp::Gt,
                Expr::Column(column()),
                Expr::Literal {
                    value: ProximaValue::Int64(1),
                    ty: ProximaType::Int64,
                },
            ),
        ] {
            assert!(bind(&s, &binary(BinaryOp::And, term.clone(), bad)).is_none());
        }
    }
}
