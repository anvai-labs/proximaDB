//! Translate only a complete, already-bound scan restriction. The native
//! operator above this source still evaluates the original expression.
use arrow_schema::{DataType, Schema};
use pgdatalake_core::published_reader::{
    IntegerComparison as Op, IntegerCondition, IntegerPredicate, IntegerSet,
};
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_relational_types::{BinaryOp, Expr};

fn operand(schema: &Schema, expression: &Expr) -> Option<(i64, DataType)> {
    let Expr::Column(col) = expression else {
        return None;
    };
    let field = schema.fields().get(col.ordinal)?;
    if field.name() != &col.name || field.is_nullable() != col.nullable {
        return None;
    }
    let width = match (field.data_type(), &col.ty) {
        (DataType::Int32, ProximaType::Int32) => DataType::Int32,
        (DataType::Int64, ProximaType::Int64) => DataType::Int64,
        _ => return None,
    };
    let id = field
        .metadata()
        .get("PARQUET:field_id")?
        .parse::<i32>()
        .ok()?;
    (id > 0).then_some((i64::from(id), width))
}

fn constant(width: &DataType, expression: &Expr) -> Option<i64> {
    let Expr::Literal { value, ty } = expression else {
        return None;
    };
    match (width, ty, value) {
        (DataType::Int32, ProximaType::Int32, ProximaValue::Int32(v)) => Some(i64::from(*v)),
        (DataType::Int64, ProximaType::Int64, ProximaValue::Int64(v)) => Some(*v),
        _ => None,
    }
}

fn condition(schema: &Schema, expr: &Expr) -> Option<IntegerPredicate> {
    let (field_id, test) = match expr {
        Expr::BinaryOp { op, left, right } => {
            let reversed = matches!(&**left, Expr::Literal { .. });
            let (column, literal) = if reversed {
                (right, left)
            } else {
                (left, right)
            };
            let (id, width) = operand(schema, column)?;
            let comparison = match (op, reversed) {
                (BinaryOp::Eq, _) => Op::Eq,
                (BinaryOp::Lt, false) | (BinaryOp::Gt, true) => Op::Lt,
                (BinaryOp::LtEq, false) | (BinaryOp::GtEq, true) => Op::Le,
                (BinaryOp::Gt, false) | (BinaryOp::Lt, true) => Op::Gt,
                (BinaryOp::GtEq, false) | (BinaryOp::LtEq, true) => Op::Ge,
                _ => return None,
            };
            (
                id,
                IntegerCondition::Compare(comparison, constant(&width, literal)?),
            )
        }
        Expr::Between {
            expr,
            low,
            high,
            not: false,
        } => {
            let (id, width) = operand(schema, expr)?;
            (
                id,
                IntegerCondition::Between(constant(&width, low)?, constant(&width, high)?),
            )
        }
        Expr::In {
            expr,
            list,
            not: false,
        } if list.len() <= 64 => {
            let (id, width) = operand(schema, expr)?;
            let keys = list
                .iter()
                .map(|item| constant(&width, item))
                .collect::<Option<Vec<_>>>()?;
            (id, IntegerCondition::In(IntegerSet::try_from(keys).ok()?))
        }
        _ => return None,
    };
    Some(IntegerPredicate { field_id, test })
}

pub(super) fn bind(schema: &Schema, filter: &Expr) -> Option<Vec<IntegerPredicate>> {
    let mut pending = vec![filter];
    let mut terms = Vec::new();
    while let Some(expr) = pending.pop() {
        if let Expr::BinaryOp {
            op: BinaryOp::And,
            left,
            right,
        } = expr
        {
            if pending.len() + terms.len() + 2 > 64 {
                return None;
            }
            pending.push(right);
            pending.push(left);
        } else {
            terms.push(condition(schema, expr)?);
        }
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
                    test: IntegerCondition::Compare(comparison, -42)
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
            binary(BinaryOp::Lt, literal(), literal()),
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

    #[test]
    fn only_positive_sets_and_intervals_bind() {
        let s = schema("17");
        let range = |not| Expr::Between {
            expr: Box::new(Expr::Column(column())),
            low: Box::new(literal()),
            high: Box::new(literal()),
            not,
        };
        let list = |not, list| Expr::In {
            expr: Box::new(Expr::Column(column())),
            list,
            not,
        };
        assert!(bind(&s, &range(false)).is_some());
        assert!(bind(&s, &range(true)).is_none());
        assert!(bind(&s, &list(false, vec![literal(); 64])).is_some());
        assert!(bind(&s, &list(true, vec![literal()])).is_none());
        assert!(bind(&s, &list(false, vec![literal(); 65])).is_none());
        assert!(bind(&s, &list(false, vec![])).is_none());
        assert!(bind(&s, &list(false, vec![literal(), Expr::Column(column())])).is_none());
        assert_eq!(
            bind(&s, &binary(BinaryOp::Lt, literal(), Expr::Column(column()))),
            bind(&s, &leaf(BinaryOp::Gt))
        );
    }
}
