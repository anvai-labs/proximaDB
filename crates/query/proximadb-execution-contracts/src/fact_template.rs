//! One typed projection slot for the 01h aggregate. No file or grant state.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, SchemaRef};

use crate::{ExecutionError, fact_groups::FactGroups};

/// The host supplies the verified scope and current projected reader schema.
/// This fixed integer operator has no variable functions or session settings.
#[derive(PartialEq)]
pub struct Shape {
    pub scope: [u8; 32],
    pub table: [u8; 16],
    pub schema_id: i32,
    pub fields: [i32; 2],
    pub schema: SchemaRef,
}

struct Compiled {
    shape: Shape,
    positions: [usize; 2],
}

/// A one-entry projection cache local to one worker.
#[derive(Default)]
pub struct TemplateSlot(Option<Arc<Compiled>>);

fn invalid() -> ExecutionError {
    ExecutionError::Schema("invalid fact projection".into())
}

impl TemplateSlot {
    /// Match after reopening the assigned plan. Every call gets fresh state.
    pub fn bind(
        &mut self,
        shape: Shape,
        limit: usize,
        budget: usize,
    ) -> Result<(BoundGroups, bool), ExecutionError> {
        let groups = FactGroups::with_payload_budget(limit, budget)?;
        let (compiled, hit) = match &self.0 {
            Some(c) if c.shape == shape => (Arc::clone(c), true),
            _ => {
                let fields = shape.schema.fields();
                if shape.schema_id < 0
                    || fields.len() != 2
                    || shape.fields[0] == shape.fields[1]
                    || fields.iter().any(|f| f.data_type() != &DataType::Int64)
                {
                    return Err(invalid());
                }
                let locate = |id: i32| {
                    if id <= 0 {
                        return Err(invalid());
                    }
                    let text = id.to_string();
                    fields
                        .iter()
                        .position(|f| f.metadata().get("PARQUET:field_id") == Some(&text))
                        .ok_or_else(invalid)
                };
                let positions = [locate(shape.fields[0])?, locate(shape.fields[1])?];
                let c = Arc::new(Compiled { shape, positions });
                self.0 = Some(Arc::clone(&c));
                (c, false)
            }
        };
        Ok((
            BoundGroups {
                compiled,
                groups: Some(groups),
            },
            hit,
        ))
    }
}

/// Single-file accumulator. The caller must discard on cancellation or read failure.
pub struct BoundGroups {
    compiled: Arc<Compiled>,
    groups: Option<FactGroups>,
}

impl BoundGroups {
    pub fn push(&mut self, batch: &RecordBatch) -> Result<(), ExecutionError> {
        let mut groups = self.groups.take().ok_or_else(invalid)?;
        if batch.schema() != self.compiled.shape.schema {
            return Err(invalid());
        }
        if self.compiled.positions == [0, 1] {
            groups.push(batch)?;
        } else {
            let reordered = batch
                .project(&self.compiled.positions)
                .map_err(|_| invalid())?;
            groups.push(&reordered)?;
        }
        self.groups = Some(groups);
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<u8>, ExecutionError> {
        self.groups.ok_or_else(invalid)?.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, Int64Array};
    use arrow_schema::{Field, Schema};

    fn shape() -> Shape {
        let field = |id: i32| {
            Field::new(format!("c{id}"), DataType::Int64, true)
                .with_metadata([("PARQUET:field_id".to_owned(), id.to_string())])
        };
        Shape {
            scope: [1; 32],
            table: [2; 16],
            schema_id: 0,
            fields: [7, 8],
            schema: Arc::new(Schema::new(vec![field(8), field(7)])),
        }
    }

    #[test]
    fn projection_reused_without_carrying_accumulator_or_budget() {
        let mut slot = TemplateSlot::default();
        let (mut first, hit) = slot.bind(shape(), 2, 84).unwrap();
        assert!(!hit);
        let array = |v| Arc::new(Int64Array::from(vec![v])) as ArrayRef;
        let batch = RecordBatch::try_new(shape().schema, vec![array(-4i64), array(12)]).unwrap();
        first.push(&batch).unwrap();
        let payload = first.finish().unwrap();
        assert_eq!(&payload[4..12], &12i64.to_be_bytes());
        assert_eq!(&payload[28..], &(-4i128).to_be_bytes());
        assert!(slot.bind(shape(), 2, 83).is_err());
        let (second, hit) = slot.bind(shape(), 1, 44).unwrap();
        assert!(hit);
        assert_eq!(second.finish().unwrap(), b"FJS1");
    }

    #[test]
    fn drift_forces_compile_or_refusal() {
        for changed in [
            Shape {
                scope: [3; 32],
                ..shape()
            },
            Shape {
                table: [4; 16],
                ..shape()
            },
            Shape {
                schema_id: 1,
                ..shape()
            },
            Shape {
                fields: [8, 7],
                ..shape()
            },
            Shape {
                schema: Arc::new(shape().schema.project(&[1, 0]).unwrap()),
                ..shape()
            },
        ] {
            let mut slot = TemplateSlot::default();
            assert!(!slot.bind(shape(), 1, 44).unwrap().1);
            assert!(!slot.bind(changed, 1, 44).unwrap().1);
        }
        let mut slot = TemplateSlot::default();
        let (mut bound, _) = slot.bind(shape(), 1, 44).unwrap();
        for fields in [[8, 8], [9, 7], [-1, 8]] {
            assert!(slot.bind(Shape { fields, ..shape() }, 1, 44).is_err());
        }
        let wrong = RecordBatch::new_empty(Arc::new(shape().schema.project(&[1, 0]).unwrap()));
        assert!(bound.push(&wrong).is_err());
        assert!(bound.finish().is_err());
    }
}
