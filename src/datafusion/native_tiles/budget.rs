//! Reservations for native-owned values that survive an operator call.
//! Source leases are paid by the reader. Selection and replication can
//! copy their payload many times, even in a small fixed-size pair batch.

use super::schedule::{Permit, fail};
use arrow_array::{
    Array, ArrayRef, BinaryArray, LargeBinaryArray, LargeStringArray, RecordBatch, StringArray,
    UInt32Array,
};
use arrow_schema::DataType;
use datafusion::{
    common::ScalarValue,
    error::Result,
    physical_expr::{
        PhysicalExpr,
        expressions::{Column, Literal},
        scalar_subquery::ScalarSubqueryExpr,
    },
};
use std::sync::Arc;

pub(super) fn variable(ty: &DataType) -> bool {
    matches!(
        ty,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    )
}

/// The admitted variable-width windows select their result from one
/// argument. One long string can be copied to every row of a partition,
/// even when all other strings are empty. Charge those copies and the
/// eventual concatenation before asking the window kernel to run.
pub(super) fn window_bytes(input: &ArrayRef, rows: usize) -> Result<usize> {
    macro_rules! widest {
        ($ty:ty) => {
            if let Some(a) = input.as_any().downcast_ref::<$ty>() {
                let width = a.iter().flatten().map(|s| s.len()).max().unwrap_or(0);
                return Ok(rows.saturating_mul(width).saturating_mul(2));
            }
        };
    }
    widest!(StringArray);
    widest!(LargeStringArray);
    widest!(arrow_array::StringViewArray);
    widest!(BinaryArray);
    widest!(LargeBinaryArray);
    widest!(arrow_array::BinaryViewArray);
    Err(fail("unsupported variable-width window argument"))
}

// A column reference aliases its input. For computed expressions reserve
// fixed-width scratch per node and count each variable-width input use.
// A literal or scalar can be broadcast to every row. Avoid building it
// first and relying on a downstream LIMIT to discard the allocation.
pub(super) fn expression(
    expr: &Arc<dyn PhysicalExpr>,
    batch: &RecordBatch,
    hold: &mut Permit,
) -> Result<()> {
    if expr.downcast_ref::<Column>().is_some() {
        return Ok(());
    }
    let rows = batch.num_rows();
    let mut stack = vec![(expr, 1usize)];
    let mut bytes = 0usize;
    while let Some((e, copies)) = stack.pop() {
        if let Some(col) = e.downcast_ref::<Column>() {
            let input = batch
                .columns()
                .get(col.index())
                .ok_or_else(|| fail("expression column outside input"))?;
            if variable(input.data_type()) {
                // Case conversion may increase the UTF-8 byte count.
                bytes = bytes.saturating_add(
                    input
                        .get_buffer_memory_size()
                        .saturating_mul(3)
                        .saturating_mul(copies),
                );
            }
            continue;
        }
        let mut width = 32usize;
        let payload = |s: &ScalarValue| {
            if variable(&s.data_type()) {
                s.size()
            } else {
                0
            }
        };
        if let Some(l) = e.downcast_ref::<Literal>() {
            width = width.saturating_add(payload(l.value()).saturating_mul(3));
        } else if let Some(sub) = e.downcast_ref::<ScalarSubqueryExpr>() {
            let value = sub
                .results()
                .get(sub.index())
                .ok_or_else(|| fail("scalar not bound"))?;
            width = width.saturating_add(payload(&value).saturating_mul(3));
        } else {
            let children = e.children();
            // A delimiter expression may be repeated for every gap. Carry
            // the multiplier down through nested expressions without
            // growing the traversal stack once per occurrence.
            let delimiter = e
                .downcast_ref::<datafusion::physical_expr::ScalarFunctionExpr>()
                .is_some_and(|f| f.name() == "concat_ws");
            for (i, child) in children.iter().enumerate() {
                let uses = if delimiter && i == 0 {
                    children.len().saturating_sub(2).max(1)
                } else {
                    1
                };
                stack.push((*child, copies.saturating_mul(uses)));
            }
        }
        bytes = bytes.saturating_add(rows.saturating_mul(width).saturating_mul(copies));
    }
    hold.grow(bytes)
}

/// Charge each copied occurrence, including duplicates. Counting the
/// entire input once would miss build-side strings repeated by fanout.
pub(super) fn selected(column: &ArrayRef, ids: &UInt32Array) -> usize {
    let n = ids.len();
    let mut bytes = 128usize.saturating_add(n.div_ceil(8));
    if let Some(width) = column.data_type().primitive_width() {
        return bytes.saturating_add(n.saturating_mul(width));
    }
    macro_rules! variable_payload {
        ($ty:ty,$offset:expr) => {
            if let Some(a) = column.as_any().downcast_ref::<$ty>() {
                bytes = bytes.saturating_add((n + 1).saturating_mul($offset));
                for &i in ids.values() {
                    bytes = bytes.saturating_add(a.value_length(i as usize) as usize);
                }
                return bytes;
            }
        };
    }
    variable_payload!(StringArray, 4);
    variable_payload!(LargeStringArray, 8);
    variable_payload!(BinaryArray, 4);
    variable_payload!(LargeBinaryArray, 8);
    // A single-column scalar subquery can pack a fixed-point value and
    // its per-row display scale. Both children participate in a gather.
    if let Some(pair) = column.as_any().downcast_ref::<arrow_array::StructArray>() {
        return pair
            .columns()
            .iter()
            .fold(bytes, |n, c| n.saturating_add(selected(c, ids)));
    }
    match column.data_type() {
        DataType::Null | DataType::Boolean => bytes.saturating_add(n.div_ceil(8)),
        DataType::Utf8View | DataType::BinaryView => bytes
            .saturating_add(n.saturating_mul(16))
            .saturating_add(column.get_buffer_memory_size()),
        DataType::FixedSizeBinary(w) => bytes.saturating_add(n.saturating_mul(*w as usize)),
        // Nested values have no admitted gather kernel in this tile.
        _ => usize::MAX,
    }
}

pub(super) fn selection(input: &RecordBatch, ids: &UInt32Array, hold: &mut Permit) -> Result<()> {
    hold.grow(
        input
            .columns()
            .iter()
            .fold(0usize, |s, c| s.saturating_add(selected(c, ids))),
    )
}
