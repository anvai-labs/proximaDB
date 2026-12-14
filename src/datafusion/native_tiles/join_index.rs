//! Duplicate-preserving lookup. One head per distinct key. The next
//! pointer has exactly one slot per build row. Use direct addressing only
//! when the key span is both bounded and proportional to the input size.

use super::schedule::{Permit, fail};
use arrow::row::{RowConverter, Rows, SortField};
use arrow_array::{Array, ArrayRef, Int32Array, Int64Array};
use arrow_schema::DataType;
use datafusion::error::Result;
use std::collections::HashMap;

pub(super) const END: u32 = u32::MAX;

enum Heads {
    Dense {
        first: i64,
        offsets: Vec<u32>,
    },
    Sparse(HashMap<i64, u32>),
    General {
        converter: RowConverter,
        heads: HashMap<Box<[u8]>, u32>,
    },
}

pub(super) struct NativeJoinIndex {
    heads: Heads,
    pub next: Vec<u32>,
    nulls_equal: bool,
}

fn number(col: &ArrayRef, i: usize) -> Result<i64> {
    if let Some(keys) = col.as_any().downcast_ref::<Int64Array>() {
        return Ok(keys.value(i));
    }
    if let Some(keys) = col.as_any().downcast_ref::<Int32Array>() {
        return Ok(i64::from(keys.value(i)));
    }
    Err(fail("join key is not an integer"))
}

fn valid(keys: &[ArrayRef], i: usize) -> bool {
    keys.iter().all(|k| k.is_valid(i))
}

fn rows(converter: &RowConverter, keys: &[ArrayRef], permit: &mut Permit) -> Result<Rows> {
    use datafusion::common::float_semantics::{has_float_leaf, normalize_floats};
    let bytes = keys
        .iter()
        .map(|a| a.get_array_memory_size())
        .sum::<usize>();
    permit.grow(bytes.saturating_mul(2))?;
    // RowConverter preserves raw float bits. SQL equality coalesces both
    // signed zeros and all NaN payloads. Keep original result arrays intact.
    if keys.iter().any(|v| has_float_leaf(v.data_type())) {
        permit.grow(bytes)?;
        let normalized = keys.iter().map(normalize_floats).collect::<Vec<_>>();
        return Ok(converter.convert_columns(&normalized)?);
    }
    Ok(converter.convert_columns(keys)?)
}

impl NativeJoinIndex {
    pub fn build(keys: &[ArrayRef], nulls_equal: bool, permit: &mut Permit) -> Result<Self> {
        let k = keys.first().ok_or_else(|| fail("no equality keys"))?;
        let len = k.len();
        if len >= END as usize {
            return Err(fail("join build exceeds 32-bit row references"));
        }
        permit.grow(len.saturating_mul(4))?;
        let mut next = vec![END; len];
        let heads = if keys.len() == 1
            && matches!(k.data_type(), DataType::Int32 | DataType::Int64)
            && !nulls_equal
        {
            let (mut first, mut last) = (i64::MAX, i64::MIN);
            for i in 0..len {
                if k.is_valid(i) {
                    let v = number(k, i)?;
                    first = first.min(v);
                    last = last.max(v);
                }
            }
            let span = last
                .checked_sub(first)
                .and_then(|d| d.checked_add(1))
                .and_then(|s| usize::try_from(s).ok());
            if let Some(n) = span.filter(|n| *n <= len.saturating_mul(3).min(16 << 20)) {
                permit.grow(n.saturating_mul(4))?;
                let mut offsets = vec![END; n];
                for (i, slot) in next.iter_mut().enumerate() {
                    if k.is_valid(i) {
                        let index = (number(k, i)? - first) as usize;
                        *slot = std::mem::replace(&mut offsets[index], i as u32);
                    }
                }
                Heads::Dense { first, offsets }
            } else {
                permit.grow(len.saturating_mul(40))?;
                let mut map = HashMap::with_capacity(len);
                for (i, slot) in next.iter_mut().enumerate() {
                    if k.is_valid(i) {
                        *slot = map.insert(number(k, i)?, i as u32).unwrap_or(END);
                    }
                }
                Heads::Sparse(map)
            }
        } else {
            let converter = RowConverter::new(
                keys.iter()
                    .map(|c| SortField::new(c.data_type().clone()))
                    .collect(),
            )?;
            let encoded = rows(&converter, keys, permit)?;
            permit.grow(len.saturating_mul(64))?;
            let mut heads = HashMap::with_capacity(len);
            for (i, slot) in next.iter_mut().enumerate() {
                if nulls_equal || valid(keys, i) {
                    let row = encoded.row(i);
                    let bytes = row.as_ref();
                    if let Some(existing) = heads.get_mut(bytes) {
                        *slot = std::mem::replace(existing, i as u32);
                    } else {
                        permit.grow(bytes.len())?;
                        heads.insert(Box::<[u8]>::from(bytes), i as u32);
                    }
                }
            }
            Heads::General { converter, heads }
        };
        Ok(Self {
            heads,
            next,
            nulls_equal,
        })
    }

    pub fn method(&self) -> &'static str {
        match &self.heads {
            Heads::Dense { .. } => "direct_join",
            Heads::Sparse(_) => "integer_hash_join",
            Heads::General { .. } => "row_hash_join",
        }
    }

    pub fn lookup(&self, keys: &[ArrayRef], permit: &mut Permit) -> Result<Vec<u32>> {
        let k = keys.first().ok_or_else(|| fail("no probe keys"))?;
        permit.grow(k.len().saturating_mul(4))?;
        let mut indices = vec![END; k.len()];
        match &self.heads {
            Heads::Dense { first, offsets } => {
                for (i, slot) in indices.iter_mut().enumerate() {
                    if k.is_valid(i) {
                        *slot = number(k, i)?
                            .checked_sub(*first)
                            .and_then(|d| usize::try_from(d).ok())
                            .and_then(|j| offsets.get(j).copied())
                            .unwrap_or(END);
                    }
                }
            }
            Heads::Sparse(map) => {
                for (i, slot) in indices.iter_mut().enumerate() {
                    if k.is_valid(i) {
                        *slot = map.get(&number(k, i)?).copied().unwrap_or(END);
                    }
                }
            }
            Heads::General { converter, heads } => {
                let encoded = rows(converter, keys, permit)?;
                for (i, slot) in indices.iter_mut().enumerate() {
                    if self.nulls_equal || valid(keys, i) {
                        *slot = heads.get(encoded.row(i).as_ref()).copied().unwrap_or(END);
                    }
                }
            }
        }
        Ok(indices)
    }
}
