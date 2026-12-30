// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Block-level predicate pruning — turn a [`FilterExpression`] into a decision
//! about whether a PAX block can be skipped without decoding any stripe.
//!
//! This is the seam that makes the reader's zone-map methods
//! ([`PaxBlockReader::column_may_contain_i64`] etc.) actually do work: it walks
//! the And/Or/Not filter tree, maps each leaf's field name to a canonical PAX
//! column id, and consults that column's min/max / bloom statistics.
//!
//! Soundness contract: pruning is **conservative**. [`PruneResult::Skip`] is
//! returned only when the block provably contains no matching row; anything
//! uncertain (an unknown column, an operator the zone map cannot bound, a
//! negation, or a comparison on a field of the record's own that is not resolved
//! to the record's own column) returns [`PruneResult::MayMatch`]. A correct pruner may yield false
//! positives (a block kept that turns out empty) but never a false negative (a
//! block skipped that held a match) — verified by `prune_never_false_negative`.

use proximadb_filter_expression::{ComparisonOperator, FilterExpression};
use serde_json::Value;

use crate::reader::PaxBlockReader;
use crate::rowgroup::RowGroupBlock;

/// Outcome of evaluating a filter against a block's statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneResult {
    /// The block provably contains no matching row — safe to skip entirely.
    Skip,
    /// The block may contain matching rows — must be read.
    MayMatch,
}

impl PruneResult {
    /// True when the block must be read (cannot be skipped).
    pub fn keep(self) -> bool {
        matches!(self, PruneResult::MayMatch)
    }
}

/// Maps a filter field name to a canonical PAX column id, or `None` if the field
/// is not a stored column (then the predicate cannot prune). Built by the engine
/// from the collection schema (canonical ids in [`crate::record::col_id`] +
/// user columns from `USER_BASE`).
pub type FieldToColumn<'a> = dyn Fn(&str) -> Option<i32> + 'a;

// data_type_id conventions stamped by the writer.
const DT_F32_VECTOR: u8 = 0x01;
const DT_I64: u8 = 0x03;
const DT_F64: u8 = 0x07;
const DT_BYTES_OR_STR: u8 = 0xff;

/// The block statistics a pruner needs, abstracted over how they were obtained.
///
/// Implemented by both the whole-block [`PaxBlockReader`] (string equality uses
/// the bloom filter) and the metadata-only [`crate::ranged::BlockLayout`] of the
/// object-storage ranged path (string equality falls back to hash bounds, since
/// the bloom bytes are not fetched). This is what lets the SAME pruning logic run
/// before a block's body is ever read.
pub trait BlockZoneSource {
    fn column_meta_type(&self, column_id: i32) -> Option<u8>;
    fn may_contain_i64(&self, column_id: i32, value: i64) -> bool;
    fn range_overlaps_i64(&self, column_id: i32, lo: i64, hi: i64) -> bool;
    fn range_overlaps_f64(&self, column_id: i32, lo: f64, hi: f64) -> bool;
    fn may_contain_str(&self, column_id: i32, value: &str) -> bool;
    fn row_group_index(&self) -> &RowGroupBlock;
    fn row_count_hint(&self) -> u32;
}

impl BlockZoneSource for PaxBlockReader<'_> {
    fn column_meta_type(&self, column_id: i32) -> Option<u8> {
        self.column_metas()
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.data_type_id)
    }
    fn may_contain_i64(&self, column_id: i32, value: i64) -> bool {
        self.column_may_contain_i64(column_id, value)
    }
    fn range_overlaps_i64(&self, column_id: i32, lo: i64, hi: i64) -> bool {
        self.column_range_overlaps_i64(column_id, lo, hi)
    }
    fn range_overlaps_f64(&self, column_id: i32, lo: f64, hi: f64) -> bool {
        self.column_range_overlaps_f64(column_id, lo, hi)
    }
    fn may_contain_str(&self, column_id: i32, value: &str) -> bool {
        self.column_may_contain_str(column_id, value)
    }
    fn row_group_index(&self) -> &RowGroupBlock {
        self.row_groups()
    }
    fn row_count_hint(&self) -> u32 {
        self.row_count()
    }
}

impl BlockZoneSource for crate::ranged::BlockLayout {
    fn column_meta_type(&self, column_id: i32) -> Option<u8> {
        self.column_metas()
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.data_type_id)
    }
    fn may_contain_i64(&self, column_id: i32, value: i64) -> bool {
        self.column_metas()
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.i64_in_range(value))
            .unwrap_or(true)
    }
    fn range_overlaps_i64(&self, column_id: i32, lo: i64, hi: i64) -> bool {
        self.column_metas()
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.i64_range_overlaps(lo, hi))
            .unwrap_or(true)
    }
    fn range_overlaps_f64(&self, column_id: i32, lo: f64, hi: f64) -> bool {
        self.column_metas()
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.f64_range_overlaps(lo, hi))
            .unwrap_or(true)
    }
    fn may_contain_str(&self, column_id: i32, value: &str) -> bool {
        // No bloom bytes fetched on the ranged path — hash bounds only.
        self.column_metas()
            .iter()
            .find(|m| m.column_id == column_id)
            .map(|m| m.hash64_in_range(crate::header::fnv1a_hash(value)))
            .unwrap_or(true)
    }
    fn row_group_index(&self) -> &RowGroupBlock {
        self.row_groups()
    }
    fn row_count_hint(&self) -> u32 {
        self.row_count()
    }
}

/// The column that holds what a comparison on a field of the record's own reads: the id for
/// `id` and `oid`, the tenant for `tenant_id`. `None` for any other field, and for a field of
/// the record's own that no column here holds.
///
/// A property column of the same name does not hold it. On a row without the property the
/// filter reads the record's field, which that column's statistics never saw. So such a
/// comparison is decided here only when the caller's map resolves the name to the record's
/// own column; resolved to anything else, or to nothing, the block is kept (TD-FILT-ID-1).
/// The map does so only where the filter reads the record's own column for the name. The SQL
/// scan resolves `id` and `oid` to it for the key column a table declares alone
/// (`collection_columns::column_holding`): a declared column of that name is a property.
fn own_column(field: &str) -> Option<i32> {
    match field {
        "id" | "oid" => Some(crate::record::col_id::OID),
        "tenant_id" => Some(crate::record::col_id::TENANT_ID),
        _ => None,
    }
}

/// Whether the leaf on `field` is a comparison on a field of the record's own that is not
/// resolved to the record's own column, so that this block's statistics cannot decide it.
/// The record type names the fields ([`proximadb_records::ProximaRecord::IDENTITY_FIELDS`]).
fn undecidable(field: &str, field_to_col: &FieldToColumn<'_>) -> bool {
    proximadb_records::ProximaRecord::IDENTITY_FIELDS.contains(&field)
        && match own_column(field) {
            Some(own) => field_to_col(field) != Some(own),
            // No column here holds it: nothing can decide it but the row.
            None => true,
        }
}

/// Evaluate a filter against `reader`'s block statistics.
///
/// `field_to_col` resolves leaf field names to column ids. See [`PruneResult`]
/// for the soundness contract.
pub fn evaluate_block(
    source: &dyn BlockZoneSource,
    filter: &FilterExpression,
    field_to_col: &FieldToColumn<'_>,
) -> PruneResult {
    match filter {
        FilterExpression::And(children) => {
            // AND prunes if ANY conjunct prunes the block.
            for c in children {
                if evaluate_block(source, c, field_to_col) == PruneResult::Skip {
                    return PruneResult::Skip;
                }
            }
            PruneResult::MayMatch
        }
        FilterExpression::Or(children) => {
            // OR prunes only if EVERY disjunct prunes the block.
            if children.is_empty() {
                return PruneResult::MayMatch;
            }
            if children
                .iter()
                .all(|c| evaluate_block(source, c, field_to_col) == PruneResult::Skip)
            {
                PruneResult::Skip
            } else {
                PruneResult::MayMatch
            }
        }
        // Negation cannot be bounded by a min/max zone map: never prune.
        FilterExpression::Not(_) => PruneResult::MayMatch,
        FilterExpression::Comparison {
            field,
            operator,
            value,
        } => {
            if undecidable(field, field_to_col) {
                return PruneResult::MayMatch;
            }
            evaluate_leaf(source, field, operator, value, field_to_col)
        }
    }
}

/// Return the indices of row groups that may contain matching rows for `filter`.
///
/// Uses the block's row-group sub-index (`reader.row_groups()`); a block with no
/// sub-index conservatively returns all row groups. Same soundness contract as
/// [`evaluate_block`]: a row group is dropped only when provably empty.
pub fn evaluate_row_groups(
    source: &dyn BlockZoneSource,
    filter: &FilterExpression,
    field_to_col: &FieldToColumn<'_>,
) -> Vec<usize> {
    let rg_block = source.row_group_index();
    let n = rg_block.n_row_groups as usize;
    if rg_block.is_empty() || n == 0 {
        // No sub-index: fall back to "all groups" (block-level pruning still applies).
        let count = crate::rowgroup::RowGroupBlock::group_count(source.row_count_hint()) as usize;
        return (0..count.max(1)).collect();
    }
    (0..n)
        .filter(|&rg| eval_rg(source, filter, rg as u32, field_to_col) == PruneResult::MayMatch)
        .collect()
}

fn eval_rg(
    source: &dyn BlockZoneSource,
    filter: &FilterExpression,
    rg: u32,
    field_to_col: &FieldToColumn<'_>,
) -> PruneResult {
    match filter {
        FilterExpression::And(children) => {
            for c in children {
                if eval_rg(source, c, rg, field_to_col) == PruneResult::Skip {
                    return PruneResult::Skip;
                }
            }
            PruneResult::MayMatch
        }
        FilterExpression::Or(children) => {
            if children.is_empty() {
                return PruneResult::MayMatch;
            }
            if children
                .iter()
                .all(|c| eval_rg(source, c, rg, field_to_col) == PruneResult::Skip)
            {
                PruneResult::Skip
            } else {
                PruneResult::MayMatch
            }
        }
        FilterExpression::Not(_) => PruneResult::MayMatch,
        FilterExpression::Comparison {
            field,
            operator,
            value,
        } => {
            if undecidable(field, field_to_col) {
                return PruneResult::MayMatch;
            }
            let Some(col) = field_to_col(field) else {
                return PruneResult::MayMatch;
            };
            let Some(entry) = source.row_group_index().get(col, rg) else {
                return PruneResult::MayMatch; // no rg stats for this column
            };
            match entry.data_type_id {
                DT_I64 => prune_i64_bounds(entry, operator, value),
                DT_F64 => prune_f64_bounds(entry, operator, value),
                _ => PruneResult::MayMatch,
            }
        }
    }
}

fn prune_i64_bounds(
    entry: &crate::rowgroup::RowGroupEntry,
    op: &ComparisonOperator,
    value: &Value,
) -> PruneResult {
    match op {
        ComparisonOperator::Equals => match integers_equal_to(value) {
            Some((lo, hi)) => keep_if(entry.i64_range_overlaps(lo, hi)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::GreaterThan | ComparisonOperator::GreaterThanOrEqual => {
            match integers_equal_to(value) {
                Some((lo, _)) => keep_if(entry.i64_range_overlaps(lo, i64::MAX)),
                None => PruneResult::MayMatch,
            }
        }
        ComparisonOperator::LessThan | ComparisonOperator::LessThanOrEqual => {
            match integers_equal_to(value) {
                Some((_, hi)) => keep_if(entry.i64_range_overlaps(i64::MIN, hi)),
                None => PruneResult::MayMatch,
            }
        }
        ComparisonOperator::Between => match integers_between(value) {
            Some((lo, hi)) => keep_if(entry.i64_range_overlaps(lo, hi)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::In => match value.as_array() {
            Some(arr) => {
                let had_ints = arr.iter().any(|v| integers_equal_to(v).is_some());
                let any = arr
                    .iter()
                    .filter_map(integers_equal_to)
                    .any(|(lo, hi)| entry.i64_range_overlaps(lo, hi));
                if had_ints {
                    keep_if(any)
                } else {
                    PruneResult::MayMatch
                }
            }
            None => PruneResult::MayMatch,
        },
        _ => PruneResult::MayMatch,
    }
}

fn prune_f64_bounds(
    entry: &crate::rowgroup::RowGroupEntry,
    op: &ComparisonOperator,
    value: &Value,
) -> PruneResult {
    match op {
        ComparisonOperator::Equals => match as_f64(value).map(floats_near) {
            Some((lo, hi)) => keep_if(entry.f64_range_overlaps(lo, hi)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::GreaterThan | ComparisonOperator::GreaterThanOrEqual => {
            match as_f64(value) {
                Some(v) => keep_if(entry.f64_range_overlaps(v, f64::INFINITY)),
                None => PruneResult::MayMatch,
            }
        }
        ComparisonOperator::LessThan | ComparisonOperator::LessThanOrEqual => match as_f64(value) {
            Some(v) => keep_if(entry.f64_range_overlaps(f64::NEG_INFINITY, v)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::Between => match between_bounds(value) {
            Some((lo, hi)) => keep_if(entry.f64_range_overlaps(lo, hi)),
            None => PruneResult::MayMatch,
        },
        _ => PruneResult::MayMatch,
    }
}

fn evaluate_leaf(
    source: &dyn BlockZoneSource,
    field: &str,
    op: &ComparisonOperator,
    value: &Value,
    field_to_col: &FieldToColumn<'_>,
) -> PruneResult {
    let Some(col) = field_to_col(field) else {
        return PruneResult::MayMatch; // unknown column → cannot prune
    };
    let Some(type_id) = source.column_meta_type(col) else {
        return PruneResult::MayMatch; // column not in this block
    };

    match type_id {
        DT_I64 => prune_i64(source, col, op, value),
        DT_F64 => prune_f64(source, col, op, value),
        DT_BYTES_OR_STR => prune_str(source, col, op, value),
        // Vectors are not a scalar zone-map-prunable column.
        DT_F32_VECTOR => PruneResult::MayMatch,
        // Anything else: unknown/non-prunable column type — conservative.
        _ => PruneResult::MayMatch,
    }
}

fn keep_if(b: bool) -> PruneResult {
    if b {
        PruneResult::MayMatch
    } else {
        PruneResult::Skip
    }
}

fn as_f64(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_i64().map(|i| i as f64))
}

/// How far two floats may lie apart for the row filter to call them equal: its relative
/// epsilon (`1 × EPSILON × max(|a|, |b|, 1)`) plus the rounding of an integer that is
/// compared as a float, with margin.
pub fn float_slack(a: f64, b: f64) -> f64 {
    4.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0)
}

/// The floats that a filter may call equal to `x`.
pub(crate) fn floats_near(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (x, x);
    }
    let slack = float_slack(x, x);
    (x - slack, x + slack)
}

/// The same on a range of integers, where the fraction is cut off.
pub(crate) fn integers_near(x: f64) -> (i64, i64) {
    let (low, high) = floats_near(x);
    (low as i64, high as i64)
}

/// The integers that a filter may call equal to its literal. Two integers are compared
/// exactly.
fn integers_equal_to(v: &Value) -> Option<(i64, i64)> {
    match v.as_i64() {
        Some(x) => Some((x, x)),
        None => v.as_f64().map(integers_near),
    }
}

fn prune_i64(
    source: &dyn BlockZoneSource,
    col: i32,
    op: &ComparisonOperator,
    value: &Value,
) -> PruneResult {
    match op {
        ComparisonOperator::Equals => match integers_equal_to(value) {
            Some((lo, hi)) => keep_if(source.range_overlaps_i64(col, lo, hi)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::GreaterThan | ComparisonOperator::GreaterThanOrEqual => {
            match integers_equal_to(value) {
                Some((lo, _)) => keep_if(source.range_overlaps_i64(col, lo, i64::MAX)),
                None => PruneResult::MayMatch,
            }
        }
        ComparisonOperator::LessThan | ComparisonOperator::LessThanOrEqual => {
            match integers_equal_to(value) {
                Some((_, hi)) => keep_if(source.range_overlaps_i64(col, i64::MIN, hi)),
                None => PruneResult::MayMatch,
            }
        }
        ComparisonOperator::Between => match integers_between(value) {
            Some((lo, hi)) => keep_if(source.range_overlaps_i64(col, lo, hi)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::In => match value.as_array() {
            // Keep if ANY listed value may be present; skip only if none can.
            Some(arr) => {
                let any = arr
                    .iter()
                    .filter_map(integers_equal_to)
                    .any(|(lo, hi)| source.range_overlaps_i64(col, lo, hi));
                let had_ints = arr.iter().any(|v| integers_equal_to(v).is_some());
                if had_ints {
                    keep_if(any)
                } else {
                    PruneResult::MayMatch
                }
            }
            None => PruneResult::MayMatch,
        },
        // NotEquals / NotIn / IsNull / IsNotNull / string ops: not prunable here.
        _ => PruneResult::MayMatch,
    }
}

fn prune_f64(
    source: &dyn BlockZoneSource,
    col: i32,
    op: &ComparisonOperator,
    value: &Value,
) -> PruneResult {
    match op {
        ComparisonOperator::Equals => match as_f64(value).map(floats_near) {
            Some((lo, hi)) => keep_if(source.range_overlaps_f64(col, lo, hi)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::GreaterThan | ComparisonOperator::GreaterThanOrEqual => {
            match as_f64(value) {
                Some(v) => keep_if(source.range_overlaps_f64(col, v, f64::INFINITY)),
                None => PruneResult::MayMatch,
            }
        }
        ComparisonOperator::LessThan | ComparisonOperator::LessThanOrEqual => match as_f64(value) {
            Some(v) => keep_if(source.range_overlaps_f64(col, f64::NEG_INFINITY, v)),
            None => PruneResult::MayMatch,
        },
        ComparisonOperator::Between => match between_bounds(value) {
            Some((lo, hi)) => keep_if(source.range_overlaps_f64(col, lo, hi)),
            None => PruneResult::MayMatch,
        },
        _ => PruneResult::MayMatch,
    }
}

fn prune_str(
    source: &dyn BlockZoneSource,
    col: i32,
    op: &ComparisonOperator,
    value: &Value,
) -> PruneResult {
    match op {
        // Only exact equality can use the string hash bounds + bloom filter.
        ComparisonOperator::Equals => match value.as_str() {
            Some(s) => keep_if(source.may_contain_str(col, s)),
            None => PruneResult::MayMatch,
        },
        _ => PruneResult::MayMatch,
    }
}

/// Extract `[lo, hi]` from a BETWEEN value (`[a, b]` array).
fn between_bounds(value: &Value) -> Option<(f64, f64)> {
    let arr = value.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let lo = as_f64(&arr[0])?;
    let hi = as_f64(&arr[1])?;
    Some((lo.min(hi), lo.max(hi)))
}

/// The same on a range of integers.
fn integers_between(value: &Value) -> Option<(i64, i64)> {
    let [a, b] = value.as_array()?.as_slice() else {
        return None;
    };
    let (a, b) = (integers_equal_to(a)?, integers_equal_to(b)?);
    Some((a.0.min(b.0), a.1.max(b.1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::{BlockCompression, BlockMode};
    use crate::record::col_id;
    use crate::writer::{PaxBlockWriter, ShredColumn};
    use proximadb_data_model::{ProximaType, ProximaValue};
    use proximadb_records::{ProximaRecord, ProximaTreeNode};
    use serde_json::json;

    fn rec(oid: &str, ts: i64) -> ProximaRecord {
        ProximaRecord {
            oid: oid.into(),
            tenant_id: "t".into(),
            created_at_ns: ts,
            updated_at_ns: ts,
            ..Default::default()
        }
    }

    // created_at is column CREATED_AT (i64); map "created_at" to it.
    fn field_map(field: &str) -> Option<i32> {
        match field {
            "created_at" => Some(col_id::CREATED_AT),
            "tenant_id" => Some(col_id::TENANT_ID),
            _ => None,
        }
    }

    fn block_with_ts(tss: &[i64]) -> Vec<u8> {
        let mut w = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "c", 0, 0);
        for (i, &ts) in tss.iter().enumerate() {
            w.add_record(&rec(&format!("r{i}"), ts)).unwrap();
        }
        w.flush().unwrap()
    }

    /// The time columns hold exact integers, which a float cannot.
    #[test]
    fn a_time_is_found_by_its_exact_value_and_by_a_rounded_one() {
        let time = 1_700_000_000_000_000_001_i64;
        let block = block_with_ts(&[time]);
        let reader = PaxBlockReader::open(&block).unwrap();
        for (operator, value, decision) in [
            (
                ComparisonOperator::Between,
                json!([time, time]),
                PruneResult::MayMatch,
            ),
            (
                ComparisonOperator::Between,
                json!([time as f64, time as f64]),
                PruneResult::MayMatch,
            ),
            (
                ComparisonOperator::LessThanOrEqual,
                json!(time as f64),
                PruneResult::MayMatch,
            ),
            (
                ComparisonOperator::Between,
                json!([time - 2, time - 1]),
                PruneResult::Skip,
            ),
            (
                ComparisonOperator::LessThanOrEqual,
                json!(time - 1),
                PruneResult::Skip,
            ),
        ] {
            let asked = format!("{operator:?} {value}");
            let filter = FilterExpression::Comparison {
                field: "created_at".into(),
                operator,
                value,
            };
            assert_eq!(
                evaluate_block(&reader, &filter, &field_map),
                decision,
                "{asked}"
            );
        }
    }

    #[test]
    fn prune_and_or_not_correctness() {
        // Block holds created_at in [1000, 2000].
        let block = block_with_ts(&[1000, 1500, 2000]);
        let reader = PaxBlockReader::open(&block).unwrap();

        // created_at > 5000 → provably empty → Skip.
        let gt = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::GreaterThan,
            value: json!(5000),
        };
        assert_eq!(evaluate_block(&reader, &gt, &field_map), PruneResult::Skip);

        // created_at > 1200 → overlaps → MayMatch.
        let gt2 = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::GreaterThan,
            value: json!(1200),
        };
        assert_eq!(
            evaluate_block(&reader, &gt2, &field_map),
            PruneResult::MayMatch
        );

        // AND(empty, overlap) → Skip (any conjunct prunes).
        let and = FilterExpression::And(vec![gt.clone(), gt2.clone()]);
        assert_eq!(evaluate_block(&reader, &and, &field_map), PruneResult::Skip);

        // OR(empty, overlap) → MayMatch (not all disjuncts prune).
        let or = FilterExpression::Or(vec![gt.clone(), gt2.clone()]);
        assert_eq!(
            evaluate_block(&reader, &or, &field_map),
            PruneResult::MayMatch
        );

        // OR(empty, empty) → Skip.
        let gt3 = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::LessThan,
            value: json!(500),
        };
        let or2 = FilterExpression::Or(vec![gt.clone(), gt3]);
        assert_eq!(evaluate_block(&reader, &or2, &field_map), PruneResult::Skip);

        // NOT(empty) → never prune.
        let not = FilterExpression::Not(Box::new(gt));
        assert_eq!(
            evaluate_block(&reader, &not, &field_map),
            PruneResult::MayMatch
        );

        // Unknown column → never prune.
        let unknown = FilterExpression::Comparison {
            field: "nope".into(),
            operator: ComparisonOperator::Equals,
            value: json!(1),
        };
        assert_eq!(
            evaluate_block(&reader, &unknown, &field_map),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn prune_never_false_negative() {
        // For a spread of blocks and equality predicates over created_at, any
        // value actually present must NEVER be pruned (no false negatives).
        let tss = [10i64, 20, 30, 40, 50];
        let block = block_with_ts(&tss);
        let reader = PaxBlockReader::open(&block).unwrap();
        for &present in &tss {
            let f = FilterExpression::Comparison {
                field: "created_at".into(),
                operator: ComparisonOperator::Equals,
                value: json!(present),
            };
            assert_eq!(
                evaluate_block(&reader, &f, &field_map),
                PruneResult::MayMatch,
                "present value {present} was wrongly pruned"
            );
        }
        // A value far outside the [10,50] zone is safely skipped.
        let out = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::Equals,
            value: json!(99999),
        };
        assert_eq!(evaluate_block(&reader, &out, &field_map), PruneResult::Skip);
    }

    #[test]
    fn row_group_subset_selection() {
        // > ROW_GROUP_SIZE rows with monotonically increasing created_at puts
        // low timestamps in rg0 and high timestamps in rg1.
        let rgs = crate::rowgroup::ROW_GROUP_SIZE;
        let n = (rgs + 1000) as usize; // two row groups
        let mut w = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "c", 0, 0);
        for i in 0..n {
            w.add_record(&rec(&format!("r{i}"), 1000 + i as i64))
                .unwrap();
        }
        let block = w.flush().unwrap();
        let reader = PaxBlockReader::open(&block).unwrap();
        assert_eq!(reader.row_groups().n_row_groups, 2);

        // rg1 covers rows [rgs .. n) → created_at >= 1000 + rgs.
        let hi_threshold = 1000 + rgs as i64 + 500;
        let f_high = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::GreaterThanOrEqual,
            value: json!(hi_threshold),
        };
        // Only rg1 can match.
        assert_eq!(evaluate_row_groups(&reader, &f_high, &field_map), vec![1]);

        // created_at < 2000 → only rg0 can match.
        let f_low = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::LessThan,
            value: json!(2000),
        };
        assert_eq!(evaluate_row_groups(&reader, &f_low, &field_map), vec![0]);

        // No predicate match anywhere → empty.
        let f_none = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::GreaterThan,
            value: json!(10_000_000),
        };
        assert!(evaluate_row_groups(&reader, &f_none, &field_map).is_empty());
    }

    #[test]
    fn prune_between_and_in() {
        let block = block_with_ts(&[1000, 1500, 2000]);
        let reader = PaxBlockReader::open(&block).unwrap();

        let between_out = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::Between,
            value: json!([3000, 4000]),
        };
        assert_eq!(
            evaluate_block(&reader, &between_out, &field_map),
            PruneResult::Skip
        );

        let between_in = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::Between,
            value: json!([1400, 1600]),
        };
        assert_eq!(
            evaluate_block(&reader, &between_in, &field_map),
            PruneResult::MayMatch
        );

        let in_out = FilterExpression::Comparison {
            field: "created_at".into(),
            operator: ComparisonOperator::In,
            value: json!([7000, 8000]),
        };
        assert_eq!(
            evaluate_block(&reader, &in_out, &field_map),
            PruneResult::Skip
        );
    }

    /// One block whose column `price`, declared as `declared`, holds `values`.
    fn block_with_prices(declared: ProximaType, values: &[ProximaValue]) -> Vec<u8> {
        let column = ShredColumn::typed("price", col_id::USER_BASE, declared);
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "c", 0, 0)
            .with_shred_columns(vec![column]);
        for (i, value) in values.iter().enumerate() {
            let mut record = rec(&format!("r{i}"), 1);
            let value = proximadb_records::ProximaTreeNode::Value(value.clone());
            record.props.insert("price".into(), value);
            writer.add_record(&record).unwrap();
        }
        writer.flush().unwrap()
    }

    /// An integer column is written, and read back from its stripe, whatever integers it
    /// holds. Only the smallest of all is left out: it stands for NULL there.
    #[test]
    fn an_integer_column_is_written_whatever_integers_it_holds() {
        let columns: [Vec<i64>; 6] = [
            vec![-3, 0, -9],
            vec![5, -3, 7],
            vec![-86_400, 3_600, -7_200],
            vec![i64::MIN + 1, 0, i64::MAX],
            (0..200).map(|i| (i * 37) % 61 - 20).collect(),
            (0..200).map(|i| (i * 737) % 2001 - 1000).collect(),
        ];
        for column in columns {
            let values: Vec<_> = column.iter().map(|x| ProximaValue::Int64(*x)).collect();
            let block = block_with_prices(ProximaType::Int64, &values);
            let reader = PaxBlockReader::open(&block).unwrap();
            let stored = reader.decode_i64_stripe(col_id::USER_BASE);
            let expected: Vec<_> = column.into_iter().map(Some).collect();
            assert_eq!(stored, Some(expected));
        }
    }

    /// Text and booleans have a place in the order of a filter, but none in a range
    /// of numbers: a block that holds one is never skipped. NULL has no place at all,
    /// and NaN satisfies no range.
    #[test]
    fn a_range_is_written_only_for_numbers() {
        use ProximaValue as V;
        let by_price = |field: &str| (field == "price").then_some(col_id::USER_BASE);
        let above = |bound: f64| FilterExpression::Comparison {
            field: "price".into(),
            operator: ComparisonOperator::GreaterThan,
            value: json!(bound),
        };
        let (one, half) = (V::Int64(1), V::Float64(0.5));
        for (declared, other, expected) in [
            (
                ProximaType::Float64,
                V::String("abc".into()),
                PruneResult::MayMatch,
            ),
            (
                ProximaType::Int64,
                V::String("abc".into()),
                PruneResult::MayMatch,
            ),
            (ProximaType::Int64, V::Boolean(true), PruneResult::MayMatch),
            (ProximaType::Float64, V::Null, PruneResult::Skip),
            (ProximaType::Int64, V::Null, PruneResult::Skip),
            (
                ProximaType::Float64,
                V::Float64(f64::NAN),
                PruneResult::Skip,
            ),
            (
                ProximaType::Float64,
                V::Float64(f64::INFINITY),
                PruneResult::MayMatch,
            ),
            (
                ProximaType::Int64,
                V::Float64(f64::INFINITY),
                PruneResult::MayMatch,
            ),
        ] {
            let block = block_with_prices(
                declared.clone(),
                &[one.clone(), other.clone(), half.clone()],
            );
            let reader = PaxBlockReader::open(&block).unwrap();
            assert_eq!(
                evaluate_block(&reader, &above(50.0), &by_price),
                expected,
                "{declared:?} with {other:?}"
            );
        }
        // Not one value that the column can hold.
        let block = block_with_prices(ProximaType::Float64, &[V::String("abc".into())]);
        let reader = PaxBlockReader::open(&block).unwrap();
        assert_eq!(
            evaluate_block(&reader, &above(50.0), &by_price),
            PruneResult::MayMatch
        );
    }

    /// A filter on a field of the record's own is decided only by the statistic of the
    /// record's own column. A property column of the same name cannot decide it: a row without
    /// the property is answered by its record id or its tenant, which that column never saw
    /// (TD-FILT-ID-1).
    #[test]
    fn a_field_of_the_record_is_decided_by_its_own_column_only() {
        let oid_column = 100;
        let dept_column = 101;
        let mut writer = PaxBlockWriter::new(BlockMode::Pax, BlockCompression::None, "c", 0, 0)
            .with_shred_columns(vec![
                ShredColumn::typed("oid", oid_column, ProximaType::String),
                ShredColumn::typed("dept", dept_column, ProximaType::String),
            ]);
        let text = |value: &str| ProximaTreeNode::Value(ProximaValue::String(value.into()));
        let mut with_property = rec("eng1", 1);
        with_property.props.insert("dept".into(), text("eng"));
        with_property.props.insert("oid".into(), text("other"));
        writer.add_record(&with_property).unwrap();
        // This row has no property `oid`: a filter on `oid` reads its record id, `eng2`.
        let mut without_property = rec("eng2", 2);
        without_property.props.insert("dept".into(), text("eng"));
        writer.add_record(&without_property).unwrap();
        let block = writer.flush().unwrap();
        let reader = PaxBlockReader::open(&block).unwrap();

        let by_name = |field: &str| match field {
            "oid" => Some(oid_column),
            "dept" => Some(dept_column),
            "tenant_id" => Some(col_id::TENANT_ID),
            "owner" => Some(col_id::TENANT_ID),
            _ => None,
        };
        let eq = |field: &str, value: &str| FilterExpression::Comparison {
            field: field.into(),
            operator: ComparisonOperator::Equals,
            value: json!(value),
        };
        // The property column `oid` holds `other` only: it would skip the block for `eng2`.
        assert_eq!(
            evaluate_block(&reader, &eq("oid", "eng2"), &by_name),
            PruneResult::MayMatch
        );
        assert_eq!(
            evaluate_block(&reader, &eq("id", "eng2"), &by_name),
            PruneResult::MayMatch
        );
        assert!(!evaluate_row_groups(&reader, &eq("oid", "eng2"), &by_name).is_empty());
        // An ordinary property column prunes as before.
        assert_eq!(
            evaluate_block(&reader, &eq("dept", "hr"), &by_name),
            PruneResult::Skip
        );
        assert_eq!(
            evaluate_block(&reader, &eq("dept", "eng"), &by_name),
            PruneResult::MayMatch
        );
        // Resolved to the record's own column, the comparison is decided by that column, as
        // under any other name for it. The caller's map says so only where the filter reads
        // the record's own column for the name (`undecidable`).
        for value in ["t", "other"] {
            assert_eq!(
                evaluate_block(&reader, &eq("tenant_id", value), &by_name),
                evaluate_block(&reader, &eq("owner", value), &by_name),
                "tenant_id = {value}"
            );
        }
    }

    /// The record type names the fields; a comparison on one of them is kept, never decided
    /// on a property column of the same name. A name the record type gains without a column
    /// here is kept too, and this test says so.
    #[test]
    fn each_field_of_the_record_has_a_column_here() {
        assert_eq!(own_column("dept"), None);
        let unknown = |_: &str| None;
        for field in ProximaRecord::IDENTITY_FIELDS {
            assert!(own_column(field).is_some(), "`{field}` has no column here");
            assert!(
                undecidable(field, &unknown),
                "`{field}`, resolved to nothing"
            );
        }
        assert!(!undecidable("dept", &unknown));
    }
}
