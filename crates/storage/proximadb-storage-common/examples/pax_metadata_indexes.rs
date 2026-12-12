// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Measure metadata lookup paths and page pruning independently of vector ranking.
use anyhow::{Result, ensure};
use proximadb_data_model::ProximaValue;
use proximadb_filter_expression::{ComparisonOperator, FilterExpression};
use proximadb_records::ProximaTreeNode;
use proximadb_storage_common::block_prune_stats::{
    BlockPruneStatsBuilder, BlockPruneStatsTable, PruneColumn,
};
use proximadb_storage_common::centroid_directory::MAX_KEY_PRUNE_STATS_BYTES;
use std::{
    collections::{BTreeMap, HashMap},
    hint::black_box,
    time::Instant,
};

type Row = (u32, u64);
fn point(rows: &[Row], key: u32) -> Option<u64> {
    rows.binary_search_by_key(&key, |r| r.0)
        .ok()
        .map(|i| rows[i].1)
}
fn window(rows: &[Row], lo: u32, hi: u32) -> u64 {
    let start = rows.partition_point(|r| r.0 < lo);
    rows[start..]
        .iter()
        .take_while(|r| r.0 < hi)
        .map(|r| r.1)
        .sum()
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn lookups() -> Result<()> {
    let rows: Vec<Row> = (0..65536).map(|i| (3 * i + 1, (i as u64) << 17)).collect();
    let tree: BTreeMap<_, _> = rows.iter().copied().collect();
    let hash: HashMap<_, _> = rows.iter().copied().collect();
    let mut dense = vec![u64::MAX; 3 * rows.len()];
    for &(k, offset) in &rows {
        dense[k as usize] = offset;
    }
    let keys: Vec<u32> = (0..262144u64)
        .map(|i| ((mix(i) % 65536) * 3 + 1 + i % 2) as u32)
        .collect();
    let mut arms = [
        "dense",
        "hash",
        "binary",
        "btree",
        "binary_range",
        "btree_range",
    ];
    println!("trial,method,queries,ns_per_lookup");
    let mut expected = [None; 2];
    for trial in 0..=6 {
        for method in arms {
            let range = method.ends_with("_range");
            let measure = |get: &dyn Fn(u32) -> u64| {
                let now = Instant::now();
                let sum = keys
                    .iter()
                    .map(|&k| get(black_box(k)))
                    .fold(0u64, u64::wrapping_add);
                (
                    black_box(sum),
                    now.elapsed().as_nanos() as f64 / keys.len() as f64,
                )
            };
            let (sum, nanos) = match method {
                "dense" => measure(&|k| dense[k as usize]),
                "hash" => measure(&|k| hash.get(&k).copied().unwrap_or(u64::MAX)),
                "binary" => measure(&|k| point(&rows, k).unwrap_or(u64::MAX)),
                "btree" => measure(&|k| tree.get(&k).copied().unwrap_or(u64::MAX)),
                "binary_range" => measure(&|k| window(&rows, k, k + 192)),
                _ => measure(&|k| tree.range(k..k + 192).map(|(_, v)| *v).sum()),
            };
            ensure!(*expected[usize::from(range)].get_or_insert(sum) == sum);
            if trial > 0 {
                println!("{trial},{method},{},{nanos:.2}", keys.len());
            }
        }
        arms.rotate_left(1);
    }
    Ok(())
}

fn tag(key: usize) -> String {
    format!("k{key:05}")
}

fn build(
    blocks: usize,
    count: usize,
    universe: usize,
) -> Result<(BlockPruneStatsTable, Vec<Vec<bool>>)> {
    let mut builder = BlockPruneStatsBuilder::new(vec![PruneColumn {
        name: "tag".to_string(),
        column_id: 1,
    }])
    .unwrap();
    ensure!(count <= 256 && count <= universe && count > 0);
    let mut present = vec![vec![false; universe]; blocks];
    for (b, mask) in present.iter_mut().enumerate() {
        let mut keys: Vec<_> = (0..universe).collect();
        keys.sort_unstable_by_key(|&key| mix((b * universe + key) as u64));
        for i in 0..256 {
            let k = keys[i % count];
            mask[k] = true;
            let prop = ProximaTreeNode::Value(ProximaValue::String(tag(k)));
            builder.push_row(&[("tag".to_owned(), prop)].into_iter().collect());
        }
        builder.cut_block(256);
    }
    let encoded = builder.finish().unwrap().to_bytes()?;
    Ok((BlockPruneStatsTable::parse(&encoded)?, present))
}

// Rebuild from all keys. Never truncate membership to meet a byte cap.
fn with_budget(
    table: &BlockPruneStatsTable,
    present: &[Vec<bool>],
    bytes: usize,
) -> Result<BlockPruneStatsTable> {
    let mut capped = table.clone();
    for (page, keys) in capped.blocks.iter_mut().zip(present) {
        if page[0].distinct.is_none() && page[0].bloom.as_ref().is_none_or(|b| b.len() > bytes) {
            let mut bloom = vec![0; bytes];
            for (i, &member) in keys.iter().enumerate() {
                if member {
                    let h = proximadb_block_format::header::fnv1a_hash(&tag(i));
                    proximadb_block_format::bloom_insert_hash(&mut bloom, h);
                }
            }
            page[0].bloom = Some(bloom);
        }
    }
    BlockPruneStatsTable::parse(&capped.to_bytes()?)
}

// Model the SegmentFilterFacts::from_footer size gate for one segment.
fn directory_kept(size: usize, kept: usize, all: usize) -> usize {
    if size <= MAX_KEY_PRUNE_STATS_BYTES {
        kept
    } else {
        all
    }
}

fn audit(blocks: usize, count: usize, universe: usize) -> Result<()> {
    let (table, present) = build(blocks, count, universe)?;
    let mut ranges = table.clone();
    for block in &mut ranges.blocks {
        block[0].bloom = None;
        block[0].distinct = None;
    }
    let mut kept = 0;
    let capped = with_budget(&table, &present, 160)?;
    let compact = with_budget(&table, &present, 128)?;
    let mut compact_kept = 0;
    let mut capped_kept = 0;
    let mut zone = 0;
    let mut hits = 0;
    for key in 0..universe {
        let filter = FilterExpression::Comparison {
            field: "tag".to_owned(),
            operator: ComparisonOperator::Equals,
            value: tag(key).into(),
        };
        for (b, mask) in present.iter().enumerate() {
            let maybe = table.block_may_match(b, &filter);
            let inside = ranges.block_may_match(b, &filter);
            let may_capped = capped.block_may_match(b, &filter);
            let may_compact = compact.block_may_match(b, &filter);
            compact_kept += usize::from(may_compact);
            ensure!(
                !mask[key] || (maybe && inside && may_capped && may_compact),
                "lost {key} in {b}"
            );
            capped_kept += usize::from(may_capped);
            hits += usize::from(mask[key]);
            zone += usize::from(inside);
            kept += usize::from(maybe);
        }
    }
    ensure!(hits == count * blocks);
    // Exact secondary structures, incremental bytes assuming shared dense term IDs.
    let bitsets = universe * blocks.div_ceil(8);
    let postings = (universe + 1) * 4 + hits * 2;
    let size = table.to_bytes()?.len();
    let large = capped.to_bytes()?.len();
    let small = compact.to_bytes()?.len();
    let all = blocks * universe;
    ensure!(small <= MAX_KEY_PRUNE_STATS_BYTES);
    println!(
        "{blocks},{universe},{count},{hits},{zone},{kept},{},{size},{bitsets},{postings},{capped_kept},{large},{compact_kept},{small},{},{},{}",
        ranges.to_bytes()?.len(),
        directory_kept(size, kept, all),
        directory_kept(large, capped_kept, all),
        directory_kept(small, compact_kept, all)
    );
    Ok(())
}

fn main() -> Result<()> {
    if std::env::args().any(|s| s == "--lookup") {
        return lookups();
    }
    println!(
        "pages,terms,per_page,matching,zone_kept,stats_kept,zone_bytes,stats_bytes,bitmap_extra,postings_extra,capped_kept,capped_bytes,compact_kept,compact_bytes,pxcd_current,pxcd_160,pxcd_128"
    );
    for count in [4, 32, 128, 129, 256] {
        audit(391, count, 4096)?;
    }
    audit(391, 92, 100)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_key_is_not_a_neighbor() {
        let rows = vec![(1, 13), (4, 27)];
        assert_eq!(point(&rows, 2), None);
        assert_eq!(point(&rows, 4), Some(27));
        assert_eq!(window(&rows, 1, 4), 13);
        assert_eq!(window(&rows, 2, 3), 0);
    }

    #[test]
    fn directory_falls_back_at_the_table_limit() {
        assert_eq!(directory_kept(MAX_KEY_PRUNE_STATS_BYTES, 1, 10), 1);
        assert_eq!(directory_kept(MAX_KEY_PRUNE_STATS_BYTES + 1, 1, 10), 10);
    }
    #[test]
    fn dropped_bloom_cannot_lose_a_match() -> Result<()> {
        for count in [4, 32, 128, 129, 256] {
            let (table, _) = build(3, count, 512)?;
            for block in &table.blocks {
                let col = &block[0];
                assert_eq!(col.distinct.is_some(), count == 4);
                assert_eq!(col.bloom.is_some(), count == 32 || count == 128);
            }
            audit(3, count, 512)?;
        }
        Ok(())
    }
}
