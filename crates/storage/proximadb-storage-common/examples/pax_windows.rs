// SPDX-License-Identifier: Apache-2.0
//! SIFT window experiment. A real PAX SQ8 region generates a shortlist,
//! and an uncompressed f32 stripe supplies final scores. This isolates the
//! range planner from SST, network latency, the catalog and the result cache.
use anyhow::{Result, ensure};
use futures::{StreamExt, TryStreamExt, stream};
use object_store::{ObjectStoreExt, memory::InMemory, path::Path};
use proximadb_block_format::coalesced_sq8::{Sq8Region, encode_region};
use proximadb_storage_filesystem_types::{
    RangeCoalescePolicy, read_ranges_plan::coalesce_ranges_budgeted,
};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{BufReader, Read},
    ops::Range,
    time::Instant,
};

const DIM: usize = 128;
const ROW: usize = DIM * 4;
const N: usize = 100_000;
const QUERIES: usize = 32;

fn load(path: &str, count: usize) -> Result<Vec<Vec<f32>>> {
    let mut reader = BufReader::new(File::open(path)?);
    (0..count)
        .map(|_| {
            let mut data = [0; ROW + 4];
            reader.read_exact(&mut data)?;
            ensure!(
                data[..4] == (DIM as u32).to_le_bytes(),
                "expected SIFT fvecs"
            );
            Ok(decode(&data[4..]))
        })
        .collect()
}

fn decode(row: &[u8]) -> Vec<f32> {
    row.as_chunks::<4>()
        .0
        .iter()
        .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
        .collect()
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn top(mut scores: Vec<(f32, usize)>, count: usize) -> Vec<usize> {
    let cmp = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    scores.select_nth_unstable_by(count, cmp);
    scores.truncate(count);
    scores.sort_unstable_by(cmp);
    scores.into_iter().map(|(_, id)| id).collect()
}

async fn measure(
    store: &InMemory,
    key: &Path,
    query: &[f32],
    ranges: &[Range<u64>],
    budget: u64,
    parallel: bool,
) -> Result<(Vec<usize>, usize, u64)> {
    let plan = coalesce_ranges_budgeted(
        ranges,
        Some(RangeCoalescePolicy {
            max_gap_bytes: 64 * 1024,
            max_merged_bytes: 1024 * 1024,
        }),
        budget,
    )?;
    let bytes = plan.physical_bytes();
    let buffers: Vec<_> = stream::iter(plan.physical.iter().cloned())
        .map(|r| store.get_range(key, r))
        .buffered(4)
        .try_collect()
        .await?;
    ensure!(buffers.iter().map(|b| b.len() as u64).sum::<u64>() == bytes);
    let score_chunk = |n: usize| {
        let slice = &plan.mapping[n];
        let index = slice.physical.expect("nonempty extent");
        let raw = &buffers[index][slice.offset..slice.offset + slice.len];
        raw.as_chunks::<ROW>()
            .0
            .iter()
            .enumerate()
            .map(move |(j, row)| {
                let distance = row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(query)
                    .map(|(p, q)| {
                        let x = f32::from_le_bytes([p[0], p[1], p[2], p[3]]) - q;
                        x * x
                    })
                    .sum();
                (distance, ranges[n].start as usize / ROW + j)
            })
    };
    let scores = if parallel && bytes >= 8 * 1024 * 1024 {
        (0..ranges.len())
            .into_par_iter()
            .flat_map_iter(score_chunk)
            .collect()
    } else {
        (0..ranges.len()).flat_map(score_chunk).collect()
    };
    Ok((top(scores, 10), buffers.len(), bytes))
}

fn main() -> Result<()> {
    let root = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("supply SIFT directory"))?;
    let base = load(&format!("{root}/sift_base.fvecs"), N)?;
    let queries = load(&format!("{root}/sift_query.fvecs"), QUERIES)?;
    let raw: Vec<_> = base
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let store = InMemory::new();
    let key = Path::from("experiment/f32");
    futures::executor::block_on(store.put(&key, raw.into()))?;
    let refs: Vec<_> = base.iter().map(|r| Some(r.as_slice())).collect();
    let (encoded, _) = encode_region(&refs, DIM as u32)?;
    let sq = Sq8Region::from_bytes(&encoded)?;
    // A periodic selective predicate. Each group drops eight rows. Their
    // bytes may be fetched, but none may enter the distance calculation.
    let groups: Vec<_> = (0..N)
        .step_by(256)
        .map(|id| (id * ROW) as u64..((id + 248).min(N) * ROW) as u64)
        .collect();
    println!("query,route,policy,gets,bytes,fetch_decode_us,hits_at_10");
    for (qid, q) in queries.iter().enumerate() {
        let exact: Vec<_> = base
            .iter()
            .enumerate()
            .map(|(id, r)| (l2(q, r), id))
            .collect();
        let full = top(exact.clone(), 10);
        let filtered = top(
            exact.into_iter().filter(|(_, id)| id % 256 < 248).collect(),
            10,
        );
        // Experimental lossy first pass drops the final 16 dimensions. This
        // is deliberately independent of the production RaBitQ cascade.
        let shortlist = top(
            (0..N)
                .map(|id| {
                    let row = sq.decode_row(id).expect("all vectors present");
                    (l2(&row[..112], q), id)
                })
                .collect(),
            128,
        );
        let rerank: Vec<_> = shortlist
            .into_iter()
            .map(|id| (id * ROW) as u64..((id + 1) * ROW) as u64)
            .collect();
        for (route, ranges, truth) in [("exact", &groups, &filtered), ("ann", &rerank, &full)] {
            let mut reference = None;
            let budget = ranges.iter().map(|r| r.end - r.start).sum::<u64>() / 4;
            let mut policies = [
                ("cpu_threshold", budget),
                ("tight", budget / 16),
                ("adjacent", 0),
                (
                    "budget",
                    ranges.iter().map(|r| r.end - r.start).sum::<u64>() / 4,
                ),
                ("fixed", u64::MAX),
            ];
            policies.rotate_left(qid % 5);
            for (policy, limit) in policies {
                let start = Instant::now();
                let (ids, gets, bytes) = futures::executor::block_on(measure(
                    &store,
                    &key,
                    q,
                    ranges,
                    limit,
                    policy == "cpu_threshold",
                ))?;
                let us = start.elapsed().as_micros();
                ensure!(
                    &ids == reference.get_or_insert_with(|| ids.clone()),
                    "range plan changed ranking"
                );
                let hits = ids.iter().filter(|id| truth.contains(id)).count();
                ensure!(route != "exact" || hits == 10);
                println!("{qid},{route},{policy},{gets},{bytes},{us},{hits}");
            }
        }
    }
    Ok(())
}
