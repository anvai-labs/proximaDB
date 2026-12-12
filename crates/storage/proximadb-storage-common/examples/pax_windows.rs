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

#[path = "pax_windows/refine.rs"]
mod refine;

const DIM: usize = 128;
const ROW: usize = DIM * 4;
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

fn top(scores: Vec<(f32, usize)>, count: usize) -> Vec<usize> {
    best(scores, count).into_iter().map(|(_, id)| id).collect()
}

fn best(mut scores: Vec<(f32, usize)>, count: usize) -> Vec<(f32, usize)> {
    let cmp = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    if scores.len() > count {
        scores.select_nth_unstable_by(count, cmp);
    }
    scores.truncate(count);
    scores.sort_unstable_by(cmp);
    scores
}

async fn measure(
    store: &InMemory,
    key: &Path,
    query: &[f32],
    ranges: &[Range<u64>],
    budget: u64,
    parallel: bool,
    ready: Vec<(f32, usize)>,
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
    let mut scores: Vec<_> = if parallel && bytes >= 8 * 1024 * 1024 {
        (0..ranges.len())
            .into_par_iter()
            .flat_map_iter(score_chunk)
            .collect()
    } else {
        (0..ranges.len()).flat_map(score_chunk).collect()
    };
    scores.extend(ready);
    Ok((top(scores, 10), buffers.len(), bytes))
}

fn main() -> Result<()> {
    let root = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("supply SIFT directory"))?;
    let million = std::env::args().any(|arg| arg == "--million");
    let replay = std::env::args().any(|arg| arg == "--cloud-fixture");
    ensure!(
        !replay
            || !std::env::args().any(|arg| matches!(
                arg.as_str(),
                "--million" | "--workloads" | "--growth-sweep" | "--rotate"
            )),
        "use --cloud-fixture alone for the 100k SIFT replay"
    );
    let rows = if million { 1_000_000 } else { 100_000 };
    let mut base = load(&format!("{root}/sift_base.fvecs"), rows)?;
    let mut queries = load(&format!("{root}/sift_query.fvecs"), QUERIES)?;
    let workloads = std::env::args().any(|arg| arg == "--workloads");
    let sweep = std::env::args().any(|arg| arg == "--growth-sweep");
    ensure!(!(sweep && workloads), "choose one experiment per run");
    // A distance-preserving change of basis stresses the residual model.
    // Original SIFT components are integers and can be unusually easy for SQ8.
    if std::env::args().any(|arg| arg == "--rotate") {
        for row in base.iter_mut().chain(&mut queries) {
            let mut stride = 1;
            while stride < DIM {
                for chunk in row.chunks_exact_mut(2 * stride) {
                    let (a, b) = chunk.split_at_mut(stride);
                    for (x, y) in a.iter_mut().zip(b) {
                        (*x, *y) = (*x + *y, *x - *y);
                    }
                }
                stride *= 2;
            }
            for x in row {
                *x /= (DIM as f32).sqrt();
            }
        }
    }
    let raw: Vec<_> = base
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let store = InMemory::new();
    if replay {
        std::fs::create_dir_all("target/pax-cloud")?;
        std::fs::write("target/pax-cloud/vectors.f32", &raw)?;
    }
    let key = Path::from("experiment/f32");
    futures::executor::block_on(store.put(&key, raw.into()))?;
    let refs: Vec<_> = base.iter().map(|r| Some(r.as_slice())).collect();
    let (encoded, _) = encode_region(&refs, DIM as u32)?;
    let sq = Sq8Region::from_bytes(&encoded)?;
    let residuals: Vec<_> = if workloads {
        base.iter()
            .enumerate()
            .map(|(id, row)| refine::radius(row, &sq.decode_row(id).expect("present")))
            .collect()
    } else {
        Vec::new()
    };
    let extra: Vec<refine::Residual<DIM>> = if workloads {
        base.iter()
            .enumerate()
            .map(|(id, row)| {
                let approx = sq.decode_row(id).expect("present");
                refine::Residual::encode(
                    row.as_slice().try_into().unwrap(),
                    approx.as_slice().try_into().unwrap(),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    // One contiguous resident f32 cache for the warm upper bound.
    let resident: Vec<_> = if workloads {
        base.iter().flatten().copied().collect()
    } else {
        Vec::new()
    };
    // A periodic selective predicate. Each group drops eight rows. Their
    // bytes may be fetched, but none may enter the distance calculation.
    let groups: Vec<_> = (0..rows)
        .step_by(256)
        .map(|id| (id * ROW) as u64..((id + 248).min(rows) * ROW) as u64)
        .collect();
    let suffix = if workloads && million {
        ",shortlist_us,fused_us,shortlist_changes,tiled_us,workers"
    } else if workloads {
        ",shortlist_us,fused_us,shortlist_changes"
    } else {
        ""
    };
    if !replay {
        println!("query,route,policy,gets,bytes,fetch_decode_us,hits_at_10{suffix}");
    }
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
        let shortlist_start = Instant::now();
        let shortlist = top(
            (0..rows)
                .map(|id| {
                    let row = sq.decode_row(id).expect("all vectors present");
                    (l2(&row[..112], q), id)
                })
                .collect(),
            128,
        );
        let shortlist_us = shortlist_start.elapsed().as_micros();
        if replay {
            println!(
                "{}",
                shortlist
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
            continue;
        }
        if workloads {
            let score = |id| {
                let codes = sq.row_codes(id).expect("present");
                let d = proximadb_codec::functions::sq8::l2_squared(
                    &codes[..112],
                    &q[..112],
                    &sq.header.params,
                )
                .expect("width");
                (d, id)
            };
            let serial = || {
                let start = Instant::now();
                let ids = top((0..rows).map(score).collect(), 128);
                (ids, start.elapsed().as_micros())
            };
            // A global top-128 row must be in its tile's top 128 under
            // the same total order. Bound each worker's score scratch.
            let tiled = || {
                let start = Instant::now();
                let retained = (0..rows)
                    .into_par_iter()
                    .chunks(8192)
                    .flat_map_iter(|tile| best(tile.into_iter().map(score).collect(), 128))
                    .collect();
                let ids = top(retained, 128);
                (ids, start.elapsed().as_micros())
            };
            let ((fused, fused_us), tile) = if million && qid % 2 == 0 {
                let first = tiled();
                (serial(), Some(first))
            } else {
                (serial(), million.then(tiled))
            };
            let extra_columns = if let Some((parallel, us)) = tile {
                ensure!(parallel == fused, "tiled shortlist order drift");
                format!(",{us},{}", rayon::current_num_threads())
            } else {
                String::new()
            };
            let changes = fused.iter().filter(|id| !shortlist.contains(id)).count();
            let shortlist = fused;
            let expected = top(
                shortlist.iter().map(|&id| (l2(&base[id], q), id)).collect(),
                10,
            );
            let mut cases = [
                "full",
                "scores",
                "ids",
                "fine_scores",
                "fine_ids",
                "resident",
            ];
            cases.rotate_left(qid % 6);
            for case in cases {
                let start = Instant::now();
                if case == "resident" {
                    let ranking = top(
                        shortlist
                            .iter()
                            .map(|&id| {
                                let row = &resident[id * DIM..(id + 1) * DIM];
                                (l2(row, q), id)
                            })
                            .collect(),
                        10,
                    );
                    let us = start.elapsed().as_micros();
                    ensure!(ranking == expected, "resident ranking drift");
                    let hits = ranking.iter().filter(|id| full.contains(id)).count();
                    println!(
                        "{qid},ann,{case},0,0,{us},{hits},{shortlist_us},{fused_us},{changes}{extra_columns}"
                    );
                    continue;
                }
                let (ids, ready) = if case == "full" {
                    (shortlist.clone(), vec![])
                } else {
                    let intervals: Vec<_> = shortlist
                        .iter()
                        .map(|&id| {
                            let mut decoded = sq.decode_row(id).expect("present");
                            let error = if case.starts_with("fine_") {
                                extra[id].apply(decoded.as_mut_slice().try_into().unwrap());
                                extra[id].error
                            } else {
                                residuals[id]
                            };
                            let (lo, hi) = refine::bounds(&decoded, q, error);
                            (lo, hi, id)
                        })
                        .collect();
                    refine::select(&intervals, 10, case.ends_with("ids"))
                };
                let ranges: Vec<_> = ids
                    .into_iter()
                    .map(|id| (id * ROW) as u64..((id + 1) * ROW) as u64)
                    .collect();
                let (ranking, gets, bytes) = futures::executor::block_on(measure(
                    &store,
                    &key,
                    q,
                    &ranges,
                    (ranges.len() * ROW / 4) as u64,
                    false,
                    ready,
                ))?;
                let us = start.elapsed().as_micros();
                let hits = ranking.iter().filter(|id| full.contains(id)).count();
                ensure!(ranking == expected, "bounds changed ordered results");
                println!(
                    "{qid},ann,{case},{gets},{bytes},{us},{hits},{shortlist_us},{fused_us},{changes}{extra_columns}"
                );
            }
            continue;
        }
        let rerank: Vec<_> = shortlist
            .into_iter()
            .map(|id| (id * ROW) as u64..((id + 1) * ROW) as u64)
            .collect();
        for (route, ranges, truth) in [("exact", &groups, &filtered), ("ann", &rerank, &full)] {
            let mut reference = None;
            let budget = ranges.iter().map(|r| r.end - r.start).sum::<u64>() / 4;
            let mut policies = if sweep {
                // Fixed extra bytes per wave. Zero and uncapped bound the
                // achievable request counts under the existing gap/span policy.
                (0..=10)
                    .rev()
                    .map(|shift| ("growth", 1024_u64 << shift))
                    .chain([("growth", 0), ("fixed", u64::MAX)])
                    .collect::<Vec<_>>()
            } else {
                vec![
                    ("cpu_threshold", budget),
                    ("tight", budget / 16),
                    ("adjacent", 0),
                    ("budget", budget),
                    ("fixed", u64::MAX),
                ]
            };
            let arms = policies.len();
            policies.rotate_left(qid % arms);
            for (policy, limit) in policies {
                let start = Instant::now();
                let (ids, gets, bytes) = futures::executor::block_on(measure(
                    &store,
                    &key,
                    q,
                    ranges,
                    limit,
                    policy == "cpu_threshold",
                    Vec::new(),
                ))?;
                let us = start.elapsed().as_micros();
                ensure!(
                    &ids == reference.get_or_insert_with(|| ids.clone()),
                    "range plan changed ranking"
                );
                let hits = ids.iter().filter(|id| truth.contains(id)).count();
                ensure!(route != "exact" || ids == *truth, "exact order drift");
                if sweep {
                    println!("{qid},{route},{limit},{gets},{bytes},{us},{hits}");
                } else {
                    println!("{qid},{route},{policy},{gets},{bytes},{us},{hits}");
                }
            }
        }
    }
    Ok(())
}
