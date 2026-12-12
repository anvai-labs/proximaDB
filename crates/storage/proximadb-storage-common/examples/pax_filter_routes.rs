// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! In-memory filtering experiments and dimension-matched CPU controls.
use anyhow::{Result, ensure};
use proximadb_block_format::{
    RankMetric,
    coalesced_rabitq::{self, RaBitQRegion},
    coalesced_sq8::{self, Sq8Region},
    row_allow::RowAllow,
};
use proximadb_codec::functions::sq8::{Sq8Params, l2_squared};
use proximadb_storage_filesystem_types::{
    RangeCoalescePolicy, read_ranges_plan::coalesce_ranges_budgeted,
};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{BufReader, Read},
    time::Instant,
};

#[path = "pax_windows/refine.rs"]
mod refine;

fn l2(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum()
}

fn rotate(v: &mut [f32; D]) {
    let mut stride = 1;
    while stride < D {
        for tile in v.chunks_exact_mut(2 * stride) {
            let (a, b) = tile.split_at_mut(stride);
            for (x, y) in a.iter_mut().zip(b) {
                (*x, *y) = (*x + *y, *x - *y);
            }
        }
        stride *= 2;
    }
    for x in v {
        *x /= (D as f32).sqrt();
    }
}

const D: usize = 128;
const N: usize = 100_000;
const K: usize = 10;
const BLOCK: usize = 256;

fn best(mut v: Vec<(f32, usize)>, k: usize) -> Vec<(f32, usize)> {
    let cmp = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    if v.len() > k {
        v.select_nth_unstable_by(k, cmp);
        v.truncate(k);
    }
    v.sort_unstable_by(cmp);
    v
}

fn top(v: Vec<(f32, usize)>, k: usize) -> Vec<usize> {
    best(v, k).into_iter().map(|(_, id)| id).collect()
}

// Model reading an f32 projection from a dense stripe or row-interleaved payload.
fn geometry(ids: &[usize], stride: usize) -> Result<(usize, u64)> {
    let ranges: Vec<_> = ids
        .iter()
        .map(|id| {
            let start = (id * stride) as u64;
            start..start + 512
        })
        .collect();
    let policy = RangeCoalescePolicy {
        max_gap_bytes: 65536,
        max_merged_bytes: 1048576,
    };
    let plan = coalesce_ranges_budgeted(&ranges, Some(policy), ids.len() as u64 * 128)?;
    Ok((plan.physical.len(), plan.physical_bytes()))
}

fn post(all: &[usize], eligible: &[usize], pool: usize) -> Vec<usize> {
    all.iter()
        .take(pool)
        .copied()
        .filter(|id| eligible.binary_search(id).is_ok())
        .take(K)
        .collect()
}

fn load(file: &str, n: usize) -> Result<Vec<[f32; D]>> {
    let mut f = BufReader::new(File::open(file)?);
    (0..n)
        .map(|_| {
            let mut header = [0; 4];
            f.read_exact(&mut header)?;
            ensure!(u32::from_le_bytes(header) == D as u32);
            let mut bytes = [0; D * 4];
            f.read_exact(&mut bytes)?;
            let (words, _) = bytes.as_chunks::<4>();
            Ok(std::array::from_fn(|i| f32::from_le_bytes(words[i])))
        })
        .collect()
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn calibration() -> Result<()> {
    // Deterministic, already-encoded bytes. No network, routing, ACLs or fetch.
    const DIM: usize = 1024;
    let params = Sq8Params {
        vmin: 0.,
        vmax: 1.,
        scale: 1. / 255.,
        offset: 0.,
    };
    let mut codes = vec![0u8; 10_000_000 * DIM];
    codes
        .par_chunks_exact_mut(8)
        .enumerate()
        .for_each(|(i, c)| c.copy_from_slice(&mix(i as u64).to_le_bytes()));
    println!("rows,dim,k,query,scan_us");
    for (n, k) in [(1_000_000, 50), (10_000_000, 10)] {
        for qid in 0..=16 {
            let q: [f32; DIM] =
                std::array::from_fn(|i| (mix((qid * DIM + i) as u64) >> 56) as f32 / 255.);
            let t = Instant::now();
            let retained = codes[..n * DIM]
                .par_chunks(8192 * DIM)
                .enumerate()
                .flat_map_iter(|(i, chunk)| {
                    best(
                        chunk
                            .as_chunks::<DIM>()
                            .0
                            .iter()
                            .enumerate()
                            .map(|(j, c)| {
                                (l2_squared(c, &q, &params).expect("width"), i * 8192 + j)
                            })
                            .collect(),
                        k,
                    )
                })
                .collect();
            let ids = top(retained, k);
            let micros = t.elapsed().as_micros();
            ensure!(std::hint::black_box(ids).len() == k);
            if qid > 0 {
                println!("{n},{DIM},{k},{qid},{micros}");
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--width"] {
        return calibration();
    }
    let [root, view, run] = args.as_slice() else {
        anyhow::bail!("expected --width or SIFT_DIRECTORY (--sift|--rotate) TRIAL");
    };
    let trial = run.parse::<usize>()?;
    ensure!((1..=3).contains(&trial), "expected trial 1, 2 or 3");
    let basis = match view.as_str() {
        "--sift" => "sift",
        "--rotate" => "rotate",
        _ => anyhow::bail!("unknown view {view}"),
    };
    let mut data = load(&format!("{root}/sift_base.fvecs"), N)?;
    let mut queries = load(&format!("{root}/sift_query.fvecs"), 32)?;
    if basis == "rotate" {
        for v in data.iter_mut().chain(&mut queries) {
            rotate(v)
        }
    }
    let fp16: Vec<_> = data.iter().map(|v| v.map(half::f16::from_f32)).collect();
    let rows: Vec<_> = data.iter().map(|v| Some(v.as_slice())).collect();
    let (a, _) =
        coalesced_rabitq::encode_region(&rows, D as u32, coalesced_rabitq::RABITQ_SEED_BASE ^ 7)?;
    let ra = RaBitQRegion::from_bytes(&a)?;
    let (b, _) = coalesced_sq8::encode_region(&rows, D as u32)?;
    let sq = Sq8Region::from_bytes(&b)?;
    let residuals: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let decoded = sq.decode_row(i).expect("present");
            refine::Residual::encode(x, decoded.as_slice().try_into().expect("width"))
        })
        .collect();
    let mut shuffled: Vec<_> = (0..N).collect();
    shuffled.sort_unstable_by_key(|i| mix(*i as u64));
    println!(
        "query,filter,matches,blocks,gets,bytes,row_gets,packed_gets,route,rank_us,hits,returned,proof_reads,qualified_at_k,view,trial,position"
    );
    for (qid, q) in queries.iter().enumerate() {
        let exact = |id: usize| {
            let d = l2(&data[id], q);
            (d, id)
        };
        let code = |id: usize| {
            (
                l2_squared(sq.row_codes(id).expect("present"), q, &sq.header.params)
                    .expect("width"),
                id,
            )
        };
        let all = top((0..N).map(exact).collect(), N);
        let rerank = |ids: &[usize]| top(ids.iter().copied().map(exact).collect(), K);
        let sq_then_raw = |ids: &[usize]| rerank(&top(ids.iter().copied().map(code).collect(), 32));
        // Rank-dependent sets stress correlation only. Do not treat them as traffic.
        for (name, raw) in [
            ("uniform_01", &shuffled[..100]),
            ("uniform_1", &shuffled[..1000]),
            ("uniform_10", &shuffled[..10000]),
            ("uniform_50", &shuffled[..50000]),
            ("near_1", &all[..1000]),
            ("far_1", &all[N - 1000..]),
            ("contiguous_1", &(0..1000).collect::<Vec<_>>()[..]),
        ] {
            let mut ids = raw.to_vec();
            ids.sort_unstable();
            let mut allow = RowAllow::new(N);
            for &id in &ids {
                allow.insert(id);
            }
            let blocks = (0..N)
                .step_by(BLOCK)
                .filter(|&i| allow.any_in_range(i..(i + BLOCK).min(N)))
                .count();
            let (gets, bytes) = geometry(&ids, 512)?;
            let (row_gets, _) = geometry(&ids, 512 + 256 + 128 + 24)?;
            let (packed_gets, _) = geometry(&(0..ids.len()).collect::<Vec<_>>(), 512)?;
            let truth: Vec<_> = all
                .iter()
                .filter(|&&id| allow.contains(id))
                .copied()
                .take(K)
                .collect();
            let mut arms = [
                "bounded_ids",
                "fp16",
                "sq8_128",
                "exact",
                "sq8",
                "ra256",
                "ra1024",
                "ideal_post256",
                "ideal_post1024",
            ];
            // Each group of nine query/trial pairs uses a fresh permutation
            // with every arm occupying every position once.
            let step = qid * 3 + trial - 1;
            let seed = mix((step / arms.len()) as u64);
            arms.sort_by_cached_key(|arm| arm.bytes().fold(seed, |h, c| mix(h ^ u64::from(c))));
            arms.rotate_left(step % 9);
            for (position, route) in arms.into_iter().enumerate() {
                let mut proof_reads = None;
                let start = Instant::now();
                let result = match route {
                    "fp16" => top(
                        ids.iter()
                            .copied()
                            .map(|id| {
                                let x = fp16[id].map(half::f16::to_f32);
                                (l2(&x, q), id)
                            })
                            .collect(),
                        K,
                    ),
                    "sq8_128" => rerank(&top(ids.iter().copied().map(code).collect(), 128)),
                    "bounded_ids" => {
                        // Cover EVERY eligible row before pruning. The shortlist
                        // experiments cannot provide this guarantee.
                        let intervals: Vec<_> = ids
                            .iter()
                            .copied()
                            .map(|id| {
                                let mut x = sq.decode_row(id).expect("present");
                                residuals[id].apply(x.as_mut_slice().try_into().expect("width"));
                                let (lo, hi) = refine::bounds(&x, q, residuals[id].error);
                                (lo, hi, id)
                            })
                            .collect();
                        let (raw, mut ready) = refine::select(&intervals, K, true);
                        proof_reads = Some(raw.len());
                        ready.extend(raw.into_iter().map(exact));
                        top(ready, K)
                    }
                    "exact" => rerank(&ids),
                    "sq8" => sq_then_raw(&ids),
                    "ra256" | "ra1024" => {
                        let pool = if route == "ra256" { 256 } else { 1024 };
                        sq_then_raw(&ra.rank_allowed(q, RankMetric::L2, pool, &allow))
                    }
                    "ideal_post256" => post(&all, &ids, 256),
                    _ => post(&all, &ids, 1024),
                };
                let us = if route.starts_with("ideal") {
                    0
                } else {
                    start.elapsed().as_micros()
                };
                ensure!(!matches!(route, "exact" | "bounded_ids") || result == truth);
                ensure!(result.iter().all(|&id| allow.contains(id)));
                // Also score membership with equivalent kth-distance ties.
                let kth = exact(truth[K - 1]).0;
                let qualified = result.iter().filter(|&&id| exact(id).0 <= kth).count();
                let proof = proof_reads.map(|v| v.to_string()).unwrap_or_default();
                let hits = result.iter().filter(|id| truth.contains(id)).count();
                println!(
                    "{qid},{name},{},{blocks},{gets},{bytes},{row_gets},{packed_gets},{route},{us},{hits},{},{proof},{qualified},{basis},{trial},{position}",
                    ids.len(),
                    result.len()
                );
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn top_resolves_ties_in_ordinal_order() {
        assert_eq!(top(vec![(2., 3), (1., 7), (1., 1), (2., 0)], 2), [1, 7]);
        assert_eq!(top(vec![(1., 7)], 2), [7]);
        assert!(top(vec![], 10).is_empty());
    }
    #[test]
    fn same_cardinality_can_have_different_read_geometry() {
        let adjacent = geometry(&[0, 1, 2, 3], 512).unwrap();
        let sparse = geometry(&[0, 256, 512, 768], 512).unwrap();
        assert_eq!(adjacent, (1, 2048));
        assert_eq!(sparse, (4, 2048));
    }
    #[test]
    fn rejected_rows_cannot_appear_in_a_filtered_shortlist() {
        let ids = [0, 1, 2, 3];
        let eligible: Vec<_> = ids.into_iter().filter(|i| i % 2 == 1).collect();
        assert_eq!(post(&ids, &eligible, 2), [1]);
        assert_eq!(post(&ids, &eligible, 4), [1, 3]);
    }
}
