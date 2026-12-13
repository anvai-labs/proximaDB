// Standalone algorithm check. Ordered composite nullable keys use NULLS FIRST.
// The four buckets simulate key ownership, without network or retry overhead.
use std::collections::HashMap;
use std::io::{self, BufRead};
mod parallel;
type Key = (Option<i64>, Option<i64>);
fn times(op: usize, l: usize, r: usize) -> usize {
    match op {
        0 => usize::from(l + r > 0),
        1 => l + r,
        2 => usize::from(l > 0 && r > 0),
        3 => l.min(r),
        4 => usize::from(l > 0 && r == 0),
        5 => l.saturating_sub(r),
        _ => unreachable!(),
    }
}
fn merge(a: &[Key], b: &[Key], op: usize) -> Vec<Key> {
    let (mut i, mut j) = (0, 0);
    let mut out = vec![];
    while i < a.len() || j < b.len() {
        let key = match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) => *x.min(y),
            (Some(x), None) | (None, Some(x)) => *x,
            _ => unreachable!(),
        };
        let (p, q) = (i, j);
        while a.get(i) == Some(&key) {
            i += 1;
        }
        while b.get(j) == Some(&key) {
            j += 1;
        }
        out.extend(std::iter::repeat_n(key, times(op, i - p, j - q)));
    }
    out
}
fn partition(xs: &[Key]) -> [Vec<Key>; 4] {
    let mut buckets: [Vec<Key>; 4] = Default::default();
    for &key in xs {
        let n = key.0.map_or(0, |v| v.rem_euclid(4) as usize);
        buckets[n].push(key);
    }
    buckets
}
fn hash(a: &[Key], b: &[Key], op: usize) -> Vec<Key> {
    let mut counts = HashMap::<Key, (usize, usize)>::new();
    for &k in a {
        counts.entry(k).or_default().0 += 1;
    }
    for &k in b {
        counts.entry(k).or_default().1 += 1;
    }
    counts
        .into_iter()
        .flat_map(|(k, (l, r))| std::iter::repeat_n(k, times(op, l, r)))
        .collect()
}
// Streaming probe for unsorted inputs. Consume right counts directly for ALL.
fn probe(a: &[Key], b: &[Key], op: usize) -> Vec<Key> {
    let mut seen = std::collections::HashSet::new();
    if op < 2 {
        return a
            .iter()
            .chain(b)
            .copied()
            .filter(|&k| op == 1 || seen.insert(k))
            .collect();
    }
    let mut rhs = HashMap::<Key, usize>::new();
    for &key in b {
        *rhs.entry(key).or_default() += 1;
    }
    a.iter()
        .copied()
        .filter(|key| match op {
            2 => rhs.remove(key).is_some(),
            4 => !rhs.contains_key(key) && seen.insert(*key),
            3 | 5 => {
                let hit = rhs.get_mut(key).is_some_and(|n| {
                    if *n == 0 {
                        return false;
                    }
                    *n -= 1;
                    true
                });
                hit == (op == 3)
            }
            _ => unreachable!(),
        })
        .collect()
}
fn sorted(mut xs: Vec<Key>) -> Vec<Key> {
    xs.sort_unstable();
    xs
}
fn partitioned(a: &[Key], b: &[Key], op: usize) -> Vec<Key> {
    partition(a)
        .into_iter()
        .zip(partition(b))
        .flat_map(|(x, y)| merge(&x, &y, op))
        .collect()
}
fn bench() {
    use std::{hint::black_box, time::Instant};
    for domain in [100, 1000000] {
        let generate = |s: u64| {
            let mut seed = s;
            (0..200000)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (Some(((seed >> 16) % domain) as i64), None)
                })
                .collect::<Vec<_>>()
        };
        let a = generate(13);
        let b = generate(29);
        let left = sorted(a.clone());
        let right = sorted(b.clone());
        for op in [0, 3, 5] {
            let expected = merge(&left, &right, op);
            assert_eq!(sorted(hash(&a, &b, op)), expected);
            assert_eq!(sorted(probe(&a, &b, op)), expected);
            for name in [
                "two_pointer",
                "copy_sort_merge",
                "hash_counts",
                "stream_hash",
            ] {
                let mut ns = vec![];
                for _ in 0..9 {
                    let t = Instant::now();
                    let out = match name {
                        "two_pointer" => merge(&left, &right, op),
                        "copy_sort_merge" => merge(&sorted(a.clone()), &sorted(b.clone()), op),
                        "stream_hash" => probe(&a, &b, op),
                        _ => hash(&a, &b, op),
                    };
                    black_box(&out);
                    ns.push(t.elapsed().as_nanos());
                    assert_eq!(out.len(), expected.len());
                }
                ns.sort();
                println!("{domain},{op},{name},{},{}", expected.len(), ns[4]);
            }
        }
    }
}
fn main() {
    if std::env::args().nth(1).as_deref() == Some("parallel") {
        return parallel::bench();
    }
    if std::env::args().nth(1).as_deref() == Some("bench") {
        return bench();
    }
    for line in io::stdin().lock().lines() {
        let s = line.unwrap();
        let mut args = s.split('|');
        let op = args.next().unwrap().parse::<usize>().unwrap();
        let parse = |x: &str| {
            if x == "_" {
                None
            } else {
                Some(x.parse::<i64>().unwrap())
            }
        };
        let rows = |input: &str| {
            input
                .split(';')
                .filter(|x| !x.is_empty())
                .map(|x| {
                    let (a, b) = x.split_once(',').unwrap();
                    (parse(a), parse(b))
                })
                .collect::<Vec<_>>()
        };
        let mut a = rows(args.next().unwrap());
        let mut b = rows(args.next().unwrap());
        let expected = rows(args.next().unwrap());
        assert_eq!(sorted(parallel::reduce(&a, &b, op, 4).0), expected);
        assert_eq!(sorted(hash(&a, &b, op)), expected);
        assert_eq!(sorted(probe(&a, &b, op)), expected);
        a.sort_unstable();
        b.sort_unstable();
        let ranges = parallel::ranges(&a, &b, op, 4).0;
        if op == 1 {
            assert_eq!(sorted(ranges), expected);
        } else {
            assert_eq!(ranges, expected);
        }
        assert_eq!(merge(&a, &b, op), expected);
        assert_eq!(sorted(partitioned(&a, &b, op)), expected);
    }
}
