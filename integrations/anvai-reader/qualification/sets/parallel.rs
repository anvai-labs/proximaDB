//! Local threads, shared memory and no transport. Diagnostic only.
use super::{merge, sorted, times, HashMap, Key};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    hint::black_box,
    thread,
    time::Instant,
};

fn workers<T: Send>(n: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    thread::scope(|s| {
        let work = &work;
        let tasks: Vec<_> = (0..n).map(|i| s.spawn(move || work(i))).collect();
        tasks.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

// Reuse ordered inputs. Use lower bounds in BOTH streams so that an
// entire equal run belongs to one owner. Repeated split points are legal.
pub fn ranges(a: &[Key], b: &[Key], op: usize, n: usize) -> (Vec<Key>, usize) {
    if op == 1 {
        return ([a, b].concat(), 0);
    }
    let sample = if a.len() >= b.len() { a } else { b };
    let mut cuts = vec![(0, 0)];
    for i in 1..n {
        if let Some(pivot) = sample.get(i * sample.len() / n) {
            cuts.push((
                a.partition_point(|x| x < pivot),
                b.partition_point(|x| x < pivot),
            ));
        }
    }
    cuts.push((a.len(), b.len()));
    let mut largest = 0;
    let mut runs = Vec::new();
    for w in cuts.windows(2) {
        let ((i, j), (k, l)) = (w[0], w[1]);
        largest = largest.max((k - i) + (l - j));
        if (i, j) != (k, l) {
            runs.push((&a[i..k], &b[j..l]));
        }
    }
    let batches = workers(runs.len(), |i| merge(runs[i].0, runs[i].1, op));
    (batches.into_iter().flatten().collect(), largest)
}

type Counts = (usize, usize);
type Bucket = Vec<(Key, Counts)>;

// Split unsorted input into arbitrary slices. Route ONE pair of counts
// per locally distinct key. Do not apply min or subtraction until after
// reduction. A shared seed and comparison contract are essential.
pub fn reduce(a: &[Key], b: &[Key], op: usize, n: usize) -> (Vec<Key>, usize) {
    if op == 1 {
        return ([a, b].concat(), 0);
    }
    let senders = workers(n, |i| {
        let mut local = HashMap::<Key, Counts>::new();
        for &k in &a[i * a.len() / n..(i + 1) * a.len() / n] {
            local.entry(k).or_default().0 += 1;
        }
        for &k in &b[i * b.len() / n..(i + 1) * b.len() / n] {
            local.entry(k).or_default().1 += 1;
        }
        let mut buckets = vec![Bucket::new(); n];
        for (k, counts) in local {
            let mut h = DefaultHasher::new();
            k.hash(&mut h);
            buckets[h.finish() as usize % n].push((k, counts));
        }
        buckets
    });
    let routed = senders.iter().flatten().map(Vec::len).sum();
    let batches = workers(n, |owner| {
        let mut counts = HashMap::<Key, Counts>::new();
        for sender in &senders {
            for &(k, (l, r)) in &sender[owner] {
                let pair = counts.entry(k).or_default();
                pair.0 += l;
                pair.1 += r;
            }
        }
        counts
            .into_iter()
            .flat_map(|(k, (l, r))| std::iter::repeat_n(k, times(op, l, r)))
            .collect::<Vec<_>>()
    });
    (batches.into_iter().flatten().collect(), routed)
}

pub fn bench() {
    println!("workload,op,workers,algorithm,output_rows,max_range_rows,routed_pairs,median_ns");
    for name in ["dense", "sparse", "skew"] {
        let generate = |mut state: u64| {
            (0..200_000)
                .map(|i| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let domain = if name == "dense" { 100 } else { 1_000_000 };
                    if name == "skew" && i % 10 != 0 {
                        (None, None)
                    } else {
                        (Some(((state >> 16) % domain) as i64), None)
                    }
                })
                .collect::<Vec<_>>()
        };
        let (a, b) = (generate(13), generate(29));
        let (x, y) = (sorted(a.clone()), sorted(b.clone()));
        for op in [0, 3, 5] {
            let expected = merge(&x, &y, op);
            for (algo, n) in [
                ("serial", 1),
                ("range", 2),
                ("range", 4),
                ("range", 8),
                ("reduce", 2),
                ("reduce", 4),
                ("reduce", 8),
            ] {
                let mut timings = vec![];
                let (mut rows, mut pairs) = (0, 0);
                for _ in 0..9 {
                    let t = Instant::now();
                    let (result, amount) = match algo {
                        "serial" => (merge(&x, &y, op), x.len() + y.len()),
                        "range" => ranges(&x, &y, op, n),
                        _ => reduce(&a, &b, op, n),
                    };
                    black_box(&result);
                    timings.push(t.elapsed().as_nanos());
                    if algo == "reduce" {
                        pairs = amount;
                        assert_eq!(sorted(result), expected);
                    } else {
                        rows = amount;
                        assert_eq!(result, expected);
                    }
                }
                timings.sort_unstable();
                println!(
                    "{name},{op},{n},{algo},{},{rows},{pairs},{}",
                    expected.len(),
                    timings[4]
                );
            }
        }
    }
}
