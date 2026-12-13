//! Feed PostgreSQL oracle lines on stdin, or pass "bench" to time the row executor.
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_relational_algebra::{SetOpKind, TableId};
use proximadb_relational_executor::{
    ExecError, ExecNode, ExecutionContext, ReaderFactory, build_executor, collect,
};
use proximadb_relational_planner::PhysicalPlan;
use proximadb_relational_reader::RelationalReader;
use proximadb_relational_types::{ColumnInfo, Expr, RelationalSchema};
use std::{io::BufRead, time::Instant};

type Key = [Option<i64>; 2];
struct NoScans;

impl ReaderFactory for NoScans {
    fn open_reader(&self, _: &TableId) -> Result<Box<dyn RelationalReader>, ExecError> {
        unreachable!("VALUES only")
    }
}

fn values(rows: &[Key]) -> PhysicalPlan {
    PhysicalPlan::Values {
        rows: rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| Expr::Literal {
                        value: v.map_or(ProximaValue::Null, ProximaValue::Int64),
                        ty: ProximaType::Int64,
                    })
                    .collect()
            })
            .collect(),
        output_schema: RelationalSchema::new(
            ["x", "y"]
                .map(|name| ColumnInfo::new(name, ProximaType::Int64, true))
                .into(),
        ),
    }
}

fn build(op: u8, a: &[Key], b: &[Key]) -> Box<dyn ExecNode> {
    let all = op % 2 == 1;
    let plan = match op {
        0 | 1 => PhysicalPlan::Union {
            inputs: vec![values(a), values(b)],
            all,
        },
        2..=5 => PhysicalPlan::SetOp {
            op: if op < 4 {
                SetOpKind::Intersect
            } else {
                SetOpKind::Except
            },
            left: Box::new(values(a)),
            right: Box::new(values(b)),
            all,
        },
        _ => panic!("unexpected set operation"),
    };
    build_executor(plan, &NoScans, &ExecutionContext::default()).unwrap()
}

fn parse(input: &str) -> Vec<Key> {
    input
        .split_terminator(';')
        .map(|pair| {
            let (x, y) = pair.split_once(',').unwrap();
            [x, y].map(|s| (s != "_").then(|| s.parse().unwrap()))
        })
        .collect()
}

async fn verify() {
    let mut cases = 0;
    for (n, line) in std::io::stdin().lock().lines().enumerate() {
        cases += 1;
        let line = line.unwrap();
        let [op, a, b, expected]: [&str; 4] =
            line.split('|').collect::<Vec<_>>().try_into().unwrap();
        let (mut a, mut b, expected) = (parse(a), parse(b), parse(expected));
        for order in ["original", "right sorted", "both sorted"] {
            match order {
                "right sorted" => b.sort_unstable(),
                "both sorted" => a.sort_unstable(),
                _ => {}
            }
            let mut node = build(op.parse().unwrap(), &a, &b);
            node.open().await.unwrap();
            let mut got = Vec::new();
            for row in collect(&mut *node).await.unwrap() {
                assert_eq!(row.len(), 2);
                got.push([0, 1].map(|i| match row[i] {
                    ProximaValue::Int64(v) => Some(v),
                    ProximaValue::Null => None,
                    _ => panic!("unexpected result type"),
                }));
            }
            node.close().await.unwrap();
            got.sort_unstable();
            assert_eq!(got, expected, "case {n}, {order}");
        }
    }
    assert!(cases > 0, "expected oracle lines on stdin");
    println!("{cases} cases passed for original, sorted-right and sorted-both inputs");
}

async fn bench() {
    println!("shape,op,rows,median_ns");
    for shape in [
        "ordered",
        "unordered",
        "dense",
        "skew",
        "small_right",
        "unordered_left",
        "late_build_inversion",
        "late_rewind",
    ] {
        let input = |n: i64, mut state: u64, sorted: bool| -> Vec<Key> {
            let domain = if shape == "dense" { 100 } else { 1_000_000 };
            let mut data: Vec<_> = (0..n)
                .map(|i| {
                    if shape == "skew" && i % 10 != 0 {
                        return [None, None];
                    }
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    [Some((state >> 32) as i64 % domain), None]
                })
                .collect();
            if sorted {
                data.sort_unstable();
            }
            data
        };
        let mut a = input(
            100_000,
            17,
            !matches!(shape, "unordered" | "unordered_left"),
        );
        let mut b = input(
            if shape == "small_right" { 64 } else { 100_000 },
            47,
            shape != "unordered",
        );
        if shape == "late_build_inversion" {
            b.rotate_left(1);
        }
        if shape == "late_rewind" {
            a.rotate_left(1);
        }
        for op in 2..=5 {
            let mut times = Vec::new();
            let mut expected = None;
            for iteration in 0..8 {
                let mut node = build(op, &a, &b);
                let start = Instant::now();
                node.open().await.unwrap();
                let mut count = 0;
                while let Some(row) = node.next_row().await.unwrap() {
                    std::hint::black_box(row);
                    count += 1;
                }
                node.close().await.unwrap();
                drop(node);
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(*expected.get_or_insert(count), count);
                if iteration > 0 {
                    times.push(elapsed);
                }
            }
            times.sort_unstable();
            println!("{shape},{op},{},{}", expected.unwrap(), times[3]);
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    if std::env::args().nth(1).as_deref() == Some("bench") {
        bench().await
    } else {
        verify().await
    }
}
