use super::*;

fn rows(keys: &[i64]) -> Box<dyn ExecNode> {
    Box::new(ValuesExec::new(
        keys.iter()
            .map(|&v| vec![Expr::literal(ProximaValue::Int64(v))])
            .collect(),
        RelationalSchema::new(vec![proximadb_relational_types::ColumnInfo::new(
            "x",
            ProximaType::Int64,
            false,
        )]),
    ))
}

fn as_rows(keys: &[i64]) -> Vec<RelationalRow> {
    keys.iter().map(|&v| vec![ProximaValue::Int64(v)]).collect()
}

#[tokio::test]
async fn late_build_inversion_yields_for_cancellation() {
    let mut keys: Vec<_> = (0..10_000).collect();
    keys.push(1);
    let flag = Arc::new(AtomicBool::new(false));
    let mut e = SetOpExec::new(rows(&[1]), rows(&keys), SetOpKind::Intersect, true);
    e.cancel = Some(flag.clone());
    // ValuesExec here has no cancellation wrapper. Only migration can yield.
    let (result, ()) = tokio::join!(biased; e.open(), async {
        flag.store(true, Ordering::Relaxed);
    });
    assert!(matches!(result, Err(ExecError::Cancelled)));
    flag.store(false, Ordering::Relaxed);
    e.open().await.unwrap();
    assert_eq!(collect(&mut e).await.unwrap(), as_rows(&[1]));
    e.close().await.unwrap();
}

#[tokio::test]
async fn intersect_distinct_needs_no_left_index() {
    let mut e = SetOpExec::new(
        rows(&[1, 1, 2, 3, 1]),
        rows(&[1, 1, 2]),
        SetOpKind::Intersect,
        false,
    );
    e.open().await.unwrap();
    assert_eq!(collect(&mut e).await.unwrap(), as_rows(&[1, 2]));
    assert!(
        e.emitted.is_empty(),
        "existence can be consumed in the right index"
    );
    e.close().await.unwrap();
}

#[tokio::test]
async fn closing_early_releases_distinct_state_and_reopens() {
    let mut e = SetOpExec::new(rows(&[1, 1, 2, 3]), rows(&[2]), SetOpKind::Except, false);
    e.open().await.unwrap();
    assert!(e.next_row().await.unwrap().is_some());
    e.close().await.unwrap();
    assert!(e.emitted.is_empty());
    e.open().await.unwrap();
    assert_eq!(collect(&mut e).await.unwrap(), as_rows(&[1, 3]));
    e.close().await.unwrap();
}

#[tokio::test]
async fn late_rewind_keeps_remaining_counts_and_left_order() {
    let left = [1, 3, 4, 1, 2, 3, 1, 2, 0];
    let right = [1, 1, 2, 3];
    for (op, all, expected) in [
        (SetOpKind::Intersect, true, vec![1, 3, 1, 2]),
        (SetOpKind::Except, true, vec![4, 3, 1, 2, 0]),
        (SetOpKind::Intersect, false, vec![1, 3, 2]),
        (SetOpKind::Except, false, vec![4, 0]),
    ] {
        for r in [right, [1, 2, 3, 1]] {
            let mut e = SetOpExec::new(rows(&left), rows(&r), op, all);
            for _ in 0..2 {
                e.open().await.unwrap();
                assert_eq!(collect(&mut e).await.unwrap(), as_rows(&expected));
                e.close().await.unwrap();
            }
        }
    }
}

fn key(v: i64) -> GroupKey {
    GroupKey::from_values(&[ProximaValue::Int64(v)]).unwrap()
}

#[tokio::test]
async fn one_rewind_keeps_runs_and_repeated_rewinds_hash_remaining_counts() {
    let mut counts = RightCounts::default();
    for i in 0..128 {
        counts.insert(key(i / 2), None).await.unwrap();
    }
    *counts.find(&key(3), None).await.unwrap().unwrap() = 0;
    assert!(counts.find(&key(100), None).await.unwrap().is_none());
    *counts.find(&key(2), None).await.unwrap().unwrap() -= 1;
    assert!(matches!(&counts, RightCounts::Ordered { runs, .. } if runs.len()==64));
    for _ in 0..16 {
        assert!(counts.find(&key(-1), None).await.unwrap().is_none());
    }
    assert!(matches!(&counts, RightCounts::Hashed(table) if table.len()==64));
    for (i, n) in [(2, 1), (3, 0), (63, 2)] {
        assert_eq!(counts.find(&key(i), None).await.unwrap().copied(), Some(n));
    }
}

#[tokio::test]
async fn cancelled_probe_migration_cannot_expose_partial_membership() {
    let mut counts = RightCounts::default();
    for i in 0..8192 {
        counts.insert(key(i), None).await.unwrap();
    }
    assert_eq!(
        counts.find(&key(8191), None).await.unwrap().copied(),
        Some(1)
    );
    let flag = AtomicBool::new(true);
    let mut cancelled = false;
    for _ in 0..8192 {
        if matches!(
            counts.find(&key(2), Some(&flag)).await,
            Err(ExecError::Cancelled)
        ) {
            cancelled = true;
            break;
        }
    }
    assert!(cancelled);
    assert!(matches!(
        counts.find(&key(2), None).await,
        Err(ExecError::Cancelled)
    ));
}

#[tokio::test]
async fn matching_uses_full_group_keys_on_both_paths() {
    use ProximaValue::*;
    let nan = Float64(f64::from_bits(0x7ff8_0000_0000_0001));
    let fields = [
        vec![Null, Null],
        vec![Null, Int8(4)],
        vec![Boolean(true), Null],
        vec![Int64(9_007_199_254_740_993), UInt64(u64::MAX)],
        vec![Float64(0.0), Null],
        vec![Float64(-0.0), Null],
        vec![nan, Null],
        vec![Binary(vec![0, 255]), String("row".into())],
    ];
    let mut keys: Vec<_> = fields
        .iter()
        .map(|v| GroupKey::from_row(v).unwrap())
        .collect();
    keys.sort_unstable();
    for reverse in [false, true] {
        let mut counts = RightCounts::default();
        if reverse {
            keys.reverse();
        }
        for k in &keys {
            counts.insert(k.clone(), None).await.unwrap();
        }
        assert_eq!(matches!(counts, RightCounts::Hashed(_)), reverse);
        for k in &keys {
            assert_eq!(counts.find(k, None).await.unwrap().copied(), Some(1));
        }
        let widened = GroupKey::from_values(&[Null, UInt64(4)]).unwrap();
        assert_eq!(counts.find(&widened, None).await.unwrap().copied(), Some(1));
        for absent in [
            [Null, Int16(5)],
            [Int64(9_007_199_254_740_992), UInt64(u64::MAX)],
        ] {
            assert!(
                counts
                    .find(&GroupKey::from_values(&absent).unwrap(), None)
                    .await
                    .unwrap()
                    .is_none()
            );
        }
    }
}

struct FailRight {
    source: Box<dyn ExecNode>,
    closed: Arc<AtomicBool>,
    fail_pull: bool,
}

#[async_trait]
impl ExecNode for FailRight {
    fn schema(&self) -> &RelationalSchema {
        self.source.schema()
    }

    async fn open(&mut self) -> Result<(), ExecError> {
        self.source.open().await
    }

    async fn next_row(&mut self) -> Result<Option<RelationalRow>, ExecError> {
        match self.source.next_row().await? {
            None if self.fail_pull => Err(ExecError::Cancelled),
            row => Ok(row),
        }
    }

    async fn close(&mut self) -> Result<(), ExecError> {
        self.closed.store(true, Ordering::Relaxed);
        Err(ExecError::Internal("right close".into()))
    }
}

#[tokio::test]
async fn failed_build_closes_right_and_preserves_first_error() {
    for fail_pull in [true, false] {
        let closed = Arc::new(AtomicBool::new(false));
        let right = FailRight {
            source: rows(&[2, 1, 2]),
            closed: closed.clone(),
            fail_pull,
        };
        let mut e = SetOpExec::new(rows(&[1]), Box::new(right), SetOpKind::Intersect, true);
        let err = e.open().await.unwrap_err();
        if fail_pull {
            assert!(matches!(err, ExecError::Cancelled));
        } else {
            assert!(matches!(err,ExecError::Internal(s) if s == "right close"));
        }
        assert!(closed.load(Ordering::Relaxed));
        assert!(matches!(&e.right_counts,RightCounts::Ordered{ runs,..} if runs.is_empty()));
    }
}

#[tokio::test]
async fn interrupted_last_probe_stays_cancelled_until_reopen() {
    // The leading match passes 8191 runs. Every backward probe costs
    // thirteen comparisons, so the final one initiates conversion.
    let right: Vec<i64> = (0..8192).collect();
    let left: Vec<i64> = std::iter::once(8191).chain(0..631).collect();
    for drop_pull in [true, false] {
        let mut e = SetOpExec::new(rows(&left), rows(&right), SetOpKind::Intersect, true);
        let flag = Arc::new(AtomicBool::new(false));
        e.cancel = Some(flag.clone());
        e.open().await.unwrap();
        for &v in &left[..left.len() - 1] {
            assert_eq!(
                e.next_row().await.unwrap(),
                Some(vec![ProximaValue::Int64(v)])
            );
        }
        if drop_pull {
            tokio::select! { biased;
                r = e.next_row() => panic!("expected migration to yield, got {r:?}"),
                () = std::future::ready(()) => {}
            }
        } else {
            let (r, ()) =
                tokio::join!(biased; e.next_row(),async {flag.store(true,Ordering::Relaxed)});
            assert!(matches!(r, Err(ExecError::Cancelled)));
            flag.store(false, Ordering::Relaxed);
        }
        assert!(matches!(e.next_row().await, Err(ExecError::Cancelled)));
        e.close().await.unwrap();
        e.open().await.unwrap();
        assert_eq!(collect(&mut e).await.unwrap(), as_rows(&left));
        e.close().await.unwrap();
    }
}
