async fn decimal_row(sql: &str) -> Vec<Option<String>> {
    let source = Arc::new(Source::default());
    let out = plan(&source, sql)
        .await
        .unwrap()
        .run(Limits::default())
        .await
        .unwrap();
    assert_eq!(out.batches.len(), 1);
    let b = &out.batches[0];
    assert_eq!(b.num_rows(), 1);
    b.columns()
        .iter()
        .map(|c| {
            if c.is_null(0) {
                return None;
            }
            let text = arrow::util::display::array_value_to_string(c, 0).unwrap();
            let text = if text.contains('.') {
                text.trim_end_matches('0').trim_end_matches('.')
            } else {
                &text
            };
            Some(text.to_owned())
        })
        .collect()
}

#[tokio::test]
async fn exact_division_keeps_significant_digits_integer_semantics_and_zero_checks() {
    let r = decimal_row(
        "SELECT sum(cast(amount AS decimal(7,2)))/3 AS third,
        CAST(-1 AS DECIMAL(7,2))/3 AS negative,
        CAST(10001 AS DECIMAL(7,2))/3 AS large,
        CAST(1 AS DECIMAL(7,2))/30000 AS small,
        CAST(1 AS DECIMAL(7,2))/3 *100 AS pct,
        1/3 AS whole FROM t WHERE amount <> 7",
    )
    .await;
    // PostgreSQL NUMERIC division selects a scale from both operands.
    assert_eq!(
        r,
        [
            "42.6666666666666667",
            "-0.33333333333333333333",
            "3333.6666666666666667",
            "0.000033333333333333333333",
            "33.333333333333333333",
            "0"
        ]
        .map(|s| Some(s.to_owned()))
    );
    let source = Arc::new(Source::default());
    let q = plan(&source, "SELECT CAST(amount AS DECIMAL(7,2))/(k-1) FROM t").await;
    assert!(match q {
        Err(_) => true,
        Ok(v) => v.run(Limits::default()).await.is_err(),
    });
}

#[tokio::test]
async fn decimal_averages_keep_precision_for_filtered_and_empty_input() {
    let r = decimal_row(
        "SELECT avg(cast(amount AS decimal(7,2))) AS avg_price,
        avg(cast(amount AS decimal(7,2))) FILTER (WHERE k IS NULL) AS missing,
        avg(cast(amount AS decimal(7,2))) FILTER (WHERE amount>1000) AS empty_avg,
        avg(cast(amount AS decimal(7,2))) FILTER (WHERE k IS NOT NULL) AS multiple
        FROM t WHERE amount <> 7",
    )
    .await;
    assert_eq!(
        r,
        [
            Some("32".into()),
            Some("99".into()),
            None,
            Some("9.6666666666666667".into())
        ]
    );
    for sql in [
        "SELECT avg(cast(amount AS decimal(7,2))) AS m FROM t WHERE k IS NOT NULL AND amount<>7 GROUP BY k>0",
        "SELECT avg(cast(amount AS decimal(7,2))) OVER () AS m FROM t WHERE k IS NOT NULL AND amount<>7 LIMIT 1",
    ] {
        assert_eq!(decimal_row(sql).await, [Some("9.6666666666666667".into())]);
    }
}

fn relation(columns: &[(&str, Vec<i64>)], estimated: usize) -> Arc<dyn BoundInput> {
    let fields = columns
        .iter()
        .map(|(name, _)| Field::new(*name, DataType::Int64, false))
        .collect::<Vec<_>>();
    let arrays = columns
        .iter()
        .map(|(_, v)| Arc::new(Int64Array::from(v.clone())) as arrow_array::ArrayRef)
        .collect();
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
    Arc::new(Sequence {
        chunks: vec![batch],
        estimated,
    })
}

#[tokio::test]
async fn pair_facts_on_both_keys_before_materializing_item_fanout() {
    let fact = relation(
        &[
            ("item", vec![5; 128]),
            ("id", (0..128).collect()),
            ("qty", (0..128).collect()),
        ],
        128,
    );
    let dim = relation(
        &[
            ("id", (0..128).collect()),
            ("bucket", (0..128).map(|v| v / 2).collect()),
        ],
        8,
    );
    let other = relation(&[("id", vec![5]), ("label", vec![101])], 1);
    for query in [
        "SELECT sum(c.label),count(*) FROM a JOIN b ON (a.item=b.item)
         JOIN c ON b.item=c.id
         JOIN d x ON x.id=a.id JOIN d y ON y.id=b.id
         WHERE x.bucket=y.bucket AND a.qty<b.qty",
        "SELECT sum(c.label),count(*) FROM b JOIN a ON (a.item=b.item AND b.qty>a.qty)
         JOIN c ON b.item=c.id
         JOIN d y ON y.id=b.id JOIN d x ON x.id=a.id AND x.bucket=y.bucket",
    ] {
        let q = NativeQuery::prepare(
            query,
            [
                ("a".into(), fact.clone()),
                ("b".into(), fact.clone()),
                ("c".into(), other.clone()),
                ("d".into(), dim.clone()),
            ],
        )
        .await
        .unwrap();
        let description = q.explain();
        let out = q.run(Limits::default()).await.unwrap();
        let results = &out.batches[0];
        for (i, n) in [101 * 64, 64].into_iter().enumerate() {
            assert_eq!(
                results
                    .column(i)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .value(0),
                n
            );
        }
        assert!(
            out.receipt.candidate_pairs <= 1024,
            "{} pairs\n{description}",
            out.receipt.candidate_pairs
        );
    }
}

#[tokio::test]
async fn describe_and_execute_share_qualified_names_numeric_scale_and_nullability() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT avg(cast(amount AS decimal(7,2))) AS price FROM \"Sales\"",
        "SELECT k,cast(amount AS decimal(7,2))/3 AS share FROM public.\"Sales\" WHERE k IN (1,2)",
    ] {
        let schema = describe(
            sql,
            vec![(
                "Sales".into(),
                Arc::new(datafusion::catalog::empty::EmptyTable::new(source.schema())),
            )],
        )
        .await
        .unwrap();
        let q = NativeQuery::prepare(
            sql,
            [("Sales".into(), source.clone() as Arc<dyn BoundInput>)],
        )
        .await
        .unwrap();
        assert_eq!(q.schema().fields(), schema.fields());
        assert_eq!(source.opens.load(Ordering::SeqCst), 0);
    }
}

async fn values(sql: &str) -> Vec<Vec<Option<i64>>> {
    let source = Arc::new(Source::default());
    let output = plan(&source, sql)
        .await
        .unwrap()
        .run(Limits::default())
        .await
        .unwrap();
    let mut rows = vec![];
    for b in output.batches {
        for i in 0..b.num_rows() {
            rows.push(
                b.columns()
                    .iter()
                    .map(|c| {
                        if c.is_null(i) {
                            None
                        } else if let Some(v) =
                            c.as_any().downcast_ref::<arrow_array::UInt64Array>()
                        {
                            Some(i64::try_from(v.value(i)).unwrap())
                        } else {
                            Some(c.as_any().downcast_ref::<Int64Array>().unwrap().value(i))
                        }
                    })
                    .collect(),
            );
        }
    }
    rows
}

#[tokio::test]
async fn group_ids_separate_null_and_rolled_up_rows() {
    let mut rows = values("SELECT k, sum(amount), count(*) FROM t GROUP BY ROLLUP(k)").await;
    rows.sort();
    assert_eq!(
        rows,
        vec![
            vec![None, Some(99), Some(1)],
            vec![None, Some(135), Some(5)],
            vec![Some(1), Some(11), Some(1)],
            vec![Some(2), Some(12), Some(2)],
            vec![Some(3), Some(13), Some(1)],
        ]
    );
    assert_eq!(
        values("SELECT count(k), count(DISTINCT k), sum(amount) FILTER (WHERE k = 2) FROM t").await,
        vec![vec![Some(4), Some(3), Some(12)]]
    );
    assert_eq!(
        values("SELECT count(k), sum(amount) FROM t WHERE k = 7").await,
        vec![vec![Some(0), None]]
    );
}

#[tokio::test]
async fn sort_top_k_respects_nulls_direction_and_offset() {
    assert_eq!(
        values("SELECT k,amount FROM t ORDER BY k DESC NULLS FIRST,amount LIMIT 3 OFFSET 1").await,
        vec![
            vec![Some(3), Some(13)],
            vec![Some(2), Some(5)],
            vec![Some(2), Some(7)]
        ]
    );
    assert_eq!(
        values("SELECT k FROM t WHERE k=1 UNION ALL SELECT k FROM t WHERE k=1").await,
        vec![vec![Some(1)], vec![Some(1)]]
    );
}

#[tokio::test]
async fn cancelled_and_exhausted_queries_cannot_report_partial_success() {
    let source = Arc::new(Source::default());
    let sql = "SELECT k FROM t";
    let q = plan(&source, sql).await.unwrap();
    let stop = Limits {
        cancelled: Arc::new(|| true),
        ..Limits::default()
    };
    assert!(q.run(stop).await.is_err());
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
    for limit in [
        Limits {
            max_rows: 2,
            ..Limits::default()
        },
        Limits {
            max_bytes: 1,
            ..Limits::default()
        },
    ] {
        assert!(plan(&source, sql).await.unwrap().run(limit).await.is_err());
    }
}

#[tokio::test]
async fn joins_preserve_multiplicity_unmatched_rows_and_filter_placement() {
    assert_eq!(
        values("SELECT count(a.k), count(b.k) FROM t a JOIN t b ON a.k=b.k").await,
        vec![vec![Some(6), Some(6)]]
    );
    assert_eq!(
        values("SELECT count(*) FROM t a JOIN t b ON a.k IS NOT DISTINCT FROM b.k").await,
        vec![vec![Some(7)]]
    );
    let mut out = values(
        "SELECT a.amount,b.amount FROM t a LEFT JOIN t b ON a.k=b.k AND a.amount < b.amount",
    )
    .await;
    out.sort();
    assert_eq!(
        out,
        vec![
            vec![Some(5), Some(7)],
            vec![Some(7), None],
            vec![Some(11), None],
            vec![Some(13), None],
            vec![Some(99), None]
        ]
    );
    assert_eq!(
        values("SELECT count(*) FROM t a FULL JOIN t b ON a.k=b.k").await,
        vec![vec![Some(8)]]
    );
    assert_eq!(
        values("SELECT sum(a.amount) FROM t a JOIN t b ON a.k=b.k AND a.amount=b.amount").await,
        vec![vec![Some(36)]]
    );
    assert_eq!(
        values("SELECT count(*) FROM t a CROSS JOIN t b WHERE a.k=1").await,
        vec![vec![Some(5)]]
    );
}

#[tokio::test]
async fn anti_and_semi_joins_count_each_retained_row_once() {
    assert_eq!(values("SELECT amount FROM t a WHERE EXISTS (SELECT 1 FROM t b WHERE b.k=a.k AND b.k=2) ORDER BY amount").await,
        vec![vec![Some(5)],vec![Some(7)]]);
    assert_eq!(
        values("SELECT amount FROM t a WHERE NOT EXISTS (SELECT 1 FROM t b WHERE b.k=a.k)").await,
        vec![vec![Some(99)]]
    );
}

#[tokio::test]
async fn null_aware_anti_never_runs_as_plain_anti() {
    let src = Arc::new(Source::default());
    let sql = "SELECT amount FROM t a WHERE k NOT IN (SELECT k FROM t b)";
    match plan(&src, sql).await {
        Ok(q) => assert!(q.run(Limits::default()).await.unwrap().batches.is_empty()),
        Err(e) => assert!(e.contains("null-aware"), "{e}"),
    }
}

#[tokio::test]
async fn windows_keep_partition_boundaries_peers_and_frames() {
    assert_eq!(values("SELECT amount, sum(amount) OVER(PARTITION BY k), rank() OVER(ORDER BY k NULLS LAST) FROM t ORDER BY amount").await,vec![
        vec![Some(5),Some(12),Some(2)],vec![Some(7),Some(12),Some(2)],
        vec![Some(11),Some(11),Some(1)],vec![Some(13),Some(13),Some(4)],vec![Some(99),Some(99),Some(5)]
    ]);
    assert_eq!(values("SELECT sum(amount) OVER(ORDER BY amount ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM t ORDER BY amount").await,
        vec![vec![Some(5)],vec![Some(12)],vec![Some(18)],vec![Some(24)],vec![Some(112)]]);
}

#[tokio::test]
async fn scalar_subqueries_reject_multiple_rows_and_map_empty_to_null() {
    assert_eq!(
        values("SELECT amount FROM t WHERE amount=(SELECT max(amount) FROM t)").await,
        vec![vec![Some(99)]]
    );
    assert_eq!(
        values("SELECT (SELECT amount FROM t WHERE k=0) FROM t WHERE k=1").await,
        vec![vec![None]]
    );
    let source = Arc::new(Source::default());
    let q = plan(&source, "SELECT (SELECT k FROM t) FROM t WHERE k=1")
        .await
        .unwrap();
    assert!(q.run(Limits::default()).await.is_err());
}

#[derive(Debug)]
struct Sequence {
    chunks: Vec<RecordBatch>,
    estimated: usize,
}

#[derive(Debug)]
struct Feeder(Vec<RecordBatch>);

#[async_trait::async_trait]
impl ExecutionOperator for Feeder {
    fn output_schema(&self) -> SchemaRef {
        self.0[0].schema()
    }
    async fn execute(&self, _: BatchStream) -> Result<BatchStream, ExecutionError> {
        Ok(Box::pin(futures::stream::iter(
            self.0.clone().into_iter().map(Ok),
        )))
    }
}

impl BoundInput for Sequence {
    fn schema(&self) -> SchemaRef {
        self.chunks[0].schema()
    }
    fn count_field(&self) -> Option<usize> {
        Some(0)
    }
    fn estimated_rows(&self) -> Option<usize> {
        Some(self.estimated)
    }
    fn scan(&self, r: ScanRequest) -> Result<Box<dyn ExecutionOperator>, String> {
        Ok(Box::new(Feeder(
            self.chunks
                .iter()
                .map(|batch| batch.project(&r.projection).unwrap())
                .collect(),
        )))
    }
}

fn seq(entries: &[Option<i64>], n: usize, estimate: usize) -> Arc<dyn BoundInput> {
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    let chunks = entries
        .chunks(n)
        .map(|chunk| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from(chunk.to_vec()))],
            )
            .unwrap()
        })
        .collect();
    Arc::new(Sequence {
        chunks,
        estimated: estimate,
    })
}

#[tokio::test]
async fn huge_sparse_key_span_and_duplicate_chains_preserve_bags_on_either_build_side() {
    let mut left = vec![Some(7); 129];
    let mut right = vec![Some(7); 73];
    left.extend([Some(i64::MIN), Some(i64::MAX), None, None, Some(99)]);
    right.extend([Some(i64::MAX), Some(i64::MIN), None, Some(11)]);
    for estimates in [[0, 9], [15, 1]] {
        let sources = [
            ("a".to_string(), seq(&left, 130, estimates[0])),
            ("b".to_string(), seq(&right, 77, estimates[1])),
        ];
        let query = NativeQuery::prepare(
            "SELECT count(a.k),count(b.k),count(*) FROM a FULL JOIN b ON a.k=b.k",
            sources,
        )
        .await
        .unwrap();
        let out = query.run(Limits::default()).await.unwrap();
        let batch = &out.batches[0];
        assert_eq!(out.receipt.operators.get("integer_hash_join"), Some(&1));
        for (i, n) in [129 * 73 + 3, 129 * 73 + 3, 129 * 73 + 7]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                batch
                    .column(i)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .value(0),
                n
            );
        }
    }
}

#[tokio::test]
async fn sorted_peers_and_limit_cross_source_batch_boundaries() {
    let input = seq(&[Some(5), Some(7), Some(1), Some(7), None], 2, 5);
    let query = NativeQuery::prepare(
        "SELECT k, rank() OVER(ORDER BY k) AS r FROM x ORDER BY k LIMIT 3 OFFSET 1",
        [("x".into(), input)],
    )
    .await
    .unwrap();
    let out = query.run(Limits::default()).await.unwrap();
    let x = &out.batches[0];
    assert_eq!(
        x.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[5, 7, 7]
    );
    assert_eq!(
        x.column(1)
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values(),
        &[2, 3, 3]
    );
}
use super::*;
use arrow_array::{Array, Int64Array};
use arrow_schema::{DataType, Field, Schema};
use proximadb_execution_contracts::{BatchStream, ExecutionError, ExecutionOperator};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Default)]
struct Source {
    opens: AtomicUsize,
    hints: AtomicUsize,
}

fn input_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("unused", DataType::Int64, true),
        Field::new("k", DataType::Int64, true),
        Field::new("amount", DataType::Int64, true),
    ]))
}

#[derive(Debug)]
struct Values(RecordBatch);

#[async_trait::async_trait]
impl ExecutionOperator for Values {
    fn output_schema(&self) -> SchemaRef {
        self.0.schema()
    }

    async fn execute(&self, _: BatchStream) -> Result<BatchStream, ExecutionError> {
        Ok(Box::pin(futures::stream::iter([Ok(self.0.clone())])))
    }
}

impl BoundInput for Source {
    fn count_field(&self) -> Option<usize> {
        Some(1)
    }
    fn schema(&self) -> SchemaRef {
        input_schema()
    }

    fn scan(&self, request: ScanRequest) -> Result<Box<dyn ExecutionOperator>, String> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        self.hints
            .fetch_add(usize::from(request.pruning.is_some()), Ordering::SeqCst);
        assert!(
            !request.projection.contains(&0),
            "unused field escaped pruning"
        );
        let batch = RecordBatch::try_new(
            self.schema(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
                Arc::new(Int64Array::from(vec![
                    Some(2),
                    None,
                    Some(2),
                    Some(1),
                    Some(3),
                ])),
                Arc::new(Int64Array::from(vec![5, 99, 7, 11, 13])),
            ],
        )
        .unwrap();
        // Deliberately ignore pruning. An exact residual is required.
        Ok(Box::new(Values(
            batch.project(&request.projection).unwrap(),
        )))
    }
}

async fn plan(input: &Arc<Source>, sql: &str) -> Result<NativeQuery, String> {
    NativeQuery::prepare(sql, [("t".into(), input.clone() as Arc<dyn BoundInput>)]).await
}

#[tokio::test]
async fn describe_is_lazy_and_a_pruning_hint_never_replaces_sql() {
    let source = Arc::new(Source::default());
    let query = plan(&source, "SELECT amount + 1 AS n FROM t WHERE k = 2")
        .await
        .unwrap();
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
    assert_eq!(query.schema().field(0).name(), "n");
    let result = query.run(Limits::default()).await.unwrap();
    assert_eq!(source.hints.load(Ordering::SeqCst), 1);
    assert_eq!(result.receipt.scans, 1);
    assert_eq!(result.receipt.rows_read, 5);
    let values = result
        .batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .iter()
        })
        .collect::<Vec<_>>();
    assert_eq!(values, [Some(6), Some(8)]);
}

#[tokio::test]
async fn errors_decline_before_any_input_opens() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT no_such FROM t",
        "SELECT k FROM missing",
        "SELECT k FROM t; SELECT k FROM t",
        "CREATE TABLE x AS SELECT k FROM t",
        "SELECT k INTO x FROM t",
        "DELETE FROM t",
        "EXPLAIN ANALYZE SELECT k FROM t",
        "SELECT * FROM t, not_bound",
    ] {
        assert!(plan(&source, sql).await.is_err(), "admitted {sql}");
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}
