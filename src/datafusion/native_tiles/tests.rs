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
                arrow::util::display::array_value_to_string(results.column(i), 0)
                    .unwrap()
                    .parse::<i64>()
                    .unwrap(),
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
        let (schema, _) = describe(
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
                            Some(
                                arrow::util::display::array_value_to_string(c, i)
                                    .unwrap()
                                    .parse::<i64>()
                                    .unwrap(),
                            )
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
async fn scalar_not_in_distinguishes_empty_null_and_duplicate_rhs() {
    for (predicate, expected) in [
        ("amount>=99", vec![]),
        ("amount <> 11", vec![]),
        ("amount < 10", vec![Some(11), Some(13)]),
        (
            "amount > 99",
            vec![Some(5), Some(7), Some(11), Some(13), Some(99)],
        ),
    ] {
        let sql = format!(
            "SELECT a.amount FROM t a WHERE a.k NOT IN (SELECT b.k FROM t b WHERE b.{predicate}) ORDER BY a.amount"
        );
        assert_eq!(
            values(&sql).await,
            expected.into_iter().map(|v| vec![v]).collect::<Vec<_>>(),
            "{sql}"
        );
    }
    // An ordinary NOT EXISTS must still retain the outer NULL.
    assert_eq!(
        values("SELECT a.amount FROM t a WHERE NOT EXISTS (SELECT 1 FROM t b WHERE a.k=b.k)").await,
        vec![vec![Some(99)]]
    );
    // Unproven tuple semantics must be refused before opening either input.
    let source = Arc::new(Source::default());
    assert!(
        plan(
            &source,
            "SELECT a.amount FROM t a WHERE (a.k,a.amount) NOT IN (SELECT b.k,b.amount FROM t b)"
        )
        .await
        .is_err()
    );
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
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
use proximadb_execution_contracts::{
    BatchStream, ExecutionError, ExecutionOperator, ScanFilterBinding,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Default)]
struct Source {
    scopes: std::sync::Mutex<Vec<Option<(uuid::Uuid, usize)>>>,
    opens: AtomicUsize,
    hints: AtomicUsize,
    binding: ScanFilterBinding,
}

fn input_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("unused", DataType::Int64, true),
        Field::new("k", DataType::Int64, true),
        Field::new("amount", DataType::Int64, true),
    ]))
}

#[derive(Debug)]
struct Values(RecordBatch, ScanFilterBinding);

#[async_trait::async_trait]
impl ExecutionOperator for Values {
    fn scan_filter_binding(&self) -> ScanFilterBinding {
        self.1
    }

    fn output_schema(&self) -> SchemaRef {
        self.0.schema()
    }

    async fn execute(&self, _: BatchStream) -> Result<BatchStream, ExecutionError> {
        Ok(Box::pin(futures::stream::iter([Ok(self.0.clone())])))
    }
}

impl BoundInput for Source {
    fn scan_scoped(
        &self,
        request: ScanRequest,
        execution: Option<super::ScanExecution>,
    ) -> Result<Box<dyn ExecutionOperator>, String> {
        self.scopes
            .lock()
            .unwrap()
            .push(execution.map(|s| (s.attempt_id, s.opening)));
        self.scan(request)
    }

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
            self.binding,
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
    assert_eq!(result.receipt.hinted_scans, 1);
    assert_eq!(
        serde_json::to_value(&result.receipt).unwrap()["filter_bindings"],
        serde_json::json!({"bound": 0, "declined": 0, "unreported": 1}),
        "A source that ignores the offered filter provided no binding evidence"
    );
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
async fn binding_is_counted_per_open_and_never_bypasses_the_residual() {
    use ScanFilterBinding::{Bound, Declined, Unreported};
    let inputs = [("b", Bound), ("d", Declined), ("u", Unreported)].map(|(name, binding)| {
        let source = Arc::new(Source {
            binding,
            ..Source::default()
        });
        (name.to_string(), source as Arc<dyn BoundInput>)
    });
    let sql = "SELECT k FROM b WHERE k=2 UNION ALL SELECT k FROM d WHERE k=2
               UNION ALL SELECT k FROM b WHERE k=2 UNION ALL SELECT k FROM u WHERE k=2
               UNION ALL SELECT k FROM u";
    let result = NativeQuery::prepare(sql, inputs)
        .await
        .unwrap()
        .run(Limits::default())
        .await
        .unwrap();
    assert_eq!(result.receipt.scans, 5);
    assert_eq!(result.receipt.hinted_scans, 4);
    assert_eq!(
        result.receipt.filter_bindings,
        FilterBindingCounts {
            bound: 2,
            declined: 1,
            unreported: 1
        }
    );
    // Even the two "bound" streams returned all five rows including NULL.
    assert_eq!(result.receipt.rows_read, 25);
    assert_eq!(
        result.batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        13
    );

    let source = Arc::new(Source {
        binding: Bound,
        ..Source::default()
    });
    let err = plan(&source, "SELECT k FROM t")
        .await
        .unwrap()
        .run(Limits::default())
        .await
        .err()
        .unwrap();
    assert!(err.contains("unsolicited scan filter"), "{err}");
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

#[tokio::test]
async fn signed_zero_and_nan_payloads_have_one_match_class_across_join_and_sets() {
    fn floats(keys: Vec<Option<f64>>) -> Arc<dyn BoundInput> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Float64, true)]));
        let estimated = keys.len();
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(arrow_array::Float64Array::from(keys))],
        )
        .unwrap();
        Arc::new(Sequence {
            chunks: vec![batch],
            estimated,
        })
    }
    let a = floats(vec![Some(0.), Some(-0.), Some(f64::NAN), None, Some(2.0)]);
    let b = floats(vec![
        Some(-0.),
        Some(f64::from_bits(0x7ff8_0000_0000_00ad)),
        None,
    ]);
    for (sql, n) in [
        ("SELECT a.k FROM a JOIN b ON a.k=b.k", 3),
        (
            "SELECT k FROM a WHERE EXISTS (SELECT k FROM b WHERE b.k=a.k)",
            3,
        ),
        (
            "SELECT k FROM a WHERE NOT EXISTS (SELECT k FROM b WHERE b.k=a.k)",
            2,
        ),
        ("SELECT k FROM a INTERSECT ALL SELECT k FROM b", 3),
        ("SELECT k FROM a EXCEPT ALL SELECT k FROM b", 2),
        (
            "SELECT a.k FROM a JOIN b ON a.k IS NOT DISTINCT FROM b.k",
            4,
        ),
    ] {
        let q = NativeQuery::prepare(sql, [("a".into(), a.clone()), ("b".into(), b.clone())])
            .await
            .unwrap();
        let out = q.run(Limits::default()).await.unwrap();
        assert_eq!(
            out.batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            n,
            "{sql}"
        );
    }
}

#[tokio::test]
async fn empty_grouping_sets_emit_only_grand_totals_including_duplicate_sets() {
    for (group, totals) in [
        ("ROLLUP(k)", 1),
        ("GROUPING SETS ((k),())", 1),
        ("GROUPING SETS ((k),(),())", 2),
        ("CUBE(k)", 1),
        ("k", 0),
    ] {
        let sql = format!("SELECT k,count(*),sum(amount) FROM t WHERE k=77 GROUP BY {group}");
        assert_eq!(
            values(&sql).await,
            vec![vec![None, Some(0), None]; totals],
            "{group}"
        );
    }
    assert_eq!(values("SELECT k,count(DISTINCT amount) FILTER (WHERE k IS NULL) FROM t WHERE k>100 GROUP BY ROLLUP(k)").await,
        vec![vec![None,Some(0)]]);
}

#[tokio::test]
async fn no_floating_roundoff_for_untyped_exact_literals() {
    assert_eq!(
        values("SELECT count(*) FROM t WHERE cast(amount AS decimal(7,2))*0.07=0.35").await,
        vec![vec![Some(1)]]
    );
    assert_eq!(
        decimal_row("SELECT CAST(1 AS DECIMAL(7,2))/3/7 AS x FROM t LIMIT 1").await,
        [Some("0.04761904761904761905".to_owned())]
    );
}

#[tokio::test]
async fn integer_sums_never_wrap() {
    for clause in ["", " OVER ()"] {
        let q = NativeQuery::prepare(
            &format!("SELECT sum(k){clause} AS total FROM t LIMIT 1"),
            [("t".into(), seq(&[Some(i64::MAX), Some(1)], 1, 2))],
        )
        .await
        .unwrap();
        let out = q.run(Limits::default()).await.unwrap();
        assert_eq!(
            arrow::util::display::array_value_to_string(out.batches[0].column(0), 0).unwrap(),
            "9223372036854775808"
        );
    }
}

#[tokio::test]
async fn unrepresentable_totals_and_unbounded_expansion_decline_cleanly() {
    for sql in [
        "SELECT SUM(CAST('99999999999999999999999999999999999999' AS DECIMAL(38,0))) FROM t",
        "SELECT SUM(CAST('99999999999999999999999999999999999999' AS DECIMAL(38,0))) OVER () FROM t",
        "SELECT sum(length(s)) FROM (SELECT repeat('x',CAST(amount AS INTEGER)*1024) AS s FROM t)",
        "SELECT amount FROM t WHERE length((SELECT repeat('x', CAST(amount AS INTEGER)*1024) FROM t WHERE amount=99))=101376",
    ] {
        let s = Arc::new(Source::default());
        if let Ok(q) = plan(&s, sql).await {
            assert!(
                q.run(Limits {
                    max_bytes: 1024,
                    ..Limits::default()
                })
                .await
                .is_err(),
                "{sql}"
            );
        }
    }
}

#[tokio::test]
async fn join_swaps_must_preserve_advertised_order_and_partition_peers() {
    let src = "FROM t a JOIN (SELECT k,amount FROM t ORDER BY amount LIMIT 5) b ON a.k=b.k";
    let top = format!("SELECT a.amount AS m,b.amount AS n {src} ORDER BY b.amount LIMIT 2");
    let rows = values(&top).await;
    assert_eq!(
        rows.iter().map(|r| r[1]).collect::<Vec<_>>(),
        vec![Some(5), Some(5)]
    );
    let win = format!(
        "SELECT b.amount,sum(a.amount) OVER(PARTITION BY b.amount) AS s {src} ORDER BY b.amount"
    );
    assert_eq!(
        values(&win).await,
        vec![
            vec![Some(5), Some(12)],
            vec![Some(5), Some(12)],
            vec![Some(7), Some(12)],
            vec![Some(7), Some(12)],
            vec![Some(11), Some(11)],
            vec![Some(13), Some(13)]
        ]
    );
    let right = src
        .replace("a JOIN", "a RIGHT JOIN")
        .replace("ORDER BY amount", "ORDER BY amount DESC");
    let sql = format!("SELECT a.amount AS m,b.amount AS n {right} ORDER BY b.amount DESC LIMIT 1");
    assert_eq!(values(&sql).await, [vec![None, Some(99)]]);
}

#[tokio::test]
async fn unimplemented_sql_semantics_are_never_ignored() {
    for sql in [
        "SELECT k FROM t TABLESAMPLE SYSTEM (0)",
        "SELECT k FROM t TABLESAMPLE BERNOULLI (0)",
        "SELECT k FROM t FOR SHARE",
        "SELECT k FROM (SELECT k FROM t FOR UPDATE SKIP LOCKED) ref",
        "WITH a AS (SELECT k FROM t FOR UPDATE) SELECT k FROM a",
        "SELECT k FROM t UNION ALL SELECT k FROM t TABLESAMPLE BERNOULLI (1)",
        "SELECT stddev(DISTINCT k) OVER () FROM t",
        "SELECT k>1,stddev(DISTINCT k),avg(amount) FROM t GROUP BY k>1",
        "SELECT k,avg(DISTINCT cast(amount AS decimal(7,2))) FROM t GROUP BY k",
        "SELECT k,avg(DISTINCT cast(amount AS decimal(7,2))) OVER(PARTITION BY k) FROM t",
        "SELECT k FROM t WHERE k < (SELECT avg(DISTINCT cast(amount AS decimal(7,2))) FROM t)",
    ] {
        let source = Arc::new(Source::default());
        assert!(plan(&source, sql).await.is_err(), "admitted {sql}");
        assert_eq!(source.opens.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn wide_averages_and_checked_sums_agree_for_groups_and_windows() {
    for p in [7, 25, 26, 38] {
        for clause in ["", " OVER ()"] {
            let q = format!(
                "SELECT avg(cast(amount AS decimal({p},2))){clause} AS m FROM t WHERE k IS NOT NULL AND amount<>7 LIMIT 1"
            );
            assert_eq!(
                decimal_row(&q).await,
                [Some("9.6666666666666667".into())],
                "{q}"
            );
        }
    }
    let q = NativeQuery::prepare(
        "SELECT k>0,sum(k) FROM t GROUP BY k>0",
        [("t".into(), seq(&[Some(i64::MAX), Some(1)], 1, 2))],
    )
    .await
    .unwrap();
    let out = q.run(Limits::default()).await.unwrap();
    assert_eq!(
        arrow::util::display::array_value_to_string(out.batches[0].column(1), 0).unwrap(),
        "9223372036854775808"
    );
}
#[derive(Debug)]
struct SlowReader {
    schema: SchemaRef,
    pulled: Arc<std::sync::atomic::AtomicBool>,
}
#[async_trait::async_trait]
impl ExecutionOperator for SlowReader {
    fn output_schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    async fn execute(&self, _: BatchStream) -> Result<BatchStream, ExecutionError> {
        let stop = self.pulled.clone();
        Ok(Box::pin(futures::stream::poll_fn(move |_cx| {
            stop.store(true, Ordering::SeqCst);
            std::task::Poll::Pending
        })))
    }
}
impl BoundInput for SlowReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn scan(&self, req: ScanRequest) -> Result<Box<dyn ExecutionOperator>, String> {
        Ok(Box::new(Self {
            schema: req.transport,
            pulled: self.pulled.clone(),
        }))
    }
}
#[derive(Debug)]
struct SingleSlot(SchemaRef);
#[async_trait::async_trait]
impl ExecutionOperator for SingleSlot {
    fn output_schema(&self) -> SchemaRef {
        self.0.clone()
    }
    async fn execute(&self, _: BatchStream) -> Result<BatchStream, ExecutionError> {
        let schema = self.0.clone();
        let mut buffers = Vec::<arrow::buffer::Buffer>::new();
        let mut i = 0;
        Ok(Box::pin(futures::stream::poll_fn(move |_cx| {
            if buffers.iter().any(|b| b.strong_count() > 1) {
                return std::task::Poll::Ready(Some(Err(ExecutionError::Execution(format!(
                    "slot occupied {:?}",
                    buffers.iter().map(|b| b.strong_count()).collect::<Vec<_>>()
                )))));
            }
            if i == 2 {
                return std::task::Poll::Ready(None);
            }
            buffers.clear();
            i += 1;
            let cols = schema
                .fields()
                .iter()
                .map(|_| {
                    let a = Int64Array::from(vec![i, i + 1, i + 2]);
                    buffers.push(a.values().inner().clone());
                    Arc::new(a) as arrow_array::ArrayRef
                })
                .collect();
            std::task::Poll::Ready(Some(
                Ok(RecordBatch::try_new(schema.clone(), cols).unwrap()),
            ))
        })))
    }
}
impl BoundInput for SingleSlot {
    fn schema(&self) -> SchemaRef {
        self.0.clone()
    }
    fn count_field(&self) -> Option<usize> {
        Some(1)
    }
    fn scan(&self, req: ScanRequest) -> Result<Box<dyn ExecutionOperator>, String> {
        Ok(Box::new(Self(req.transport)))
    }
}

#[tokio::test]
async fn cancellation_releases_a_pending_reader() {
    let pulled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader = Arc::new(SlowReader {
        schema: input_schema(),
        pulled: pulled.clone(),
    });
    let q = NativeQuery::prepare(
        "SELECT k FROM t",
        [("t".into(), reader as Arc<dyn BoundInput>)],
    )
    .await
    .unwrap();
    let watch = pulled.clone();
    let limits = Limits {
        cancelled: Arc::new(move || watch.load(Ordering::Acquire)),
        ..Default::default()
    };
    let r = tokio::time::timeout(std::time::Duration::from_secs(1), q.run(limits)).await;
    assert!(pulled.load(Ordering::Acquire));
    assert!(matches!(r,Ok(Err(e)) if e.contains("cancel")));
}

#[tokio::test]
async fn scalar_filters_return_single_slot_before_next_pull() {
    let q=NativeQuery::prepare("SELECT sum(amount) FILTER (WHERE k>0), min(amount) FILTER (WHERE k>0), count(*) FILTER (WHERE k>0) FROM t",
        [("t".into(),Arc::new(SingleSlot(input_schema())) as Arc<dyn BoundInput>)]).await.unwrap();
    let out = q.run(Limits::default()).await.unwrap();
    for (col, value) in ["15", "1", "6"].iter().enumerate() {
        assert_eq!(
            arrow::util::display::array_value_to_string(out.batches[0].column(col), 0).unwrap(),
            *value
        );
    }
    let src = Arc::new(Source::default());
    for sql in [
        "SELECT array_agg(amount) FROM t",
        "WITH c AS (SELECT amount,random() AS r FROM t) SELECT count(*) FROM c a JOIN c b ON a.amount=b.amount WHERE a.r=b.r",
    ] {
        assert!(plan(&src, sql).await.is_err());
    }
    assert_eq!(src.opens.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn bigint_average_and_ratios_of_sums_use_postgres_numeric() {
    // The type of the first division is fixed before the decimal
    // multiplier is encountered. SUM(bigint) must already be numeric.
    let r=decimal_row("SELECT avg(amount) AS mean_n, sum(amount)/sum(amount+1)/3.0*100 AS pct FROM t WHERE k IS NOT NULL AND amount<>7").await;
    assert_eq!(
        r,
        [
            Some("9.6666666666666667".into()),
            Some("30.208333333333333333".into())
        ]
    );
    let w = decimal_row(
        "SELECT avg(amount) OVER () AS mean_n FROM t WHERE k IS NOT NULL AND amount<>7 LIMIT 1",
    )
    .await;
    assert_eq!(w, [Some("9.6666666666666667".into())]);
}

fn text_source(rows: usize, width: usize, estimate: usize) -> Arc<dyn BoundInput> {
    let text = "x".repeat(width);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("s", DataType::Utf8, false),
    ]));
    let chunk = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1; rows])),
            Arc::new(arrow_array::StringArray::from_iter_values(
                std::iter::repeat_n(text, rows),
            )),
        ],
    )
    .unwrap();
    Arc::new(Sequence {
        chunks: vec![chunk],
        estimated: estimate,
    })
}

#[tokio::test]
async fn scalar_and_streamed_results_are_charged_while_consumers_run() {
    // The final count is small. The scalar string, computed projection,
    // and fanout of the build-side string all have live intermediate bytes.
    for (sql, bytes) in [
        (
            "SELECT count(*) FROM a WHERE length((SELECT s FROM b))>100",
            32 * 1024,
        ),
        (
            "SELECT count(*) FROM (SELECT upper(s) AS string_value FROM b) d WHERE length(string_value)>1",
            32 * 1024,
        ),
        (
            "SELECT sum(length(b.s)) FROM a JOIN b ON a.k=b.k",
            1024 * 1024,
        ),
    ] {
        let q = NativeQuery::prepare(
            sql,
            [
                ("a".into(), seq(&[Some(1); 32], 32, 32)),
                ("b".into(), text_source(1, 100 * 1024, 1)),
            ],
        )
        .await
        .unwrap();
        let result = q
            .run(Limits {
                max_bytes: bytes,
                ..Default::default()
            })
            .await;
        assert!(
            matches!(&result,Err(e) if e.contains("memory budget")),
            "uncharged {sql}"
        );
    }
}

#[tokio::test]
async fn conditional_sum_division_respects_the_declared_integer_width() {
    let sql = "SELECT a/b AS whole, a*1.000/b AS fraction, wide/b AS from_bigint FROM (
        SELECT SUM(CASE WHEN k=1 THEN CAST(amount AS INTEGER) ELSE 0 END) a,
               SUM(CASE WHEN k=3 THEN CAST(amount AS INTEGER) ELSE 0 END) b,
               SUM(CASE WHEN amount=11 THEN CAST(amount AS INTEGER) ELSE CAST(0 AS BIGINT) END) wide
        FROM t) AS group_sums";
    let r = decimal_row(sql).await;
    assert_eq!(
        r,
        [
            Some("0".into()),
            Some("0.84615384615384615385".into()),
            Some("0.84615384615384615385".into())
        ]
    );
}

mod display;
mod inspection;
mod semantics;

#[tokio::test]
async fn parameter_types_come_from_the_bound_columns_before_text_substitution() {
    use datafusion::catalog::empty::EmptyTable;
    let schema = Arc::new(Schema::new(vec![
        Field::new("d", DataType::Decimal128(8, 2), true),
        Field::new("i", DataType::Int32, true),
        Field::new("day", DataType::Date32, false),
    ]));
    for (sql, wanted) in [
        (
            "SELECT d FROM t WHERE d=$1",
            vec![DataType::Decimal128(8, 2)],
        ),
        (
            "SELECT d FROM t WHERE $1=d AND i=$2",
            vec![DataType::Decimal128(8, 2), DataType::Int32],
        ),
        (
            "SELECT d FROM t WHERE d IN ($1,$2)",
            vec![DataType::Decimal128(8, 2); 2],
        ),
        (
            "SELECT d FROM t WHERE d BETWEEN $1 AND $2",
            vec![DataType::Decimal128(8, 2); 2],
        ),
        (
            "SELECT x.d FROM public.t x WHERE x.day=$1",
            vec![DataType::Date32],
        ),
        (
            "SELECT $1::numeric AS price FROM t",
            vec![DataType::Decimal128(38, 0)],
        ),
        ("SELECT d FROM t WHERE i=$1::bigint", vec![DataType::Int64]),
        (
            "SELECT d FROM t WHERE i BETWEEN $1::bigint AND $2::bigint",
            vec![DataType::Int64; 2],
        ),
        ("SELECT d FROM t WHERE day=$1::date", vec![DataType::Date32]),
    ] {
        let source = Arc::new(EmptyTable::new(schema.clone())) as Arc<dyn TableProvider>;
        let got = super::parameter_types(sql, vec![("t".to_owned(), source)])
            .await
            .unwrap();
        for (i, t) in wanted.into_iter().enumerate() {
            assert_eq!(got.get(&format!("${}", i + 1)), Some(&Some(t)), "{sql}");
        }
    }
}

#[tokio::test]
async fn explicit_text_is_not_a_lossy_decimal_predicate() {
    for sql in [
        "SELECT amount FROM t WHERE cast(amount AS decimal(8,2))=CAST('5.001' AS text)",
        "SELECT amount FROM t WHERE cast(amount AS decimal(8,2)) IN (CAST('5.001' AS varchar))",
    ] {
        let source = Arc::new(Source::default());
        assert!(plan(&source, sql).await.is_err(), "{sql}");
        assert_eq!(source.opens.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn cancellation_and_scalar_cardinality_keep_typed_causes() {
    for (sql, cancelled, cause) in [
        (
            "SELECT (SELECT amount FROM t) FROM t LIMIT 1",
            false,
            NativeFailure::Cardinality,
        ),
        ("SELECT k FROM t", true, NativeFailure::Cancelled),
    ] {
        let q = plan(&Arc::new(Source::default()), sql).await.unwrap();
        let res = q
            .run_typed(Limits {
                cancelled: Arc::new(move || cancelled),
                ..Limits::default()
            })
            .await;
        let Err(datafusion::error::DataFusionError::External(error)) = res else {
            panic!("missing typed error for {sql}")
        };
        assert_eq!(error.downcast_ref::<NativeFailure>(), Some(&cause));
    }
}

#[tokio::test]
async fn result_labels_follow_sql_syntax_for_both_description_and_rows() {
    for (sql, want) in [
        (
            "SELECT substr('abcd',1,2), substring('abcd' FROM 2 FOR 2) FROM t",
            vec!["substr", "substring"],
        ),
        (
            "SELECT avg(k),avg(amount),sum(k),sum(amount),count(*) FROM t",
            vec!["avg", "avg", "sum", "sum", "count"],
        ),
        (
            "SELECT t.k, amount+1, amount/2.0, \"amount\" AS \"Original\", 7::int,cast(k as int) FROM t",
            vec!["k", "?column?", "?column?", "Original", "int4", "k"],
        ),
        (
            "SELECT round(avg(k),2),sum(k)/3 AS n FROM t UNION ALL SELECT avg(amount),sum(amount) FROM t",
            vec!["round", "n"],
        ),
        (
            "SELECT a.*, k+1 FROM (SELECT k,amount FROM t) a LIMIT 1",
            vec!["k", "amount", "?column?"],
        ),
    ] {
        let source = Arc::new(Source::default());
        let (fields, _) = describe(
            sql,
            vec![(
                "t".into(),
                Arc::new(datafusion::catalog::empty::EmptyTable::new(source.schema())),
            )],
        )
        .await
        .unwrap();
        let names = |s: &SchemaRef| {
            s.fields()
                .iter()
                .map(|f| f.name().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&fields), want, "{sql}");
        let q = plan(&source, sql).await.unwrap();
        assert_eq!(names(&q.schema()), want);
        let out = q.run(Limits::default()).await.unwrap();
        for batch in out.batches {
            assert_eq!(names(&batch.schema()), want);
        }
    }
}

#[tokio::test]
async fn untyped_projection_widths_do_not_change_positional_ordering() {
    let source = Arc::new(Source::default());
    let q = plan(
        &source,
        "SELECT 0 AS g, 1 AS b, amount AS n FROM t ORDER BY 3 DESC LIMIT 1",
    )
    .await
    .unwrap();
    assert_eq!(q.schema().field(0).data_type(), &DataType::Int32);
    assert_eq!(q.schema().field(1).data_type(), &DataType::Int32);
    let out = q.run(Limits::default()).await.unwrap();
    assert_eq!(
        out.batches[0]
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        99
    );
}

#[tokio::test]
async fn exact_statistics_cover_masks_nulls_and_high_offset_inputs() {
    let result = decimal_row(
        "SELECT stddev_samp(amount), stddev_pop(amount),
        variance(amount), var_pop(amount), stddev(amount+9007199254740992),
        stddev(cast(amount AS DECIMAL(8,2))*0.01),
        stddev_samp(amount) filter (where amount<99) AS sample_trimmed,
        stddev_pop(amount) filter (where amount<99) AS pop_trimmed FROM t",
    )
    .await;
    assert_eq!(
        result,
        [
            "40.3732584763726991",
            "36.1109401705355769",
            "1630",
            "1304",
            "40.3732584763726991",
            "0.4037325847637269914",
            "3.6514837167011074",
            "3.1622776601683793"
        ]
        .map(|x| Some(x.to_string()))
    );
    let result=decimal_row("SELECT stddev(k) FILTER(WHERE k IS NULL),var_samp(k) FILTER(WHERE amount=5),
        stddev_pop(k) FILTER(WHERE amount=5),var_pop(k) FILTER(WHERE k IS NULL) FROM t GROUP BY amount>0").await;
    assert_eq!(result, [None, None, Some("0".to_string()), None]);
    assert_eq!(
        decimal_row("SELECT stddev(amount) OVER () FROM t LIMIT 1").await,
        [Some("40.3732584763726991".to_owned())]
    );
    let p = plan(
        &Arc::new(Source::default()),
        "SELECT stddev(amount),stddev(k::double precision) FROM t",
    )
    .await
    .unwrap();
    assert_eq!(p.schema().field(0).data_type(), &numeric::OUTPUT);
    assert_eq!(p.schema().field(1).data_type(), &DataType::Float64);
}

#[tokio::test]
async fn exact_aggregate_arithmetic_preserves_scale_across_derived_tables() {
    for sql in [
        "SELECT stddev_samp(amount)/avg(amount),avg(amount)/7 FROM t",
        "SELECT d/m,m/7 FROM (SELECT stddev(amount) d,avg(amount) m FROM t GROUP BY amount>0) s WHERE d/m>1",
        "WITH s AS (SELECT stddev(amount) d,avg(amount) m FROM t) SELECT d/m,m/7 FROM s",
    ] {
        assert_eq!(
            decimal_row(sql).await,
            ["1.4953058694952852", "3.8571428571428571"].map(|x| Some(x.to_string())),
            "{sql}"
        );
    }
    assert_eq!(
        decimal_row("SELECT d/m FROM (SELECT stddev(amount)*1.000 d,avg(amount) m FROM t) s").await,
        [Some("1.4953058694952851519".to_string())]
    );
}

#[tokio::test]
async fn derived_scale_preserves_zero_and_explicit_precision() {
    let r = decimal_row("SELECT (avg(0)+7)/3, (stddev_pop(0)+7)/3, (0.00/1000+7)/3 FROM t").await;
    assert_eq!(
        r,
        [
            "2.33333333333333333333",
            "2.3333333333333333",
            "2.33333333333333333333"
        ]
        .map(|x| Some(x.to_owned()))
    );
    let r =
        decimal_row("SELECT (v+7)/3 FROM (SELECT CAST(0 AS DECIMAL(38,24)) AS v FROM t LIMIT 1) s")
            .await;
    assert_eq!(r, [Some("2.333333333333333333333333".to_owned())]);
    let r = decimal_row("SELECT (m+7)/3 FROM (SELECT avg(0) AS m FROM t) s").await;
    assert_eq!(r, [Some("2.33333333333333333333".to_owned())]);
}

#[tokio::test]
async fn hidden_scale_never_affects_visibility_or_group_keys() {
    let q=plan(&Arc::new(Source::default()),"SELECT * FROM (SELECT avg(amount) m, stddev(amount) d, 1 AS __px_private_scale_12 FROM t GROUP BY amount>0) s WHERE d/m>1 ORDER BY d/m").await.unwrap();
    assert_eq!(q.schema().fields().len(), 3);
    let out = q.run(Limits::default()).await.unwrap();
    assert_eq!(out.receipt.scans, 1);
    assert_eq!(out.batches[0].num_columns(), 3);
    assert_eq!(out.batches[0].num_rows(), 1);
    assert_eq!(decimal_row("SELECT d/m FROM (SELECT avg(amount) FILTER(WHERE k IS NULL) m, stddev(amount) FILTER(WHERE k IS NULL) d FROM t) x").await,[None]);
}

#[tokio::test]
async fn high_scale_division_never_loses_digits_and_fixed_width_text_cannot_be_ignored() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT 1.0/3::decimal(38,25) FROM t LIMIT 1",
        "SELECT count(*) FROM t WHERE cast(amount AS varchar(1))='1'",
        "SELECT 'abc'::varchar(2) FROM t",
        "SELECT 'a'::character(3)='a  ' FROM t",
        "SELECT cast('a' AS CHAR) FROM t",
    ] {
        assert!(plan(&source, sql).await.is_err(), "admitted {sql}");
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn integer_literals_are_width_stable_under_parens_and_signs() {
    for value in ["(1)", "+1", "+(1)", "((+1))", "(-1)", "-(1)"] {
        let sql = format!("SELECT sum({value})/2 FROM t");
        let expected = if value.contains('-') { "-2" } else { "2" };
        assert_eq!(
            decimal_row(&sql).await,
            [Some(expected.to_string())],
            "{sql}"
        );
    }
}

#[tokio::test]
async fn scale_follows_the_selected_branch_and_unconstrained_numeric_casts() {
    for expr in [
        "coalesce(avg(amount),0)",
        "(avg(amount))::numeric",
        "CASE WHEN min(amount)>0 THEN avg(amount) ELSE 1.00 END",
        "coalesce(avg(amount) FILTER(WHERE amount>500),avg(amount))",
        "nullif(avg(amount),1)",
    ] {
        let sql = format!("SELECT count(*) FROM t HAVING avg(amount)/7={expr}/7");
        assert_eq!(decimal_row(&sql).await, [Some("5".into())], "{sql}");
    }
    for expr in [
        "coalesce(avg(amount) FILTER(WHERE amount>500),7)",
        "CASE WHEN min(amount)<0 THEN avg(amount) ELSE 7 END",
    ] {
        let sql = format!("SELECT {expr}/3 FROM t");
        assert_eq!(
            decimal_row(&sql).await,
            [Some("2.3333333333333333".into())],
            "{sql}"
        );
    }
}

#[tokio::test]
async fn scalar_subquery_mean_does_not_multiply_twenty_four_padding_places() {
    let sql = "SELECT count(*) FROM t WHERE amount>1.2*(SELECT avg(amount) FROM t)";
    assert_eq!(decimal_row(sql).await, [Some("1".into())]);
    let sql =
        "SELECT count(*) FROM t i WHERE i.amount>0.9*(SELECT avg(j.amount) FROM t j WHERE i.k=j.k)";
    assert_eq!(decimal_row(sql).await, [Some("3".into())]);
    let sql = "SELECT count(*) FROM (SELECT 1.0/3 AS x FROM t) q WHERE x/7 = 1.0/3/7";
    assert_eq!(decimal_row(sql).await, [Some("5".into())]);
    let sql = "SELECT (SELECT avg(amount) FROM t)/7 FROM t LIMIT 1";
    assert_eq!(decimal_row(sql).await, [Some("3.8571428571428571".into())]);
}

#[tokio::test]
async fn exact_statistics_reject_nontransportable_inputs_and_timestamp_precision() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT avg(cast(amount AS decimal(38,25))) FROM t",
        "SELECT timestamp '2024-01-01 00:00:00.123456789' FROM t",
        "SELECT CAST('2024-01-01 00:00:00.123456789' AS timestamp) FROM t",
    ] {
        assert!(plan(&source, sql).await.is_err(), "{sql}");
    }
}

#[tokio::test]
async fn date_subtraction_and_date_part_keep_postgres_widths() {
    assert_eq!(
        decimal_row("SELECT sum(date '2022-02-01'-date '2022-01-01')/2 FROM t").await,
        [Some("77".into())]
    );
    assert_eq!(
        decimal_row("SELECT date_part('year',date '1999-01-01')/2 FROM t LIMIT 1").await,
        [Some("999.5".into())]
    );
}

#[tokio::test]
async fn aggregate_filter_excludes_rows_before_argument_evaluation() {
    for sql in [
        "SELECT sum(amount/(k-1)) FILTER (WHERE k>1) FROM t",
        "SELECT sum(amount/(k-1)) FILTER (WHERE k>1) FROM t GROUP BY amount>0",
    ] {
        assert_eq!(decimal_row(sql).await, [Some("18".into())], "{sql}");
    }
}

#[tokio::test]
async fn concat_ws_charges_each_possible_delimiter_copy() {
    let args = std::iter::repeat_n("k::text", 16)
        .collect::<Vec<_>>()
        .join(",");
    let sql = format!("SELECT sum(length(concat_ws(s,{args}))) FROM y");
    let q = NativeQuery::prepare(&sql, [("y".into(), text_source(10, 1024, 10))])
        .await
        .unwrap();
    assert!(
        q.run(Limits {
            max_bytes: 65536,
            ..Limits::default()
        })
        .await
        .is_err()
    );
}

#[tokio::test]
async fn mixed_sets_decline_before_the_outer_expression_can_use_the_left_type() {
    let source = Arc::new(Source::default());
    for op in ["EXCEPT", "INTERSECT", "INTERSECT ALL", "EXCEPT ALL"] {
        let sql = format!("SELECT x/2 FROM (SELECT 1 AS x FROM t {op} SELECT 1.0 AS y FROM t) q");
        assert!(plan(&source, &sql).await.is_err(), "{sql}");
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn display_scale_can_cross_a_join_and_a_window() {
    for sql in [
        "SELECT x/7 FROM (SELECT 1.0/3 x FROM t) q JOIN t b ON q.x>0 AND b.k>0 LIMIT 1",
        "SELECT x/7 FROM (SELECT 1.0/3 x FROM t) q JOIN t b ON b.k=1 LIMIT 1",
        "SELECT x/7 FROM (SELECT row_number() OVER(ORDER BY k) i, x FROM (SELECT k, 1.0/3 x FROM t) q) w WHERE i=1",
    ] {
        assert_eq!(
            decimal_row(sql).await,
            [Some("0.04761904761904761905".to_string())],
            "{sql}"
        );
    }
}

#[tokio::test]
async fn nested_window_and_grouped_numeric_results_keep_their_scale() {
    for sql in [
        "SELECT m/7 FROM (SELECT avg(amount) OVER() m FROM t) x LIMIT 1",
        "SELECT m/7 FROM (SELECT avg(amount) OVER(PARTITION BY amount>0) m FROM t) x LIMIT 1",
    ] {
        assert_eq!(
            decimal_row(sql).await,
            [Some("3.8571428571428571".into())],
            "{sql}"
        );
    }
}

#[tokio::test]
async fn sum_carries_the_maximum_nonnull_scale_through_grouping_and_filters() {
    for sql in [
        "SELECT m/7 FROM (SELECT sum(1.0/3) OVER () AS m FROM t) q LIMIT 1",
        "SELECT sum(1.0/3)/7 FROM t",
        "SELECT sum(x)/7 FROM (SELECT 1.0/3 AS x FROM t) q",
        "SELECT sum(x)/7 FROM (SELECT 1.0/3 AS x FROM t) q GROUP BY x>0",
        "SELECT sum(1.0/3) FILTER(WHERE amount>0)/7 FROM t",
    ] {
        assert_eq!(
            decimal_row(sql).await,
            [Some("0.23809523809523809524".into())],
            "{sql}"
        );
    }
}

#[tokio::test]
async fn negating_a_derived_numeric_keeps_its_scale() {
    assert_eq!(
        decimal_row("SELECT count(*) FROM t HAVING -avg(amount)/7 + avg(amount)/7 = 0").await,
        [Some("5".into())]
    );
}

#[tokio::test]
async fn reject_unproven_scale_survivors_before_scanning() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT count(*) FROM t HAVING min(1.0/3)/7=1.0/3/7",
        "SELECT count(*) FROM t HAVING max(1.0/3)/7=1.0/3/7",
        "SELECT x/7 FROM (SELECT DISTINCT 1.0/3 AS x FROM t) q",
        "SELECT x/7 FROM (SELECT 1.0/3 AS x FROM t GROUP BY x) q",
        "SELECT x/7 FROM (SELECT 1.0/3 AS x FROM t UNION SELECT 1.0/3 FROM t) q",
        "SELECT x/7 FROM (SELECT first_value(1.0/3) OVER() AS x FROM t) q",
        "SELECT x/7 FROM (SELECT lag(1.0/3) OVER() AS x FROM t) q",
    ] {
        assert!(
            plan(&source, sql).await.is_err(),
            "would use a padded value for {sql}"
        );
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn window_filter_protects_its_arguments_and_counts_only_included_rows() {
    for (expr, want) in [
        ("sum(amount/(k-1)) FILTER(WHERE k>1) OVER()", "18"),
        ("count(*) FILTER(WHERE amount>50) OVER()", "1"),
        ("count(k) FILTER(WHERE amount>50) OVER()", "0"),
    ] {
        let sql = format!("SELECT {expr} FROM t LIMIT 1");
        assert_eq!(decimal_row(&sql).await, [Some(want.to_string())], "{sql}");
    }
}

#[tokio::test]
async fn union_all_retains_per_branch_scales_for_year_total_ratios() {
    let sql = "WITH y AS (SELECT sum(CAST(amount AS DECIMAL(7,2))/2) s FROM t UNION ALL SELECT sum(CAST(amount AS DECIMAL(7,2))/2) s FROM t) SELECT count(*) FROM y WHERE s/7 = 9.6428571428571429";
    assert_eq!(decimal_row(sql).await, [Some("2".into())]);
    let sql = "WITH y AS (SELECT 1.0/3 AS s FROM t UNION ALL SELECT CAST(7 AS decimal(8,1)) FROM t) SELECT count(*) FROM y WHERE s/7 = 1.0/3/7 OR s/3 = 7.0/3";
    assert_eq!(decimal_row(sql).await, [Some("10".into())]);
}

#[tokio::test]
async fn signed_array_negation_never_wraps_the_minimum() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT -(amount - 5 + '-9223372036854775808'::bigint) FROM t WHERE amount=5",
        "SELECT -(amount::int-5+'-2147483648'::int) FROM t",
    ] {
        let query = plan(&source, sql).await.unwrap();
        assert!(
            query.run(Limits::default()).await.is_err(),
            "silent wrap {sql}"
        );
    }
}

#[tokio::test]
async fn repeated_typed_parameter_values_can_share_a_postgres_label() {
    let source = Arc::new(Source::default());
    for val in ["NULL", "'1'"] {
        let sql = format!("SELECT CAST({val} AS INTEGER), CAST({val} AS INTEGER) FROM t LIMIT 1");
        let q = plan(&source, &sql).await.unwrap();
        let out = q.run(Limits::default()).await.unwrap();
        let b = &out.batches[0];
        assert_eq!(b.num_columns(), 2);
        for col in b.schema().fields() {
            assert_eq!(col.data_type(), &DataType::Int32);
            assert_eq!(col.name(), "int4");
        }
    }
}

#[test]
fn prepared_names_apply_the_original_slots_around_one_expanding_wildcard() {
    use crate::datafusion::logical_lowering::result_labels::Labels;
    let mut names = ["int4", "k", "amount", "int4"].map(String::from);
    let labels = Labels::from_prepared("SELECT $1,t.*,$2 FROM t").unwrap();
    assert!(labels.assign(names.len(), |i, name| names[i] = name.into()));
    assert_eq!(names, ["?column?", "k", "amount", "?column?"]);
    let ambiguous = Labels::from_prepared("SELECT a.*,$1,b.* FROM a,b").unwrap();
    assert!(!ambiguous.assign(names.len(), |_, _| panic!("partial renaming")));
}

#[tokio::test]
async fn profile_is_redacted_repeatable_and_distinguishes_scan_occurrences() {
    let source = Arc::new(Source::default());
    let sql = "SELECT amount AS private_label FROM t WHERE k = 741258963
               UNION ALL SELECT amount FROM t WHERE k = 741258963";
    let query = plan(&source, sql).await.unwrap();
    let profile = query.profile().unwrap();
    let json = serde_json::to_string(&profile).unwrap();
    assert!(!json.contains("741258963") && !json.contains("private_label"));
    assert!(!json.contains("amount"));
    assert_eq!(profile.version, 1);
    assert_eq!(profile.shape_sha256.len(), 64);
    assert_eq!(profile.nodes[0].parent, None);
    for (index, node) in profile.nodes.iter().enumerate() {
        assert_eq!(node.id, index);
        if node.operator == "scan" {
            assert_eq!(node.partitions, 1);
        }
        if index > 0 {
            assert!(node.parent.unwrap() < index);
        }
    }
    let scans = profile
        .nodes
        .iter()
        .filter(|n| n.operator == "scan")
        .collect::<Vec<_>>();
    assert_eq!(scans.len(), 2);
    assert_ne!(scans[0].id, scans[1].id);
    let union = profile
        .nodes
        .iter()
        .find(|n| n.operator == "union_all")
        .unwrap();
    assert_eq!(union.partitions, 2);
    assert!(scans.iter().all(|node| node.hint_offered == Some(true)));
    let changed_literal = plan(&source, &sql.replace("741258963", "2")).await.unwrap();
    assert_eq!(profile, changed_literal.profile().unwrap());
    let smaller = plan(&source, "SELECT k FROM t").await.unwrap();
    assert_ne!(
        profile.shape_sha256,
        smaller.profile().unwrap().shape_sha256
    );
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
    let actual = query.run(Limits::default()).await.unwrap();
    assert_eq!(actual.receipt.scans, 2);
    assert_eq!(source.opens.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn scan_occurrences_are_local_to_execution_even_on_one_binding() {
    let source = Arc::new(Source::default());
    let sql = "SELECT k FROM t WHERE k=2 UNION ALL SELECT k FROM t WHERE k=1";
    let a = uuid::Uuid::from_u128(1);
    let b = uuid::Uuid::from_u128(2);
    for attempt in [Some(a), None, Some(b)] {
        plan(&source, sql)
            .await
            .unwrap()
            .run_for_attempt(Limits::default(), attempt)
            .await
            .unwrap();
    }
    assert_eq!(
        *source.scopes.lock().unwrap(),
        [
            Some((a, 1)),
            Some((a, 2)),
            None,
            None,
            Some((b, 1)),
            Some((b, 2))
        ]
    );
}

#[tokio::test]
async fn bigint_sum_uses_bounded_batch_scratch_and_preserves_wide_totals() {
    // One full batch plus a partial one. The final answer needs more than 64 bits.
    let mut data = vec![Some(i64::MAX); 1027];
    data[0] = None;
    data[1024] = Some(i64::MIN);
    // The planner discards immaterial ordering for this checked sum.
    for sql in [
        "SELECT sum(k) AS total FROM t",
        "SELECT sum(k ORDER BY k) AS total FROM t",
    ] {
        let plan = NativeQuery::prepare(sql, [("t".into(), seq(&data, 1024, data.len()))])
            .await
            .unwrap();
        // The scan is already paid for. 32 KiB covers the standard batch
        // reservation, but cannot also hold a Decimal256 vector of 1024 rows.
        let out = plan
            .run(Limits {
                max_bytes: 32 << 10,
                ..Limits::default()
            })
            .await
            .unwrap();
        let value = out.batches[0].column(0);
        assert_eq!(value.data_type(), &DataType::Decimal128(38, 0));
        let total: i128 = data.iter().flatten().copied().map(i128::from).sum();
        assert_eq!(
            arrow::util::display::array_value_to_string(value, 0).unwrap(),
            total.to_string()
        );
    }
}

#[tokio::test]
async fn bigint_sum_preserves_nulls_and_separate_aggregate_policies() {
    let data = [None, None, Some(-5), Some(8), Some(8), None];
    for (sql, expected) in [
        ("SELECT sum(k) FROM t WHERE k IS NULL", vec![None]),
        ("SELECT sum(k) FROM t WHERE k > 8", vec![None]),
        (
            "SELECT sum(k), sum(DISTINCT k), sum(k) FILTER (WHERE k < 0), count(k) FROM t",
            vec![Some("11"), Some("3"), Some("-5"), Some("3")],
        ),
        (
            "SELECT sum(k), sum(k+1) FROM t",
            vec![Some("11"), Some("14")],
        ),
    ] {
        let out = NativeQuery::prepare(sql, [("t".into(), seq(&data, 2, data.len()))])
            .await
            .unwrap()
            .run(Limits::default())
            .await
            .unwrap();
        let b = &out.batches[0];
        assert_eq!(b.num_columns(), expected.len());
        for (column, want) in b.columns().iter().zip(expected) {
            let actual = (!column.is_null(0))
                .then(|| arrow::util::display::array_value_to_string(column, 0).unwrap());
            assert_eq!(actual.as_deref(), want, "{sql}");
        }
    }
}

#[tokio::test]
async fn bigint_subtotals_keep_the_reservation_boundary() {
    // Fit the standard batch and either the subtotal or accumulator
    // alone. A successful reduction must reserve both at the same time.
    let one_temporary = size_of::<arrow_array::Decimal256Array>() + 128;
    for (sql, cap) in [
        ("SELECT sum(k) FROM t", (24 << 10) + one_temporary),
        ("SELECT sum(DISTINCT k) FROM t", 32 << 10),
        ("SELECT sum(k) FILTER (WHERE k > 1) FROM t", 32 << 10),
    ] {
        let q = NativeQuery::prepare(sql, [("t".into(), seq(&[Some(2); 1024], 1024, 1024))])
            .await
            .unwrap();
        let error = q
            .run(Limits {
                max_bytes: cap,
                ..Limits::default()
            })
            .await
            .err()
            .expect("reservation required");
        assert!(
            error.contains("native statement memory budget"),
            "{sql}: {error}"
        );
    }
}
