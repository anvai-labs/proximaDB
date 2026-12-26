//! PostgreSQL comparison, typing and resource-limit regressions.
use super::*;

// Stock PostgreSQL 19 groups signed zero as peers in an ordinary window,
// even when a secondary key must distinguish them in the final output.
#[tokio::test]
async fn floating_sort_keys_preserve_the_original_payload_and_share_window_peers() {
    use arrow_array::{ArrayRef, Float64Array};
    let f = Arc::new(Float64Array::from(vec![-0.0, 1.0, 0.0, -1.0])) as ArrayRef;
    let k = Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef;
    let b = RecordBatch::try_from_iter([("f", f), ("k", k)]).unwrap();
    let t = Arc::new(Sequence {
        chunks: vec![b.slice(0, 2), b.slice(2, 2)],
        estimated: 4,
    }) as Arc<dyn BoundInput>;
    for suffix in ["", " LIMIT 3"] {
        let sql = format!(
            "SELECT f, k, count(*) OVER (PARTITION BY f) AS n,
        rank() OVER (ORDER BY f) AS r, sum(k) OVER (ORDER BY f) AS s
        FROM t ORDER BY f, k DESC{suffix}"
        );
        let out = NativeQuery::prepare(&sql, [("t".into(), t.clone())])
            .await
            .unwrap()
            .run(Limits::default())
            .await
            .unwrap();
        let b = &out.batches[0];
        let f = b.column(0).as_any().downcast_ref::<Float64Array>().unwrap();
        let expected = [
            (-1.0_f64, 4, 1, 1, 4),
            (0.0, 3, 2, 2, 8),
            (-0.0, 1, 2, 2, 8),
            (1.0, 2, 1, 4, 10),
        ];
        assert_eq!(b.num_rows(), if suffix.is_empty() { 4 } else { 3 });
        for (row, (x, key, count, rank, amount)) in
            expected.into_iter().take(b.num_rows()).enumerate()
        {
            assert_eq!(f.value(row).to_bits(), x.to_bits());
            for (col, expected) in [key, count, rank, amount].into_iter().enumerate() {
                assert_eq!(
                    arrow::util::display::array_value_to_string(b.column(col + 1), row).unwrap(),
                    expected.to_string(),
                    "{sql}: row {row} column {col}"
                );
            }
        }
    }
}

#[tokio::test]
async fn empty_plans_preserve_schema_and_global_reduction_without_opening_readers() {
    for (sql, expected) in [
        ("SELECT k FROM t WHERE false", None),
        ("SELECT k FROM t LIMIT 0", None),
        (
            "SELECT count(*) FROM t WHERE k = CAST(NULL AS BIGINT)",
            Some(0),
        ),
        ("SELECT count(*) FROM t WHERE false", Some(0)),
    ] {
        let source = Arc::new(Source::default());
        let q = plan(&source, sql).await.unwrap();
        assert_eq!(q.schema().fields().len(), 1);
        let out = q.run(Limits::default()).await.unwrap();
        assert_eq!(source.opens.load(Ordering::SeqCst), 0, "{sql}");
        assert_eq!(out.receipt.scans, 0);
        let actual = out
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
        assert_eq!(actual, expected.into_iter().map(Some).collect::<Vec<_>>());
    }
}

#[tokio::test]
async fn computed_sort_and_window_arguments_are_reserved_before_running_the_kernel() {
    for sql in [
        "SELECT k FROM y ORDER BY concat(s,s,s,s,s,s,s,s)",
        "SELECT k, sum(length(concat(s,s,s,s,s,s,s,s))) OVER () FROM y",
        "SELECT k, rank() OVER (ORDER BY concat(s,s,s,s,s,s,s,s)) FROM y",
    ] {
        let q = NativeQuery::prepare(sql, [("y".into(), text_source(10, 1024, 10))])
            .await
            .unwrap();
        let result = q
            .run(Limits {
                max_bytes: 40_000,
                ..Default::default()
            })
            .await;
        assert!(
            result.is_err_and(|e| e.contains("budget") || e.contains("exhausted")),
            "{sql}"
        );
    }
}

#[tokio::test]
async fn untyped_integers_get_postgres_width_without_retyping_ordinals_or_casts() {
    let sql = "SELECT sum(1)/2 AS constant, sum(coalesce(cast(k as int),0))/3 AS filled,
    sum(cast(k as int)+1)/5 AS incremented, sum(cast(1 as bigint))/2 AS wide,
    sum(-2147483648)/2 AS negative, sum(2147483648)/3 AS positive FROM t ORDER BY 1";
    let r = decimal_row(sql).await;
    assert_eq!(
        r,
        ["2", "2", "2", "2.5", "-5368709120", "3579139413.33333333"].map(|s| Some(s.into()))
    );
}

#[tokio::test]
async fn padded_scales_do_not_change_downstream_quotients() {
    let r = decimal_row(
        "SELECT avg(1)/3 AS a, avg(2)/3 AS b, avg(10)/3 AS c,
       (1.0/3+0)/2 AS d, (1.0/3-0)/2 AS e, (10.0/3+0)/7 AS f FROM t",
    )
    .await;
    assert_eq!(
        r,
        [
            "0.33333333333333333333",
            "0.66666666666666666667",
            "3.3333333333333333",
            "0.16666666666666666667",
            "0.16666666666666666667",
            "0.47619047619047618571"
        ]
        .map(|s| Some(s.into()))
    );
}

#[tokio::test]
async fn unbounded_numeric_cast_and_integral_rounding_do_not_silently_truncate() {
    let r = decimal_row(
        "SELECT cast(cast('1.23456789123456789' as decimal(18,17)) as numeric) AS n,
        1.55::int AS p, (-1.55)::int AS m, 2.50::bigint AS h, (-2.50)::smallint AS l,
        cast(cast(23 as int) as numeric) AS i FROM t LIMIT 1",
    )
    .await;
    assert_eq!(
        r,
        ["1.23456789123456789", "2", "-2", "3", "-3", "23"].map(|s| Some(s.into()))
    );
}

#[tokio::test]
async fn decline_syntax_with_unimplemented_shared_columns_and_group_modifiers() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT k FROM t a FULL JOIN t b USING(k)",
        "SELECT * FROM t a LEFT JOIN t b USING(k)",
        "SELECT * FROM t a NATURAL RIGHT JOIN t b",
        "SELECT k FROM t PREWHERE false",
        "SELECT k FROM (SELECT k FROM t PREWHERE false) q",
        "SELECT k FROM t START WITH k=1 CONNECT BY PRIOR k=k",
        "SELECT k FROM t GROUP BY k WITH ROLLUP",
    ] {
        assert!(plan(&source, sql).await.is_err(), "admitted {sql}");
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn scalar_and_vector_overflow_have_the_same_failure_semantics() {
    for sql in [
        "SELECT sum(amount+9223372036854775807) FROM t",
        "SELECT 9223372036854775807::bigint+1::bigint FROM t LIMIT 1",
        "SELECT 2147483647+1 FROM t LIMIT 1",
        "SELECT cast(amount AS float8) / cast(0 AS float8) FROM t",
        "SELECT cast(amount AS bigint) * 9223372036854775807 FROM t",
        "SELECT cast(-9223372036854775807 as bigint)-amount FROM t",
    ] {
        if let Ok(q) = plan(&Arc::new(Source::default()), sql).await {
            assert!(
                q.run(Limits::default()).await.is_err(),
                "did not reject {sql}"
            );
        }
    }
}

#[tokio::test]
async fn intervals_preserve_subday_offsets_and_extract_returns_numeric() {
    let r = decimal_row(
        "SELECT (date '2024-01-01'+interval '12 hours')>date '2024-01-01' AS pos,
       (date '2024-01-01'-interval '1 hour')<date '2024-01-01' AS neg,
       extract(year from date '1999-01-01')/2 AS n FROM t LIMIT 1",
    )
    .await;
    assert_eq!(r, ["true", "true", "999.5"].map(|s| Some(s.into())));
}

#[tokio::test]
async fn quoted_numeric_predicates_never_round_to_the_column_scale() {
    for (test, expected) in [
        ("n='5.001'", "0"),
        ("n IN ('5.001', '6.999')", "0"),
        ("n BETWEEN '4.999' AND '4.9999'", "0"),
        ("'4.9999'<n", "5"),
        ("'5.000'=n", "1"),
        ("n='-0.0005' OR n='13.0'", "1"),
        ("n IN ('5.00000','7.0')", "2"),
    ] {
        let sql = format!(
            "SELECT count(*) FROM (SELECT cast(amount AS DECIMAL(8,2)) AS n FROM t) a WHERE {test}"
        );
        assert_eq!(decimal_row(&sql).await, [Some(expected.into())], "{test}");
    }
}

#[tokio::test]
async fn mixed_date_bounds_type_a_quoted_lower_bound_from_the_left_operand() {
    let sql = "SELECT count(*) FROM t WHERE date '2002-04-02'
      BETWEEN '2002-4-01' AND (cast('2002-4-01' AS date)+interval '60 days')";
    assert_eq!(decimal_row(sql).await, [Some("5".into())]);
}

#[tokio::test]
async fn parent_arithmetic_keeps_avg_filter_frame_and_null_semantics() {
    for (sql, expected) in [
        (
            "SELECT (avg(amount) FILTER (WHERE amount=5))/7 AS x FROM t",
            Some("0.71428571428571428571"),
        ),
        (
            "SELECT (avg(amount) FILTER (WHERE amount=0))/7 AS x FROM t",
            None,
        ),
        (
            "SELECT (avg(amount) OVER (ORDER BY amount ROWS BETWEEN CURRENT ROW AND CURRENT ROW))/7 AS x FROM t ORDER BY amount LIMIT 1",
            Some("0.71428571428571428571"),
        ),
        (
            "SELECT (avg(amount) - 24)/7 AS x FROM t",
            Some("0.42857142857142857143"),
        ),
    ] {
        assert_eq!(
            decimal_row(sql).await,
            [expected.map(str::to_owned)],
            "{sql}"
        );
    }
}
