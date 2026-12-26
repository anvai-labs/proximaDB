//! Type and display contracts that numeric equality alone cannot check.
use super::*;

async fn texts(sql: &str) -> Vec<Option<String>> {
    let source = Arc::new(Source::default());
    let out = plan(&source, sql)
        .await
        .unwrap()
        .run(Limits::default())
        .await
        .unwrap();
    assert_eq!(out.batches.len(), 1);
    let batch = &out.batches[0];
    assert_eq!(batch.num_rows(), 1);
    batch
        .columns()
        .iter()
        .map(|a| {
            assert!(a.data_type().is_string());
            a.is_valid(0)
                .then(|| arrow::util::display::array_value_to_string(a, 0).unwrap())
        })
        .collect()
}

#[tokio::test]
async fn fractional_seconds_keep_the_fraction_for_intervals_and_timestamps() {
    for (expr, seconds) in [
        ("interval '1.25 seconds'", "1.25"),
        ("interval '-61.25 seconds'", "-1.25"),
        (
            "date '1999-01-01' + interval '8.123456 seconds'",
            "8.123456",
        ),
    ] {
        let sql = format!("SELECT date_part('second', {expr}) FROM t LIMIT 1");
        assert_eq!(decimal_row(&sql).await, [Some(seconds.into())], "{sql}");
    }
    assert_eq!(
        decimal_row("SELECT date_part('milliseconds', interval '8.123456 seconds') FROM t LIMIT 1")
            .await,
        [Some("8123.456".into())]
    );
}

#[tokio::test]
async fn numeric_to_text_has_the_sql_scale_in_a_predicate_and_projection() {
    assert_eq!(texts("SELECT (5.0/3)::text, cast(5.0/2 AS VARCHAR), (5.00::decimal(7,2))::text, (NULL::decimal(7,2)/3)::text FROM t LIMIT 1").await,
        [Some("1.6666666666666667".into()),Some("2.5000000000000000".into()),Some("5.00".into()),None]);
    assert_eq!(
        values("SELECT count(*) FROM t WHERE (5.0/3)::text='1.6666666666666667'").await,
        vec![vec![Some(5)]]
    );
    assert_eq!(
        texts("SELECT x::text FROM (SELECT 5.0/3 AS x FROM t) q LIMIT 1").await,
        [Some("1.6666666666666667".into())]
    );
}

#[tokio::test]
async fn mean_keeps_the_maximum_participating_scale() {
    // SUM of the six per-row quotients is exactly seven. Only the
    // first three rows contribute the longer 20-place display scale.
    let data = "(SELECT row_number() OVER (ORDER BY amount) v FROM t) numbers";
    let sql = "SELECT avg(x) FROM (SELECT v::numeric/3 AS x FROM {} UNION ALL SELECT 6::numeric/3 FROM t WHERE amount=5) d";
    assert_eq!(
        decimal_row(&sql.replace("{}", data)).await,
        [Some("1.16666666666666666667".into())]
    );
    assert_eq!(
        decimal_row(
            "SELECT avg(v::numeric/3) FILTER (WHERE v>1) FROM {}"
                .replace("{}", data)
                .as_str()
        )
        .await,
        [Some("1.16666666666666666667".into())]
    );
    assert_eq!(decimal_row("SELECT avg(v::numeric/3) OVER(ORDER BY v ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) FROM {} ORDER BY v DESC LIMIT 1".replace("{}",data).as_str()).await,[Some("1.16666666666666666667".into())]);
}

#[tokio::test]
async fn normalize_distinct_arguments_as_comparison_keys() {
    assert_eq!(
        values("SELECT count(DISTINCT CASE WHEN amount=5 THEN -0.0::float8 ELSE 0.0::float8 END) FROM t").await,
        vec![vec![Some(1)]]
    );
    assert_eq!(
        values("SELECT count(DISTINCT k) FILTER (WHERE amount<50) FROM t").await,
        vec![vec![Some(3)]]
    );
}

#[tokio::test]
async fn caret_never_falls_through_to_integer_xor() {
    let source = Arc::new(Source::default());
    assert!(plan(&source, "SELECT 2 ^ 3 AS x FROM t").await.is_err());
    assert_eq!(source.opens.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[tokio::test]
async fn floating_round_ties_to_even_and_exact_numbers_round_away() {
    assert_eq!(
        decimal_row("SELECT round(2.5::double precision),round(-2.5::double precision),round(3.5::double precision),round(2.5::numeric) FROM t LIMIT 1").await,
        ["2","-2","4","3"].map(|s|Some(s.into()))
    );
}

#[tokio::test]
async fn reserve_before_window_evaluation_for_a_single_wide_peer() {
    let wide = "x".repeat(16384);
    let data = RecordBatch::try_from_iter([
        (
            "k",
            Arc::new(Int64Array::from_iter_values(1..=512)) as arrow_array::ArrayRef,
        ),
        (
            "s",
            Arc::new(arrow_array::StringArray::from_iter_values(
                (0..512).map(|i| if i == 0 { wide.as_str() } else { "q" }),
            )) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let source = Arc::new(Sequence {
        chunks: vec![data],
        estimated: 512,
    }) as Arc<dyn BoundInput>;
    for expr in ["first_value(s) OVER (ORDER BY k)", "max(s) OVER ()"] {
        let sql = format!("SELECT sum(length(v)) FROM (SELECT {expr} AS v FROM t) q");
        let query = NativeQuery::prepare(&sql, [("t".into(), source.clone())])
            .await
            .unwrap();
        let result = query
            .run(Limits {
                max_bytes: 262144,
                ..Default::default()
            })
            .await;
        let error = result.err().expect("repeated payload must exceed the cap");
        assert!(
            error.contains("before window evaluation"),
            "{expr}: {error}"
        );
    }
}

#[tokio::test]
async fn varchar_labels_survive_positional_expansion_and_explicit_text_casts() {
    let source = Arc::new(Source::default());
    for (sql, expected) in [
        (
            "SELECT CAST(NULL AS VARCHAR), a.*, (NULL::VARCHAR)::text, ('abc'::varchar) out_col FROM t a",
            vec![true, false, false, false, false, true],
        ),
        (
            "SELECT 'a'::varchar::text AS a, ('b'::varchar) AS b FROM t",
            vec![false, true],
        ),
        (
            "SELECT CAST('a' AS CHARACTER VARYING), 'b' AS varchar FROM t",
            vec![true, false],
        ),
    ] {
        let (schema, casts) = describe(
            sql,
            vec![(
                "t".into(),
                Arc::new(datafusion::catalog::empty::EmptyTable::new(source.schema())),
            )],
        )
        .await
        .unwrap();
        let query = plan(&source, sql).await.unwrap();
        assert_eq!(schema.fields().len(), expected.len());
        assert_eq!(casts, expected, "{sql}");
        assert_eq!(query.varchar, expected, "{sql}");
    }
    assert!(
        plan(&source, "SELECT CAST(NULL AS VARCHAR),a.*,a.* FROM t a")
            .await
            .is_err()
    );
}

#[tokio::test]
async fn variable_group_keys_are_reserved_before_interning() {
    let data = RecordBatch::try_from_iter([(
        "s",
        Arc::new(arrow_array::StringArray::from_iter_values(
            (0..128).map(|i| format!("{i:04096}")),
        )) as arrow_array::ArrayRef,
    )])
    .unwrap();
    let source = Arc::new(Sequence {
        chunks: vec![data],
        estimated: 128,
    }) as Arc<dyn BoundInput>;
    for sql in [
        "SELECT s,count(*) FROM t GROUP BY s",
        "SELECT min(s) FROM t",
    ] {
        let query = NativeQuery::prepare(sql, [("t".into(), source.clone())])
            .await
            .unwrap();
        let result = query
            .run(Limits {
                max_bytes: 262144,
                ..Default::default()
            })
            .await;
        let error = result.err().expect("wide keys or state must be charged");
        assert!(
            error.contains("before aggregate retention"),
            "{sql}: {error}"
        );
    }
}

const DERIVED: &str = "(SELECT amount::numeric/3 AS x FROM t WHERE amount IN (5,7)) q";

#[tokio::test]
async fn dependent_group_and_join_keep_the_producers_scale() {
    for join in ["JOIN", "LEFT JOIN"] {
        let sql = format!(
            "SELECT count(y) FROM {DERIVED} {join} (SELECT '1.6666666666666667'::text AS y FROM t LIMIT 1) z ON x::text=y"
        );
        assert_eq!(values(&sql).await, vec![vec![Some(1)]], "{sql}");
    }
    for expr in [
        "(x+0)::text='1.6666666666666667'",
        "(x/3)=0.55555555555555556667",
    ] {
        let sql = format!("SELECT count(*) FROM {DERIVED} GROUP BY {expr}");
        assert_eq!(
            values(&sql).await,
            vec![vec![Some(1)], vec![Some(1)]],
            "{sql}"
        );
    }
}

#[tokio::test]
async fn string_consumers_receive_numeric_display() {
    for expr in [
        "concat(5.0/3,'x')",
        "(5.0/3)||'x'",
        "concat_ws('',5.0/3,'x')",
    ] {
        assert_eq!(
            texts(&format!("SELECT {expr} FROM t LIMIT 1")).await,
            [Some("1.6666666666666667x".into())],
            "{expr}"
        );
    }
}

#[tokio::test]
async fn unproven_scales_and_sub_microsecond_intervals_decline_early() {
    let source = Arc::new(Source::default());
    for expr in ["greatest(x,x)", "least(x,x)", "x%10", "trunc(x,17)"] {
        let sql = format!("SELECT count(*) FROM {DERIVED} WHERE ({expr})/3=x/3");
        assert!(plan(&source, &sql).await.is_err(), "{sql}");
    }
    for expr in [
        "date_part('second',interval '1.9999998 seconds')",
        "extract(minute from interval '59.9999997 seconds')",
        "date_part('microseconds','1.0000001 s'::interval)",
    ] {
        assert!(
            plan(&source, &format!("SELECT {expr} AS v FROM t"))
                .await
                .is_err(),
            "{expr}"
        );
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn nan_sign_is_not_part_of_postgres_equality() {
    assert_eq!(
        values("SELECT count(*) FROM t WHERE 'NaN'::float8='-NaN'::float8").await,
        vec![vec![Some(5)]]
    );
    let key = "CASE WHEN amount=5 THEN 'NaN'::float8 ELSE -('NaN'::float8) END";
    assert_eq!(
        values(&format!("SELECT count(DISTINCT {key}) FROM t")).await,
        vec![vec![Some(1)]]
    );
    assert_eq!(
        values(&format!("SELECT count(*) FROM t GROUP BY {key}")).await,
        vec![vec![Some(5)]]
    );
}

#[tokio::test]
async fn integral_round_resolves_to_postgres_overloads() {
    let source = Arc::new(Source::default());
    let q = plan(&source, "SELECT round(amount) r,round(2,2) d FROM t")
        .await
        .unwrap();
    assert_eq!(q.schema().field(0).data_type(), &DataType::Float64);
    assert!(q.schema().field(1).data_type().is_decimal());
}

#[tokio::test]
async fn projected_varchar_survives_logical_boundaries() {
    let source = Arc::new(Source::default());
    for sql in [
        "SELECT v FROM (SELECT 'x'::varchar AS v FROM t) q",
        "SELECT 'x'::varchar AS v FROM t UNION ALL SELECT 'y'::varchar FROM t",
        "SELECT CASE WHEN k>0 THEN 'x'::varchar ELSE 'y'::varchar END FROM t",
        "SELECT coalesce('x'::varchar,'y'::varchar) FROM t",
    ] {
        let q = plan(&source, sql).await.unwrap();
        assert_eq!(q.varchar, [true], "{sql}");
    }
}

#[tokio::test]
async fn wire_output_preserves_per_row_scale_without_private_columns_in_arrow() {
    for (sql, expected) in [
        ("SELECT 5.0/3 AS n FROM t LIMIT 1", "1.6666666666666667"),
        ("SELECT 5.0/2 AS n FROM t LIMIT 1", "2.5000000000000000"),
        (
            "SELECT avg(amount::numeric/3) AS n FROM t WHERE amount=5",
            "1.66666666666666670000",
        ),
        (
            "SELECT (SELECT 5.0/3 AS x FROM t LIMIT 1) AS n FROM t LIMIT 1",
            "1.6666666666666667",
        ),
        (
            "SELECT 5.0/3 AS n FROM t UNION SELECT 5.0/3 AS n FROM t",
            "1.6666666666666667",
        ),
    ] {
        let source = Arc::new(Source::default());
        let query = NativeQuery::prepare_typed(
            sql,
            [("t".into(), source.clone() as Arc<dyn BoundInput>)],
            true,
        )
        .await
        .unwrap();
        assert_eq!(query.schema().fields().len(), 1);
        let scale = query.display[&0];
        let out = query.run_typed(Limits::default()).await.unwrap();
        assert_eq!(
            wire_decimal(&out.batches[0], 0, scale, 0).unwrap(),
            Some(expected.to_owned()),
            "{sql}"
        );
        let embedded = plan(&source, sql)
            .await
            .unwrap()
            .run(Limits::default())
            .await
            .unwrap();
        assert_eq!(embedded.batches[0].num_columns(), 1);
    }
}

#[tokio::test]
async fn explicit_precision_extends_numeric_scale() {
    assert_eq!(texts("SELECT round(2,2)::text r, round(2.5,2)::text d, trunc(2.5,2)::text t, round(2.555,2)::text s, round(-25,-1)::text n FROM t LIMIT 1").await,
    ["2.00","2.50","2.50","2.56","-30"].map(|v|Some(v.to_string())));
    let source = Arc::new(Source::default());
    for expr in ["round(2,30)", "round(2,amount)", "trunc(5,39)"] {
        assert!(
            plan(&source, &format!("SELECT {expr} FROM t"))
                .await
                .is_err(),
            "{expr}"
        );
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}
#[tokio::test]
async fn refuse_ambiguous_temporal_window_and_string_results_before_scan() {
    let source = Arc::new(Source::default());
    for expr in [
        "time '16:42:01.125'",
        "interval '1.23 seconds'",
        "now()",
        "date_trunc('day',date '2020-01-01')",
        "extract(hour from date '2020-01-01')",
        "date_part('hour',date '2020-01-01')",
        "count(distinct k) filter(where k<2) over (order by k rows between 1 preceding and current row)",
        "lag('abc') over(order by k)",
        "first_value('abc') over(order by k)",
    ] {
        let sql = format!("SELECT {expr} AS x FROM t");
        let query = NativeQuery::prepare_typed(
            &sql,
            [("t".into(), source.clone() as Arc<dyn BoundInput>)],
            true,
        )
        .await;
        assert!(query.is_err(), "unexpected admission {expr}");
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn checked_floating_arithmetic_rejects_range_errors_and_keeps_explicit_infinity() {
    for expr in [
        "'1e308'::float8*2::float8",
        "'1e-308'::float8*'1e-308'::float8",
        "'1e308'::float8+'1e308'::float8",
        "'1e-308'::float8/'1e308'::float8",
    ] {
        let source = Arc::new(Source::default());
        if let Ok(q) = plan(&source, &format!("SELECT {expr} AS x FROM t")).await {
            assert!(q.run(Limits::default()).await.is_err(), "{expr}");
        }
    }
    assert_eq!(
        values("SELECT count(*) FROM t WHERE 'Infinity'::float8*2::float8='Infinity'::float8")
            .await,
        vec![vec![Some(5)]]
    );
}

#[tokio::test]
async fn trunc_and_nullif_follow_sql_result_types() {
    assert_eq!(texts("SELECT trunc(2.5000,2)::text t, trunc(2.5,0)::text u, trunc(2.5)::text v FROM t LIMIT 1").await,["2.50","2","2"].map(|s|Some(s.to_string())));
    let source = Arc::new(Source::default());
    let q = plan(&source, "SELECT nullif('a'::varchar,'b'::varchar) x FROM t")
        .await
        .unwrap();
    assert_eq!(q.varchar, [false]);
}

#[tokio::test]
async fn mixed_case_widths_never_gain_trailing_zeroes_in_text() {
    for (rhs, want) in [("2.0", "2.0"), ("2", "2")] {
        let sql = format!(
            "SELECT (CASE WHEN amount=999 THEN 1.00 ELSE {rhs} END)::text AS txt FROM t LIMIT 1"
        );
        assert_eq!(texts(&sql).await, [Some(want.to_string())]);
    }
}
#[tokio::test]
async fn projected_scales_and_window_types_cannot_silently_drift() {
    let source = Arc::new(Source::default());
    for query in [
        "SELECT count(*) FROM (SELECT CASE WHEN amount=999 THEN 1.00 ELSE 2.0 END AS x FROM t) y WHERE x::text='2.0'",
        "SELECT count(*) FROM (SELECT coalesce(2.0,1.00) AS x FROM t) y WHERE x::text='2.0'",
        "SELECT count(*) FROM (SELECT 1.00 AS x FROM t UNION ALL SELECT 2.0 FROM t) y WHERE x::text='2.0'",
    ] {
        assert_eq!(values(query).await, vec![vec![Some(5)]], "{query}");
    }
    for expr in [
        "first_value(amount::varchar) over(order by amount)",
        "lag(amount::varchar) over(order by amount)",
        "greatest('x'::varchar,'y'::varchar)",
    ] {
        let q = plan(&source, &format!("SELECT {expr} AS v FROM t LIMIT 1"))
            .await
            .unwrap();
        assert_eq!(q.varchar, [true], "{expr}");
    }
}
#[tokio::test]
async fn wrapped_scalar_and_unrepresentable_sql_scales_must_not_silently_round() {
    let source = Arc::new(Source::default());
    for expr in [
        "abs((select 5.0/3 from t limit 1))/3",
        "coalesce((select 5.0/3 from t limit 1),1)/3",
        "((1.0/100000000)+1.0)/3",
    ] {
        if let Ok(q) = plan(&source, &format!("SELECT {expr} AS v FROM t LIMIT 1")).await {
            assert!(q.run(Limits::default()).await.is_err(), "{expr}");
        }
    }
}
#[tokio::test]
async fn signed_zeros_compare_equal_through_nullif_and_case() {
    for clause in [
        "nullif(r,0::float8) IS NULL",
        "CASE r WHEN 0::float8 THEN true ELSE false END",
    ] {
        let sql = format!(
            "SELECT count(*) FROM (SELECT CASE WHEN amount=5 THEN '-0'::float8 ELSE '0'::float8 END r FROM t) q WHERE {clause}"
        );
        assert_eq!(values(&sql).await, vec![vec![Some(5)]], "{clause}");
    }
}

#[tokio::test]
async fn submicrosecond_units_decline_before_extraction() {
    let source = Arc::new(Source::default());
    for raw in [
        "0.9999 milliseconds",
        "99.9999 ms",
        "100.01 us",
        "0.75 microseconds",
        "0.0000001 seconds",
    ] {
        let sql = format!("SELECT date_part('second', interval '{raw}') FROM t");
        assert!(plan(&source, &sql).await.is_err(), "{raw}");
    }
    assert_eq!(source.opens.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn direct_wire_selected_scale_and_paired_scalar_projection() {
    for (expr, want) in [
        ("coalesce(2.0,1.00)", "2.0"),
        ("CASE WHEN amount=999 THEN 1.00 ELSE 2.0 END", "2.0"),
        (
            "CASE WHEN amount=999 THEN (SELECT 1.0/3 FROM t LIMIT 1) ELSE (SELECT 5.0/3 FROM t LIMIT 1) END",
            "1.6666666666666667",
        ),
    ] {
        let source = Arc::new(Source::default());
        let q = NativeQuery::prepare_typed(
            &format!("SELECT {expr} AS x FROM t LIMIT 1"),
            [("t".into(), source as Arc<dyn BoundInput>)],
            true,
        )
        .await
        .unwrap();
        let col = q.display[&0];
        let out = q.run_typed(Limits::default()).await.unwrap();
        assert_eq!(
            wire_decimal(&out.batches[0], 0, col, 0).unwrap().as_deref(),
            Some(want),
            "{expr}"
        );
    }
}
