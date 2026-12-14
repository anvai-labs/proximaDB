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
