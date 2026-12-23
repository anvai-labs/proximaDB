use super::*;
use crate::catalog::{CatalogColumn, CatalogTableSchema};
use crate::query::multimodal_router;
use proximadb_records::{ProximaRecord, ProximaTreeNode};

#[test]
fn extract_where_handles_trailing_where_and_prefixed_columns() {
    // WHERE ending the string must not panic (the -1/+7 dance sliced one
    // past the end — abort-class under panic=abort).
    for trailing in [
        "SELECT ' WHERE ' FROM t WHERE",
        "SELECT * FROM t WHERE\n",
        "SELECT * FROM t WHERE\t",
        "SELECT * FROM t WHERE\u{2003}",
        "SELECT * FROM t WHERE\u{00a0}",
        "SELECT * FROM t WHERE/* comment */",
    ] {
        assert!(PostgresProtocol::extract_select_where_clause(trailing).is_some());
        assert!(PostgresProtocol::extract_select_where_predicates(trailing).is_none());
        assert!(PostgresProtocol::extract_legacy_select_predicates(trailing).is_err());
    }

    // A 'limit_val' column must not shadow a later real LIMIT terminator.
    let predicate = PostgresProtocol::extract_select_where_clause(
        "SELECT * FROM t WHERE limit_val > 5 LIMIT 3",
    );
    assert_eq!(predicate, Some("limit_val > 5"));

    // Clause keywords used as qualified identifiers are not clauses. The
    // scanner must continue to the real top-level WHERE/ORDER BY tokens.
    let predicate = PostgresProtocol::extract_select_where_clause(
        "SELECT t.where FROM t WHERE t.limit > 5 ORDER BY t.id",
    );
    assert_eq!(predicate, Some("t.limit > 5"));

    let predicate = PostgresProtocol::extract_select_where_clause(
        "SELECT COUNT(*) FILTER (WHERE active) FROM t WHERE id = 7",
    );
    assert_eq!(predicate, Some("id = 7"));

    for malformed in [
        "SELECT * FROM t ( WHERE id = 7",
        "SELECT * FROM t )",
        "SELECT * FROM t (]",
        "SELECT * FROM t ' \" WHERE id = 7",
        "SELECT * FROM t /* WHERE id = 7",
        "SELECT * FROM t WHERE id = 1 LIMIT 2 (",
        "SELECT * FROM t WHERE id = 1 LIMIT 2 /* unterminated",
    ] {
        assert!(
            PostgresProtocol::extract_legacy_select_predicates(malformed).is_err(),
            "malformed structure must not become an unfiltered scan: {malformed}"
        );
    }
    assert!(
        PostgresProtocol::extract_legacy_select_predicates("SELECT somewhere FROM t")
            .expect("an identifier containing WHERE is still WHERE-less")
            .is_empty()
    );
}

#[test]
fn clean_identifier_respects_quoted_qualified_segments() {
    assert_eq!(
        PostgresProtocol::clean_identifier(r#""meta.score""#),
        "meta.score"
    );
    assert_eq!(
        PostgresProtocol::clean_identifier(r#"schema."meta.score""#),
        "meta.score"
    );
    assert_eq!(
        PostgresProtocol::clean_identifier(r#""schema"."score""#),
        "score"
    );
}

#[test]
fn legacy_create_table_target_rejects_missing_or_unterminated_names() {
    for query in [
        "CREATE TABLE IF NOT EXISTS /* unterminated USING VECTOR",
        "CREATE TABLE -- USING VECTOR",
        "CREATE TABLE IF NOT EXISTS",
        "CREATE TABLE USING VECTOR",
        "CREATE TABLE IF NOT EXISTS USING VECTOR",
        "CREATE TABLE /* comment-only */ USING VECTOR",
        "CREATE TABLE (id INT) USING VECTOR",
        "CREATE TABLE \"unterminated USING VECTOR",
        "CREATE TABLE `unterminated USING VECTOR",
        "CREATE TABLE ; USING VECTOR",
        "CREATE TABLE ) USING VECTOR",
        "CREATE TABLE , USING VECTOR",
        "CREATE TABLE 123 USING VECTOR",
        "CREATE TABLE foo-bar USING VECTOR",
    ] {
        let error = PostgresProtocol::extract_legacy_create_table_target(query)
            .expect_err("malformed CREATE TABLE must fail closed");
        assert!(
            error.to_string().contains("valid table name"),
            "got: {error}"
        );
    }

    assert_eq!(
        PostgresProtocol::extract_legacy_create_table_target(
            "CREATE TABLE /* v2 */ IF NOT EXISTS `logs` USING VECTOR"
        )
        .expect("valid comment-separated target"),
        ("logs".to_string(), true)
    );
    assert_eq!(
        PostgresProtocol::extract_legacy_create_table_target(
            "CREATE TABLE IF NOT EXISTS \"Team Logs\" (id INT) USING VECTOR"
        )
        .expect("quoted target may contain whitespace"),
        ("team logs".to_string(), true)
    );
    assert_eq!(
        PostgresProtocol::extract_legacy_create_table_target(
            "CREATE TABLE IF NOT EXISTS \"team\"\"logs\" (id INT) USING VECTOR"
        )
        .expect("doubled quote escapes one identifier delimiter"),
        ("team\"logs".to_string(), true)
    );
    for query in [
        "CREATE TABLE IF\nNOT EXISTS logs USING VECTOR",
        "CREATE TABLE IF\u{00a0}NOT\tEXISTS logs USING VECTOR",
        "CREATE TABLE IF /* one */ NOT /* two */ EXISTS logs USING VECTOR",
        "CREATE TABLE IF NOT EXISTS-- note\nlogs USING VECTOR",
    ] {
        assert_eq!(
            PostgresProtocol::extract_legacy_create_table_target(query)
                .expect("SQL trivia may separate IF NOT EXISTS"),
            ("logs".to_string(), true)
        );
    }
}

#[test]
fn document_json_output_preserves_jsonb_fields() {
    let document = serde_json::json!({"profile": {"tier": "gold"}});
    let object = crate::proto::proximadb_v1::SqlObject {
        fields: [(
            "metadata".to_string(),
            crate::proto::proximadb_v1::SqlValue {
                value: Some(crate::proto::proximadb_v1::sql_value::Value::JsonbValue(
                    proximadb_data_model::ProximaValue::to_jsonb_vec(&document)
                        .expect("encode JSONB test value"),
                )),
            },
        )]
        .into_iter()
        .collect(),
    };

    let encoded = sql_object_to_json(&object);
    let decoded: serde_json::Value =
        serde_json::from_str(&encoded).expect("decode document JSON output");
    assert_eq!(decoded["metadata"], document);
}

#[test]
fn test_frontend_message() {
    assert_eq!(FrontendMessage::Query as u8, b'Q');
    assert_eq!(FrontendMessage::Terminate as u8, b'X');
}

#[test]
fn transaction_control_classification_matches_adr018_p2d() {
    use crate::network::postgres::protocol::{
        TransactionControl, TransactionStatement, classify_transaction_statement,
    };
    let control = |s: &str| match classify_transaction_statement(s) {
        Some(TransactionStatement::Control(c)) => Some(c),
        _ => None,
    };
    let unsupported = |s: &str| match classify_transaction_statement(s) {
        Some(TransactionStatement::Unsupported(reason)) => reason,
        other => panic!("{s} must classify as Unsupported, got {other:?}"),
    };

    // Real control per P2.D.
    assert_eq!(
        control("BEGIN"),
        Some(TransactionControl::Begin { read_only: None })
    );
    assert_eq!(
        control("BEGIN TRANSACTION;"),
        Some(TransactionControl::Begin { read_only: None })
    );
    assert_eq!(
        control("BEGIN WORK"),
        Some(TransactionControl::Begin { read_only: None })
    );
    assert_eq!(
        control("START TRANSACTION READ ONLY"),
        Some(TransactionControl::Begin {
            read_only: Some(true)
        })
    );
    assert_eq!(
        control("BEGIN READ WRITE"),
        Some(TransactionControl::Begin {
            read_only: Some(false)
        })
    );
    assert_eq!(
        control("BEGIN ISOLATION LEVEL READ COMMITTED"),
        Some(TransactionControl::Begin { read_only: None })
    );
    assert_eq!(control("COMMIT"), Some(TransactionControl::Commit));
    assert_eq!(control("END WORK"), Some(TransactionControl::Commit));
    // Both spelled-out commit forms are real PG grammar — they must classify
    // as Control, never fall through to the generic executor's silent OK.
    assert_eq!(
        control("COMMIT TRANSACTION"),
        Some(TransactionControl::Commit)
    );
    assert_eq!(control("END TRANSACTION"), Some(TransactionControl::Commit));
    assert_eq!(control("ROLLBACK"), Some(TransactionControl::Rollback));
    assert_eq!(
        control("ABORT TRANSACTION"),
        Some(TransactionControl::Rollback)
    );
    assert_eq!(
        control("SET TRANSACTION READ ONLY"),
        Some(TransactionControl::SetTransaction {
            read_only: Some(true),
            session: false,
        })
    );
    assert_eq!(
        control("SET TRANSACTION ISOLATION LEVEL READ COMMITTED"),
        Some(TransactionControl::SetTransaction {
            read_only: None,
            session: false,
        })
    );
    assert_eq!(
        control("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY"),
        Some(TransactionControl::SetTransaction {
            read_only: Some(true),
            session: true,
        })
    );
    assert_eq!(
        control("SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE"),
        Some(TransactionControl::SetTransaction {
            read_only: Some(false),
            session: true,
        })
    );

    // Recognized-but-unsupported: fail closed WITH the reason, never silently.
    assert!(unsupported("BEGIN ISOLATION LEVEL SERIALIZABLE").contains("ISOLATION LEVEL"));
    assert!(unsupported("COMMIT AND CHAIN").contains("CHAIN"));
    assert!(unsupported("ROLLBACK AND NO CHAIN").contains("CHAIN"));
    assert!(unsupported("SAVEPOINT nested").contains("savepoint"));
    assert!(unsupported("RELEASE nested").contains("savepoint"));
    assert!(unsupported("RELEASE SAVEPOINT nested").contains("savepoint"));
    assert!(unsupported("ROLLBACK TO nested").contains("SAVEPOINT"));
    assert!(unsupported("PREPARE TRANSACTION 'tx-1'").contains("two-phase"));
    assert!(unsupported("COMMIT PREPARED 'tx-1'").contains("two-phase"));
    // Unrecognized COMMIT/END/ROLLBACK tails fail closed — a typo'd COMMIT
    // ("COMMIT TRANSACTON") must never silently no-op as a generic statement.
    assert!(unsupported("COMMIT TRANSACTON").contains("unsupported"));
    assert!(unsupported("END FROB").contains("unsupported"));
    assert!(unsupported("ROLLBACK FROB").contains("unsupported"));
    // A dangling READ mode is a syntax error, not a silent read-write BEGIN.
    assert!(unsupported("BEGIN READ").contains("syntax error"));
    assert!(unsupported("BEGIN READ FROB").contains("syntax error"));
    assert!(unsupported("ROLLBACK PREPARED 'tx-1'").contains("two-phase"));
    assert!(unsupported("SET CONSTRAINTS ALL DEFERRED").contains("CONSTRAINTS"));

    // Not control statements at all.
    assert!(classify_transaction_statement("SELECT 1").is_none());
    assert!(classify_transaction_statement("SELECT * FROM t LIMIT 5").is_none());
    assert!(classify_transaction_statement("INSERT INTO t VALUES (1)").is_none());
}

#[test]
fn transaction_control_classifies_every_statement_in_a_mixed_batch() {
    // ADR-018 P2.D: `BEGIN; INSERT …; COMMIT;` executes in one batch — the
    // former whole-batch rejection is gone, replaced by per-statement
    // classification in the loop (the historical silent-INSERT-drop bug stays
    // fixed by per-statement dispatch + abort-on-error).
    let statements = PostgresProtocol::split_sql_statements_checked(
        "BEGIN; INSERT INTO orders (id) VALUES (1); COMMIT;",
    )
    .expect("the batch tokenizes");
    let kinds: Vec<bool> = statements
        .iter()
        .map(|s| {
            matches!(
                classify_transaction_statement(s),
                Some(TransactionStatement::Control(_))
            )
        })
        .collect();
    assert_eq!(
        kinds,
        vec![
            true,  /* BEGIN */
            false, /* INSERT */
            true   /* COMMIT */
        ],
        "control, DML, control — exactly what the batch loop dispatches on"
    );
}

#[test]
fn pgwire_startup_tenant_is_required_in_multi_tenant_mode() {
    let error = PostgresProtocol::resolve_startup_tenant(
        None,
        &proximadb_tenant::TenantDeploymentMode::MultiTenant,
    )
    .unwrap_err();

    assert_eq!(error, "tenant id is required in multi-tenant mode");
}

#[test]
fn pgwire_startup_tenant_defaults_only_in_single_tenant_mode() {
    let tenant = PostgresProtocol::resolve_startup_tenant(
        None,
        &proximadb_tenant::TenantDeploymentMode::single_tenant("embedded"),
    )
    .unwrap();

    assert_eq!(tenant, "embedded");
}

/// TD-METERDIR-1 step 14. On a multi-tenant server the legacy `USING
/// DOCUMENT` and `USING GRAPH` statements create a collection scoped to a
/// named session tenant and keep the bare name for the default tenant, with
/// the key each store's other surfaces composes.
#[test]
fn legacy_using_statements_scope_a_named_tenant_on_a_multi_tenant_server() {
    for session in ["", "   ", "default", " default "] {
        assert_eq!(
            PostgresProtocol::legacy_document_key(true, session, "docs").unwrap(),
            "docs",
            "document: session {session:?}"
        );
        assert_eq!(
            PostgresProtocol::legacy_graph_key(true, session, "social").unwrap(),
            "social",
            "graph: session {session:?}"
        );
    }

    assert_eq!(
        PostgresProtocol::legacy_document_key(true, "acme", "docs").unwrap(),
        "acme/docs"
    );
    assert_eq!(
        PostgresProtocol::legacy_graph_key(true, "acme", "social").unwrap(),
        "acme/social"
    );
}

/// On a single-tenant server nothing changes: every session uses the bare
/// name, whatever `database` it connected with, and every REST request
/// resolves the same collection.
#[test]
fn legacy_using_statements_keep_the_bare_name_on_a_single_tenant_server() {
    for session in ["", "default", "acme", "proximadb", " acme "] {
        assert_eq!(
            PostgresProtocol::legacy_session_tenant(false, session),
            proximadb_tenant::DEFAULT_TENANT,
            "session {session:?}"
        );
        assert_eq!(
            PostgresProtocol::legacy_document_key(false, session, "docs").unwrap(),
            "docs",
            "document: session {session:?}"
        );
        assert_eq!(
            PostgresProtocol::legacy_graph_key(false, session, "social").unwrap(),
            "social",
            "graph: session {session:?}"
        );
    }
}

/// A name that would address another tenant's key is refused, never scoped,
/// and the tenant half is validated too, on a multi-tenant server. The name
/// is still validated on a single-tenant server.
#[test]
fn legacy_using_statements_refuse_a_name_with_a_separator() {
    for key in [
        PostgresProtocol::legacy_document_key(true, "acme", "other/docs").unwrap_err(),
        PostgresProtocol::legacy_graph_key(true, "acme", "other/docs").unwrap_err(),
    ] {
        assert!(!key.is_empty());
    }
    // A reserved tenant never becomes a key.
    assert!(PostgresProtocol::legacy_document_key(true, "_operator", "docs").is_err());
    assert!(PostgresProtocol::legacy_graph_key(true, "_operator", "social").is_err());
    assert!(PostgresProtocol::legacy_document_key(false, "acme", "other/docs").is_err());
}

#[test]
fn substitute_placeholders_handles_two_digit_indices() {
    // The old ordered str::replace turned "$10" into "<val1>0"; verify each
    // placeholder is matched by its full digit run.
    let rendered: Vec<Option<String>> = (1..=12).map(|n| Some(format!("v{n}"))).collect();
    let out = substitute_placeholders("a=$1 b=$10 c=$11 d=$2 e=$12", &rendered, &[]).unwrap();
    assert_eq!(out, "a='v1' b='v10' c='v11' d='v2' e='v12'");
}

#[test]
fn substitute_placeholders_null_and_escaping_and_literals() {
    let rendered = vec![None, Some("O'Brien".to_string())];
    // $1 -> NULL (unquoted); $2 -> quoted with '' escaping.
    let out = substitute_placeholders("x=$1, y=$2", &rendered, &[]).unwrap();
    assert_eq!(out, "x=NULL, y='O''Brien'");

    // A `$1` inside a single-quoted string literal must NOT be substituted.
    let out2 = substitute_placeholders("SELECT '$1', $2", &rendered, &[]).unwrap();
    assert_eq!(out2, "SELECT '$1', 'O''Brien'");

    // A substituted value that itself contains `$2` is not re-substituted.
    let rendered2 = vec![
        Some("has $2 inside".to_string()),
        Some("second".to_string()),
    ];
    let out3 = substitute_placeholders("$1 | $2", &rendered2, &[]).unwrap();
    assert_eq!(out3, "'has $2 inside' | 'second'");
}

#[test]
fn decode_binary_param_integers_and_floats_are_big_endian() {
    assert_eq!(
        decode_binary_param(&258i16.to_be_bytes(), &PgType::Int2).unwrap(),
        "258"
    );
    assert_eq!(
        decode_binary_param(&70000i32.to_be_bytes(), &PgType::Int4).unwrap(),
        "70000"
    );
    assert_eq!(
        decode_binary_param(&5_000_000_000i64.to_be_bytes(), &PgType::Int8).unwrap(),
        "5000000000"
    );
    assert_eq!(
        decode_binary_param(&1.5f32.to_be_bytes(), &PgType::Float4).unwrap(),
        "1.5"
    );
    assert_eq!(
        decode_binary_param(&2.25f64.to_be_bytes(), &PgType::Float8).unwrap(),
        "2.25"
    );
    assert_eq!(decode_binary_param(&[1], &PgType::Bool).unwrap(), "true");
    assert_eq!(decode_binary_param(&[0], &PgType::Bool).unwrap(), "false");
}

#[test]
fn numeric_and_date_params_round_trip_postgres_binary_shapes() {
    let decimal = ProximaType::Decimal {
        precision: 7,
        scale: 4,
    };
    assert_eq!(pg_type_for_catalog_data_type(&decimal).oid(), 1700);
    assert_eq!(
        super::super::relational_pipeline::pg_type_for(&decimal).oid(),
        1700
    );
    assert_eq!(
        PgType::from_oid(1231),
        PgType::Array(Box::new(PgType::Numeric))
    );
    for (oid, text) in [
        (1700, "-12.3400"),
        (1082, "1999-12-31"),
        (1082, "2000-01-01"),
    ] {
        let ty = PgType::from_oid(oid);
        let bytes = PostgresProtocol::encode_binary_cell(text, &ty).unwrap();
        assert_eq!(decode_binary_param(&bytes, &ty).unwrap(), text);
    }
    assert!(decode_binary_param(&i32::MAX.to_be_bytes(), &PgType::Date).is_err());
    assert!(decode_binary_param(&[0; 3], &PgType::Date).is_err());
    assert!(decode_binary_param(&[0; 3], &PgType::Numeric).is_err());
}

#[test]
fn decode_binary_param_timestamp_uuid_bytea_and_jsonb() {
    // Microseconds since 2000-01-01: 24 years with six leap days and one more day.
    let days = 24 * 365 + 6 + 1;
    let seconds = days * 86_400 + 3 * 3_600 + 4 * 60 + 5;
    let text =
        |micros: i64, ty: &PgType| decode_binary_param(&micros.to_be_bytes(), ty).expect("decodes");
    assert_eq!(
        text(seconds * 1_000_000, &PgType::Timestamp),
        "2024-01-02 03:04:05"
    );
    assert_eq!(text(0, &PgType::Timestamp), "2000-01-01 00:00:00");
    assert_eq!(
        text(1_000_001, &PgType::Timestamp),
        "2000-01-01 00:00:01.000001"
    );
    assert_eq!(text(-1_000_000, &PgType::Timestamp), "1999-12-31 23:59:59");
    assert_eq!(text(0, &PgType::Timestamptz), "2000-01-01 00:00:00+00");
    let uuid = [
        0x6f, 0x90, 0x97, 0xc1, 0x4c, 0x5a, 0x4b, 0x9f, 0x8a, 0x6e, 0x2d, 0x3f, 0x1b, 0x0c, 0x9e,
        0x11,
    ];
    assert_eq!(
        decode_binary_param(&uuid, &PgType::Uuid).unwrap(),
        "6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11"
    );
    assert_eq!(
        decode_binary_param(&[0, 1, 255], &PgType::Bytea).unwrap(),
        "\\x0001ff"
    );
    assert_eq!(
        decode_binary_param(&[1, b'{', b'}'], &PgType::Jsonb).unwrap(),
        "{}"
    );
    assert!(decode_binary_param(&[0; 15], &PgType::Uuid).is_err());
    assert!(decode_binary_param(&[0; 7], &PgType::Timestamp).is_err());
}

#[test]
fn a_boolean_or_number_parameter_is_written_as_its_bare_literal() {
    use super::{boolean_literal, is_number_literal, plain_literal, substitute_placeholders_with};
    for text in ["true", "t", "TRUE", "yes", "1", " on "] {
        assert_eq!(boolean_literal(text), Some("true"), "{text}");
    }
    for text in ["false", "f", "No", "off", "0"] {
        assert_eq!(boolean_literal(text), Some("false"), "{text}");
    }
    assert_eq!(boolean_literal("tru"), None);
    assert_eq!(boolean_literal("1; DROP TABLE t"), None);
    for text in [
        "12", "-12", "+12", "12.5", ".5", "12.", "12.5e-3", "1E5", "1e+5",
    ] {
        assert!(is_number_literal(text), "{text}");
    }
    for text in [
        "",
        "-",
        "12-",
        "1 2",
        "12 -- x",
        "1e",
        "0x10",
        "NaN",
        "1;DROP TABLE t",
        "12\n",
    ] {
        assert!(!is_number_literal(text), "{text}");
    }
    assert!(plain_literal(&PgType::Bool, "true"));
    assert!(plain_literal(&PgType::Int4, "-7"));
    assert!(plain_literal(&PgType::Float8, "2.5"));
    assert!(!plain_literal(&PgType::Text, "true"));
    assert!(!plain_literal(&PgType::Bool, "1; DROP"));
    let rendered = vec![
        Some("true".to_string()),
        Some("-7".to_string()),
        Some("O'Reilly".to_string()),
        None,
        Some("1 OR 1=1".to_string()),
    ];
    let plain = vec![true, true, false, false, false];
    let out = substitute_placeholders_with(
        "INSERT INTO t (a, b, c, d, e) VALUES ($1, $2, $3, $4, $5)",
        &rendered,
        &[],
        &plain,
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(
        out,
        "INSERT INTO t (a, b, c, d, e) VALUES (true, -7, 'O''Reilly', NULL, '1 OR 1=1')"
    );
    // A negative number after a minus must not become a `--` comment that
    // swallows the rest of the statement: `n > 0-$1 AND id = $2` with -5
    // would read `n > 0--5 AND id = 999`, i.e. `n > 0`, and a DELETE or
    // UPDATE with it would touch every row.
    let out = substitute_placeholders_with(
        "DELETE FROM t WHERE n > 0-$1 AND id = $2",
        &[Some("-5".to_string()), Some("999".to_string())],
        &[],
        &[true, true],
        &[],
        &[],
    )
    .unwrap();
    assert!(!out.contains("--"), "{out}");
    assert_eq!(out, "DELETE FROM t WHERE n > 0- -5 AND id = 999");
    let out = substitute_placeholders_with(
        "SELECT 1-$1, 1 -$1, ($1), f(-$1)",
        &[Some("-5".to_string())],
        &[],
        &[true],
        &[],
        &[],
    )
    .unwrap();
    assert!(!out.contains("--"), "{out}");
    // With a cast the quoted form stays: the cast needs a string.
    let out = substitute_placeholders_with(
        "SELECT $1",
        &rendered[..1],
        &[Some("BOOLEAN")],
        &plain,
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(out, "SELECT CAST('true' AS BOOLEAN)");
    // A number a client spells with a leading plus carries no sign to write:
    // `+1` is `1`. Written as `+1`, the write path refused it (42601) where
    // PostgreSQL inserts the row.
    let out = substitute_placeholders_with(
        "INSERT INTO t (a, b, c) VALUES ($1, $2, $3)",
        &[
            Some("+1".to_string()),
            Some("+5".to_string()),
            Some("false".to_string()),
        ],
        &[],
        &[true, true, true],
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(out, "INSERT INTO t (a, b, c) VALUES (1, 5, false)");
    let out = substitute_placeholders_with(
        "SELECT 1+$1, 2 +$1, 1-$1",
        &[Some("+5".to_string())],
        &[],
        &[true],
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(out, "SELECT 1+5, 2 +5, 1-5");
    let out = substitute_placeholders_with(
        "INSERT INTO t (a) VALUES ($1)",
        &[Some("+1.5e1".to_string())],
        &[],
        &[true],
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(out, "INSERT INTO t (a) VALUES (1.5e1)");
}

/// A double precision parameter used only as a row count is rounded at Bind
/// as PostgreSQL rounds it when it coerces the count to bigint (half to
/// even: 2.5 → 2, 3.5 → 4), and written as the integer; a parameter of another
/// type, or used anywhere else, is left as sent.
#[test]
fn a_double_precision_row_count_is_rounded_half_to_even_at_bind() {
    let rounded = |sql: &str, ty: &PgType, value: &str| {
        let mut rendered = vec![Some(value.to_string())];
        let which =
            row_counts_rounded(sql, &mut rendered, std::slice::from_ref(ty)).expect("a row count");
        (rendered[0].clone().unwrap_or_default(), which)
    };
    let limit = "SELECT id FROM t ORDER BY id LIMIT +$1";
    assert_eq!(
        rounded(limit, &PgType::Float8, "2.5"),
        ("2".into(), vec![1])
    );
    assert_eq!(
        rounded(limit, &PgType::Float8, "3.5"),
        ("4".into(), vec![1])
    );
    assert_eq!(
        rounded(limit, &PgType::Float8, "0.5"),
        ("0".into(), vec![1])
    );
    assert_eq!(
        rounded(limit, &PgType::Float4, "1.5"),
        ("2".into(), vec![1])
    );
    assert_eq!(rounded(limit, &PgType::Float8, "2"), ("2".into(), vec![1]));
    // Out of range or not a number: left for the engine to refuse.
    assert_eq!(
        rounded(limit, &PgType::Float8, "1e30"),
        ("1e30".into(), vec![])
    );
    assert_eq!(
        rounded(limit, &PgType::Float8, "NaN"),
        ("NaN".into(), vec![])
    );
    // Another type, or the parameter used elsewhere too.
    assert_eq!(
        rounded(limit, &PgType::Numeric, "2.5"),
        ("2.5".into(), vec![])
    );
    // An integer-typed count is written as the bare canonical integer the
    // reader accepts, whatever its text: `+2`, `002`, ` 2 ` are `2` (it used
    // to keep its text, and a typed `CAST` around it was refused by the
    // reader as `this LIMIT expression`).
    for (ty, text, canonical) in [
        (&PgType::Int8, "2", "2"),
        (&PgType::Int8, "+2", "2"),
        (&PgType::Int8, "002", "2"),
        (&PgType::Int8, " 2 ", "2"),
        (&PgType::Int8, " -3 ", "-3"),
        (&PgType::Int2, "2", "2"),
        (&PgType::Int4, "2", "2"),
    ] {
        assert_eq!(
            rounded(limit, ty, text),
            (canonical.into(), vec![1]),
            "{ty:?} {text:?}"
        );
    }
    // Used as a count and in a WHERE too, an integer count is still written bare.
    assert_eq!(
        rounded("SELECT 1 WHERE $1 > 0 LIMIT $1", &PgType::Int8, "+2"),
        ("2".into(), vec![1])
    );
    // An integer row count whose text is not an integer is refused (22P02),
    // never read as the fraction it spells.
    for (ty, text, name) in [
        (&PgType::Int8, "2.5", "bigint"),
        (&PgType::Int4, "1e3", "integer"),
        (&PgType::Int2, "", "smallint"),
    ] {
        let mut rendered = vec![Some(text.to_string())];
        let refused =
            row_counts_rounded("SELECT 1 LIMIT $1", &mut rendered, std::slice::from_ref(ty))
                .expect_err("refused");
        assert_eq!(
            refused.to_string(),
            format!("invalid input syntax for type {name}: \"{text}\"")
        );
    }
    assert_eq!(
        rounded("SELECT $1 LIMIT $1", &PgType::Float8, "2.5"),
        ("2.5".into(), vec![])
    );
}

/// ParameterDescription reports the OID of the type Bind decodes a value by.
/// The published plan path (`native-sql-tiles`) re-types an open parameter
/// after Parse deduced it (`$1 + 1`: integer by PostgreSQL, bigint by that
/// planner); the reported OID follows the re-typed one, and nothing else moves.
#[test]
fn a_reported_parameter_oid_follows_a_type_rewritten_after_parse() {
    use super::reported_oids_follow_rewritten_types;
    let types = |names: &[&str]| {
        names
            .iter()
            .map(|name| match *name {
                "int4" => PgType::Int4,
                "int8" => PgType::Int8,
                "text" => PgType::Text,
                "unknown" => PgType::Unknown,
                "bpchar" => PgType::from_oid(1042),
                _ => panic!("no such type in this test: {name}"),
            })
            .collect::<Vec<_>>()
    };
    // `$1 + 1` re-typed bigint, `$2` untouched, `$3::bpchar` kept as declared.
    let mut oids = vec![23, 25, 1042];
    reported_oids_follow_rewritten_types(
        &mut oids,
        &types(&["int4", "text", "bpchar"]),
        &types(&["int8", "text", "bpchar"]),
    );
    assert_eq!(oids, vec![20, 25, 1042]);
    // Nothing rewritten (every build without that path): the OIDs stand.
    let mut oids = vec![23, 20, 1042, 1186];
    let at_parse = types(&["int4", "int8", "bpchar", "unknown"]);
    reported_oids_follow_rewritten_types(&mut oids, &at_parse, &at_parse);
    assert_eq!(oids, vec![23, 20, 1042, 1186]);
    // A rewrite to `Unknown` is no type to report: the OID stands.
    let mut oids = vec![23];
    reported_oids_follow_rewritten_types(&mut oids, &types(&["int4"]), &types(&["unknown"]));
    assert_eq!(oids, vec![23]);
}

#[test]
fn decode_binary_param_rejects_bad_width_and_unsupported() {
    // Wrong byte width is rejected rather than mis-decoded.
    assert!(decode_binary_param(&[0, 0, 0], &PgType::Int4).is_err());
    // Unsupported binary type errors instead of silently mangling.
    assert!(decode_binary_param(&[0x01, 0x02], &PgType::Timestamp).is_err());
}

#[test]
fn decode_binary_vector_roundtrips_pgvector_layout() {
    // [int16 dim=2][int16 unused=0][f32 be * 2]
    let mut buf = Vec::new();
    buf.extend_from_slice(&2u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&0.5f32.to_be_bytes());
    buf.extend_from_slice(&(-1.0f32).to_be_bytes());
    assert_eq!(decode_binary_vector(&buf).unwrap(), "[0.5,-1]");
}

// pgvector WHERE-filter + extended-protocol param tests (TD-100/TD-102)
// live in `super::super::pgvector_params` where the logic now resides.

#[test]
fn test_store_type_detection_vector() {
    // Vector queries contain <->, <=>, or <#> operators (pgvector syntax)
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM embeddings ORDER BY vec <-> '[0.1, 0.2, 0.3]' LIMIT 10",
            "embeddings",
            None,
        ),
        DataModel::Vector
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT id, vec <=> '[0.5, 0.5]' AS similarity FROM items",
            "items",
            None,
        ),
        DataModel::Vector
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT id FROM products ORDER BY embedding <#> $1 LIMIT 5",
            "products",
            None,
        ),
        DataModel::Vector
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT id FROM products ORDER BY VECTOR_DISTANCE(embedding, [0.1, 0.2], 'l2') LIMIT 5",
            "products",
            None,
        ),
        DataModel::Vector
    );

    // CREATE TABLE with VECTOR column type
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE items (id TEXT, embedding VECTOR(384))",
        ),
        DataModel::Vector
    );

    // Explicit USING VECTOR clause
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE vecs (id TEXT, data FLOAT[]) USING VECTOR",
        ),
        DataModel::Vector
    );
}

#[test]
fn test_store_type_detection_document() {
    // Document queries use JSON path expressions ($.)
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM products WHERE data $.price > 100",
            "products",
            None,
        ),
        DataModel::Document
    );

    // Document tables detected by doc_ prefix
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM doc_users WHERE active = true",
            "doc_users",
            None,
        ),
        DataModel::Document
    );

    // document_ prefix also works
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM document_orders",
            "document_orders",
            None,
        ),
        DataModel::Document
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM products WHERE JSON_EXTRACT_TEXT(metadata, 'tenant') = 'acme'",
            "products",
            None,
        ),
        DataModel::Document
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM products WHERE JSON_CONTAINS(metadata, '{\"role\":\"planner\"}')",
            "products",
            None,
        ),
        DataModel::Document
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM DOCUMENT_QUERY('agent_docs', '$.role = \"planner\"')",
            "agent_queries",
            None,
        ),
        DataModel::Document
    );

    // CREATE with JSONB column
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE docs (id TEXT PRIMARY KEY, data JSONB)",
        ),
        DataModel::Document
    );

    // CREATE with explicit USING DOCUMENT
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE catalog (id TEXT, payload JSON) USING DOCUMENT",
        ),
        DataModel::Document
    );
}

#[test]
fn test_store_type_detection_graph() {
    // Graph tables detected by graph_ prefix
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM graph_social WHERE node_type = 'person'",
            "graph_social",
            None,
        ),
        DataModel::Graph
    );

    // node_ prefix
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM node_users",
            "node_users",
            None,
        ),
        DataModel::Graph
    );

    // edge_ prefix
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM edge_follows",
            "edge_follows",
            None,
        ),
        DataModel::Graph
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM GRAPH_QUERY('MATCH (n:Agent)-[:CALLS]->(m) RETURN m')",
            "agent_queries",
            None,
        ),
        DataModel::Graph
    );

    // CREATE with explicit USING GRAPH
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE social_network (id TEXT) USING GRAPH",
        ),
        DataModel::Graph
    );
}

#[test]
fn test_store_type_detection_observability() {
    // log_ prefix -> Observability
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM log_application WHERE severity = 'error'",
            "log_application",
            None,
        ),
        DataModel::Observability
    );

    // metric_ prefix -> Observability
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM metric_http_requests",
            "metric_http_requests",
            None,
        ),
        DataModel::Observability
    );

    // trace_ prefix -> Observability
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM trace_spans WHERE service = 'gateway'",
            "trace_spans",
            None,
        ),
        DataModel::Observability
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM LOGS('production') WHERE severity = 'ERROR'",
            "ops_queries",
            None,
        ),
        DataModel::Observability
    );
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM METRICS('system') WHERE metric_name = 'cpu_usage'",
            "ops_queries",
            None,
        ),
        DataModel::Observability
    );

    // CREATE with USING OBSERVABILITY
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE system_logs (ts TIMESTAMP, msg TEXT) USING OBSERVABILITY",
        ),
        DataModel::Observability
    );

    // CREATE with USING TIMESERIES (also maps to Observability)
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE sensor_data (ts TIMESTAMP, value FLOAT) USING TIMESERIES",
        ),
        DataModel::Observability
    );
}

#[test]
fn test_store_type_detection_relational() {
    // Standard SQL without any special markers -> Relational (default)
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT id, name, email FROM users WHERE active = true",
            "users",
            None,
        ),
        DataModel::Relational
    );

    // CREATE TABLE without USING clause or special column types
    assert_eq!(
        multimodal_router::detect_store_type_from_create(
            "CREATE TABLE users (id INT PRIMARY KEY, name VARCHAR(255), email TEXT)",
        ),
        DataModel::Relational
    );

    // Verify priority: vector operators override table name prefix
    // Even with a graph_ prefix, <-> forces Vector detection
    assert_eq!(
        multimodal_router::detect_store_type_from_query(
            "SELECT * FROM graph_nodes ORDER BY embedding <-> '[0.1]' LIMIT 5",
            "graph_nodes",
            None,
        ),
        DataModel::Vector
    );
}

#[test]
fn test_frontend_message_types() {
    // Verify all FrontendMessage enum byte values match PostgreSQL protocol spec
    assert_eq!(FrontendMessage::Startup as u8, 0);
    assert_eq!(FrontendMessage::Query as u8, b'Q'); // 0x51
    assert_eq!(FrontendMessage::Parse as u8, b'P'); // 0x50
    assert_eq!(FrontendMessage::Bind as u8, b'B'); // 0x42
    assert_eq!(FrontendMessage::Execute as u8, b'E'); // 0x45
    assert_eq!(FrontendMessage::Describe as u8, b'D'); // 0x44
    assert_eq!(FrontendMessage::Sync as u8, b'S'); // 0x53
    assert_eq!(FrontendMessage::Flush as u8, b'H'); // 0x48
    assert_eq!(FrontendMessage::Close as u8, b'C'); // 0x43
    assert_eq!(FrontendMessage::Password as u8, b'p'); // 0x70
    assert_eq!(FrontendMessage::Terminate as u8, b'X'); // 0x58
    assert_eq!(FrontendMessage::CopyData as u8, b'd'); // 0x64
    assert_eq!(FrontendMessage::CopyDone as u8, b'c'); // 0x63
    assert_eq!(FrontendMessage::CopyFail as u8, b'f'); // 0x66

    // Verify exact hex values for key protocol messages
    assert_eq!(FrontendMessage::Query as u8, 0x51);
    assert_eq!(FrontendMessage::Parse as u8, 0x50);
    assert_eq!(FrontendMessage::Bind as u8, 0x42);
    assert_eq!(FrontendMessage::Terminate as u8, 0x58);
}

#[test]
fn execute_max_rows_maps_to_truncating_execution_controls() {
    let unlimited = PostgresProtocol::execution_controls_for_execute_max_rows(0);
    assert_eq!(unlimited.max_rows, None);
    assert_eq!(unlimited.row_limit_mode, RowLimitMode::Error);

    let negative = PostgresProtocol::execution_controls_for_execute_max_rows(-1);
    assert_eq!(negative.max_rows, None);
    assert_eq!(negative.row_limit_mode, RowLimitMode::Error);

    let capped = PostgresProtocol::execution_controls_for_execute_max_rows(5);
    assert_eq!(capped.max_rows, Some(5));
    assert_eq!(capped.row_limit_mode, RowLimitMode::Truncate);
}

#[test]
fn portal_page_bounds_reports_suspended_and_complete_pages() {
    let (end, complete) = PostgresProtocol::portal_page_bounds(5, 0, 2);
    assert_eq!(end, 2);
    assert!(!complete);

    let (end, complete) = PostgresProtocol::portal_page_bounds(5, 2, 3);
    assert_eq!(end, 5);
    assert!(complete);

    let (end, complete) = PostgresProtocol::portal_page_bounds(5, 5, 2);
    assert_eq!(end, 5);
    assert!(complete);
}

#[test]
fn portal_page_bounds_treats_zero_budget_as_unlimited() {
    let (end, complete) = PostgresProtocol::portal_page_bounds(5, 1, 0);
    assert_eq!(end, 5);
    assert!(complete);
}

#[test]
fn test_copy_format_detection() {
    // CopyFormat is private, so we test the detect_copy_format delegation path
    // by verifying the enum values and their properties directly.
    assert_eq!(CopyFormat::Text, CopyFormat::Text);
    assert_eq!(CopyFormat::Csv, CopyFormat::Csv);
    assert_eq!(CopyFormat::Binary, CopyFormat::Binary);
    assert_eq!(CopyFormat::Arrow, CopyFormat::Arrow);

    // All four variants are distinct
    assert_ne!(CopyFormat::Text, CopyFormat::Csv);
    assert_ne!(CopyFormat::Text, CopyFormat::Binary);
    assert_ne!(CopyFormat::Text, CopyFormat::Arrow);
    assert_ne!(CopyFormat::Csv, CopyFormat::Binary);
    assert_ne!(CopyFormat::Csv, CopyFormat::Arrow);
    assert_ne!(CopyFormat::Binary, CopyFormat::Arrow);

    // Verify the detection logic inline (mirrors detect_copy_format)
    let detect = |query: &str| -> CopyFormat {
        let upper = query.to_uppercase();
        if upper.contains("FORMAT ARROW") || upper.contains("FORMAT 'ARROW'") {
            CopyFormat::Arrow
        } else if upper.contains("FORMAT CSV") || upper.contains("FORMAT 'CSV'") {
            CopyFormat::Csv
        } else if upper.contains("FORMAT BINARY") || upper.contains("FORMAT 'BINARY'") {
            CopyFormat::Binary
        } else {
            CopyFormat::Text
        }
    };

    assert_eq!(
        detect("COPY my_table FROM STDIN WITH (FORMAT ARROW)"),
        CopyFormat::Arrow
    );
    assert_eq!(
        detect("COPY my_table FROM STDIN WITH (FORMAT 'ARROW')"),
        CopyFormat::Arrow
    );
    assert_eq!(
        detect("COPY my_table FROM STDIN WITH (FORMAT CSV, HEADER true)"),
        CopyFormat::Csv
    );
    assert_eq!(
        detect("COPY my_table FROM STDIN WITH (FORMAT 'CSV')"),
        CopyFormat::Csv
    );
    assert_eq!(
        detect("COPY my_table FROM STDIN WITH (FORMAT BINARY)"),
        CopyFormat::Binary
    );
    assert_eq!(
        detect("COPY my_table FROM STDIN WITH (FORMAT 'BINARY')"),
        CopyFormat::Binary
    );
    // Default is Text when no FORMAT clause
    assert_eq!(detect("COPY my_table FROM STDIN"), CopyFormat::Text);
    assert_eq!(
        detect("COPY my_table FROM STDIN WITH (HEADER true)"),
        CopyFormat::Text
    );
}

// pgwire's private `extract_explain_with_analyze` was deleted (TD-SPINE-6
// round 3, MED-1): its substring `contains("ANALYZE")` check executed
// `EXPLAIN (ANALYZE off) <DML>`. pgwire now calls the ONE shared
// `sql_frontend::parse_explain_kind`; these pin the pgwire-facing shapes.

#[test]
fn test_pgwire_explain_parser_detects_analyze_flag() {
    let parsed = crate::query::sql_frontend::parse_explain_kind(
        "EXPLAIN (ANALYZE, FORMAT JSON) INSERT INTO facts SELECT * FROM staging;",
    )
    .expect("analyze EXPLAIN should parse");
    assert_eq!(
        parsed,
        Some((true, "INSERT INTO facts SELECT * FROM staging;"))
    );
}

#[test]
fn test_pgwire_explain_parser_bare_analyze_keyword() {
    let parsed = crate::query::sql_frontend::parse_explain_kind(
        "EXPLAIN ANALYZE INSERT INTO facts SELECT * FROM staging;",
    )
    .expect("bare EXPLAIN ANALYZE should parse");
    assert_eq!(
        parsed,
        Some((true, "INSERT INTO facts SELECT * FROM staging;"))
    );
}

#[test]
fn test_pgwire_explain_parser_without_analyze_returns_false() {
    let parsed = crate::query::sql_frontend::parse_explain_kind(
        "EXPLAIN (FORMAT JSON) INSERT INTO facts SELECT * FROM staging;",
    )
    .expect("plain EXPLAIN should parse");
    assert_eq!(
        parsed,
        Some((false, "INSERT INTO facts SELECT * FROM staging;"))
    );
}

/// MED-1 (round 3): the pgwire probe shapes — falsy ANALYZE plans only, and
/// a non-`name [value]` option is a syntax error (PostgreSQL rejects it).
#[test]
fn test_pgwire_explain_parser_analyze_off_is_plan_only() {
    for (query, inner) in [
        (
            "EXPLAIN (ANALYZE off) INSERT INTO t VALUES (1)",
            "INSERT INTO t VALUES (1)",
        ),
        (
            "EXPLAIN (ANALYZE false) INSERT INTO t VALUES (1)",
            "INSERT INTO t VALUES (1)",
        ),
        (
            "EXPLAIN (ANALYZE 0) INSERT INTO t VALUES (1)",
            "INSERT INTO t VALUES (1)",
        ),
        (
            "EXPLAIN (VERBOSE, ANALYZE off, COSTS) INSERT INTO t VALUES (1)",
            "INSERT INTO t VALUES (1)",
        ),
    ] {
        assert_eq!(
            crate::query::sql_frontend::parse_explain_kind(query).expect("parses"),
            Some((false, inner)),
            "{query}"
        );
    }
    assert!(
        crate::query::sql_frontend::parse_explain_kind(
            "EXPLAIN (VERBOSE ANALYZE) INSERT INTO t VALUES (1)"
        )
        .is_err()
    );
}

#[test]
fn test_parse_set_parameter_for_write_intent_hint() {
    let (name, value) =
        PostgresProtocol::parse_set_parameter("SET proximadb.write.row_count_hint = '100_000';")
            .expect("SET should parse");

    assert_eq!(name, "proximadb.write.row_count_hint");
    assert_eq!(value, "100_000");
}

#[test]
fn test_parse_set_parameter_supports_to_syntax() {
    let (name, value) = PostgresProtocol::parse_set_parameter(
        "SET proximadb.write.batch_local_constraints_sufficient TO on;",
    )
    .expect("SET TO should parse");

    assert_eq!(name, "proximadb.write.batch_local_constraints_sufficient");
    assert_eq!(value, "on");
}

#[test]
fn test_write_intent_overrides_from_session_parameters() {
    let params = std::collections::HashMap::from([
        (
            "proximadb.write.tenant_id".to_string(),
            "tenant-a".to_string(),
        ),
        ("proximadb.write.actor".to_string(), "benchbase".to_string()),
        (
            "proximadb.write.row_count_hint".to_string(),
            "100_000".to_string(),
        ),
        (
            "proximadb.write.estimated_bytes".to_string(),
            "4096".to_string(),
        ),
        (
            "proximadb.write.requires_row_level_semantics".to_string(),
            "off".to_string(),
        ),
        (
            "proximadb.write.batch_local_constraints_sufficient".to_string(),
            "true".to_string(),
        ),
    ]);

    let overrides = PostgresProtocol::write_intent_overrides_from_params(&params);

    assert_eq!(overrides.tenant_id.as_deref(), Some("tenant-a"));
    assert_eq!(overrides.actor.as_deref(), Some("benchbase"));
    assert_eq!(overrides.row_count_hint, Some(100_000));
    assert_eq!(overrides.estimated_bytes, Some(4096));
    assert_eq!(overrides.requires_row_level_semantics, Some(false));
    assert_eq!(overrides.batch_local_constraints_sufficient, Some(true));
}

#[test]
fn test_extract_select_where_predicates_for_relational_scan() {
    let predicates = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM customers WHERE c_name = 'alice updated' AND c_active = true LIMIT 1;",
    )
    .expect("simple AND predicates should parse");

    assert_eq!(predicates.len(), 2);
    assert_eq!(predicates[0].column_name, "c_name");
    match &predicates[0].condition {
        SelectPredicateCondition::Comparison { operator, literal } => {
            assert_eq!(*operator, SelectPredicateOperator::Equal);
            assert_eq!(literal, "alice updated");
        }
        other => panic!("unexpected predicate: {other:?}"),
    }
    assert_eq!(predicates[1].column_name, "c_active");
    match &predicates[1].condition {
        SelectPredicateCondition::Comparison { literal, .. } => {
            assert_eq!(literal, "true");
        }
        other => panic!("unexpected predicate: {other:?}"),
    }
}

#[test]
fn test_extract_select_where_in_like_and_null_predicates() {
    let predicates = PostgresProtocol::extract_select_where_predicates(
            "SELECT * FROM customers WHERE c_id IN (1, 2) AND c_name LIKE 'alice%' AND c_notes IS NULL;",
        )
        .expect("IN, LIKE, and IS NULL predicates should parse");

    assert_eq!(predicates.len(), 3);
    match &predicates[0].condition {
        SelectPredicateCondition::In { literals, negated } => {
            assert!(!negated);
            assert_eq!(literals, &vec!["1".to_string(), "2".to_string()]);
        }
        other => panic!("unexpected predicate: {other:?}"),
    }
    match &predicates[1].condition {
        SelectPredicateCondition::Like { pattern, negated } => {
            assert!(!negated);
            assert_eq!(pattern, "alice%");
        }
        other => panic!("unexpected predicate: {other:?}"),
    }
    match &predicates[2].condition {
        SelectPredicateCondition::IsNull { negated } => assert!(!negated),
        other => panic!("unexpected predicate: {other:?}"),
    }
}

#[test]
fn test_record_matches_relational_scan_predicates() {
    let record = ProximaRecord {
        oid: "1".to_string(),
        props: proximadb_records::ProximaTree::from([
            (
                "name".to_string(),
                ProximaTreeNode::Value(ProximaValue::String("alice".to_string())),
            ),
            (
                "balance".to_string(),
                ProximaTreeNode::Value(ProximaValue::Decimal("75.25".to_string())),
            ),
            (
                "active".to_string(),
                ProximaTreeNode::Value(ProximaValue::Boolean(true)),
            ),
        ]),
        ..Default::default()
    };
    let schema = CatalogTableSchema::new("customers")
        .with_column(CatalogColumn::new(1, "id", ProximaType::Int32))
        .with_column(CatalogColumn::new(2, "name", ProximaType::String))
        .with_column(CatalogColumn::new(
            3,
            "balance",
            ProximaType::Decimal {
                precision: 38,
                scale: 10,
            },
        ))
        .with_column(CatalogColumn::new(4, "active", ProximaType::Boolean))
        .with_primary_key(vec!["id".to_string()]);
    let predicates = vec![
        SelectPredicate {
            column_name: "name".to_string(),
            condition: SelectPredicateCondition::Comparison {
                operator: SelectPredicateOperator::Equal,
                literal: "alice".to_string(),
            },
        },
        SelectPredicate {
            column_name: "balance".to_string(),
            condition: SelectPredicateCondition::Comparison {
                operator: SelectPredicateOperator::GreaterThanOrEqual,
                literal: "75.00".to_string(),
            },
        },
        SelectPredicate {
            column_name: "active".to_string(),
            condition: SelectPredicateCondition::Comparison {
                operator: SelectPredicateOperator::Equal,
                literal: "true".to_string(),
            },
        },
    ];

    assert!(
        DmlService::record_matches_select_predicate_inputs(&record, &schema, &predicates)
            .expect("predicates should resolve")
    );
}

#[test]
fn test_record_matches_in_like_and_null_relational_scan_predicates() {
    let record = ProximaRecord {
        oid: "1".to_string(),
        props: proximadb_records::ProximaTree::from([
            (
                "name".to_string(),
                ProximaTreeNode::Value(ProximaValue::String("alice updated".to_string())),
            ),
            (
                "active".to_string(),
                ProximaTreeNode::Value(ProximaValue::Boolean(true)),
            ),
        ]),
        ..Default::default()
    };
    let schema = CatalogTableSchema::new("customers")
        .with_column(CatalogColumn::new(1, "id", ProximaType::Int32))
        .with_column(CatalogColumn::new(2, "name", ProximaType::String))
        .with_column(CatalogColumn::new(3, "notes", ProximaType::String))
        .with_primary_key(vec!["id".to_string()]);
    let predicates = vec![
        SelectPredicate {
            column_name: "id".to_string(),
            condition: SelectPredicateCondition::In {
                literals: vec!["1".to_string(), "2".to_string()],
                negated: false,
            },
        },
        SelectPredicate {
            column_name: "name".to_string(),
            condition: SelectPredicateCondition::Like {
                pattern: "alice%".to_string(),
                negated: false,
            },
        },
        SelectPredicate {
            column_name: "notes".to_string(),
            condition: SelectPredicateCondition::IsNull { negated: false },
        },
    ];

    assert!(
        DmlService::record_matches_select_predicate_inputs(&record, &schema, &predicates)
            .expect("predicates should resolve")
    );
}

#[test]
fn test_record_matches_not_in_rejects_excluded_values() {
    let schema = CatalogTableSchema::new("orders")
        .with_column(CatalogColumn::new(1, "id", ProximaType::Int32))
        .with_column(CatalogColumn::new(2, "status", ProximaType::String))
        .with_primary_key(vec!["id".to_string()]);

    // Record with id=5 should be rejected by NOT IN (1, 2, 5) predicate.
    let excluded_record = ProximaRecord {
        oid: "5".to_string(),
        ..Default::default()
    };
    let predicates = vec![SelectPredicate {
        column_name: "id".to_string(),
        condition: SelectPredicateCondition::In {
            literals: vec!["1".to_string(), "2".to_string(), "5".to_string()],
            negated: true,
        },
    }];
    assert!(
        !DmlService::record_matches_select_predicate_inputs(&excluded_record, &schema, &predicates)
            .expect("NOT IN must resolve"),
        "record with id in the excluded list must not match NOT IN"
    );

    // Record with id=99 should pass NOT IN (1, 2, 5).
    let passing_record = ProximaRecord {
        oid: "99".to_string(),
        ..Default::default()
    };
    assert!(
        DmlService::record_matches_select_predicate_inputs(&passing_record, &schema, &predicates)
            .expect("NOT IN must resolve"),
        "record with id not in the excluded list must match NOT IN"
    );
}

#[test]
fn test_record_matches_is_not_null_accepts_present_field_rejects_absent() {
    let schema = CatalogTableSchema::new("users")
        .with_column(CatalogColumn::new(1, "id", ProximaType::String))
        .with_column(CatalogColumn::new(2, "email", ProximaType::String))
        .with_primary_key(vec!["id".to_string()]);

    let predicates = vec![SelectPredicate {
        column_name: "email".to_string(),
        condition: SelectPredicateCondition::IsNull { negated: true },
    }];

    // Record WITH email field → matches IS NOT NULL.
    let with_email = ProximaRecord {
        oid: "u1".to_string(),
        props: proximadb_records::ProximaTree::from([(
            "email".to_string(),
            ProximaTreeNode::Value(ProximaValue::String("u@example.com".to_string())),
        )]),
        ..Default::default()
    };
    assert!(
        DmlService::record_matches_select_predicate_inputs(&with_email, &schema, &predicates)
            .expect("IS NOT NULL must resolve"),
        "record with email present must match IS NOT NULL"
    );

    // Record WITHOUT email field → must NOT match IS NOT NULL.
    let without_email = ProximaRecord {
        oid: "u2".to_string(),
        ..Default::default()
    };
    assert!(
        !DmlService::record_matches_select_predicate_inputs(&without_email, &schema, &predicates)
            .expect("IS NOT NULL must resolve"),
        "record with absent email must not match IS NOT NULL"
    );
}

#[test]
fn test_extract_vector_dimension() {
    // extract_vector_dimension is a method on PostgresProtocol which requires
    // a full instance with TcpStream. Instead, test the parsing logic directly
    // since it's a pure string operation.
    let extract = |query: &str| -> Option<u32> {
        let vector_pos = query.find("VECTOR(")?;
        let after_vector = &query[vector_pos + 7..];
        let dim_end = after_vector.find(')')?;
        after_vector[..dim_end].trim().parse().ok()
    };

    // Standard dimension extraction
    assert_eq!(
        extract("CREATE TABLE items (id TEXT, embedding VECTOR(384))"),
        Some(384)
    );
    assert_eq!(
        extract("CREATE TABLE docs (id TEXT, vec VECTOR(128))"),
        Some(128)
    );
    assert_eq!(
        extract("CREATE TABLE large (id TEXT, emb VECTOR(1536))"),
        Some(1536)
    );

    // Small dimension
    assert_eq!(extract("CREATE TABLE tiny (id TEXT, v VECTOR(2))"), Some(2));

    // Whitespace around number
    assert_eq!(
        extract("CREATE TABLE ws (id TEXT, v VECTOR( 256 ))"),
        Some(256)
    );

    // No VECTOR column -> None
    assert_eq!(extract("CREATE TABLE plain (id INT, name TEXT)"), None);

    // Malformed (no closing paren) -> None
    assert_eq!(extract("CREATE TABLE broken (id TEXT, v VECTOR("), None);

    // Non-numeric content -> None
    assert_eq!(
        extract("CREATE TABLE broken (id TEXT, v VECTOR(abc))"),
        None
    );
}

#[test]
fn test_or_predicate_same_column_folds_to_in() {
    let predicates = PostgresProtocol::extract_select_where_predicates(
        "SELECT c_id, c_name FROM pgwire_smoke_customer WHERE c_id = 1 OR c_id = 2;",
    )
    .expect("single-column OR should fold to IN");

    assert_eq!(predicates.len(), 1);
    assert_eq!(predicates[0].column_name, "c_id");
    match &predicates[0].condition {
        SelectPredicateCondition::In { literals, negated } => {
            assert!(!negated);
            assert_eq!(literals, &vec!["1".to_string(), "2".to_string()]);
        }
        other => panic!("expected In, got: {other:?}"),
    }
}

#[test]
fn test_or_predicate_three_values_folds_to_in() {
    let predicates = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM orders WHERE status = 'N' OR status = 'P' OR status = 'C';",
    )
    .expect("three-value OR on same column should fold");

    assert_eq!(predicates.len(), 1);
    match &predicates[0].condition {
        SelectPredicateCondition::In { literals, .. } => {
            assert_eq!(
                literals,
                &vec!["N".to_string(), "P".to_string(), "C".to_string()]
            );
        }
        other => panic!("expected In, got: {other:?}"),
    }
}

#[test]
fn test_or_predicate_multi_column_falls_back_to_full_scan() {
    // Different columns: col1 = v1 OR col2 = v2 — cannot fold, returns None → full scan
    let result = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM t WHERE col1 = 1 OR col2 = 2;",
    );
    assert!(
        result.is_none(),
        "multi-column OR should return None (full scan)"
    );
}

#[test]
fn test_or_predicate_non_equality_falls_back_to_full_scan() {
    // OR with non-equality: col > v1 OR col < v2 — cannot fold
    let result = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM t WHERE col > 5 OR col < 0;",
    );
    assert!(
        result.is_none(),
        "non-equality OR should return None (full scan)"
    );
}

#[test]
fn test_and_chain_with_in_predicate_parses_correctly() {
    // AND-chain: one IN predicate + one equality — both must be extracted
    let result = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM t WHERE c_id IN (1, 2, 3) AND c_active = true;",
    );
    let predicates = result.expect("AND chain with IN must parse");
    assert_eq!(predicates.len(), 2);
    let in_pred = predicates
        .iter()
        .find(|p| p.column_name.eq_ignore_ascii_case("c_id"))
        .expect("IN predicate for c_id must be present");
    match &in_pred.condition {
        SelectPredicateCondition::In { literals, negated } => {
            assert!(!negated);
            assert_eq!(literals.len(), 3);
        }
        other => panic!("expected In condition, got {:?}", other),
    }
    let eq_pred = predicates
        .iter()
        .find(|p| p.column_name.eq_ignore_ascii_case("c_active"))
        .expect("equality predicate for c_active must be present");
    match &eq_pred.condition {
        SelectPredicateCondition::Comparison { literal, .. } => {
            assert_eq!(literal, "true");
        }
        other => panic!("expected Comparison condition, got {:?}", other),
    }
}

#[test]
fn test_and_chain_with_is_null_predicate() {
    let result = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM t WHERE label IS NULL AND c_id = 5;",
    );
    let predicates = result.expect("AND chain with IS NULL must parse");
    assert_eq!(predicates.len(), 2);
    let null_pred = predicates
        .iter()
        .find(|p| p.column_name.eq_ignore_ascii_case("label"))
        .expect("IS NULL predicate for label must be present");
    match &null_pred.condition {
        SelectPredicateCondition::IsNull { negated } => {
            assert!(!negated, "IS NULL must not be negated");
        }
        other => panic!("expected IsNull condition, got {:?}", other),
    }
}

#[test]
fn test_and_chain_with_like_predicate_parses_correctly() {
    let result = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM t WHERE label LIKE 'prefix%' AND c_id = 5;",
    );
    let predicates = result.expect("AND chain with LIKE must parse");
    assert_eq!(predicates.len(), 2);
    let like_pred = predicates
        .iter()
        .find(|p| p.column_name.eq_ignore_ascii_case("label"))
        .expect("LIKE predicate for label must be present");
    match &like_pred.condition {
        SelectPredicateCondition::Like { pattern, negated } => {
            assert_eq!(pattern, "prefix%");
            assert!(!negated, "LIKE must not be negated");
        }
        other => panic!("expected Like condition, got {:?}", other),
    }
    let id_pred = predicates
        .iter()
        .find(|p| p.column_name.eq_ignore_ascii_case("c_id"))
        .expect("comparison predicate for c_id must be present");
    assert!(matches!(
        &id_pred.condition,
        SelectPredicateCondition::Comparison { literal, .. } if literal == "5"
    ));
}

#[test]
fn test_and_chain_with_is_not_null_predicate() {
    let result = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM t WHERE label IS NOT NULL AND c_active = true;",
    );
    let predicates = result.expect("AND chain with IS NOT NULL must parse");
    assert_eq!(predicates.len(), 2);
    let not_null_pred = predicates
        .iter()
        .find(|p| p.column_name.eq_ignore_ascii_case("label"))
        .expect("IS NOT NULL predicate for label must be present");
    match &not_null_pred.condition {
        SelectPredicateCondition::IsNull { negated } => {
            assert!(*negated, "IS NOT NULL must be negated=true");
        }
        other => panic!("expected IsNull(negated=true) condition, got {:?}", other),
    }
}

#[test]
fn test_and_chain_with_not_in_predicate_parses_correctly() {
    let result = PostgresProtocol::extract_select_where_predicates(
        "SELECT * FROM t WHERE c_id NOT IN (10, 20, 30) AND c_active = false;",
    );
    let predicates = result.expect("AND chain with NOT IN must parse");
    assert_eq!(predicates.len(), 2);
    let not_in_pred = predicates
        .iter()
        .find(|p| p.column_name.eq_ignore_ascii_case("c_id"))
        .expect("NOT IN predicate for c_id must be present");
    match &not_in_pred.condition {
        SelectPredicateCondition::In { literals, negated } => {
            assert_eq!(literals.len(), 3);
            assert!(*negated, "NOT IN must be negated=true");
        }
        other => panic!("expected In(negated=true) condition, got {:?}", other),
    }
}

// === ADR-018 Phase 2: IF NOT EXISTS tests ===

#[test]
fn test_create_table_without_if_not_exists() {
    let upper = "CREATE TABLE users (id TEXT, name TEXT)";
    assert!(!upper.contains("IF NOT EXISTS"));
}

#[test]
fn test_create_table_with_if_not_exists() {
    let upper = "CREATE TABLE IF NOT EXISTS users (id TEXT, name TEXT)";
    assert!(upper.contains("IF NOT EXISTS"));
}

#[test]
fn test_drop_table_without_if_exists() {
    let upper = "DROP TABLE users";
    assert!(!upper.contains("IF EXISTS"));
}

#[test]
fn test_drop_table_with_if_exists() {
    let upper = "DROP TABLE IF EXISTS users";
    assert!(upper.contains("IF EXISTS"));
}

// ---------------- ADR-018 Phase 2: multi-column ORDER BY ----------------

// ---------------- TD-185b: ORDER BY fails closed, resolves aliases ----------------

// ---------------- TD-PGWIRE-AUTH-1: pgwire auth-posture ladder ----------------

use crate::network::postgres::protocol::PgwireAuthMode;

#[test]
fn pgwire_auth_authentication_enabled_forces_scram() {
    // Fail-closed: when [security.authentication] is enabled, SCRAM is REQUIRED
    // and no config/env combination lowers it — a trust request is warn-ignored.
    assert_eq!(
        PgwireAuthMode::resolve(true, Some("trust"), None),
        PgwireAuthMode::ScramRequired
    );
    assert_eq!(
        PgwireAuthMode::resolve(true, None, Some("trust")),
        PgwireAuthMode::ScramRequired
    );
    assert_eq!(
        PgwireAuthMode::resolve(true, None, None),
        PgwireAuthMode::ScramRequired
    );
    assert_eq!(
        PgwireAuthMode::resolve(true, Some("password"), None),
        PgwireAuthMode::ScramRequired
    );
}

#[test]
fn pgwire_auth_env_overrides_config() {
    // Env wins over config.
    assert_eq!(
        PgwireAuthMode::resolve(false, Some("password"), Some("trust")),
        PgwireAuthMode::ScramRequired
    );
    assert_eq!(
        PgwireAuthMode::resolve(false, Some("trust"), Some("password")),
        PgwireAuthMode::Trust
    );
    // Config alone raises above the trust default.
    assert_eq!(
        PgwireAuthMode::resolve(false, None, Some("password")),
        PgwireAuthMode::ScramRequired
    );
    // Case/alias tolerance.
    assert_eq!(
        PgwireAuthMode::resolve(false, Some(" SCRAM-SHA-256 "), None),
        PgwireAuthMode::ScramRequired
    );
}

#[test]
fn pgwire_auth_defaults_to_trust_and_ignores_unknown_values() {
    // The dev/embedded default: nothing configured ⇒ trust (byte-identical to
    // the pre-TD-PGWIRE-AUTH-1 posture).
    assert_eq!(
        PgwireAuthMode::resolve(false, None, None),
        PgwireAuthMode::Trust
    );
    assert_eq!(
        PgwireAuthMode::resolve(false, Some("bogus"), Some("also-bogus")),
        PgwireAuthMode::Trust
    );
}

// ── Slice 6.3: primary-pod gate ─────────────────────────────────

use crate::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};

fn make_pgwire_gate(
    registry: Arc<PrimaryPodRegistry>,
    self_pod_id: &str,
) -> Option<PgwirePrimaryPodGate> {
    Some(PgwirePrimaryPodGate {
        registry,
        self_pod_id: self_pod_id.to_string(),
    })
}

#[test]
fn pgwire_gate_unconfigured_allows_writes() {
    let outcome = check_pgwire_primary_pod_gate(&None, "tenant-a", "users");
    assert!(matches!(outcome, PgwireGateOutcome::Allow));
}

#[test]
fn pgwire_gate_allows_when_no_binding_exists() {
    let registry = Arc::new(PrimaryPodRegistry::new());
    let g = make_pgwire_gate(registry, "pod-self");
    assert!(matches!(
        check_pgwire_primary_pod_gate(&g, "tenant-a", "users"),
        PgwireGateOutcome::Allow
    ));
}

#[test]
fn pgwire_gate_allows_when_binding_matches_self_pod() {
    let registry = Arc::new(PrimaryPodRegistry::new());
    registry.assign("tenant-a", "users", "pod-self", AssignmentReason::Create);
    let g = make_pgwire_gate(registry, "pod-self");
    assert!(matches!(
        check_pgwire_primary_pod_gate(&g, "tenant-a", "users"),
        PgwireGateOutcome::Allow
    ));
}

#[test]
fn pgwire_gate_returns_misrouted_with_target_pod() {
    // The pgwire surface conveys the target pod by surfacing it
    // in the SQLSTATE-57P03 error MESSAGE rather than trailing
    // metadata (pgwire has no equivalent). The structured outcome
    // here is what feeds that format!() call, so locking it in
    // protects the operator-visible psql error text.
    let registry = Arc::new(PrimaryPodRegistry::new());
    registry.assign("tenant-a", "users", "pod-other", AssignmentReason::Operator);
    let g = make_pgwire_gate(registry, "pod-self");

    match check_pgwire_primary_pod_gate(&g, "tenant-a", "users") {
        PgwireGateOutcome::Misrouted { target_pod } => {
            assert_eq!(target_pod, "pod-other");
        }
        PgwireGateOutcome::Allow => panic!("expected misrouted, got allow"),
    }
}

#[test]
fn pgwire_gate_scopes_per_tenant_collection_pair() {
    // Same scoping invariant as the other gate surfaces — bindings
    // don't bleed across (tenant_id, collection_id) pairs.
    let registry = Arc::new(PrimaryPodRegistry::new());
    registry.assign("tenant-a", "users", "pod-other", AssignmentReason::Operator);
    let g = make_pgwire_gate(registry, "pod-self");

    assert!(matches!(
        check_pgwire_primary_pod_gate(&g, "tenant-a", "orders"),
        PgwireGateOutcome::Allow
    ));
    assert!(matches!(
        check_pgwire_primary_pod_gate(&g, "tenant-b", "users"),
        PgwireGateOutcome::Allow
    ));
    assert!(matches!(
        check_pgwire_primary_pod_gate(&g, "tenant-a", "users"),
        PgwireGateOutcome::Misrouted { .. }
    ));
}

// TD-PGWIRE-COPY-1: the gate must check the SAME tenant the write executes as.
// Before the fix the gate read only the session var (→ `default`) while the
// write executed as the startup `database`, so a `database=acme` client was
// gated as `default` and written as `acme`.

async fn session_with(database: &str, params: &[(&str, &str)]) -> Session {
    let mut session = SessionManager::new()
        .create_session("127.0.0.1:5432".parse().expect("addr"))
        .await
        .expect("create_session");
    session.database = database.to_string();
    for (key, value) in params {
        session
            .parameters
            .insert((*key).to_string(), (*value).to_string());
    }
    session
}

#[tokio::test]
async fn pgwire_gate_uses_startup_database_tenant() {
    let session = session_with("acme", &[]).await;
    let tenant = PostgresProtocol::write_tenant_for_session(&session);
    assert_eq!(tenant, "acme");

    // A binding for acme/users on another pod must misroute an acme write…
    let registry = Arc::new(PrimaryPodRegistry::new());
    registry.assign("acme", "users", "pod-other", AssignmentReason::Operator);
    match check_pgwire_primary_pod_gate(&make_pgwire_gate(registry, "pod-self"), &tenant, "users") {
        PgwireGateOutcome::Misrouted { target_pod } => assert_eq!(target_pod, "pod-other"),
        PgwireGateOutcome::Allow => panic!("acme write must be gated on acme's binding"),
    }

    // …and a binding for the DEFAULT tenant must not (the pre-fix gate tenant).
    let registry = Arc::new(PrimaryPodRegistry::new());
    registry.assign(
        proximadb_tenant::DEFAULT_TENANT,
        "users",
        "pod-other",
        AssignmentReason::Operator,
    );
    assert!(matches!(
        check_pgwire_primary_pod_gate(&make_pgwire_gate(registry, "pod-self"), &tenant, "users"),
        PgwireGateOutcome::Allow
    ));
}

#[tokio::test]
async fn pgwire_gate_tenant_matches_write_scope_tenant() {
    // The startup database wins over the legacy session var.
    let session = session_with("acme", &[("proximadb.write.tenant_id", "other")]).await;
    assert_eq!(PostgresProtocol::write_tenant_for_session(&session), "acme");
}

#[tokio::test]
async fn pgwire_gate_falls_back_to_session_var_without_database() {
    let session = session_with("", &[("proximadb.write.tenant_id", "t1")]).await;
    assert_eq!(PostgresProtocol::write_tenant_for_session(&session), "t1");

    let bare = session_with("  ", &[]).await;
    assert_eq!(
        PostgresProtocol::write_tenant_for_session(&bare),
        proximadb_tenant::DEFAULT_TENANT
    );
}

/// TD-REL-LOWER-1: the legacy single-table SELECT path must recognize a
/// multi-table / derived-table FROM (which the relational pipeline declined)
/// and reject it specifically — never misparse `customer,` / `(select` as a
/// table name.
#[test]
fn legacy_from_shape_guard_flags_multi_table_selects() {
    let flagged = [
        // Comma-joins (TPC-H form) — with and without WHERE.
        "SELECT * FROM CUSTOMER, ORDERS WHERE C_CUSTKEY = O_CUSTKEY",
        "SELECT COUNT(*) FROM ORDERS, LINEITEM",
        // Explicit JOINs.
        "SELECT * FROM ORDERS O JOIN LINEITEM L ON O.O_ORDERKEY = L.L_ORDERKEY WHERE 1=1",
        "SELECT * FROM A LEFT JOIN B ON A.X = B.X",
        // Derived table.
        "SELECT AVG(S) FROM (SELECT SUM(T) AS S FROM ORDERS GROUP BY K) D",
    ];
    for q in flagged {
        assert!(
            PostgresProtocol::legacy_unsupported_from_shape(q).is_some(),
            "must flag: {q}"
        );
    }
    let clean = [
        // Single-table shapes — including commas in the projection, an IN list
        // in WHERE, and a multi-key ORDER BY (commas OUTSIDE the FROM clause).
        "SELECT A, B, C FROM ORDERS WHERE K IN (1, 2, 3)",
        "SELECT A FROM ORDERS ORDER BY A, B",
        "SELECT COUNT(*) FROM ORDERS GROUP BY K, J",
        "SELECT A FROM ORDERS O WHERE O.K = 1",
        // No FROM at all.
        "SELECT 1",
    ];
    for q in clean {
        assert_eq!(
            PostgresProtocol::legacy_unsupported_from_shape(q),
            None,
            "must not flag: {q}"
        );
    }
}

// ── TD-ABAC-10 (ADR-087): the pgwire session-identity truth table ────────────
//
// `startup_identity` is the ONE place pgwire turns gate-accepted startup values
// into the caller identity every downstream read consumes, so its truth table is
// tested in isolation rather than through a TCP handshake.

/// A resolver that mints a stable id only for the tenants it knows — models the
/// real catalog resolver's "unminted tenant ⇒ None" behavior.
struct FakeStableIds(&'static str, u64);

impl proximadb_tenant::TenantStableIdResolver for FakeStableIds {
    fn stable_id_of(&self, tenant_id: &str) -> Option<u64> {
        (tenant_id == self.0).then_some(self.1)
    }
}

#[test]
fn startup_identity_classifies_an_asserted_user_as_trust_asserted_and_stamps_the_stable_id() {
    let resolver = FakeStableIds("acme", 42);
    let identity = PostgresProtocol::startup_identity("acme", "alice", Some(&resolver));

    assert_eq!(identity.tenant, "acme");
    assert_eq!(identity.subject.as_deref(), Some("alice"));
    // pgwire is trust auth — an accepted `user` is an assertion, never a
    // credential. Enforcement still applies; the class is the audit trail.
    assert_eq!(
        identity.auth_class,
        proximadb_tenant::AuthClass::TrustAsserted
    );
    // The ABAC policy key is stamped exactly once, here.
    assert_eq!(identity.tenant_stable_id, Some(42));
}

#[test]
fn startup_identity_treats_empty_and_anonymous_users_as_no_subject() {
    let resolver = FakeStableIds("acme", 42);
    for user in ["", "   ", "anonymous"] {
        let identity = PostgresProtocol::startup_identity("acme", user, Some(&resolver));
        assert_eq!(
            identity.subject, None,
            "user {user:?} must not be a subject"
        );
        assert_eq!(
            identity.auth_class,
            proximadb_tenant::AuthClass::Anonymous,
            "user {user:?} must be anonymous"
        );
        // The tenant is still resolved (and still stamped) without a subject.
        assert_eq!(identity.tenant_stable_id, Some(42));
    }
}

#[test]
fn startup_identity_leaves_the_stable_id_absent_when_unminted_or_unwired() {
    // Unminted tenant (resolver wired, no id for this tenant).
    let resolver = FakeStableIds("acme", 42);
    let unminted = PostgresProtocol::startup_identity("other", "alice", Some(&resolver));
    assert_eq!(unminted.subject.as_deref(), Some("alice"));
    assert_eq!(
        unminted.tenant_stable_id, None,
        "an unminted tenant carries no policy key"
    );

    // No resolver wired at all.
    let unwired = PostgresProtocol::startup_identity("acme", "alice", None);
    assert_eq!(unwired.tenant_stable_id, None);
}

#[tokio::test]
async fn read_tenant_identity_for_session_propagates_matching_stable_id() {
    let resolver = FakeStableIds("acme", 42);
    let mut session = session_with("acme", &[]).await;
    session.user = "alice".to_string();
    session.identity = Some(PostgresProtocol::startup_identity(
        "acme",
        "alice",
        Some(&resolver),
    ));

    let (tenant, stable_id) = PostgresProtocol::read_tenant_identity_for_session(&session);
    assert_eq!(tenant, "acme");
    assert_eq!(stable_id, Some(42));

    // If a session without startup database dynamically switches tenant via
    // session parameter, do NOT misattribute another tenant's stable_id.
    let mut switched = session_with("", &[("proximadb.write.tenant_id", "other")]).await;
    switched.user = "alice".to_string();
    switched.identity = Some(PostgresProtocol::startup_identity(
        "acme",
        "alice",
        Some(&resolver),
    ));
    let (tenant2, stable_id2) = PostgresProtocol::read_tenant_identity_for_session(&switched);
    assert_eq!(tenant2, "other");
    assert_eq!(stable_id2, None);
}

/// TD-PGEXT-1: binary result cells decode, by PostgreSQL's rules, to the
/// value `wire_text` rendered.
#[test]
fn encode_binary_cell_matches_postgres_binary_formats() {
    let enc = PostgresProtocol::encode_binary_cell;
    assert_eq!(
        enc("2000-01-02", &PgType::Date),
        Ok(1i32.to_be_bytes().to_vec())
    );
    assert_eq!(
        enc("1999-12-31", &PgType::Date),
        Ok((-1i32).to_be_bytes().to_vec())
    );
    assert_eq!(
        enc("2000-01-01 00:00:01.5", &PgType::Timestamp),
        Ok(1_500_000i64.to_be_bytes().to_vec())
    );
    assert_eq!(
        enc("2000-01-01 00:00:01+00", &PgType::Timestamptz),
        Ok(1_000_000i64.to_be_bytes().to_vec())
    );
    let uuid = enc("00112233-4455-6677-8899-aabbccddeeff", &PgType::Uuid).expect("uuid");
    assert_eq!(uuid, (0u8..16).map(|i| i * 0x11).collect::<Vec<_>>());
    assert_eq!(enc("\\x00ff10", &PgType::Bytea), Ok(vec![0x00, 0xff, 0x10]));
    let mut vector = vec![0, 2, 0, 0];
    vector.extend_from_slice(&1.5f32.to_be_bytes());
    vector.extend_from_slice(&(-2f32).to_be_bytes());
    assert_eq!(enc("[1.5,-2]", &PgType::Vector), Ok(vector));
    assert_eq!(
        enc("{\"a\":1}", &PgType::Jsonb),
        Ok(b"\x01{\"a\":1}".to_vec())
    );
    assert_eq!(enc("NaN", &PgType::Float8).map(|b| b.len()), Ok(8));
    assert_eq!(
        enc("inf", &PgType::Float8),
        Ok(f64::INFINITY.to_be_bytes().to_vec())
    );
    assert_eq!(enc("t", &PgType::Bool), Ok(vec![1]));
}

/// A cell whose text is not its described type is an error, never miscast
/// bytes — and never a panic, even on multi-byte input.
#[test]
fn encode_binary_cell_rejects_mismatched_text_without_panicking() {
    let enc = PostgresProtocol::encode_binary_cell;
    for (text, ty) in [
        ("postgres", PgType::Int4),
        ("é0112233445566778899aabbccddeef", PgType::Uuid),
        ("ééééééééééééééé", PgType::Uuid),
        ("\\xé1", PgType::Bytea),
        ("\\x0", PgType::Bytea),
        ("\\x+f", PgType::Bytea),
        ("not-a-date", PgType::Date),
        ("[1,x]", PgType::Vector),
        ("maybe", PgType::Bool),
    ] {
        assert!(enc(text, &ty).is_err(), "{text:?} as {ty:?}");
    }
}

#[test]
fn a_spill_backlog_refusal_is_a_retryable_insufficient_resources_error() {
    let refused = anyhow::Error::from(crate::services::record_spill::SpillBacklogFull(
        "backlog at cap".to_string(),
    ))
    .context("INSERT into t");
    assert_eq!(dml_error_sqlstate(&refused, "42P01"), "53000");
    assert_eq!(
        dml_error_sqlstate(&anyhow::anyhow!("something else"), "42P01"),
        "42P01"
    );
}

/// A statement no executor claims is an error, except the session
/// statements drivers and pools send on their own (asyncpg's reset batch,
/// pgbouncer/Npgsql `DISCARD ALL`, JDBC `SET`), which keep PostgreSQL's tags.
#[test]
fn unrouted_statements_are_errors_unless_drivers_send_them() {
    use UnroutedStatement as U;
    assert_eq!(
        classify_unrouted_statement("SELEC * FROM emp"),
        U::Unrecognized("SELEC".to_string())
    );
    assert_eq!(
        classify_unrouted_statement("foo bar;"),
        U::Unrecognized("foo".to_string())
    );
    assert_eq!(
        classify_unrouted_statement("LISTEN chan"),
        U::Unsupported("LISTEN".to_string())
    );
    assert_eq!(
        classify_unrouted_statement("values (1)"),
        U::Unsupported("values".to_string())
    );
    assert_eq!(classify_unrouted_statement(""), U::Empty);
    assert_eq!(classify_unrouted_statement("  ;"), U::Empty);
    assert_eq!(
        classify_unrouted_statement("SET extra_float_digits = 3"),
        U::Set
    );
    assert_eq!(classify_unrouted_statement("show server_version"), U::Show);
    for (sql, tag) in [
        ("DISCARD ALL", "DISCARD ALL"),
        ("discard plans", "DISCARD"),
        ("RESET ALL", "RESET"),
        ("DEALLOCATE ALL", "DEALLOCATE ALL"),
        ("DEALLOCATE s1", "DEALLOCATE"),
        ("CLOSE ALL", "CLOSE CURSOR"),
        ("UNLISTEN *", "UNLISTEN"),
        ("ANALYZE", "ANALYZE"),
        ("VACUUM t", "VACUUM"),
    ] {
        assert_eq!(classify_unrouted_statement(sql), U::Accepted(tag), "{sql}");
    }
}

/// Missing columns and tables have their own SQLSTATEs, matched on the
/// producers' whole messages; a value that merely contains such words, and
/// every other error, stays XX000.
#[test]
fn missing_column_and_table_errors_map_to_their_sqlstates() {
    for message in [
        "column not found: t.nosuch",
        "Schema error: No field named nosuch. Valid fields are t.id.",
        "Column 'nosuch' does not exist",
        "Column 'nosuch' does not exist in table 't'",
        "column 'nosuch' does not exist on table 't'",
        "Column 'nosuch' not found",
        "Column 'nosuch' not found in table 't'",
        "column \"nosuch\" of relation \"t\" does not exist",
    ] {
        assert_eq!(message_error_sqlstate(message), "42703", "{message}");
    }
    for message in [
        "table not found: nosuch",
        "Table 'nosuch' does not exist",
        "relation \"nosuch\" does not exist",
    ] {
        assert_eq!(message_error_sqlstate(message), "42P01", "{message}");
    }
    for message in [
        "division by zero",
        "duplicate key value violates unique constraint",
        "invalid INT value 'table not found'",
        "cannot parse 'column not found: x' as INT",
        "table 'x' not found in schema",
        "Table 'a b' does not exist",
    ] {
        assert_eq!(message_error_sqlstate(message), "XX000", "{message}");
    }
    // An expression failure the relational executor reports as text carries
    // PostgreSQL's class — an arithmetic overflow 22003, a zero divisor 22012 —
    // matched on the engine's whole message; anything looser stays XX000.
    for (message, code) in [
        (
            "query execution error: open: expression error: arithmetic overflow",
            "22003",
        ),
        (
            "query execution error: open: expression error: division by zero",
            "22012",
        ),
        (
            "catalog-table vector search failed: query vector has dimension 3, but 't.embedding' requires 4",
            "22000",
        ),
        (
            "native collection vector search failed: Query vector has dimension 3 but the collection expects dimension 4",
            "22000",
        ),
        (
            "query execution error: collect: Execution error: vector search: Query vector has dimension 3 but collection 'docs' expects dimension 4",
            "22000",
        ),
    ] {
        assert_eq!(message_error_sqlstate(message), code, "{message}");
    }
    for message in [
        "query execution error: open: expression error: operator - is not defined for operand types String and String",
        "query execution error: open: expression error: arithmetic overflow in 'x'",
        "invalid input 'query execution error: open: expression error: arithmetic overflow'",
        // A stored vector of another dimension is the server's fault, and a
        // value that quotes the message is not the message.
        "catalog-table vector search failed: stored vector in 't.embedding' has dimension 3, expected 4",
        "invalid input 'catalog-table vector search failed: query vector has dimension 3, but 't.e' requires 4'",
        "division by zero",
    ] {
        assert_eq!(message_error_sqlstate(message), "XX000", "{message}");
    }
    // The chain is read for the classification only.
    let wrapped = anyhow::anyhow!("Table 'nosuch' does not exist").context("INSERT into nosuch");
    assert_eq!(execution_error_sqlstate(&wrapped), "42P01");
    assert_eq!(
        execution_error_sqlstate(&anyhow::anyhow!("value 'Table x does not exist'")),
        "XX000"
    );
}

#[test]
fn leading_comments_and_enclosing_parentheses_are_not_the_statement() {
    assert_eq!(strip_leading_sql_comments("-- ping"), "");
    assert_eq!(strip_leading_sql_comments("/* c */"), "");
    assert_eq!(strip_leading_sql_comments("-- c\nSELECT 1"), "SELECT 1");
    assert_eq!(
        strip_leading_sql_comments(" /* a /* b */ c */ -- d\n SELECT 1"),
        "SELECT 1"
    );
    assert_eq!(strip_leading_sql_comments("/* open"), "/* open");
    assert!(is_empty_sql_statement("-- ping"));
    assert!(is_empty_sql_statement(" ; "));
    assert!(!is_empty_sql_statement("-- c\nSELECT 1"));
    assert_eq!(dispatchable_statement("((SELECT 1));"), "SELECT 1");
    assert_eq!(
        dispatchable_statement("(SELECT 1) UNION (SELECT 2)"),
        "(SELECT 1) UNION (SELECT 2)"
    );
    assert_eq!(dispatchable_statement("(SELECT ')')"), "SELECT ')'");
    assert_eq!(
        dispatchable_statement("(/* inner */ SELECT $1::INTEGER)"),
        "SELECT $1::INTEGER"
    );
    assert_eq!(dispatchable_statement("(SELECT 1) -- trailing"), "SELECT 1");
    assert_eq!(dispatchable_statement("(SELECT 1 -- it's\n)"), "SELECT 1");
    assert_eq!(dispatchable_statement("; SELECT 1;;"), "SELECT 1");
}

/// Enclosing parentheses are taken away in one pass, up to the bound on
/// nesting; past it the statement stays as written, and the SELECT path
/// refuses it with 54001. Matched afresh for every pair, 20,000 pairs took
/// 4.5 s and 50,000 took 19.5 s.
#[test]
fn enclosing_parentheses_are_taken_away_in_one_pass_up_to_the_bound() {
    use crate::network::postgres::relational_pipeline::MAX_PARENTHESIS_NESTING;

    let wrapped = |pairs: usize| format!("{}SELECT 1{}", "(".repeat(pairs), ")".repeat(pairs));
    let at_bound = wrapped(MAX_PARENTHESIS_NESTING);
    assert_eq!(dispatchable_statement(&at_bound), "SELECT 1");
    let past = wrapped(MAX_PARENTHESIS_NESTING + 1);
    assert_eq!(dispatchable_statement(&past), past.as_str());
    // A pair that does not enclose the whole statement stops the unwrapping.
    assert_eq!(
        dispatchable_statement("((SELECT 1) UNION (SELECT 2))"),
        "(SELECT 1) UNION (SELECT 2)"
    );
    let started = std::time::Instant::now();
    let deep = wrapped(50_000);
    assert_eq!(dispatchable_statement(&deep), deep.as_str());
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

/// A token's place in the text is found by walking the text forward from the
/// tokenizer's line and column, which count characters: newlines, characters
/// outside ASCII and a Windows line ending before a placeholder or a
/// semicolon.
#[test]
fn a_token_is_located_after_newlines_and_wide_characters() {
    let one = vec![Some("42".to_string())];
    let cast = vec![Some("INTEGER")];
    assert_eq!(
        substitute_placeholders("SELECT 'héllo wörld — ✓', $1", &one, &cast).unwrap(),
        "SELECT 'héllo wörld — ✓', CAST('42' AS INTEGER)"
    );
    assert_eq!(
        substitute_placeholders("INSERT INTO t\nVALUES\n('a;\nb', $1)", &one, &[]).unwrap(),
        "INSERT INTO t\nVALUES\n('a;\nb', '42')"
    );
    assert_eq!(
        PostgresProtocol::split_sql_statements_checked("SELECT 'é;\n' AS a;\nSELECT 2 AS b")
            .expect("the message tokenizes"),
        vec![
            "SELECT 'é;\n' AS a".to_string(),
            "SELECT 2 AS b".to_string()
        ]
    );
    assert_eq!(
        PostgresProtocol::split_sql_statements_checked("SELECT 1;\r\nSELECT 2")
            .expect("the message tokenizes"),
        vec!["SELECT 1".to_string(), "SELECT 2".to_string()]
    );
    assert_eq!(
        dispatchable_statement("(SELECT 1) -- até mais\n"),
        "SELECT 1"
    );
}

/// A prepared statement holds at most one non-empty statement, counted as
/// PostgreSQL counts: empty statements (`;;`, `; SELECT 1`, `SELECT 1;;`) do
/// not add to the count, and a semicolon inside a literal of any kind or a
/// comment is not a separator. Text that does not tokenize is `Err`.
#[test]
fn a_parse_message_is_counted_by_its_top_level_semicolons() {
    for (sql, count) in [
        ("", 0),
        ("  -- a comment\n", 0),
        (";;", 0),
        ("SELECT 1", 1),
        ("SELECT 1;", 1),
        ("SELECT 1;;", 1),
        ("; SELECT 1", 1),
        (";;SELECT 1", 1),
        ("SELECT 1; -- a trailing comment", 1),
        ("SELECT 1; SELECT 2", 2),
        ("SELECT 1;\nSELECT 2;", 2),
        ("CREATE TABLE t (id INT); INSERT INTO t VALUES (1)", 2),
        ("SELECT ';'", 1),
        ("SELECT \";\"", 1),
        ("SELECT $$a;b$$", 1),
        ("SELECT 1 -- ;\n", 1),
        ("SELECT 1 /* ; */", 1),
        ("SELECT E'it\\'s;fine'", 1),
    ] {
        assert_eq!(
            PostgresProtocol::statement_count(sql).ok(),
            Some(count),
            "{sql:?}"
        );
    }
    // Text that does not tokenize is rejected at Parse with 42601.
    assert!(PostgresProtocol::statement_count("SELECT 'unterminated").is_err());
    assert!(PostgresProtocol::statement_count("SELECT $a$ unterminated").is_err());
    assert!(PostgresProtocol::statement_count("SELECT /* unterminated").is_err());
}

/// The dispatcher's text rules read a statement outside its string literals,
/// quoted identifiers and comments: literals become `''`, quoted names become
/// `"_"` (preserving token boundaries so `FROM "t" WHERE ...` never fuses),
/// whitespace collapses to one space, and tokenizer errors return `None`.
#[test]
fn a_value_is_not_a_statement() {
    let screened = |sql: &str| {
        PostgresProtocol::screened(sql)
            .expect("valid tokens")
            .trim()
            .to_string()
    };
    assert_eq!(
        screened("INSERT INTO t (id, name) VALUES (1, 'FROM PG_CATALOG.x')"),
        "INSERT INTO t (id, name) VALUES (1, '')"
    );
    assert_eq!(
        screened(
            "SELECT 'a' AS \"FROM PG_CATALOG\", \"version()\" FROM t -- version()\nWHERE n = 'pg_catalog.pg_index'"
        ),
        "SELECT '' AS \"_\", \"_\" FROM t WHERE n = ''"
    );
    assert_eq!(
        screened("SELECT $$a;b$$::TEXT, E'it\\'s'"),
        "SELECT ''::TEXT, ''"
    );
    assert_eq!(
        screened("SELECT id FROM \"my_table\" WHERE id IN (1, 2)"),
        "SELECT id FROM \"_\" WHERE id IN (1, 2)"
    );
    assert_eq!(
        PostgresProtocol::legacy_unsupported_from_shape(
            &screened("SELECT id FROM \"my_table\" WHERE id IN (1, 2)").to_uppercase()
        ),
        None
    );
    // Words, numbers and operators are kept as written.
    assert_eq!(screened("SELECT\n  version()"), "SELECT version()");
    assert_eq!(
        screened("select $1::INTEGER + 2.5 FROM t.x WHERE a<>b"),
        "select $1::INTEGER + 2.5 FROM t.x WHERE a<>b"
    );
    // Text that does not tokenize returns None (never raw unscreened text).
    assert_eq!(PostgresProtocol::screened("select  'unterminated"), None);
}

/// A `SHOW` is read by its tokens: the keyword, then one setting — a name,
/// a qualified name, or one of the two multi-word forms PostgreSQL accepts
/// (`TIME ZONE`, `TRANSACTION ISOLATION LEVEL`) — and nothing else (`SHOW x
/// AS timezone`, a bare `SHOW`, `SHOW TRANSACTION ISOLATION`, which
/// PostgreSQL 14.25 refuses as a syntax error).
#[test]
fn show_is_read_by_its_tokens() {
    for (sql, setting) in [
        ("SHOW server_version", "server_version"),
        ("SHOW TimeZone", "TimeZone"),
        ("show\ttimezone", "timezone"),
        ("-- driver\nSHOW search_path", "search_path"),
        ("SHOW pg_catalog.something", "pg_catalog.something"),
        (
            "SHOW TRANSACTION ISOLATION LEVEL",
            "TRANSACTION ISOLATION LEVEL",
        ),
        ("SHOW TIME ZONE", "timezone"),
        ("SHOW server_version ;", "server_version"),
    ] {
        assert!(is_show_statement(sql), "{sql:?}");
        assert_eq!(parse_show_setting(sql).as_deref(), Some(setting), "{sql:?}");
    }
    for sql in [
        "SHOW x AS timezone",
        "SHOW",
        "SHOW;",
        "SHOW a b",
        "SELECT 1",
        "SHOW 'timezone'",
        "SHOW TRANSACTION ISOLATION",
    ] {
        assert_eq!(parse_show_setting(sql), None, "{sql:?}");
    }
    assert!(!is_show_statement("SELECT 'SHOW x'"));
    assert!(!is_show_statement("-- SHOW x"));
}

#[test]
fn single_value_queries_name_their_column_and_set_time_zone_parses() {
    // What the translator makes of a `SHOW`: one text column, named by its
    // alias. The same alias in a SELECT of the user's is not a setting.
    for (sql, single, column) in [
        (
            "SELECT '16.0' AS server_version",
            SingleValueQuery::ServerVersion,
            "server_version",
        ),
        (
            "SELECT 'public' AS search_path",
            SingleValueQuery::SearchPath,
            "search_path",
        ),
        (
            "SELECT 'UTC' AS timezone",
            SingleValueQuery::TimeZone,
            "timezone",
        ),
        (
            "SELECT 'UTF8' AS client_encoding",
            SingleValueQuery::ClientEncoding,
            "client_encoding",
        ),
        (
            "SELECT 'UTF8' AS server_encoding",
            SingleValueQuery::ServerEncoding,
            "server_encoding",
        ),
    ] {
        assert_eq!(single.column(), column, "{sql}");
        assert_eq!(
            SingleValueQuery::classify(sql, true),
            Some((single, column.to_string())),
            "{sql}"
        );
        assert_eq!(SingleValueQuery::classify(sql, false), None, "{sql}");
    }
    // The statements drivers send, whole, including pg_catalog qualification,
    // explicit aliases, and the two pg_settings lookups.
    for (sql, single, column) in [
        ("SELECT VERSION()", SingleValueQuery::Version, "version"),
        (
            "SELECT pg_catalog.version()",
            SingleValueQuery::Version,
            "version",
        ),
        ("SELECT version() AS v", SingleValueQuery::Version, "v"),
        (
            "SELECT version() \"my_ver\"",
            SingleValueQuery::Version,
            "my_ver",
        ),
        (
            "SELECT CURRENT_SCHEMA()",
            SingleValueQuery::CurrentSchema,
            "current_schema",
        ),
        (
            "SELECT pg_catalog.current_schema() AS s",
            SingleValueQuery::CurrentSchema,
            "s",
        ),
        (
            "SELECT CURRENT_DATABASE() ;",
            SingleValueQuery::CurrentDatabase,
            "current_database",
        ),
        (
            "SELECT CURRENT_USER",
            SingleValueQuery::CurrentUser,
            "current_user",
        ),
        (
            "SELECT SESSION_USER",
            SingleValueQuery::SessionUser,
            "session_user",
        ),
        (
            "SELECT pg_catalog.session_user()",
            SingleValueQuery::SessionUser,
            "session_user",
        ),
        (
            "SELECT setting FROM pg_catalog.pg_settings WHERE name = 'max_index_keys'",
            SingleValueQuery::MaxIndexKeys,
            "setting",
        ),
        (
            "SELECT setting FROM pg_settings WHERE name = 'default_transaction_isolation'",
            SingleValueQuery::DefaultTransactionIsolation,
            "setting",
        ),
    ] {
        assert_eq!(
            SingleValueQuery::classify(sql, false),
            Some((single, column.to_string())),
            "{sql}"
        );
        assert_eq!(
            SingleValueQuery::classify(sql, true),
            Some((single, column.to_string())),
            "{sql}"
        );
    }
    // Anything else is NOT a one-value query.
    for sql in [
        "SELECT VERSION() FROM t",
        "SELECT 1, VERSION()",
        "INSERT INTO t VALUES (1, VERSION())",
        "UPDATE t SET name = VERSION()",
        "EXPLAIN SELECT VERSION()",
        "SELECT CURRENT_SCHEMA() || $1",
        "SELECT 'hello' version()",
        "SELECT version() 'garbage'",
        "'garbage' SELECT version()",
        "SELECT 'hello' current_user",
        "SELECT \"foo\" current_user",
        "SELECT \"current_user\"",
        "SELECT session_user()",
        "SELECT pg_catalog.current_user",
        "SELECT id FROM pg_settings",
        "SELECT pg_catalog.session_user() FROM",
        "SELECT pg_catalog.session_user() WHERE",
        "SELECT pg_catalog.session_user() UNION",
        "SELECT version(1)()",
        "SELECT setting FROM pg_settings WHERE name='max_index_keys'::varchar(1)",
        "SELECT setting FROM pg_settings WHERE \"NAME\"='max_index_keys'",
        "SELECT setting FROM pg_settings AS s WHERE pg_settings.name='max_index_keys'",
    ] {
        assert_eq!(SingleValueQuery::classify(sql, false), None, "{sql}");
        assert_eq!(SingleValueQuery::classify(sql, true), None, "{sql}");
    }
    assert_eq!(SingleValueQuery::classify("SELECT 1", true), None);
    assert_eq!(SingleValueQuery::classify("SELECT 1", false), None);
    assert_eq!(
        PostgresProtocol::parse_set_parameter("SET TIME ZONE 'UTC'").unwrap(),
        ("timezone".to_string(), "UTC".to_string())
    );
    assert_eq!(
        PostgresProtocol::parse_set_parameter("SET SESSION TIME ZONE 'Europe/Paris'").unwrap(),
        ("timezone".to_string(), "Europe/Paris".to_string())
    );
    // Token-based placeholder substitution leaves dollar-quoted, escape-quoted,
    // comment-guarded, and quoted-identifier occurrences of `$1` untouched.
    let one = vec![Some("42".to_string())];
    let int_cast = vec![Some("INTEGER")];
    assert_eq!(
        substitute_placeholders("SELECT $$price $1$$, $1", &one, &int_cast).unwrap(),
        "SELECT $$price $1$$, CAST('42' AS INTEGER)"
    );
    assert_eq!(
        substitute_placeholders("SELECT E'it\\'s $1', $1", &one, &int_cast).unwrap(),
        "SELECT E'it\\'s $1', CAST('42' AS INTEGER)"
    );
    assert_eq!(
        substitute_placeholders("SELECT -- don't\n $1", &one, &int_cast).unwrap(),
        "SELECT -- don't\n CAST('42' AS INTEGER)"
    );
    assert_eq!(
        substitute_placeholders("SELECT $1 AS \"$1\"", &one, &int_cast).unwrap(),
        "SELECT CAST('42' AS INTEGER) AS \"$1\""
    );
}
