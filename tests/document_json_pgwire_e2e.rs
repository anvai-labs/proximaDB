//! Document (SQL/JSON) over pgwire — ACCURACY conformance harness (ADR-040).
//!
//! Documents are modeled as a relational table with a JSON column, queried over
//! the PostgreSQL wire protocol — the open, standard way to store + query
//! semi-structured documents in a SQL database. Same model as the TPC-H/TPC-DS
//! harnesses: CREATE → INSERT → MATERIALIZE → query one by one, routed by
//! ProximaDB.
//!
//! Per ADR-040 (TD-182), a query counts toward the ratchet only when it is
//! verified CORRECT, not merely that it executes without error:
//!   * **Anchored** — the materialized (DataFusion) result must equal a
//!     hand-computed expected answer derived from the deterministic seed.
//!   * **Differential** — when BOTH the native (pre-MATERIALIZE) and DataFusion
//!     (post-MATERIALIZE) engines return rows, they must agree after
//!     canonicalization; disagreement means at least one engine is wrong and the
//!     query does not count.
//!
//! The accuracy conversion exposed that JSON-path extraction in a SELECT
//! projection or WHERE filter returned 0 rows (the queries were misrouted to the
//! document store). Fixed incrementally: the routing fix (#480) repaired the
//! projections d04/d05/d08; the DataFusion `json_extract_path_text` alias UDF (#486)
//! repaired the function-form projection d10; the native predicate fix (this PR)
//! repaired d07 (pushed-down WHERE predicates now evaluate against the real builtin
//! registry and reject unresolvable functions loudly instead of silently dropping
//! rows). 9 of 11 are now accurate. d06 (a cast-wrapped predicate that bypasses the
//! new pre-validation) and d11 (DataFusion `Utf8 = Boolean` coercion) stay KNOWN-BAD
//! under TD-183 — asserted to still be wrong so the next fix trips the guard —
//! excluded from the ratchet.
//!
//!   RUST_LOG=proximadb=debug cargo test --test document_json_pgwire_e2e -- --nocapture

/// All 11 document queries are verified CORRECT (anchored + differential cross-engine).
/// The TD-183 saga is closed across ADR-043: routing (#480), DataFusion alias (#486),
/// fail-loud predicates (Inv 1, #502), typed JSON functions + Json coercion (Inv 3), and
/// cast unification — the frontend Cast arm + deleting the translator strip (Inv 2, this
/// PR). Native and DataFusion now agree on every query.
const DOC_ACCURACY_RATCHET: usize = 11;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
const SCHEMA: &[(&str, &str)] = &[(
    "docs",
    "CREATE TABLE docs (doc_id INT PRIMARY KEY, kind VARCHAR, doc JSON)",
)];

const DATA: &[&str] = &[
    "INSERT INTO docs (doc_id, kind, doc) VALUES (1, 'product', '{\"title\":\"alpha\",\"price\":10,\"in_stock\":true,\"tags\":[\"x\",\"y\"],\"author\":{\"name\":\"Ann\",\"country\":\"CA\"}}')",
    "INSERT INTO docs (doc_id, kind, doc) VALUES (2, 'product', '{\"title\":\"beta\",\"price\":25,\"in_stock\":false,\"tags\":[\"y\",\"z\"],\"author\":{\"name\":\"Bob\",\"country\":\"US\"}}')",
    "INSERT INTO docs (doc_id, kind, doc) VALUES (3, 'article', '{\"title\":\"gamma\",\"price\":5,\"in_stock\":true,\"tags\":[\"x\"],\"author\":{\"name\":\"Ann\",\"country\":\"CA\"}}')",
];

/// Document/JSON queries probing increasing capability. Numbered for reporting.
fn doc_queries() -> Vec<(&'static str, String)> {
    vec![
        // Baseline: store + retrieve the whole JSON document.
        ("d01_select_all", "select doc_id, kind, doc from docs order by doc_id".to_string()),
        // Filter on a normal relational column alongside the JSON blob.
        ("d02_filter_col", "select doc_id, doc from docs where kind = 'product' order by doc_id".to_string()),
        ("d03_count_by_kind", "select kind, count(*) as n from docs group by kind order by kind".to_string()),
        // JSON scalar field extraction (-> as json, ->> as text).
        ("d04_arrow_text", "select doc_id, doc->>'title' as title from docs order by doc_id".to_string()),
        ("d05_arrow_json", "select doc_id, doc->'price' as price from docs order by doc_id".to_string()),
        // Filter on an extracted JSON scalar.
        ("d06_filter_json_scalar", "select doc_id from docs where (doc->>'price')::int > 8 order by doc_id".to_string()),
        ("d07_filter_json_text", "select doc_id from docs where doc->>'title' = 'alpha'".to_string()),
        // Nested path.
        ("d08_nested_path", "select doc_id, doc->'author'->>'name' as author from docs order by doc_id".to_string()),
        // Group by an extracted JSON field.
        ("d09_group_by_json", "select doc->'author'->>'country' as country, count(*) as n from docs group by doc->'author'->>'country' order by country".to_string()),
        // json_extract_path_text function form (portable alternative to ->>).
        ("d10_json_extract_fn", "select doc_id, json_extract_path_text(doc, 'title') as title from docs order by doc_id".to_string()),
        // Boolean field extraction.
        ("d11_bool_field", "select doc_id from docs where (doc->>'in_stock')::boolean = true order by doc_id".to_string()),
    ]
}

/// JSON-path bugs still open under TD-183, asserted to STAY wrong so the next
/// fix trips the guard and forces the ratchet up. Excluded from the ratchet.
///
/// Resolved so far: the routing fix (#480) fixed the projections d04/d05/d08; the
/// DataFusion `json_extract_path_text` alias UDF (#486) fixed the function-form
/// projection d10; the native predicate fix (this PR — pushed-down WHERE predicates
/// now evaluate against the real builtin registry and reject unresolvable functions
/// loudly instead of silently dropping rows) made d07 accurate (native errors on the
/// unregistered JSON function → anchored single-engine; DataFusion is correct).
/// Remaining:
///   * d06 — `(doc->>'price')::int > 8`: the cast-wrapped predicate takes a path that
///     bypasses the new `DmlTableReader::open` pre-validation, so it still silently
///     returns 0 rows on native (DataFusion is correct). Needs that path to route
///     through the same validate/evaluate fix.
///   * d11 — DataFusion cannot coerce `Utf8 = Boolean` for `(doc->>'in_stock')::boolean
///     = true`; the `::boolean` cast is dropped in lowering.
// All 11 document queries are now accurate. d06/d11 were fixed by ADR-043 Invariant 2
// (the frontend Cast arm + deleting the translator strip list): `::int` now lowers and
// native `cast_value` String→Int32 computes it; `::boolean` is preserved as a real cast
// instead of being string-stripped, so the comparison is `cast(... AS Boolean) = true`
// (no `Utf8 = Boolean` clash).
const KNOWN_BAD_TD183: &[&str] = &[];

/// One result row as text cells (pgwire `simple_query` form); SQL NULL → "NULL".
type Rows = Vec<Vec<String>>;

/// Run a query, returning ordered text rows or the server error string.
async fn collect(client: &tokio_postgres::Client, sql: &str) -> Result<Rows, String> {
    match client.simple_query(sql).await {
        Ok(msgs) => Ok(msgs
            .into_iter()
            .filter_map(|m| match m {
                tokio_postgres::SimpleQueryMessage::Row(r) => Some(
                    (0..r.len())
                        .map(|i| {
                            r.get(i)
                                .map(str::to_string)
                                .unwrap_or_else(|| "NULL".into())
                        })
                        .collect(),
                ),
                _ => None,
            })
            .collect()),
        Err(e) => Err(pg_server::db_err(&e)),
    }
}

/// Normalize a cell: JSON values are reparsed + reserialized (default serde_json
/// sorts object keys) so whitespace / key-order differences across engines do not
/// matter; non-JSON text (e.g. `alpha`, `product`) passes through unchanged.
fn norm_cell(s: &str) -> String {
    serde_json::from_str::<serde_json::Value>(s)
        .map(|v| v.to_string())
        .unwrap_or_else(|_| s.to_string())
}

/// Canonicalize a result for set-comparison: normalize every cell, then sort rows
/// (order-independent; all anchored queries also carry ORDER BY, so this only
/// guards against cross-engine ordering quirks).
fn canon(rows: &Rows) -> Rows {
    let mut out: Rows = rows
        .iter()
        .map(|row| row.iter().map(|c| norm_cell(c)).collect())
        .collect();
    out.sort();
    out
}

/// Hand-computed CORRECT answer for each query id, derived from the seed `DATA`
/// (docs 1/2/3 = Ann-CA / Bob-US / Ann-CA). Used to anchor good queries and to
/// detect when a TD-183 known-bad query becomes correct.
fn expected(id: &str) -> Rows {
    let j1 = r#"{"title":"alpha","price":10,"in_stock":true,"tags":["x","y"],"author":{"name":"Ann","country":"CA"}}"#;
    let j2 = r#"{"title":"beta","price":25,"in_stock":false,"tags":["y","z"],"author":{"name":"Bob","country":"US"}}"#;
    let j3 = r#"{"title":"gamma","price":5,"in_stock":true,"tags":["x"],"author":{"name":"Ann","country":"CA"}}"#;
    let r = |cols: &[&str]| cols.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    match id {
        "d01_select_all" => vec![
            r(&["1", "product", j1]),
            r(&["2", "product", j2]),
            r(&["3", "article", j3]),
        ],
        "d02_filter_col" => vec![r(&["1", j1]), r(&["2", j2])],
        "d03_count_by_kind" => vec![r(&["article", "1"]), r(&["product", "2"])],
        "d04_arrow_text" => vec![r(&["1", "alpha"]), r(&["2", "beta"]), r(&["3", "gamma"])],
        "d05_arrow_json" => vec![r(&["1", "10"]), r(&["2", "25"]), r(&["3", "5"])],
        "d06_filter_json_scalar" => vec![r(&["1"]), r(&["2"])],
        "d07_filter_json_text" => vec![r(&["1"])],
        "d08_nested_path" => vec![r(&["1", "Ann"]), r(&["2", "Bob"]), r(&["3", "Ann"])],
        "d09_group_by_json" => vec![r(&["CA", "2"]), r(&["US", "1"])],
        "d10_json_extract_fn" => vec![r(&["1", "alpha"]), r(&["2", "beta"]), r(&["3", "gamma"])],
        "d11_bool_field" => vec![r(&["1"]), r(&["3"])],
        other => panic!("no expected answer registered for {other}"),
    }
}

fn fmt(res: &Result<Rows, String>) -> String {
    match res {
        Ok(rows) => format!("{} rows {:?}", rows.len(), rows),
        Err(e) => format!("ERR {e}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn document_json_pgwire_accuracy() {
    let (_server, client) = document_server().await;

    pg_server::load_schema(&client, SCHEMA, DATA, "documents").await;

    let queries = doc_queries();

    // Phase 1 — NATIVE engine (pre-MATERIALIZE).
    let mut native: Vec<(&str, Result<Rows, String>)> = Vec::new();
    for (id, sql) in &queries {
        native.push((*id, collect(&client, sql).await));
    }

    // MATERIALIZE flips the table parquet-backed → DataFusion route.
    let mut materialized = 0;
    for (name, _) in SCHEMA {
        match client
            .simple_query(&format!("ALTER TABLE {name} MATERIALIZE"))
            .await
        {
            Ok(_) => materialized += 1,
            Err(e) => eprintln!("  · MATERIALIZE {name}: {}", pg_server::db_err(&e)),
        }
    }
    eprintln!("✓ materialize: {materialized}/{} tables", SCHEMA.len());

    // Phase 2 — DataFusion engine (post-MATERIALIZE).
    let mut df: Vec<(&str, Result<Rows, String>)> = Vec::new();
    for (id, sql) in &queries {
        df.push((*id, collect(&client, sql).await));
    }

    // Classify each query: anchored (DataFusion == expected) AND differential
    // (native == DataFusion when both returned rows).
    let mut accurate: Vec<&str> = Vec::new();
    let mut violations: Vec<String> = Vec::new();
    eprintln!("\n=== Document accuracy (native | DataFusion vs expected) ===");
    for ((id, nat), (_, dfr)) in native.iter().zip(df.iter()) {
        let exp = canon(&expected(id));
        let df_ok = matches!(dfr, Ok(rows) if canon(rows) == exp);
        // Differential holds when native errors (single-engine) or matches DF.
        let diff_ok = match (nat, dfr) {
            (Ok(n), Ok(d)) => canon(n) == canon(d),
            (Err(_), _) => true,
            (_, Err(_)) => false,
        };
        let known_bad = KNOWN_BAD_TD183.contains(id);
        let is_accurate = df_ok && diff_ok;

        let tag = if known_bad {
            if is_accurate {
                "TD183-FIXED?"
            } else {
                "td183-known"
            }
        } else if is_accurate {
            "OK"
        } else {
            "MISMATCH"
        };
        eprintln!(
            "  [{tag:>12}] {id}\n      native: {}\n      datafu: {}",
            fmt(nat),
            fmt(dfr)
        );

        if known_bad {
            // The guard: a known-bad query must STAY wrong. When PR2 fixes the
            // projection path it becomes accurate → this fires → flip it to a
            // normal anchored query and raise DOC_ACCURACY_RATCHET.
            if is_accurate {
                violations.push(format!(
                    "{id}: TD-183 known-bad query now passes — remove it from \
                     KNOWN_BAD_TD183 and raise DOC_ACCURACY_RATCHET"
                ));
            }
            continue;
        }
        if is_accurate {
            accurate.push(id);
        } else {
            violations.push(format!(
                "{id}: not accurate (anchored={df_ok}, differential={diff_ok})\n      \
                 native:   {}\n      datafu:   {}\n      expected: {:?}",
                fmt(nat),
                fmt(dfr),
                exp
            ));
        }
    }

    eprintln!(
        "\n=== accurate: {}/{} (ratchet {}; {} known-bad under TD-183) ===",
        accurate.len(),
        queries.len(),
        DOC_ACCURACY_RATCHET,
        KNOWN_BAD_TD183.len()
    );
    eprintln!("  accurate: {accurate:?}");
    if !violations.is_empty() {
        eprintln!("violations:");
        for v in &violations {
            eprintln!("  ✗ {v}");
        }
    }

    assert!(
        violations.is_empty(),
        "Document accuracy violations ({}):\n{}",
        violations.len(),
        violations.join("\n")
    );
    assert!(
        accurate.len() >= DOC_ACCURACY_RATCHET,
        "Document accuracy regressed: {} accurate < ratchet {}",
        accurate.len(),
        DOC_ACCURACY_RATCHET
    );
}

// ---------------------------------------------------------------------------
// A table made with `USING DOCUMENT` — a document collection, not a relational table with a
// JSON column. The `WHERE` of its `SELECT`, with `ORDER BY`, `LIMIT` and `OFFSET`, as PostgreSQL
// 19 answers them. Two versioned lists, written against the oracle by
// `scripts/pgwire_drivers/document_where_corpus.py`: `tests/fixtures/pgwire_document_where.tsv`
// (the clauses with PostgreSQL's ids) and `tests/fixtures/pgwire_document_where_errors.tsv`
// (the statements PostgreSQL refuses, with its SQLSTATE).
// ---------------------------------------------------------------------------

const DOCUMENT_WHERE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/pgwire_document_where.tsv"
));

/// The statements PostgreSQL 19 refuses, with the SQLSTATE it answers each by: the same table,
/// the same documents, written by the same script.
const DOCUMENT_WHERE_ERRORS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/pgwire_document_where_errors.tsv"
));

const DOCUMENT_IDS: [&str; 4] = ["a", "b", "c", "d"];

/// The clauses the server answers as PostgreSQL does: the whole list. A clause added to the
/// list is one more to answer.
const DOCUMENT_WHERE_RATCHET: usize = 22;

/// The lines of a fixture after its header: the name, the clause ProximaDB is sent, the clause
/// PostgreSQL was sent, and PostgreSQL's answer (its ids, or its SQLSTATE).
fn fixture_lines(fixture: &str) -> Vec<[String; 4]> {
    fixture
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("--"))
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 4, "{line}");
            let unescaped = |text: &str| text.replace("\\n", "\n");
            [
                fields[0].to_string(),
                unescaped(fields[1]),
                unescaped(fields[2]),
                fields[3].to_string(),
            ]
        })
        .collect()
}

/// The clauses of the fixture: name, the text after `WHERE`, and PostgreSQL's ids.
fn document_where() -> Vec<(String, String, Vec<String>)> {
    fixture_lines(DOCUMENT_WHERE)
        .into_iter()
        .map(|[name, clause, _, ids]| (name, clause, ids.split(' ').map(str::to_string).collect()))
        .collect()
}

/// The statements PostgreSQL 19 refuses: name, the text after `WHERE`, and its SQLSTATE.
fn document_where_errors() -> Vec<(String, String, String)> {
    fixture_lines(DOCUMENT_WHERE_ERRORS)
        .into_iter()
        .map(|[name, clause, _, sqlstate]| (name, clause, sqlstate))
        .collect()
}

/// The SQLSTATE the server answers a statement by: `00000` when it answers rows. The simple
/// protocol, or the extended one (Parse, Bind, Describe, Execute).
async fn sqlstate(client: &tokio_postgres::Client, sql: &str, extended: bool) -> String {
    let error = if extended {
        client.query(sql, &[]).await.err()
    } else {
        client.simple_query(sql).await.err()
    };
    error
        .and_then(|error| error.as_db_error().map(|db| db.code().code().to_string()))
        .unwrap_or_else(|| "00000".to_string())
}

/// A `json` cell as the binary protocol sends it: its text. It accepts no other type.
struct JsonCell(String);

impl<'a> tokio_postgres::types::FromSql<'a> for JsonCell {
    fn from_sql(
        _: &tokio_postgres::types::Type,
        raw: &'a [u8],
    ) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        Ok(Self(String::from_utf8(raw.to_vec())?))
    }

    fn accepts(ty: &tokio_postgres::types::Type) -> bool {
        *ty == tokio_postgres::types::Type::JSON
    }
}

/// The first cell of every row a statement answers: the simple protocol, or the extended one.
async fn first_cells(
    client: &tokio_postgres::Client,
    sql: &str,
    extended: bool,
) -> Result<Vec<String>, String> {
    if extended {
        client
            .query(sql, &[])
            .await
            .map(|rows| rows.iter().map(|row| row.get::<_, String>(0)).collect())
            .map_err(|error| pg_server::db_err(&error))
    } else {
        collect(client, sql)
            .await
            .map(|rows| rows.iter().map(|row| row[0].clone()).collect())
    }
}

/// A document into a collection over REST.
async fn insert_document(
    http: &reqwest::Client,
    base: &str,
    table: &str,
    id: &str,
    document: serde_json::Value,
) {
    let response = http
        .post(format!(
            "{base}/api/v2/document-collections/{table}/documents"
        ))
        .json(&serde_json::json!({"id": id, "document": document}))
        .send()
        .await
        .expect("the document is sent");
    assert!(response.status().is_success(), "insert {id} into {table}");
}

/// A server and a pgwire connection to it, for the tests of tables made with `USING DOCUMENT`.
async fn document_server() -> (TestPgServer, tokio_postgres::Client) {
    let server = TestPgServer::start().await.expect("server start");
    // The shared fixture's connection: it waits for the pgwire listener on a loaded machine.
    let client = server.connect().await.expect("connect");
    (server, client)
}

/// A table made with `USING DOCUMENT`, created over pgwire.
async fn create_document_table(client: &tokio_postgres::Client, table: &str) {
    assert_eq!(
        collect(
            client,
            &format!("CREATE TABLE {table} (id TEXT, data JSONB) USING DOCUMENT"),
        )
        .await,
        Ok(Vec::<Vec<String>>::new()),
        "CREATE TABLE {table} … USING DOCUMENT"
    );
}

/// The four documents of the fixture, in their order.
fn document_table() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        ("a", serde_json::json!({"n": 1, "t": "x", "s": "p AND q"})),
        ("b", serde_json::json!({"n": 2, "t": "x", "s": "p"})),
        ("c", serde_json::json!({"n": 3, "t": "y", "s": "q"})),
        ("d", serde_json::json!({"n": 4, "t": "y", "s": "p AND q"})),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_where_of_a_select_on_a_document_table_is_postgresql_s() {
    let (server, client) = document_server().await;
    create_document_table(&client, "notes").await;
    // The table is the document reader's from its CREATE: it reads, empty and without an error.
    assert_eq!(
        collect(&client, "SELECT * FROM notes WHERE $.n = 1")
            .await
            .map(|rows| rows.len()),
        Ok(0),
        "the table right after its CREATE"
    );
    let (http, base) = server.rest_client().expect("the server's REST client");
    for (id, document) in document_table() {
        insert_document(&http, &base, "notes", id, document).await;
    }

    let clauses = document_where();
    assert_eq!(clauses.len(), 22, "the versioned list");
    let mut agreeing = 0;
    let mut differing = Vec::new();
    for (name, clause, postgresql) in &clauses {
        let sql = if clause.is_empty() {
            "SELECT * FROM notes".to_string()
        } else {
            format!("SELECT * FROM notes WHERE {clause}")
        };
        let answer = collect(&client, &sql).await.map(|rows| {
            rows.iter()
                .map(|row| row.first().cloned().unwrap_or_default())
                .collect::<Vec<_>>()
        });
        // PostgreSQL promises no order without ORDER BY: those clauses compare as sets. A window
        // without ORDER BY (`LIMIT 1 OFFSET 3`) picks any of the rows its WHERE keeps: as many as
        // PostgreSQL, each one of PostgreSQL's.
        let same = match (&answer, name.as_str()) {
            (Ok(ids), "order by") => *ids == *postgresql,
            (Ok(ids), "limit and offset") => {
                ids.len() == postgresql.len()
                    && ids.iter().all(|id| DOCUMENT_IDS.contains(&id.as_str()))
            }
            (Ok(ids), _) => {
                let (mut a, mut b) = (ids.clone(), postgresql.clone());
                a.sort();
                b.sort();
                a == b
            }
            (Err(_), _) => false,
        };
        if same {
            agreeing += 1;
        } else {
            differing.push(format!(
                "{}: {:?} answered {:?}; PostgreSQL {:?}",
                name, clause, answer, postgresql
            ));
        }
    }
    assert!(
        differing.is_empty(),
        "{} clauses differ from PostgreSQL:\n{}",
        differing.len(),
        differing.join("\n")
    );
    assert_eq!(
        agreeing, DOCUMENT_WHERE_RATCHET,
        "clauses that agree with PostgreSQL: a clause added to the list is one more to answer"
    );
}

/// A statement the reader refuses answers its error, with PostgreSQL's code: a failed query
/// never reads as "no rows".
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_fault_of_a_select_on_a_document_table_is_postgresql_s_code() {
    let (server, client) = document_server().await;
    create_document_table(&client, "notes").await;
    let (http, base) = server.rest_client().expect("the server's REST client");
    for (id, document) in document_table() {
        insert_document(&http, &base, "notes", id, document).await;
    }

    let faults = document_where_errors();
    assert_eq!(faults.len(), 8, "the versioned list");
    for (name, clause, postgresql) in &faults {
        assert_eq!(
            sqlstate(
                &client,
                &format!("SELECT * FROM notes WHERE {clause}"),
                false
            )
            .await,
            postgresql.as_str(),
            "{name}: {clause:?}"
        );
    }
    // The list after SELECT is read, never ignored. Before, the first two were answered with
    // document rows behind a success (two rows for the count, all four for the maximum).
    for (sql, code) in [
        ("SELECT count(*) FROM notes WHERE $.n > 2", "0A000"),
        ("SELECT max($.n) FROM notes", "0A000"),
        ("SELECT count(*) FROM notes", "0A000"),
        ("SELECT nosuch FROM notes", "42703"),
        ("SELECT * FROM notes LIMIT -1", "2201W"),
    ] {
        for extended in [false, true] {
            assert_eq!(sqlstate(&client, sql, extended).await, code, "{sql}");
        }
    }
    // The arrows in the list, on both protocols: the wire's translator rewrites them, so the
    // reader is given the statement as it was written. `->` answers JSON, `->>` text, and the
    // extended protocol asks each in binary.
    for extended in [false, true] {
        assert_eq!(
            first_cells(
                &client,
                "SELECT document->>'t' AS kind FROM notes WHERE id = 'a'",
                extended
            )
            .await
            .expect("->>"),
            ["x"],
            "extended protocol: {extended}"
        );
    }
    let sql = "SELECT document->'n' FROM notes WHERE id = 'a'";
    assert_eq!(first_cells(&client, sql, false).await.expect("->"), ["1"]);
    let json = client.query(sql, &[]).await.expect("-> in binary");
    assert_eq!(json[0].get::<_, JsonCell>(0).0, "1");
    let binary = client
        .query("SELECT version FROM notes WHERE id = 'a'", &[])
        .await
        .expect("a binary column");
    assert_eq!(binary[0].get::<_, i64>(0), 1);
    assert_eq!(
        collect(&client, "SELECT id FROM notes WHERE NULL").await,
        Ok(Vec::<Vec<String>>::new())
    );
    // The table still answers after its refusals.
    assert_eq!(
        collect(&client, "SELECT * FROM notes WHERE $.n = 1")
            .await
            .map(|rows| rows.len()),
        Ok(1)
    );
}
/// The ids of the whole scan whose document answers `true` to a predicate (`None` is NULL),
/// and those the statement answers: the same set. The statement without a `WHERE` is the
/// reference: read completely, the predicate applied to what it returned.
async fn where_matches_whole_scan(
    client: &tokio_postgres::Client,
    whole: &[(String, serde_json::Value)],
    sql: &'static str,
    predicate: &dyn Fn(&serde_json::Value) -> Option<bool>,
) {
    let mut expected: Vec<String> = whole
        .iter()
        .filter(|(_, document)| predicate(document) == Some(true))
        .map(|(id, _)| id.clone())
        .collect();
    let mut got = first_cells(client, sql, false)
        .await
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    expected.sort();
    got.sort();
    assert_eq!(got, expected, "{sql}");
}

/// A table made with `USING DOCUMENT` is routed by its kind when its statement shows no JSON
/// path, on both protocols (TD-PGDOC-1). The relational reader is asked first: a SQL table
/// keeps its own answer, a name that is both a SQL table and a document collection is the SQL
/// table's, and a name no store knows keeps the relational reader's error. A SQL table that
/// the text of its own statement sends to the document reader (a `doc_` prefix on its name, a
/// `$.` inside a literal) is answered by the relational reader, where the document reader
/// answered nothing. Describe answers the three columns Execute sends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_select_of_a_document_table_is_routed_by_the_kind_of_the_table() {
    let (server, client) = document_server().await;
    for statement in [
        "CREATE TABLE plain_rows (id TEXT PRIMARY KEY, name TEXT)",
        "INSERT INTO plain_rows VALUES ('r1', 'one'), ('r2', 'two')",
        "CREATE TABLE doc_rows (id TEXT PRIMARY KEY, name TEXT)",
        "INSERT INTO doc_rows VALUES ('p1', 'one')",
        "CREATE TABLE both_kinds (id TEXT PRIMARY KEY, name TEXT)",
        "CREATE TABLE both_kinds (id TEXT, data JSONB) USING DOCUMENT",
    ] {
        let answer = collect(&client, statement).await;
        assert!(answer.is_ok(), "{statement}: {answer:?}");
    }
    create_document_table(&client, "notes").await;
    let (http, base) = server.rest_client().expect("the server's REST client");
    insert_document(&http, &base, "notes", "d1", serde_json::json!({"n": 1})).await;
    insert_document(&http, &base, "notes", "d2", serde_json::json!({"n": 2})).await;
    insert_document(
        &http,
        &base,
        "both_kinds",
        "d9",
        serde_json::json!({"n": 9}),
    )
    .await;

    for extended in [false, true] {
        // Without a JSON path the statement used to be the relational reader's, which answered
        // `42P01`.
        let mut every = first_cells(&client, "SELECT * FROM notes", extended)
            .await
            .expect("every document");
        every.sort();
        assert_eq!(every, ["d1", "d2"], "extended protocol: {extended}");
        assert_eq!(
            first_cells(&client, "SELECT * FROM notes WHERE id = 'd2'", extended)
                .await
                .expect("one document"),
            ["d2"],
            "extended protocol: {extended}"
        );
        // The alias of the table, as it is written and as it is read.
        for statement in [
            "SELECT \"D\".id FROM notes AS \"D\" WHERE \"D\".id = 'd2'",
            "SELECT D.id FROM notes AS d WHERE D.id = 'd2'",
        ] {
            assert_eq!(
                first_cells(&client, statement, extended).await,
                Ok(vec!["d2".to_string()]),
                "{statement}, extended protocol: {extended}"
            );
        }
        // With a JSON path: the same reader.
        assert_eq!(
            first_cells(&client, "SELECT * FROM notes WHERE $.n = 2", extended)
                .await
                .expect("one document"),
            ["d2"]
        );
        // A SQL table keeps its own answer.
        let mut every = first_cells(&client, "SELECT id FROM plain_rows", extended)
            .await
            .expect("the SQL table");
        every.sort();
        assert_eq!(every, ["r1", "r2"], "extended protocol: {extended}");
        assert_eq!(
            first_cells(
                &client,
                "SELECT id FROM plain_rows WHERE name = 'two'",
                extended
            )
            .await
            .expect("one row of the SQL table"),
            ["r2"]
        );
        // A name that is both is the SQL table's: the document reader has no column `name`.
        assert!(
            first_cells(&client, "SELECT name FROM both_kinds", extended)
                .await
                .expect("the SQL table, not the document collection")
                .is_empty(),
            "extended protocol: {extended}"
        );
        // A name no store knows keeps the relational reader's error.
        assert_eq!(
            sqlstate(&client, "SELECT * FROM nosuch_table", extended).await,
            "42P01",
            "extended protocol: {extended}"
        );
        // With a JSON path too, where the document reader answered an empty result.
        assert_eq!(
            sqlstate(
                &client,
                "SELECT * FROM nosuch_table WHERE $.n = 1",
                extended
            )
            .await,
            "42P01",
            "extended protocol: {extended}"
        );
        // A SQL table the router reads as a document table: by its name's prefix, or by a text
        // with `$.` in a literal. The document service knows no collection of the name, so the
        // relational reader answers.
        assert_eq!(
            first_cells(&client, "SELECT id FROM doc_rows", extended)
                .await
                .expect("the SQL table"),
            ["p1"],
            "extended protocol: {extended}"
        );
        let mut every = first_cells(
            &client,
            "SELECT id FROM plain_rows WHERE name <> '$.x'",
            extended,
        )
        .await
        .expect("the SQL table");
        every.sort();
        assert_eq!(every, ["r1", "r2"], "extended protocol: {extended}");
    }

    // A SQL table with a `doc_` prefix keeps its answer beside a document table of the name
    // without it; a document table made with such a name is read under its own name.
    for statement in [
        "CREATE TABLE doc_notes (id TEXT PRIMARY KEY, name TEXT)",
        "INSERT INTO doc_notes (id, name) VALUES ('p9', 'sql')",
    ] {
        client.simple_query(statement).await.expect(statement);
    }
    create_document_table(&client, "doc_things").await;
    insert_document(
        &http,
        &base,
        "doc_things",
        "t1",
        serde_json::json!({"n": 1}),
    )
    .await;
    // `things` beside `doc_things`: two tables, each read under its own name.
    create_document_table(&client, "things").await;
    insert_document(&http, &base, "things", "o1", serde_json::json!({"n": 2})).await;
    // A vector collection is no document table: its records are not an empty document table.
    let created = http
        .post(format!("{base}/api/v2/collections"))
        .json(&serde_json::json!({"name": "vectors_by_rest", "dimension": 3}))
        .send()
        .await
        .expect("the collection is created");
    assert!(created.status().is_success(), "{}", created.status());
    for extended in [false, true] {
        for (sql, first) in [
            ("SELECT id FROM doc_notes", "p9"),
            ("SELECT id FROM doc_things", "t1"),
            ("SELECT id FROM things", "o1"),
            ("SELECT id FROM doc_things WHERE $.n > 0", "t1"),
        ] {
            assert_eq!(
                first_cells(&client, sql, extended).await.expect(sql),
                [first],
                "extended protocol: {extended}"
            );
        }
        assert_eq!(
            sqlstate(&client, "SELECT * FROM vectors_by_rest", extended).await,
            "42P01",
            "extended protocol: {extended}"
        );
    }

    // Describe answers what Execute sends: the columns of the statement's list.
    use tokio_postgres::types::Type;
    let named = client
        .prepare("SELECT id AS key, $.n FROM notes LIMIT $1")
        .await
        .expect("a parameter in LIMIT is described");
    let names: Vec<&str> = named.columns().iter().map(|column| column.name()).collect();
    assert_eq!(names, ["key", "?column?"]);
    let one = client
        .prepare("SELECT id FROM notes")
        .await
        .expect("one column");
    assert_eq!(one.columns().len(), 1);
    for sql in ["SELECT * FROM notes", "SELECT * FROM notes WHERE $.n = 2"] {
        let statement = client.prepare(sql).await.expect(sql);
        let described: Vec<(&str, &Type)> = statement
            .columns()
            .iter()
            .map(|column| (column.name(), column.type_()))
            .collect();
        assert_eq!(
            described,
            [
                ("id", &Type::TEXT),
                ("document", &Type::JSONB),
                ("version", &Type::INT8)
            ],
            "Describe of {sql}"
        );
    }
    // A parameter, on the extended protocol.
    let rows = client
        .query_typed(
            "SELECT * FROM notes WHERE id = $1",
            &[(
                &"d2" as &(dyn tokio_postgres::types::ToSql + Sync),
                Type::TEXT,
            )],
        )
        .await
        .expect("a statement with a parameter");
    assert_eq!(
        rows.iter()
            .map(|row| row.get::<_, String>(0))
            .collect::<Vec<_>>(),
        ["d2"]
    );
}

/// A `WHERE` on a table of many documents of mixed kinds is the whole scan read by the
/// executor's evaluation (TD-PGDOC-1). The reference is the statement without a `WHERE`, read
/// completely, and the predicate applied to what it returned. More rows than the hundred the
/// reader used to stop at; numbers, texts, a missing field and a null; a comparison that a text
/// among the numbers makes the query's error; then the order, an offset and a limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_where_on_many_documents_is_the_whole_scan_read_by_the_executor() {
    const DOCUMENTS: i64 = 260;
    let (server, client) = document_server().await;
    create_document_table(&client, "wide").await;
    let (http, base) = server.rest_client().expect("the server's REST client");
    for i in 0..DOCUMENTS {
        let mut document = serde_json::json!({
            "n": i,
            // Half of the documents, more than the hundred rows the reader used to stop at.
            "kind": if i % 2 == 0 { "x" } else { "y" },
            "f": i as f64 + 0.5,
        });
        // A text where the others are numbers.
        if i % 5 == 1 {
            document["n"] = serde_json::Value::String(i.to_string());
        }
        // A number, a null, or no field at all.
        if i % 7 == 0 {
            document["opt"] = serde_json::json!(i);
        } else if i % 7 == 1 {
            document["opt"] = serde_json::Value::Null;
        }
        insert_document(&http, &base, "wide", &format!("d{i:04}"), document).await;
    }

    // The reference: every document, as the wire shows it.
    let scan = collect(&client, "SELECT * FROM wide")
        .await
        .expect("the whole table");
    assert_eq!(scan.len(), DOCUMENTS as usize, "no cap on the rows");
    let whole: Vec<(String, serde_json::Value)> = scan
        .iter()
        .map(|row| {
            (
                row[0].clone(),
                serde_json::from_str(&row[1]).expect("the document as the wire shows it"),
            )
        })
        .collect();
    assert!(
        whole.iter().any(|(_, document)| document["n"].is_string()),
        "a text among the numbers"
    );
    assert!(
        whole
            .iter()
            .any(|(_, document)| document.get("opt").is_none()),
        "a missing field"
    );
    assert!(
        whole.iter().any(|(_, document)| document["opt"].is_null()),
        "a null"
    );

    where_matches_whole_scan(
        &client,
        &whole,
        "SELECT * FROM wide WHERE $.kind = 'x'",
        &|document| document["kind"].as_str().map(|kind| kind == "x"),
    )
    .await;
    where_matches_whole_scan(
        &client,
        &whole,
        "SELECT * FROM wide WHERE $.f > 250.5",
        &|document| document["f"].as_f64().map(|f| f > 250.5),
    )
    .await;
    // A missing field and a null are not a number: no row, and no error.
    where_matches_whole_scan(
        &client,
        &whole,
        "SELECT * FROM wide WHERE $.opt = 14",
        &|document| document["opt"].as_i64().map(|opt| opt == 14),
    )
    .await;
    where_matches_whole_scan(
        &client,
        &whole,
        "SELECT * FROM wide WHERE $.nosuch = 1",
        &|document| document["nosuch"].as_i64().map(|n| n == 1),
    )
    .await;
    assert!(
        first_cells(
            &client,
            "SELECT * FROM wide WHERE $.kind = 'x' LIMIT 0",
            false
        )
        .await
        .unwrap()
        .is_empty()
    );
    // A text among the numbers: PostgreSQL's `42883`, never the rows whose field compares.
    assert_eq!(
        sqlstate(&client, "SELECT * FROM wide WHERE $.n > 100", false).await,
        "42883"
    );

    // The order, an offset and a limit come after the WHERE.
    let mut kept: Vec<String> = whole
        .iter()
        .filter(|(_, document)| document["kind"] == "x")
        .map(|(id, _)| id.clone())
        .collect();
    kept.sort();
    assert_eq!(
        kept.len(),
        130,
        "more than the hundred rows the reader used to stop at"
    );
    assert_eq!(
        first_cells(
            &client,
            "SELECT * FROM wide WHERE $.kind = 'x' ORDER BY id LIMIT 10 OFFSET 120",
            false
        )
        .await
        .unwrap(),
        kept[120..130]
    );
    assert_eq!(
        first_cells(
            &client,
            "SELECT * FROM wide WHERE $.kind = 'x' ORDER BY id DESC LIMIT 3",
            false
        )
        .await
        .unwrap(),
        kept[127..130]
            .iter()
            .rev()
            .map(String::as_str)
            .collect::<Vec<_>>()
    );
}
