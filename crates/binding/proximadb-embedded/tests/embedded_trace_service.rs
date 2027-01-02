//! The service of a span is written with it, so that a search by service finds the span.

use proximadb_embedded::{EmbeddedConfig, EmbeddedProximaDB, EmbeddedTraceSpan};
use tempfile::TempDir;

fn span(trace_id: &str, service: Option<&str>) -> EmbeddedTraceSpan {
    EmbeddedTraceSpan {
        trace_id: trace_id.to_string(),
        span_id: format!("{trace_id}-root"),
        parent_span_id: None,
        name: "submit".to_string(),
        kind: "INTERNAL".to_string(),
        start_time_ns: 1_000,
        end_time_ns: 2_000,
        service: service.map(str::to_string),
        status_code: "OK".to_string(),
        status_message: None,
        attributes: std::collections::HashMap::new(),
    }
}

fn found(db: &EmbeddedProximaDB, service: Option<&str>) -> Vec<(String, Option<String>)> {
    let mut spans: Vec<_> = db
        .query_traces("app", 0, 10_000, None, service, None, None, None, 100)
        .expect("query traces")
        .into_iter()
        .map(|span| (span.trace_id, span.service))
        .collect();
    spans.sort();
    spans
}

#[test]
fn a_span_keeps_its_service_and_is_found_by_it() {
    let dir = TempDir::new().expect("create temp dir");
    let path = dir.path().to_string_lossy().to_string();
    let all = vec![
        ("t1".to_string(), Some("api".to_string())),
        ("t2".to_string(), Some("worker".to_string())),
        ("t3".to_string(), None),
    ];
    {
        let db =
            EmbeddedProximaDB::new(EmbeddedConfig::for_low_memory(path.as_str())).expect("open");
        db.create_observability_namespace("app", Some(24))
            .expect("create namespace");
        let spans = vec![
            span("t1", Some("api")),
            span("t2", Some("worker")),
            span("t3", None),
        ];
        assert_eq!(db.ingest_traces("app", spans).expect("ingest"), 3);
        assert_eq!(found(&db, None), all);
        assert_eq!(found(&db, Some("api")), all[..1]);
        assert!(found(&db, Some("nobody")).is_empty());
        assert!(db.close().is_empty(), "the database closed");
    }
    let db =
        EmbeddedProximaDB::new(EmbeddedConfig::for_low_memory(path.as_str())).expect("open again");
    assert_eq!(found(&db, None), all, "after a restart");
    assert_eq!(found(&db, Some("worker")), all[1..2], "after a restart");
}

/// The service field wins over the span's own `service.name`; an empty field counts as none.
#[test]
fn the_service_field_wins_and_an_empty_one_counts_as_none() {
    let dir = TempDir::new().expect("create temp dir");
    let path = dir.path().to_string_lossy().to_string();
    let db = EmbeddedProximaDB::new(EmbeddedConfig::for_low_memory(path.as_str())).expect("open");
    db.create_observability_namespace("app", Some(24))
        .expect("create namespace");
    let own = |trace_id: &str, service: &str| {
        let mut span = span(trace_id, Some(service));
        span.attributes
            .insert("service.name".to_string(), serde_json::json!("own"));
        span
    };
    let spans = vec![own("t1", "field"), own("t2", ""), span("t3", Some(""))];
    assert_eq!(db.ingest_traces("app", spans).expect("ingest"), 3);
    let t1 = ("t1".to_string(), Some("field".to_string()));
    let t2 = ("t2".to_string(), Some("own".to_string()));
    assert_eq!(
        found(&db, None),
        [t1.clone(), t2.clone(), ("t3".to_string(), None)]
    );
    assert_eq!(found(&db, Some("field")), [t1]);
    assert_eq!(found(&db, Some("own")), [t2]);
}
