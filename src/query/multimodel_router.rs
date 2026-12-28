//! Multi-Model SQL Router
//!
//! The store that a `CREATE TABLE` asks for: its `USING` clause, else the types of its
//! columns (VECTOR → Vector, JSONB → Document), else Relational. A statement that reads or
//! writes a table finds it in the catalog, never by what its name or text looks like.

pub use proximadb_data_model::DataModel;

/// Physical storage preference parsed from pgwire-compatible CREATE TABLE DDL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageOptions {
    pub engine: Option<String>,
    pub layout: Option<String>,
}

impl StorageOptions {
    pub fn is_columnar(&self) -> bool {
        self.layout.as_deref() == Some("columnar")
            || matches!(self.engine.as_deref(), Some("VIPER") | Some("RAPTOR"))
    }

    pub fn is_record_or_hybrid(&self) -> bool {
        self.layout
            .as_deref()
            .is_none_or(|layout| matches!(layout, "record" | "hybrid"))
    }
}

/// Detect the store type from a SQL CREATE TABLE statement.
///
/// Priority:
/// 1. Explicit USING clause
/// 2. Column type inference
/// 3. Default to Relational
pub fn detect_store_type_from_create(sql: &str) -> DataModel {
    let upper = sql.to_uppercase();

    // 1. Explicit USING clause
    if upper.contains("USING DOCUMENT") {
        return DataModel::Document;
    }
    if upper.contains("USING GRAPH") {
        return DataModel::Graph;
    }
    if upper.contains("USING OBSERVABILITY") || upper.contains("USING TIMESERIES") {
        return DataModel::Observability;
    }
    if upper.contains("USING VECTOR") {
        return DataModel::Vector;
    }

    // 2. Column type inference
    if upper.contains("VECTOR(") || upper.contains("EMBEDDING(") {
        return DataModel::Vector;
    }
    if upper.contains("JSONB") || upper.contains("JSON") {
        return DataModel::Document;
    }
    if upper.contains("SEVERITY") && upper.contains("MESSAGE") {
        return DataModel::Observability;
    }

    // 3. Default: standard relational table
    DataModel::Relational
}

/// Extract physical storage options from pgwire-compatible CREATE TABLE DDL.
///
/// Supported forms:
/// - `CREATE TABLE t (...) USING VIPER`
/// - `CREATE TABLE t (...) WITH (storage_engine='helix', layout='hybrid')`
/// - xcatalog comments emitted by SDK DDL helpers:
///   `COMMENT ON TABLE t IS 'xcatalog.namespace=...;engine=SST;layout=hybrid'`
pub fn detect_storage_options_from_create(sql: &str) -> StorageOptions {
    let engine = extract_using_engine(sql)
        .or_else(|| extract_option_value(sql, "storage_engine"))
        .or_else(|| extract_option_value(sql, "engine"))
        .map(|engine| engine.to_ascii_uppercase());
    let layout = extract_option_value(sql, "layout").map(|layout| layout.to_ascii_lowercase());

    StorageOptions { engine, layout }
}

fn extract_using_engine(sql: &str) -> Option<String> {
    let mut tokens = sql
        .split(|ch: char| ch.is_whitespace() || matches!(ch, ';' | ',' | ')'))
        .filter(|token| !token.is_empty());
    while let Some(token) = tokens.next() {
        if token.eq_ignore_ascii_case("USING") {
            let candidate = tokens.next()?.trim_matches('"').trim_matches('\'');
            let upper = candidate.to_ascii_uppercase();
            if matches!(
                upper.as_str(),
                "SST"
                    | "VIPER"
                    | "SWIFT"
                    | "HELIX"
                    | "NOVA"
                    | "RAPTOR"
                    | "MMAP"
                    | "HYBRID"
                    | "TST"
                    | "CEDAR"
                    | "TITAN"
                    | "CHRONO"
            ) {
                return Some(upper);
            }
        }
    }
    None
}

fn extract_option_value(sql: &str, key: &str) -> Option<String> {
    let lower_sql = sql.to_ascii_lowercase();
    let key_lower = key.to_ascii_lowercase();
    let key_pos = lower_sql.find(&key_lower)?;
    let after_key = &sql[key_pos + key.len()..];
    let equals_pos = after_key.find('=')?;
    let value = after_key[equals_pos + 1..].trim_start();
    let trimmed = value.trim_start_matches(['"', '\'']);
    let end = trimmed
        .find(['\'', '"', ';', ',', ')', ' '])
        .unwrap_or(trimmed.len());
    let candidate = trimmed[..end].trim();
    if candidate.is_empty() {
        None
    } else {
        Some(candidate.to_string())
    }
}

/// Result type envelope for multi-model query results.
///
/// Each variant wraps the native result type of its data model,
/// preserving type safety while allowing unified handling in
/// protocol layers (PG wire, Arrow Flight).
#[derive(Debug)]
pub enum MultiModelResult {
    /// Vector search results
    Vector {
        results: Vec<crate::core::search::results::OptimizedSearchRecord>,
        total_count: Option<u64>,
    },
    /// Document query results
    Document {
        records: Vec<crate::storage::document::DocumentRecord>,
        total_count: Option<u64>,
    },
    /// Graph query results
    Graph {
        nodes: Vec<crate::proto::proximadb_v1::Node>,
        edges: Vec<crate::proto::proximadb_v1::Edge>,
    },
    /// Observability query results
    Observability(ObservabilityResult),
    /// Relational query results
    Relational {
        rows: Vec<proximadb_relational_types::RelationalRow>,
        column_names: Vec<String>,
        total_count: Option<u64>,
    },
    /// DDL result (CREATE/DROP/ALTER)
    Ddl { success: bool, message: String },
    /// DML result (INSERT/UPDATE/DELETE)
    Dml { rows_affected: u64 },
}

/// Observability-specific results (logs, metrics, or traces)
#[derive(Debug)]
pub enum ObservabilityResult {
    Logs(Vec<crate::proto::proximadb_v1::LogEntry>),
    Metrics(Vec<crate::proto::proximadb_v1::MetricSample>),
    Traces(Vec<crate::proto::proximadb_v1::TraceData>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_create_relational() {
        assert_eq!(
            detect_store_type_from_create("CREATE TABLE users (id INT, name VARCHAR(255))"),
            DataModel::Relational
        );
    }

    #[test]
    fn test_detect_create_document() {
        assert_eq!(
            detect_store_type_from_create("CREATE TABLE docs (id TEXT, data JSONB) USING DOCUMENT"),
            DataModel::Document
        );
    }

    #[test]
    fn test_detect_create_vector() {
        assert_eq!(
            detect_store_type_from_create("CREATE TABLE vecs (id TEXT, embedding VECTOR(384))"),
            DataModel::Vector
        );
    }

    #[test]
    fn test_detect_create_graph() {
        assert_eq!(
            detect_store_type_from_create("CREATE TABLE social (id TEXT) USING GRAPH"),
            DataModel::Graph
        );
    }

    #[test]
    fn test_detect_create_observability() {
        assert_eq!(
            detect_store_type_from_create(
                "CREATE TABLE app_logs (ts TIMESTAMP, severity TEXT) USING OBSERVABILITY"
            ),
            DataModel::Observability
        );
    }

    #[test]
    fn test_detect_create_storage_options_for_engines_and_layouts() {
        let viper = detect_storage_options_from_create(
            "CREATE TABLE events (id TEXT, payload JSONB) WITH (storage_engine='viper', layout='columnar')",
        );
        assert_eq!(viper.engine.as_deref(), Some("VIPER"));
        assert_eq!(viper.layout.as_deref(), Some("columnar"));
        assert!(viper.is_columnar());

        let helix =
            detect_storage_options_from_create("CREATE TABLE vectors (id TEXT) USING HELIX");
        assert_eq!(helix.engine.as_deref(), Some("HELIX"));
        assert!(helix.is_record_or_hybrid());

        let from_comment = detect_storage_options_from_create(
            "COMMENT ON TABLE agent_store IS 'xcatalog.namespace=agentic.demo;engine=NOVA;layout=hybrid'",
        );
        assert_eq!(from_comment.engine.as_deref(), Some("NOVA"));
        assert_eq!(from_comment.layout.as_deref(), Some("hybrid"));
        assert!(from_comment.is_record_or_hybrid());
    }

    #[test]
    fn test_store_type_display() {
        assert_eq!(DataModel::Vector.to_string(), "vector");
        assert_eq!(DataModel::Document.to_string(), "document");
        assert_eq!(DataModel::Graph.to_string(), "graph");
        assert_eq!(DataModel::Observability.to_string(), "observability");
        assert_eq!(DataModel::Relational.to_string(), "relational");
    }
}
