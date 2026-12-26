/*
 * Copyright 2025 Vijaykumar Singh
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! # Cypher Query Language Parser
//!
//! The Cypher entry point of this crate. The grammar lives in one place, the
//! write seam in `proximadb_graph_query::parser` (TD-GRAPH-4); this module is
//! the thin layer around it:
//!
//! ```text
//! Cypher text ──► seam grammar (`write_seam::parse_cypher_query`)
//!             ──► this crate's AST (`seam_conversion`)
//!             ──► `ExecutableGraphQuery` envelope (`cypher_to_graph_query`)
//! ```
//!
//! [`CypherParser::parse`] is the read entry: it delegates to the seam and
//! requires the whole input to be consumed. The aliases at the top re-export
//! the crate's AST types under the names this module's consumers use. The
//! accepted surface is pinned by `cypher_corpus_pin.rs`.

use std::collections::HashMap;

use nom::IResult;
use nom_language::error::{VerboseError, VerboseErrorKind};
use proximadb_kernel::error::ProximaDBError;

use crate::query_ast::CompiledPattern;

pub type EdgeDirection = crate::query_ast::EdgeDirection;
pub type CypherQuery = crate::query_ast::CypherStatement;
pub type MatchPattern = CompiledPattern;
pub type NodePattern = crate::query_ast::PatternNode;
pub type EdgePattern = crate::query_ast::PatternEdge;
pub type ReturnSpec = crate::query_ast::ReturnClause;
pub type WhereClause = crate::query_ast::WhereClause;

// Re-export types from cypher_ast
pub use crate::query_ast::{
    CreateClause, CreateEdgeSpec, CreateNodeSpec, DeleteClause, MergeClause, PropertyConstraint,
    PropertyProjection, RemoveItem, SetClause, SetItem, WithClause,
};
pub use crate::query_ast::{ReadingClause, RemoveClause, UpdatingClause};

type ParseResult<'a, T> = IResult<&'a str, T, VerboseError<&'a str>>;

// ============================================================================
// PARSER - Pattern, Clause, and Expression Parsing
// ============================================================================

/// Cypher parser: the seam grammar behind this crate's read entry
pub struct CypherParser;

impl CypherParser {
    /// Create a new parser instance
    pub fn new() -> Self {
        Self
    }

    /// Parse a Cypher query string into a CypherQuery AST
    pub fn parse(&self, input: &str) -> Result<CypherQuery, ProximaDBError> {
        match parse_cypher_query(input.trim()) {
            Ok((remaining, query)) => {
                if remaining.trim().is_empty() {
                    Ok(query)
                } else {
                    Err(ProximaDBError::InvalidInput(format!(
                        "Unexpected input remaining after parsing: '{}'",
                        remaining.chars().take(50).collect::<String>()
                    )))
                }
            }
            Err(e) => Err(ProximaDBError::InvalidInput(format!(
                "Failed to parse Cypher query: {:?}",
                e
            ))),
        }
    }
}

impl Default for CypherParser {
    fn default() -> Self {
        Self::new()
    }
}

impl super::QueryParser for CypherParser {
    type Output = CypherQuery;

    fn parse(&self, input: &str) -> anyhow::Result<Self::Output> {
        CypherParser::parse(self, input).map_err(|e| anyhow::anyhow!("{}", e))
    }
}

/// Parse a complete Cypher query
fn parse_cypher_query(input: &str) -> ParseResult<'_, CypherQuery> {
    // TD-GRAPH-4 step 3: the SEAM grammar is the one parser; this crate's
    // AST is produced by the conversion layer (seam_conversion), which the
    // 60-entry pinned corpus gates byte-for-byte against the retired
    // parser's output.
    match proximadb_graph_query::parser::write_seam::parse_cypher_query(input) {
        Ok((remaining, seam_query)) => {
            if remaining.trim().is_empty() {
                Ok((
                    remaining,
                    crate::seam_conversion::seam_query_to_statement(seam_query),
                ))
            } else {
                Err(nom::Err::Error(VerboseError {
                    errors: vec![(remaining, VerboseErrorKind::Nom(nom::error::ErrorKind::Eof))],
                }))
            }
        }
        Err(_) => Err(nom::Err::Error(VerboseError {
            errors: vec![(input, VerboseErrorKind::Nom(nom::error::ErrorKind::Tag))],
        })),
    }
}

// ============================================================================
// GRAPH QUERY CONVERSION
// ============================================================================

/// ExecutableGraphQuery represents an executable graph query (renamed
/// from GraphQuery 2026-11-07: three same-named types in one crate made
/// the crate's public GraphQuery ambiguous — this one is the executable
/// envelope built by cypher_to_graph_query)
#[derive(Debug, Clone)]
pub struct ExecutableGraphQuery {
    /// Graph ID to execute against
    pub graph_id: String,
    /// Query type
    pub query_type: ExecutableGraphQueryType,
    /// Query parameters
    pub parameters: HashMap<String, serde_json::Value>,
    /// Timeout in milliseconds
    pub timeout_ms: Option<u64>,
}

/// Types of executable graph queries (the parsed Cypher statement opcode).
///
/// Renamed from `GraphQueryType` 2026-11-07 to complete the #2447 disambiguation:
/// `query::GraphQueryType` (the traversal algorithm selector) shared the name.
///
/// The MATCH variant carries a much heavier payload than the others
/// (multiple `Pattern`/`Constraint`/`Order` lists). Boxing it would
/// touch every constructor and pattern-match site in the parser and
/// the executor; it's intentionally deferred until those sites have
/// settled. See `clippy::large_enum_variant`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum ExecutableGraphQueryType {
    /// Read-only pattern match
    Match {
        /// Patterns to match in the graph
        patterns: Vec<MatchPattern>,
        /// Specification for what to return
        return_spec: ReturnSpec,
    },
    /// Create nodes and edges
    Create {
        /// Node specifications to create
        nodes: Vec<CreateNodeSpec>,
        /// Edge specifications to create
        edges: Vec<CreateEdgeSpec>,
        /// Optional return specification
        return_spec: Option<ReturnSpec>,
    },
    /// Merge (create if not exists)
    Merge {
        /// Pattern to merge
        pattern: MatchPattern,
        /// SET clause to apply on CREATE
        on_create: Option<SetClause>,
        /// SET clause to apply on MATCH
        on_match: Option<SetClause>,
        /// Optional return specification
        return_spec: Option<ReturnSpec>,
    },
    /// Delete nodes and edges
    Delete {
        /// Variables to delete
        variables: Vec<String>,
        /// Whether to detach (delete relationships first)
        detach: bool,
        /// Patterns to match for deletion
        patterns: Vec<MatchPattern>,
    },
    /// Update properties
    Update {
        /// Patterns to match for updating
        patterns: Vec<MatchPattern>,
        /// SET clause with property updates
        set_clause: SetClause,
        /// Optional return specification
        return_spec: Option<ReturnSpec>,
    },
}

/// Convert CypherQuery AST to an executable ExecutableGraphQuery
pub fn cypher_to_graph_query(
    cypher: &CypherQuery,
    graph_id: &str,
) -> Result<ExecutableGraphQuery, ProximaDBError> {
    // Stub implementation - full conversion not yet implemented
    let patterns = cypher
        .reading_clauses
        .iter()
        .filter_map(|clause| match clause {
            ReadingClause::Match { pattern, .. } => Some(pattern.clone()),
            ReadingClause::With(_) => None,
        })
        .collect();

    Ok(ExecutableGraphQuery {
        graph_id: graph_id.to_string(),
        query_type: ExecutableGraphQueryType::Match {
            patterns,
            return_spec: cypher.return_spec.clone().unwrap_or_else(|| ReturnSpec {
                items: vec![],
                variables: None,
                projections: None,
                distinct: false,
                order_by: vec![],
                limit: None,
                skip: None,
            }),
        },
        parameters: std::collections::HashMap::new(),
        timeout_ms: None,
    })
}

#[deprecated(
    since = "0.5.1",
    note = "renamed ExecutableGraphQuery 2026-11-07 (three same-named GraphQuery types in one crate); alias kept for source compatibility"
)]
pub type GraphQuery = ExecutableGraphQuery;

#[deprecated(
    since = "0.5.1",
    note = "renamed ExecutableGraphQueryType 2026-11-07 (shadowed query::GraphQueryType, the traversal selector); alias kept for source compatibility"
)]
pub type GraphQueryType = ExecutableGraphQueryType;

#[cfg(test)]
mod step2_decisions {
    use super::*;

    #[test]
    fn null_rejected_in_match_maps_but_not_create() {
        let p = CypherParser::new();
        assert!(p.parse("MATCH (n {x: null}) RETURN n").is_err());
        // CREATE still accepts null (set-to-null).
        assert!(p.parse("CREATE (n:Person {x: null})").is_ok());
    }

    #[test]
    fn oversized_float_fails_not_zero() {
        let p = CypherParser::new();
        assert!(p.parse("CREATE (n:Person {v: 1.0e999})").is_err());
        assert!(p.parse("CREATE (n:Person {v: 1.5e2})").is_ok());
    }

    #[test]
    fn null_decision_scope_pinned() {
        // The null rejection is CONSTRAINT-MAP position only. The other
        // forms are deliberately left as-is (step-2 scope decision,
        // recorded in TD-GRAPH-4):
        let p = CypherParser::new();
        // (a) WHERE n.x = null: still accepted (a separate code path —
        // comparison parsing, not the map). Downstream it evaluates as
        // an accidental IS NULL (matches only nodes missing the
        // property); deciding its real semantics is clause-by-clause
        // step work.
        assert!(p.parse("MATCH (n) WHERE n.x = null RETURN n").is_ok());
        // (b) MERGE maps REJECT null — they route through the constraint
        // map even though MERGE is write-shaped (Cypher-correct; Neo4j
        // rejects null in MERGE patterns too). CREATE/SET (true write
        // paths) still accept it.
        assert!(p.parse("MERGE (n:Person {x: null})").is_err());
        assert!(p.parse("CREATE (n:Person {x: null})").is_ok());
        // (c) [null] in a constraint map passes the TOP-LEVEL check —
        // pinned as-is: the effect downstream is an empty result (0
        // rows), NOT the unconstrained-scan hazard the map rejection
        // targets; storage cannot hold nulls in arrays.
        assert!(p.parse("MATCH (n {x: [null]}) RETURN n").is_ok());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_match() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person) RETURN n")
            .expect("parser should parse simple match");
        assert_eq!(query.reading_clauses.len(), 1);
        assert!(query.is_read_only());
    }

    #[test]
    fn test_parse_match_with_properties() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person {name: 'Alice', age: 30}) RETURN n")
            .expect("parser should parse match with properties");
        assert_eq!(query.reading_clauses.len(), 1);
    }

    #[test]
    fn test_parse_match_with_edge() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (a:Person)-[r:KNOWS]->(b:Person) RETURN a, r, b")
            .expect("parser should parse match with edge");
        assert_eq!(query.reading_clauses.len(), 1);
        if let ReadingClause::Match { pattern, .. } = &query.reading_clauses[0] {
            assert_eq!(pattern.nodes.len(), 2);
            assert_eq!(pattern.edges.len(), 1);
        }
    }

    #[test]
    fn test_parse_where_clause() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person) WHERE n.age > 25 RETURN n")
            .expect("parser should parse where clause");
        if let ReadingClause::Match { pattern, .. } = &query.reading_clauses[0] {
            assert!(pattern.where_clause.is_some());
        }
    }

    #[test]
    fn test_parse_where_and() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person) WHERE n.age > 25 AND n.name = 'Alice' RETURN n")
            .expect("parser should parse where with AND");
        if let ReadingClause::Match { pattern, .. } = &query.reading_clauses[0] {
            assert!(pattern.where_clause.is_some());
            assert!(matches!(
                pattern.where_clause.as_ref().unwrap(),
                WhereClause::And(_, _)
            ));
        }
    }

    #[test]
    fn test_parse_create() {
        let parser = CypherParser::new();
        let query = parser
            .parse("CREATE (n:Person {name: 'Alice'}) RETURN n")
            .expect("parser should parse create");
        assert!(!query.is_read_only());
        assert!(query.has_create());
    }

    #[test]
    fn test_parse_delete() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person) WHERE n.age > 100 DELETE n")
            .expect("parser should parse delete");
        assert!(query.has_delete());
    }

    #[test]
    fn test_parse_set() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person {name: 'Alice'}) SET n.age = 31 RETURN n")
            .expect("parser should parse set");
        assert!(!query.is_read_only());
    }

    #[test]
    fn test_parse_merge() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MERGE (n:Person {name: 'Alice'}) RETURN n")
            .expect("parser should parse merge");
        assert!(query.has_merge());
    }

    #[test]
    fn test_parse_aggregation() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person) RETURN COUNT(*)")
            .expect("parser should parse aggregation");
        if let Some(ref return_spec) = query.return_spec {
            assert!(matches!(
                return_spec.projections.as_ref().unwrap()[0],
                PropertyProjection::Count
            ));
        }
    }

    #[test]
    fn test_parse_order_limit() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person) RETURN n ORDER BY n ASC LIMIT 10")
            .expect("parser should parse order by and limit");
        if let Some(ref return_spec) = query.return_spec {
            assert_eq!(return_spec.order_by.len(), 1);
            assert_eq!(return_spec.limit, Some(10));
        }
    }

    #[test]
    fn test_conversion_to_graph_query() {
        let parser = CypherParser::new();
        let cypher = parser
            .parse("MATCH (n:Person) RETURN n")
            .expect("parser should parse for conversion test");
        let graph_query = cypher_to_graph_query(&cypher, "test_graph")
            .expect("conversion to graph query should succeed");
        assert_eq!(graph_query.graph_id, "test_graph");
        assert!(matches!(
            graph_query.query_type,
            ExecutableGraphQueryType::Match { .. }
        ));
    }

    #[test]
    fn test_parse_optional_match() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person) OPTIONAL MATCH (n)-[r:KNOWS]->(m) RETURN n, m")
            .expect("parser should parse optional match");
        assert_eq!(query.reading_clauses.len(), 2);
        if let ReadingClause::Match { optional, .. } = &query.reading_clauses[1] {
            assert!(*optional);
        }
    }

    #[test]
    fn test_parse_multiple_labels() {
        let parser = CypherParser::new();
        let query = parser
            .parse("MATCH (n:Person:Employee) RETURN n")
            .expect("parser should parse multiple labels");
        if let ReadingClause::Match { pattern, .. } = &query.reading_clauses[0] {
            assert_eq!(pattern.nodes[0].labels.len(), 2);
        }
    }
}
