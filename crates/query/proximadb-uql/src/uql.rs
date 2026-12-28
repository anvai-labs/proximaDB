//! Unified Query Language (UQL) Parser
//!
//! A SQL-like query language for multi-modal queries that combines:
//! - Vector similarity search (`VECTOR_SIMILAR`, `VECTOR_DISTANCE`)
//! - Document JSON path queries (`$.field`, `JSON_PATH`)
//! - Graph traversal (`GRAPH_TRAVERSE`, `GRAPH_CONNECTED`, `GRAPH_PATH`)
//! - Observability queries (`LOGS`, `METRICS`, `TRACES`)
//!
//! ## Syntax Examples
//!
//! ```sql
//! -- Vector search
//! SELECT * FROM vectors.products
//! WHERE VECTOR_SIMILAR(embedding, ?, 0.8)
//! LIMIT 10;
//!
//! -- Document query
//! SELECT * FROM documents.products
//! WHERE $.category = 'electronics' AND $.price < 100
//! LIMIT 10;
//!
//! -- Hybrid vector + graph query
//! SELECT v.*, g.path FROM vectors.items v
//! JOIN GRAPH knowledge g ON v.id = g.start_node
//! WHERE VECTOR_SIMILAR(v.embedding, ?, 0.7)
//!   AND GRAPH_CONNECTED(g, 'RELATED_TO', 2)
//! FUSION RRF(60);
//!
//! -- Multi-modal fusion query
//! MULTIMODAL {
//!     VECTOR: SELECT id, score FROM embeddings WHERE SIMILAR(?, 0.8) LIMIT 100,
//!     DOCUMENT: SELECT id FROM docs WHERE $.status = 'active',
//!     GRAPH: TRAVERSE FROM ? VIA 'KNOWS' DEPTH 2
//! } FUSION INTERSECTION;
//! ```
//!
//! This is what the parser reads. The server runs the first two forms and refuses
//! what it does not apply: a condition beside `VECTOR_SIMILAR`, and `JOIN`,
//! `ORDER BY`, `OFFSET` and `FUSION`. The number in `VECTOR_SIMILAR` is the lowest
//! `score` of a hit, as the search returns it, and not the raw cosine: with the cosine
//! metric the score is `(1 + cos) / 2`, so 0.8 keeps a cosine of 0.6 and more. With
//! the Euclidean metric it is `1 / (1 + distance)`, and for a dot product `x` it is
//! `0.5 + 0.5 * x / (1 + |x|)`. A filtered vector search is `filters` of the REST search route, or
//! SQL over pgwire (`WHERE ... ORDER BY embedding <-> ...`).

use std::collections::HashMap;

use anyhow::{Result, anyhow};
use tracing::debug;

use super::ast::{
    DataModel, DistanceMetric, DocumentQueryExpr, FilterOperator, FilterValue, GraphTraversalExpr,
    LogQueryExpr, ModelOperation, MultiModelQuery, PathFilter, QueryComponent, StartNodeSpec,
    TraversalDirection, VectorSearchExpr, VectorSearchParams,
};
use super::fusion::FusionStrategy;

/// UQL Statement types
#[derive(Debug, Clone)]
pub enum UQLStatement {
    /// Standard SELECT query
    Select(SelectStatement),
    /// Multi-modal query with explicit components
    MultiModal(MultiModalStatement),
    /// EXPLAIN query for query planning
    Explain(Box<UQLStatement>),
}

/// SELECT statement structure
#[derive(Debug, Clone)]
pub struct SelectStatement {
    /// Columns to select (* or specific columns)
    pub columns: Vec<String>,
    /// Primary data source
    pub from: DataSource,
    /// Join clauses
    pub joins: Vec<JoinClause>,
    /// WHERE conditions
    pub where_clause: Option<WhereClause>,
    /// ORDER BY
    pub order_by: Option<OrderByClause>,
    /// LIMIT
    pub limit: Option<u32>,
    /// OFFSET
    pub offset: Option<u32>,
    /// Fusion strategy (for multi-model queries)
    pub fusion: Option<FusionStrategy>,
}

/// Multi-modal statement with explicit components
#[derive(Debug, Clone)]
pub struct MultiModalStatement {
    /// Query components per model
    pub components: HashMap<DataModel, String>,
    /// Fusion strategy
    pub fusion: FusionStrategy,
    /// Post-fusion filters
    pub post_filters: Vec<PostFilter>,
    /// Limit
    pub limit: Option<u32>,
}

/// Data source (FROM clause)
#[derive(Debug, Clone)]
pub struct DataSource {
    /// Model type (vectors, documents, graph, logs, metrics)
    pub model: DataModel,
    /// Collection/namespace name
    pub collection: String,
    /// Alias
    pub alias: Option<String>,
}

/// Join clause
#[derive(Debug, Clone)]
pub struct JoinClause {
    /// Join type
    pub join_type: JoinType,
    /// Joined data source
    pub source: DataSource,
    /// Join condition
    pub condition: JoinCondition,
}

/// Join type
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JoinType {
    /// Inner join
    Inner,
    /// Left outer join
    Left,
    /// Right outer join
    Right,
    /// Full outer join
    Full,
    /// Cross join
    Cross,
    /// Graph-specific join
    Graph,
}

/// Join condition
#[derive(Debug, Clone)]
pub enum JoinCondition {
    /// Column equality (a.id = b.id)
    On {
        /// Left column reference
        left: String,
        /// Right column reference
        right: String,
    },
    /// Graph traversal join
    GraphTraversal {
        /// Starting field for graph traversal
        start_field: String,
        /// Edge type to traverse
        edge_type: String,
        /// Maximum traversal depth
        depth: u32,
    },
    /// Vector similarity join
    VectorSimilarity {
        /// Left vector field
        left_vector: String,
        /// Right vector field
        right_vector: String,
        /// Similarity threshold
        threshold: f32,
    },
}

/// WHERE clause
#[derive(Debug, Clone)]
pub struct WhereClause {
    /// List of conditions in the WHERE clause
    pub conditions: Vec<Condition>,
    /// Logic operator combining the conditions
    pub logic: LogicOperator,
}

/// The conditions of one side of an `OR`, as one condition.
fn all_of(mut conditions: Vec<Condition>) -> Condition {
    match conditions.pop() {
        Some(only) if conditions.is_empty() => only,
        last => {
            conditions.extend(last);
            Condition::Nested {
                conditions,
                logic: LogicOperator::And,
            }
        }
    }
}

/// Condition in WHERE clause
#[derive(Debug, Clone)]
pub enum Condition {
    /// Simple comparison (field = value)
    Comparison {
        /// Field name
        field: String,
        /// Comparison operator
        operator: ComparisonOperator,
        /// Value to compare against
        value: Value,
    },
    /// Vector similarity condition
    VectorSimilar {
        /// Vector field name
        field: String,
        /// Positional parameter index for query vector
        query_param: usize,
        /// Similarity threshold
        threshold: f32,
    },
    /// Vector distance condition
    VectorDistance {
        /// Vector field name
        field: String,
        /// Positional parameter index for query vector
        query_param: usize,
        /// Maximum distance threshold
        max_distance: f32,
    },
    /// Graph connected condition
    GraphConnected {
        /// Start node reference
        start: String,
        /// Edge type to check
        edge_type: String,
        /// End node reference
        end: String,
    },
    /// Graph traversal condition
    GraphTraverse {
        /// Start node reference
        start: String,
        /// Edge types to traverse
        edge_types: Vec<String>,
        /// Maximum depth
        depth: u32,
    },
    /// JSON path condition
    JsonPath {
        /// JSON path expression
        path: String,
        /// Comparison operator
        operator: ComparisonOperator,
        /// Value to compare against
        value: Value,
    },
    /// Exists subquery
    Exists(Box<SelectStatement>),
    /// NOT condition
    Not(Box<Condition>),
    /// Nested conditions with AND/OR
    Nested {
        conditions: Vec<Condition>,
        logic: LogicOperator,
    },
}

/// Comparison operators
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComparisonOperator {
    Eq,
    Ne,
    Lt,
    Lte,
    Gt,
    Gte,
    Like,
    In,
    NotIn,
    Between,
    IsNull,
    IsNotNull,
    Contains,
}

/// Logic operators
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogicOperator {
    And,
    Or,
}

/// Value in conditions
#[derive(Debug, Clone)]
pub enum Value {
    String(String),
    Number(f64),
    Integer(i64),
    Boolean(bool),
    Null,
    Array(Vec<Value>),
    Param(usize), // Positional parameter (?)
    /// A word without quotes: no value, but the name of a column.
    Name(String),
}

/// ORDER BY clause
#[derive(Debug, Clone)]
pub struct OrderByClause {
    pub columns: Vec<(String, SortOrder)>,
}

/// Sort order
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SortOrder {
    Asc,
    Desc,
}

/// Post-fusion filter
#[derive(Debug, Clone)]
pub struct PostFilter {
    pub field: String,
    pub operator: ComparisonOperator,
    pub value: Value,
}

/// UQL Parser
pub struct UQLParser {
    /// Tokens from lexer
    tokens: Vec<Token>,
    /// Current position
    pos: usize,
    recursion: usize,
}

const MAX_UQL_BYTES: usize = 1024 * 1024;
const MAX_UQL_TOKENS: usize = 32 * 1024;
const MAX_UQL_RECURSION: usize = 128;

/// A UQL request exceeded its lexer or parser budget.
#[derive(Debug)]
pub struct UqlResourceLimit;

impl std::fmt::Display for UqlResourceLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UQL query exceeds its byte, token or nesting limit")
    }
}

impl std::error::Error for UqlResourceLimit {}

/// Token types
#[derive(Debug, Clone, PartialEq)]
enum Token {
    // Keywords
    Select,
    From,
    Where,
    Join,
    Inner,
    Left,
    Right,
    Full,
    Cross,
    On,
    And,
    Or,
    Not,
    Order,
    By,
    Asc,
    Desc,
    Limit,
    Offset,
    As,
    Fusion,
    MultiModal,
    Vector,
    Document,
    Graph,
    Logs,
    Metrics,
    Explain,

    // Functions
    VectorSimilar,
    VectorDistance,
    GraphConnected,
    GraphTraverse,
    GraphPath,
    JsonPath,
    Exists,

    // Fusion types
    Rrf,
    Intersection,
    Union,
    Ranked,

    // Operators
    Eq,  // =
    Ne,  // != or <>
    Lt,  // <
    Lte, // <=
    Gt,  // >
    Gte, // >=
    Like,
    In,
    Between,
    Is,
    Null,
    Contains,

    // Literals
    Identifier(String),
    StringLit(String),
    NumberLit(f64),
    IntegerLit(i64),
    Param, // ?

    // Punctuation
    Star,      // *
    Comma,     // ,
    Dot,       // .
    LParen,    // (
    RParen,    // )
    LBrace,    // {
    RBrace,    // }
    LBracket,  // [
    RBracket,  // ]
    Colon,     // :
    Semicolon, // ;
    Dollar,    // $

    // Special
    Eof,
}

fn bad_number(text: &str) -> anyhow::Error {
    anyhow!("'{text}' is not a number")
}

fn bad_token(expected: &str, found: &Token) -> anyhow::Error {
    anyhow!("Expected {expected}, got {found:?}")
}

impl UQLParser {
    /// Create a new UQL parser
    pub fn new() -> Self {
        Self {
            tokens: vec![],
            pos: 0,
            recursion: 0,
        }
    }

    /// Parse a UQL query string into a statement
    pub fn parse(&mut self, query: &str) -> Result<UQLStatement> {
        if query.len() > MAX_UQL_BYTES {
            return Err(UqlResourceLimit.into());
        }
        self.tokens = self.tokenize(query)?;
        self.pos = 0;

        debug!("Parsing UQL: {}", query);

        let stmt = self.parse_statement()?;

        // Ensure we consumed all tokens
        while self.current() == Token::Semicolon {
            self.advance();
        }
        if !self.is_at_end() {
            return Err(anyhow!(
                "Unexpected token after statement: {:?}",
                self.current()
            ));
        }

        Ok(stmt)
    }

    fn parse_nested<T>(&mut self, parse: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.recursion >= MAX_UQL_RECURSION {
            return Err(UqlResourceLimit.into());
        }
        self.recursion += 1;
        let parsed = parse(self);
        self.recursion -= 1;
        parsed
    }

    /// Parse a UQL query and convert to MultiModelQuery
    pub fn parse_to_multi_model_query(&mut self, query: &str) -> Result<MultiModelQuery> {
        let stmt = self.parse(query)?;
        let query = self.convert_to_multi_model_query(stmt)?;
        query
            .validate()
            .map_err(|reason| anyhow!("Invalid UQL multi-model query: {}", reason))?;
        Ok(query)
    }

    /// Tokenize input string
    fn tokenize(&self, input: &str) -> Result<Vec<Token>> {
        let mut tokens = vec![];
        let chars: Vec<char> = input.chars().collect();
        let mut i = 0;

        while i < chars.len() {
            let c = chars[i];

            // Skip whitespace
            if c.is_whitespace() {
                i += 1;
                continue;
            }

            // Skip comments
            if c == '-' && i + 1 < chars.len() && chars[i + 1] == '-' {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
                continue;
            }

            if tokens.len() >= MAX_UQL_TOKENS {
                return Err(UqlResourceLimit.into());
            }
            // Single character tokens
            match c {
                '*' => {
                    tokens.push(Token::Star);
                    i += 1;
                    continue;
                }
                ',' => {
                    tokens.push(Token::Comma);
                    i += 1;
                    continue;
                }
                '.' => {
                    tokens.push(Token::Dot);
                    i += 1;
                    continue;
                }
                '(' => {
                    tokens.push(Token::LParen);
                    i += 1;
                    continue;
                }
                ')' => {
                    tokens.push(Token::RParen);
                    i += 1;
                    continue;
                }
                '{' => {
                    tokens.push(Token::LBrace);
                    i += 1;
                    continue;
                }
                '}' => {
                    tokens.push(Token::RBrace);
                    i += 1;
                    continue;
                }
                '[' => {
                    tokens.push(Token::LBracket);
                    i += 1;
                    continue;
                }
                ']' => {
                    tokens.push(Token::RBracket);
                    i += 1;
                    continue;
                }
                ':' => {
                    tokens.push(Token::Colon);
                    i += 1;
                    continue;
                }
                ';' => {
                    tokens.push(Token::Semicolon);
                    i += 1;
                    continue;
                }
                '$' => {
                    tokens.push(Token::Dollar);
                    i += 1;
                    continue;
                }
                '?' => {
                    tokens.push(Token::Param);
                    i += 1;
                    continue;
                }
                _ => {}
            }

            // Multi-character operators
            if c == '=' {
                tokens.push(Token::Eq);
                i += 1;
                continue;
            }

            if c == '!' && i + 1 < chars.len() && chars[i + 1] == '=' {
                tokens.push(Token::Ne);
                i += 2;
                continue;
            }

            if c == '<' {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token::Lte);
                    i += 2;
                } else if i + 1 < chars.len() && chars[i + 1] == '>' {
                    tokens.push(Token::Ne);
                    i += 2;
                } else {
                    tokens.push(Token::Lt);
                    i += 1;
                }
                continue;
            }

            if c == '>' {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token::Gte);
                    i += 2;
                } else {
                    tokens.push(Token::Gt);
                    i += 1;
                }
                continue;
            }

            // String literals
            if c == '\'' || c == '"' {
                let quote = c;
                i += 1;
                let mut text = String::new();
                loop {
                    let next = chars.get(i + 1).copied();
                    match chars.get(i) {
                        None => return Err(anyhow!("A quoted text is not closed")),
                        // The quote itself is written twice or after a backslash.
                        Some(c) if *c == quote && next == Some(quote) => {
                            text.push(quote);
                            i += 2;
                        }
                        Some(c) if *c == quote => break,
                        Some('\\') if matches!(next, Some('\\' | '\'' | '"')) => {
                            text.extend(next);
                            i += 2;
                        }
                        Some(c) => {
                            text.push(*c);
                            i += 1;
                        }
                    }
                }
                tokens.push(Token::StringLit(text));
                i += 1; // Skip closing quote
                continue;
            }

            // Numbers
            if c.is_ascii_digit()
                || (c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit())
            {
                let start = i;
                if c == '-' {
                    i += 1;
                }
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let num_str: String = chars[start..i].iter().collect();
                if let Ok(number) = num_str.parse() {
                    tokens.push(Token::IntegerLit(number));
                } else {
                    // Also a whole number that is too large for an integer.
                    let number: f64 = num_str.parse().map_err(|_| bad_number(&num_str))?;
                    if !number.is_finite() {
                        return Err(bad_number(&num_str));
                    }
                    tokens.push(Token::NumberLit(number));
                }
                continue;
            }

            // Identifiers and keywords
            if c.is_alphabetic() || c == '_' {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let ident: String = chars[start..i].iter().collect();
                let next = chars[i..].iter().find(|c| !c.is_whitespace());
                let token = match ident.to_uppercase().as_str() {
                    // After a dot stands a name, also where it spells a keyword.
                    _ if tokens.last() == Some(&Token::Dot) => Token::Identifier(ident),
                    "SELECT" => Token::Select,
                    "FROM" => Token::From,
                    "WHERE" => Token::Where,
                    "JOIN" => Token::Join,
                    "INNER" => Token::Inner,
                    "LEFT" => Token::Left,
                    "RIGHT" => Token::Right,
                    "FULL" => Token::Full,
                    "CROSS" => Token::Cross,
                    "ON" => Token::On,
                    "AND" => Token::And,
                    "OR" => Token::Or,
                    "NOT" => Token::Not,
                    "ORDER" => Token::Order,
                    "BY" => Token::By,
                    "ASC" => Token::Asc,
                    "DESC" => Token::Desc,
                    "LIMIT" => Token::Limit,
                    "OFFSET" => Token::Offset,
                    "AS" => Token::As,
                    "FUSION" => Token::Fusion,
                    "MULTIMODAL" => Token::MultiModal,
                    "VECTOR" => Token::Vector,
                    "VECTORS" => Token::Vector,
                    // `document` is also a column of a document query: only `document.notes`
                    // and `DOCUMENT: ...` name a source.
                    "DOCUMENT" | "DOCUMENTS" | "DOCS" if matches!(next, Some('.' | ':')) => {
                        Token::Document
                    }
                    "GRAPH" => Token::Graph,
                    "LOGS" => Token::Logs,
                    "METRICS" => Token::Metrics,
                    "EXPLAIN" => Token::Explain,
                    "VECTOR_SIMILAR" => Token::VectorSimilar,
                    "SIMILAR" => Token::VectorSimilar,
                    "VECTOR_DISTANCE" => Token::VectorDistance,
                    "DISTANCE" => Token::VectorDistance,
                    "GRAPH_CONNECTED" => Token::GraphConnected,
                    "CONNECTED" => Token::GraphConnected,
                    "GRAPH_TRAVERSE" => Token::GraphTraverse,
                    "TRAVERSE" => Token::GraphTraverse,
                    "GRAPH_PATH" => Token::GraphPath,
                    "PATH" => Token::GraphPath,
                    "JSON_PATH" => Token::JsonPath,
                    "EXISTS" => Token::Exists,
                    "RRF" => Token::Rrf,
                    "INTERSECTION" => Token::Intersection,
                    "UNION" => Token::Union,
                    "RANKED" => Token::Ranked,
                    "LIKE" => Token::Like,
                    "IN" => Token::In,
                    "BETWEEN" => Token::Between,
                    "IS" => Token::Is,
                    "NULL" => Token::Null,
                    "CONTAINS" => Token::Contains,
                    _ => Token::Identifier(ident),
                };
                tokens.push(token);
                continue;
            }

            return Err(anyhow!("Unexpected character: '{}'", c));
        }

        tokens.push(Token::Eof);
        Ok(tokens)
    }

    fn current(&self) -> Token {
        // TD-007: unwrap_or with safe default - Token::Eof is correct fallback for parser position
        // When pos exceeds tokens length, we're at end of input, so Eof is the correct token
        self.tokens.get(self.pos).cloned().unwrap_or(Token::Eof)
    }

    fn advance(&mut self) -> Token {
        let token = self.current();
        self.pos += 1;
        token
    }

    fn is_at_end(&self) -> bool {
        self.current() == Token::Eof
    }

    fn expect(&mut self, expected: Token) -> Result<()> {
        if self.current() == expected {
            self.advance();
            Ok(())
        } else {
            Err(anyhow!("Expected {:?}, got {:?}", expected, self.current()))
        }
    }

    /// The next token as a count, a name or a text. Another token is an error: a
    /// default in its place would answer another query.
    fn count(&mut self, what: &str) -> Result<u32> {
        match self.advance() {
            Token::IntegerLit(number) => {
                u32::try_from(number).map_err(|_| anyhow!("{number} is not {what}"))
            }
            other => Err(bad_token(what, &other)),
        }
    }

    fn name(&mut self, what: &str) -> Result<String> {
        match self.advance() {
            Token::Identifier(name) => Ok(name),
            other => Err(bad_token(what, &other)),
        }
    }

    fn text(&mut self, what: &str) -> Result<String> {
        match self.advance() {
            Token::StringLit(text) => Ok(text),
            other => Err(bad_token(what, &other)),
        }
    }

    fn number(&mut self, what: &str) -> Result<f32> {
        match self.advance() {
            Token::NumberLit(number) => Ok(number as f32),
            Token::IntegerLit(number) => Ok(number as f32),
            other => Err(bad_token(what, &other)),
        }
    }

    fn parse_statement(&mut self) -> Result<UQLStatement> {
        match self.current() {
            Token::Explain => {
                self.advance();
                let inner = self.parse_nested(Self::parse_statement)?;
                Ok(UQLStatement::Explain(Box::new(inner)))
            }
            Token::Select => {
                let select = self.parse_select()?;
                Ok(UQLStatement::Select(select))
            }
            Token::MultiModal => {
                let mm = self.parse_multimodal()?;
                Ok(UQLStatement::MultiModal(mm))
            }
            _ => Err(anyhow!(
                "Expected SELECT or MULTIMODAL, got {:?}",
                self.current()
            )),
        }
    }

    fn parse_select(&mut self) -> Result<SelectStatement> {
        self.expect(Token::Select)?;

        // Parse columns
        let columns = self.parse_columns()?;

        // Parse FROM
        self.expect(Token::From)?;
        let from = self.parse_data_source()?;

        // Parse optional JOINs
        let mut joins = vec![];
        while matches!(
            self.current(),
            Token::Join | Token::Inner | Token::Left | Token::Right | Token::Full | Token::Cross
        ) {
            joins.push(self.parse_join()?);
        }

        // Parse optional WHERE
        let where_clause = if self.current() == Token::Where {
            self.advance();
            Some(self.parse_where()?)
        } else {
            None
        };

        // Parse optional ORDER BY
        let order_by = if self.current() == Token::Order {
            self.advance();
            self.expect(Token::By)?;
            Some(self.parse_order_by()?)
        } else {
            None
        };

        // Parse optional LIMIT
        let limit = if self.current() == Token::Limit {
            self.advance();
            Some(self.count("a number of rows after LIMIT")?)
        } else {
            None
        };

        // Parse optional OFFSET
        let offset = if self.current() == Token::Offset {
            self.advance();
            Some(self.count("a number of rows after OFFSET")?)
        } else {
            None
        };

        // Parse optional FUSION
        let fusion = if self.current() == Token::Fusion {
            self.advance();
            Some(self.parse_fusion_strategy()?)
        } else {
            None
        };

        Ok(SelectStatement {
            columns,
            from,
            joins,
            where_clause,
            order_by,
            limit,
            offset,
            fusion,
        })
    }

    fn parse_columns(&mut self) -> Result<Vec<String>> {
        let mut columns = vec![];

        if self.current() == Token::Star {
            self.advance();
            columns.push("*".to_string());
        } else {
            loop {
                let col = self.parse_column_expr()?;
                columns.push(col);

                if self.current() != Token::Comma {
                    break;
                }
                self.advance(); // Skip comma
            }
        }

        Ok(columns)
    }

    fn parse_column_expr(&mut self) -> Result<String> {
        // table.column or just column
        let mut expr = self.name("a column")?;
        if self.current() == Token::Dot {
            self.advance();
            match self.advance() {
                Token::Identifier(column) => expr.push_str(&format!(".{column}")),
                Token::Star => expr.push_str(".*"),
                other => return Err(bad_token("a name after the dot", &other)),
            }
        }
        if self.current() == Token::As {
            self.advance();
            expr.push_str(&format!(" AS {}", self.name("a name after AS")?));
        }
        Ok(expr)
    }

    fn parse_data_source(&mut self) -> Result<DataSource> {
        // Parse model.collection or just collection
        let (model, collection) = if let Token::Identifier(first) = self.current() {
            self.advance();

            if self.current() == Token::Dot {
                self.advance();
                if let Token::Identifier(second) = self.advance() {
                    let model = self.string_to_model(&first)?;
                    (model, second)
                } else {
                    return Err(anyhow!("Expected collection name after dot"));
                }
            } else {
                // No model prefix, infer from context
                (DataModel::Vector, first.to_string())
            }
        } else if matches!(
            self.current(),
            Token::Vector | Token::Document | Token::Graph | Token::Logs | Token::Metrics
        ) {
            let model = match self.advance() {
                Token::Vector => DataModel::Vector,
                Token::Document => DataModel::Document,
                Token::Graph => DataModel::Graph,
                Token::Logs | Token::Metrics => DataModel::Observability,
                _ => DataModel::Vector,
            };

            self.expect(Token::Dot)?;

            if let Token::Identifier(collection) = self.advance() {
                (model, collection)
            } else {
                return Err(anyhow!("Expected collection name"));
            }
        } else {
            return Err(anyhow!("Expected data source"));
        };

        // Parse optional alias
        let alias = if self.current() == Token::As {
            self.advance();
            Some(self.name("a name after AS")?)
        } else if let Token::Identifier(name) = self.current() {
            // Alias without AS
            self.advance();
            Some(name)
        } else {
            None
        };

        Ok(DataSource {
            model,
            collection,
            alias,
        })
    }

    fn parse_join(&mut self) -> Result<JoinClause> {
        // Parse join type
        let join_type = match self.current() {
            Token::Inner => {
                self.advance();
                self.expect(Token::Join)?;
                JoinType::Inner
            }
            Token::Left => {
                self.advance();
                self.expect(Token::Join)?;
                JoinType::Left
            }
            Token::Right => {
                self.advance();
                self.expect(Token::Join)?;
                JoinType::Right
            }
            Token::Full => {
                self.advance();
                self.expect(Token::Join)?;
                JoinType::Full
            }
            Token::Cross => {
                self.advance();
                self.expect(Token::Join)?;
                JoinType::Cross
            }
            Token::Join => {
                self.advance();
                JoinType::Inner
            }
            Token::Graph => {
                self.advance();
                JoinType::Graph
            }
            _ => return Err(anyhow!("Expected JOIN keyword")),
        };

        let source = self.parse_data_source()?;

        // Parse ON condition
        self.expect(Token::On)?;
        let condition = self.parse_join_condition()?;

        Ok(JoinClause {
            join_type,
            source,
            condition,
        })
    }

    fn parse_join_condition(&mut self) -> Result<JoinCondition> {
        // Check for special join conditions
        if self.current() == Token::GraphConnected || self.current() == Token::GraphTraverse {
            return self.parse_graph_join_condition();
        }

        // Standard ON a.id = b.id
        let left = self.parse_column_expr()?;
        self.expect(Token::Eq)?;
        let right = self.parse_column_expr()?;

        Ok(JoinCondition::On { left, right })
    }

    fn parse_graph_join_condition(&mut self) -> Result<JoinCondition> {
        match self.advance() {
            Token::GraphConnected | Token::GraphTraverse => {
                self.expect(Token::LParen)?;
                let start_field = self.parse_column_expr()?;
                self.expect(Token::Comma)?;
                let edge_type = self.text("an edge type")?;
                self.expect(Token::Comma)?;
                let depth = self.count("a depth")?;
                self.expect(Token::RParen)?;

                Ok(JoinCondition::GraphTraversal {
                    start_field,
                    edge_type,
                    depth,
                })
            }
            _ => Err(anyhow!("Expected GRAPH_CONNECTED or GRAPH_TRAVERSE")),
        }
    }

    /// `AND` binds closer than `OR`: `a OR b AND c` is `a OR (b AND c)`.
    fn parse_where(&mut self) -> Result<WhereClause> {
        let mut alternatives = vec![];
        let mut conditions = vec![self.parse_condition()?];
        loop {
            match self.current() {
                Token::And => {
                    self.advance();
                }
                Token::Or => {
                    self.advance();
                    alternatives.push(all_of(std::mem::take(&mut conditions)));
                }
                _ => break,
            }
            conditions.push(self.parse_condition()?);
        }
        if alternatives.is_empty() {
            return Ok(WhereClause {
                conditions,
                logic: LogicOperator::And,
            });
        }
        alternatives.push(all_of(conditions));
        Ok(WhereClause {
            conditions: alternatives,
            logic: LogicOperator::Or,
        })
    }

    fn parse_condition(&mut self) -> Result<Condition> {
        // Check for NOT
        if self.current() == Token::Not {
            self.advance();
            let inner = self.parse_nested(Self::parse_condition)?;
            return Ok(Condition::Not(Box::new(inner)));
        }

        // Check for EXISTS
        if self.current() == Token::Exists {
            self.advance();
            self.expect(Token::LParen)?;
            let subquery = self.parse_nested(Self::parse_select)?;
            self.expect(Token::RParen)?;
            return Ok(Condition::Exists(Box::new(subquery)));
        }

        // Check for parenthesized conditions
        if self.current() == Token::LParen {
            self.advance();
            let where_clause = self.parse_nested(Self::parse_where)?;
            self.expect(Token::RParen)?;
            return Ok(Condition::Nested {
                conditions: where_clause.conditions,
                logic: where_clause.logic,
            });
        }

        // Check for vector/graph functions
        match self.current() {
            Token::VectorSimilar => return self.parse_vector_similar_condition(),
            Token::VectorDistance => return self.parse_vector_distance_condition(),
            Token::GraphConnected => return self.parse_graph_connected_condition(),
            Token::GraphTraverse => return self.parse_graph_traverse_condition(),
            _ => {}
        }

        // Check for JSON path (starts with $)
        if self.current() == Token::Dollar {
            return self.parse_json_path_condition();
        }

        // Standard comparison
        let field = self.parse_column_expr()?;
        let operator = self.parse_comparison_operator()?;
        let value = self.parse_value()?;

        Ok(Condition::Comparison {
            field,
            operator,
            value,
        })
    }

    fn parse_vector_similar_condition(&mut self) -> Result<Condition> {
        self.advance(); // Skip VECTOR_SIMILAR
        self.expect(Token::LParen)?;

        let field = self.parse_column_expr()?;
        self.expect(Token::Comma)?;

        // Parse query parameter (? or specific param)
        let query_param = match self.current() {
            Token::Param => {
                self.advance();
                0 // First positional parameter
            }
            _ => self.count("? or the number of a parameter")? as usize,
        };

        self.expect(Token::Comma)?;

        // Parse threshold
        let threshold = self.number("a similarity threshold")?;

        self.expect(Token::RParen)?;

        Ok(Condition::VectorSimilar {
            field,
            query_param,
            threshold,
        })
    }

    fn parse_vector_distance_condition(&mut self) -> Result<Condition> {
        self.advance(); // Skip VECTOR_DISTANCE
        self.expect(Token::LParen)?;

        let field = self.parse_column_expr()?;
        self.expect(Token::Comma)?;

        self.expect(Token::Param)?;
        let query_param = 0;
        self.expect(Token::RParen)?;

        // Parse comparison
        match self.advance() {
            Token::Lt | Token::Lte => {}
            other => return Err(bad_token("< or <= after VECTOR_DISTANCE", &other)),
        }
        let max_distance = self.number("a distance")?;

        Ok(Condition::VectorDistance {
            field,
            query_param,
            max_distance,
        })
    }

    fn parse_graph_connected_condition(&mut self) -> Result<Condition> {
        self.advance(); // Skip GRAPH_CONNECTED
        self.expect(Token::LParen)?;

        let start = self.parse_column_expr()?;
        self.expect(Token::Comma)?;

        let edge_type = self.text("an edge type")?;

        self.expect(Token::Comma)?;

        let end = self.parse_column_expr()?;
        self.expect(Token::RParen)?;

        Ok(Condition::GraphConnected {
            start,
            edge_type,
            end,
        })
    }

    fn parse_graph_traverse_condition(&mut self) -> Result<Condition> {
        self.advance(); // Skip GRAPH_TRAVERSE
        self.expect(Token::LParen)?;

        let start = self.parse_column_expr()?;
        self.expect(Token::Comma)?;

        // Parse edge types (comma-separated strings or array)
        let mut edge_types = vec![self.text("an edge type")?];
        self.expect(Token::Comma)?;
        while let Token::StringLit(edge_type) = self.current() {
            self.advance();
            edge_types.push(edge_type);
            self.expect(Token::Comma)?;
        }

        let depth = self.count("a depth")?;

        self.expect(Token::RParen)?;

        Ok(Condition::GraphTraverse {
            start,
            edge_types,
            depth,
        })
    }

    fn parse_json_path_condition(&mut self) -> Result<Condition> {
        self.advance(); // Skip $

        // Parse the path
        let mut path = String::from("$");

        // Parse path segments
        while self.current() == Token::Dot || self.current() == Token::LBracket {
            if self.current() == Token::Dot {
                self.advance();
                path.push_str(&format!(".{}", self.name("a name after the dot")?));
            } else if self.current() == Token::LBracket {
                self.advance();
                match self.advance() {
                    Token::IntegerLit(i) => path.push_str(&format!("[{i}]")),
                    Token::StringLit(s) => {
                        path.push_str(&format!("['{}']", s.replace('\'', "''")));
                    }
                    other => return Err(bad_token("a name or a number in []", &other)),
                }
                self.expect(Token::RBracket)?;
            }
        }

        let operator = self.parse_comparison_operator()?;
        let value = self.parse_value()?;

        Ok(Condition::JsonPath {
            path,
            operator,
            value,
        })
    }

    fn parse_comparison_operator(&mut self) -> Result<ComparisonOperator> {
        let op = match self.advance() {
            Token::Eq => ComparisonOperator::Eq,
            Token::Ne => ComparisonOperator::Ne,
            Token::Lt => ComparisonOperator::Lt,
            Token::Lte => ComparisonOperator::Lte,
            Token::Gt => ComparisonOperator::Gt,
            Token::Gte => ComparisonOperator::Gte,
            Token::Like => ComparisonOperator::Like,
            Token::In => ComparisonOperator::In,
            Token::Between => ComparisonOperator::Between,
            Token::Contains => ComparisonOperator::Contains,
            Token::Is => {
                if self.current() == Token::Not {
                    self.advance();
                    self.expect(Token::Null)?;
                    ComparisonOperator::IsNotNull
                } else {
                    self.expect(Token::Null)?;
                    ComparisonOperator::IsNull
                }
            }
            Token::Not => {
                self.expect(Token::In)?;
                ComparisonOperator::NotIn
            }
            t => return Err(anyhow!("Expected comparison operator, got {:?}", t)),
        };
        Ok(op)
    }

    fn parse_value(&mut self) -> Result<Value> {
        match self.advance() {
            Token::StringLit(s) => Ok(Value::String(s)),
            Token::NumberLit(n) => Ok(Value::Number(n)),
            Token::IntegerLit(i) => Ok(Value::Integer(i)),
            Token::Null => Ok(Value::Null),
            Token::Param => Ok(Value::Param(0)),
            Token::LParen => {
                // Parse array of values
                let mut values = vec![];
                loop {
                    values.push(self.parse_nested(Self::parse_value)?);
                    if self.current() != Token::Comma {
                        break;
                    }
                    self.advance();
                }
                self.expect(Token::RParen)?;
                Ok(Value::Array(values))
            }
            Token::Identifier(s) => {
                if s.eq_ignore_ascii_case("true") {
                    Ok(Value::Boolean(true))
                } else if s.eq_ignore_ascii_case("false") {
                    Ok(Value::Boolean(false))
                } else {
                    Ok(Value::Name(s))
                }
            }
            t => Err(anyhow!("Expected value, got {:?}", t)),
        }
    }

    fn parse_order_by(&mut self) -> Result<OrderByClause> {
        let mut columns = vec![];

        loop {
            let col = self.parse_column_expr()?;
            let order = if self.current() == Token::Desc {
                self.advance();
                SortOrder::Desc
            } else {
                if self.current() == Token::Asc {
                    self.advance();
                }
                SortOrder::Asc
            };
            columns.push((col, order));

            if self.current() != Token::Comma {
                break;
            }
            self.advance();
        }

        Ok(OrderByClause { columns })
    }

    fn parse_fusion_strategy(&mut self) -> Result<FusionStrategy> {
        match self.current() {
            Token::Rrf => {
                self.advance();
                let k = if self.current() == Token::LParen {
                    self.advance();
                    let k = self.count("a number in RRF()")?;
                    self.expect(Token::RParen)?;
                    k
                } else {
                    60
                };
                Ok(FusionStrategy::ReciprocalRankFusion { k })
            }
            Token::Intersection => {
                self.advance();
                Ok(FusionStrategy::Intersection)
            }
            Token::Union => {
                self.advance();
                Ok(FusionStrategy::Union)
            }
            Token::Ranked => {
                self.advance();
                Ok(FusionStrategy::RankedFusion {
                    weights: HashMap::new(),
                    normalize: true,
                })
            }
            Token::Identifier(name) => {
                self.advance();
                Ok(FusionStrategy::Custom(name))
            }
            other => Err(bad_token("a fusion strategy", &other)),
        }
    }

    fn parse_multimodal(&mut self) -> Result<MultiModalStatement> {
        self.expect(Token::MultiModal)?;
        self.expect(Token::LBrace)?;

        let mut components = HashMap::new();

        loop {
            // Parse model: query pairs
            let model = match self.current() {
                Token::Vector => {
                    self.advance();
                    DataModel::Vector
                }
                Token::Document => {
                    self.advance();
                    DataModel::Document
                }
                Token::Graph => {
                    self.advance();
                    DataModel::Graph
                }
                Token::Logs | Token::Metrics => {
                    self.advance();
                    DataModel::Observability
                }
                _ => break,
            };

            self.expect(Token::Colon)?;

            // Collect query string until comma or closing brace
            let mut query_tokens = vec![];
            let mut depth = 0;
            while !self.is_at_end() {
                match self.current() {
                    Token::Comma if depth == 0 => break,
                    Token::RBrace if depth == 0 => break,
                    Token::LParen | Token::LBrace | Token::LBracket => {
                        depth += 1;
                        query_tokens.push(self.advance());
                    }
                    Token::RParen | Token::RBrace | Token::RBracket => {
                        depth -= 1;
                        query_tokens.push(self.advance());
                    }
                    _ => query_tokens.push(self.advance()),
                }
            }

            components.insert(model, format!("{:?}", query_tokens));

            if self.current() == Token::Comma {
                self.advance();
            } else {
                break;
            }
        }

        self.expect(Token::RBrace)?;

        // Parse FUSION
        let fusion = if self.current() == Token::Fusion {
            self.advance();
            self.parse_fusion_strategy()?
        } else {
            FusionStrategy::Intersection
        };

        // Parse optional LIMIT
        let limit = if self.current() == Token::Limit {
            self.advance();
            Some(self.count("a number of rows after LIMIT")?)
        } else {
            None
        };

        Ok(MultiModalStatement {
            components,
            fusion,
            post_filters: vec![],
            limit,
        })
    }

    fn string_to_model(&self, s: &str) -> Result<DataModel> {
        match s.to_lowercase().as_str() {
            "vectors" | "vector" | "v" => Ok(DataModel::Vector),
            "documents" | "document" | "docs" | "doc" | "d" => Ok(DataModel::Document),
            "graph" | "graphs" | "g" => Ok(DataModel::Graph),
            "logs" | "metrics" | "traces" | "observability" | "o" => Ok(DataModel::Observability),
            _ => Err(anyhow!("Unknown data model: {}", s)),
        }
    }

    /// Convert UQL statement to MultiModelQuery
    fn convert_to_multi_model_query(&self, stmt: UQLStatement) -> Result<MultiModelQuery> {
        match stmt {
            UQLStatement::Select(select) => self.convert_select_to_query(select),
            UQLStatement::MultiModal(mm) => self.convert_multimodal_to_query(mm),
            UQLStatement::Explain(inner) => self.convert_to_multi_model_query(*inner),
        }
    }

    fn convert_select_to_query(&self, select: SelectStatement) -> Result<MultiModelQuery> {
        let mut query = MultiModelQuery::new();

        // Convert primary data source to component
        let primary_component =
            self.data_source_to_component(&select.from, &select.where_clause)?;
        query.components.push(primary_component);

        // Convert joins to additional components
        for join in &select.joins {
            let join_component = self.join_to_component(join)?;
            query.components.push(join_component);
        }

        // Set fusion strategy
        // TD-007: unwrap_or with safe default - Intersection is sensible default for multi-model queries
        query.fusion_strategy = select.fusion.unwrap_or(FusionStrategy::Intersection);

        // Set limit
        query.limit = select.limit;
        query.offset = select.offset;

        query
            .validate()
            .map_err(|reason| anyhow!("Invalid SELECT multi-model query: {}", reason))?;
        Ok(query)
    }

    fn convert_multimodal_to_query(&self, mm: MultiModalStatement) -> Result<MultiModelQuery> {
        let mut query = MultiModelQuery::new();
        query.fusion_strategy = mm.fusion;
        query.limit = mm.limit;

        for (model, component_query) in mm.components {
            query
                .components
                .push(self.multimodal_component_to_query_component(
                    model,
                    component_query,
                    query.limit.unwrap_or(10),
                )?);
        }

        query
            .validate()
            .map_err(|reason| anyhow!("Invalid MULTIMODAL query: {}", reason))?;
        Ok(query)
    }

    fn multimodal_component_to_query_component(
        &self,
        model: DataModel,
        component_query: String,
        limit: u32,
    ) -> Result<QueryComponent> {
        let limit = limit.max(1);
        let target =
            Self::extract_component_collection(&component_query).unwrap_or_else(|| match model {
                DataModel::Vector => "vectors".to_string(),
                DataModel::Document => "documents".to_string(),
                DataModel::Graph => "graph".to_string(),
                DataModel::Observability => "observability".to_string(),
                DataModel::Relational => "relational".to_string(),
                DataModel::TimeSeries => "timeseries".to_string(),
                DataModel::Event => "events".to_string(),
            });

        let operation = match model {
            DataModel::Vector => ModelOperation::VectorSearch(VectorSearchExpr {
                collection: target,
                vector_column: None,
                query_vector: vec![0.0],
                top_k: limit,
                threshold: None,
                metric: DistanceMetric::Cosine,
                filter: None,
                params: VectorSearchParams::default(),
            }),
            DataModel::Document => ModelOperation::DocumentQuery(DocumentQueryExpr {
                collection: target,
                path_filters: Vec::new(),
                text_search: None,
                projection: Vec::new(),
                sort: None,
                limit: Some(limit),
            }),
            DataModel::Graph => ModelOperation::GraphTraversal(GraphTraversalExpr {
                graph_name: target,
                start_nodes: StartNodeSpec::Ids(vec!["?".to_string()]),
                edge_types: Vec::new(),
                direction: TraversalDirection::Outgoing,
                max_depth: 1,
                min_depth: 0,
                node_filters: Vec::new(),
                edge_filters: Vec::new(),
                return_paths: false,
            }),
            DataModel::Observability => ModelOperation::LogQuery(LogQueryExpr {
                namespace: target,
                start_time_ns: 0,
                end_time_ns: i64::MAX,
                query: None,
                severities: Vec::new(),
                services: Vec::new(),
                limit,
            }),
            DataModel::Relational | DataModel::TimeSeries | DataModel::Event => {
                return Err(anyhow!(
                    "MULTIMODAL component for data model {:?} is not supported by UQL lowering",
                    model
                ));
            }
        };

        Ok(QueryComponent {
            model,
            operation,
            filters: Vec::new(),
            dependencies: Vec::new(),
        })
    }

    fn extract_component_collection(component_query: &str) -> Option<String> {
        component_query
            .split(|ch: char| ch.is_whitespace() || matches!(ch, ',' | ';' | ')' | '('))
            .collect::<Vec<_>>()
            .windows(2)
            .find(|window| window[0].eq_ignore_ascii_case("FROM"))
            .and_then(|window| {
                let collection = window[1].trim_matches(|ch| ch == '"' || ch == '\'');
                (!collection.is_empty()).then(|| collection.to_string())
            })
    }

    fn data_source_to_component(
        &self,
        source: &DataSource,
        where_clause: &Option<WhereClause>,
    ) -> Result<QueryComponent> {
        let operation = match source.model {
            DataModel::Vector => {
                // Extract vector search from WHERE clause if present
                let (query_vector, threshold) = if let Some(wc) = where_clause {
                    self.extract_vector_search_params(wc)?
                } else {
                    (vec![0.0; 384], 0.8)
                };

                ModelOperation::VectorSearch(VectorSearchExpr {
                    collection: source.collection.clone(),
                    vector_column: None,
                    query_vector,
                    top_k: 100,
                    threshold: Some(threshold),
                    metric: DistanceMetric::Cosine,
                    filter: None,
                    params: VectorSearchParams::default(),
                })
            }
            DataModel::Document => {
                let path_filters = if let Some(wc) = where_clause {
                    self.extract_path_filters(wc)?
                } else {
                    vec![]
                };

                ModelOperation::DocumentQuery(DocumentQueryExpr {
                    collection: source.collection.clone(),
                    path_filters,
                    text_search: None,
                    projection: vec![],
                    sort: None,
                    limit: Some(100),
                })
            }
            DataModel::Graph => ModelOperation::GraphTraversal(GraphTraversalExpr {
                graph_name: source.collection.clone(),
                start_nodes: StartNodeSpec::Ids(vec![]),
                edge_types: vec![],
                direction: TraversalDirection::Outgoing,
                max_depth: 2,
                min_depth: 1,
                node_filters: vec![],
                edge_filters: vec![],
                return_paths: false,
            }),
            DataModel::Observability
            | DataModel::TimeSeries
            | DataModel::Relational
            | DataModel::Event => ModelOperation::LogQuery(LogQueryExpr {
                namespace: source.collection.clone(),
                start_time_ns: 0,
                end_time_ns: i64::MAX,
                query: None,
                severities: vec![],
                services: vec![],
                limit: 100,
            }),
        };

        Ok(QueryComponent {
            model: source.model,
            operation,
            filters: vec![],
            dependencies: vec![],
        })
    }

    fn join_to_component(&self, join: &JoinClause) -> Result<QueryComponent> {
        self.data_source_to_component(&join.source, &None)
    }

    fn extract_vector_search_params(&self, _wc: &WhereClause) -> Result<(Vec<f32>, f32)> {
        // Placeholder - would extract from VECTOR_SIMILAR conditions
        Ok((vec![0.0; 384], 0.8))
    }

    fn extract_path_filters(&self, wc: &WhereClause) -> Result<Vec<PathFilter>> {
        let mut filters = vec![];

        for condition in &wc.conditions {
            if let Condition::JsonPath {
                path,
                operator,
                value,
            } = condition
            {
                filters.push(PathFilter {
                    path: path.clone(),
                    operator: self.convert_operator(operator),
                    value: self.convert_value(value),
                });
            }
        }

        Ok(filters)
    }

    fn convert_operator(&self, op: &ComparisonOperator) -> FilterOperator {
        match op {
            ComparisonOperator::Eq => FilterOperator::Eq,
            ComparisonOperator::Ne => FilterOperator::Ne,
            ComparisonOperator::Lt => FilterOperator::Lt,
            ComparisonOperator::Lte => FilterOperator::Lte,
            ComparisonOperator::Gt => FilterOperator::Gt,
            ComparisonOperator::Gte => FilterOperator::Gte,
            ComparisonOperator::In => FilterOperator::In,
            ComparisonOperator::NotIn => FilterOperator::NotIn,
            ComparisonOperator::Contains => FilterOperator::Contains,
            ComparisonOperator::Like => FilterOperator::Contains,
            _ => FilterOperator::Eq,
        }
    }

    fn convert_value(&self, value: &Value) -> FilterValue {
        match value {
            Value::String(s) => FilterValue::String(s.clone()),
            Value::Number(n) => FilterValue::Number(*n),
            Value::Integer(i) => FilterValue::Number(*i as f64),
            Value::Boolean(b) => FilterValue::Bool(*b),
            Value::Null => FilterValue::Null,
            Value::Array(arr) => {
                FilterValue::Array(arr.iter().map(|v| self.convert_value(v)).collect())
            }
            Value::Param(_) => FilterValue::Null, // Placeholder
            Value::Name(name) => FilterValue::String(name.clone()),
        }
    }
}

impl Default for UQLParser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursion_refusal_releases_the_parser_budget() {
        let mut parser = UQLParser::new();
        parser.recursion = MAX_UQL_RECURSION - 1;
        assert!(
            parser
                .parse("EXPLAIN EXPLAIN SELECT * FROM vectors.products")
                .unwrap_err()
                .is::<UqlResourceLimit>()
        );
        assert!(
            parser
                .parse("EXPLAIN SELECT * FROM vectors.products")
                .is_ok()
        );
    }

    #[test]
    fn test_tokenize_simple_select() -> Result<()> {
        let parser = UQLParser::new();
        let tokens = parser.tokenize("SELECT * FROM vectors.products")?;

        assert!(matches!(tokens[0], Token::Select));
        assert!(matches!(tokens[1], Token::Star));
        assert!(matches!(tokens[2], Token::From));
        assert!(matches!(tokens[3], Token::Vector));
        Ok(())
    }

    #[test]
    fn test_parse_simple_select() -> Result<()> {
        let mut parser = UQLParser::new();
        let result = parser.parse("SELECT * FROM vectors.products LIMIT 10")?;

        if let UQLStatement::Select(select) = result {
            assert_eq!(select.columns, vec!["*"]);
            assert_eq!(select.from.collection, "products");
            assert_eq!(select.limit, Some(10));
        } else {
            return Err(anyhow!("Expected SELECT statement"));
        }
        Ok(())
    }

    #[test]
    fn test_parse_where_clause() -> Result<()> {
        let mut parser = UQLParser::new();
        let result =
            parser.parse("SELECT * FROM docs.products WHERE $.category = 'electronics'")?;

        if let UQLStatement::Select(select) = result {
            assert!(select.where_clause.is_some());
        } else {
            return Err(anyhow!("Expected SELECT statement"));
        }
        Ok(())
    }

    #[test]
    fn test_parse_vector_similar() -> Result<()> {
        let mut parser = UQLParser::new();
        let result = parser
            .parse("SELECT * FROM vectors.products WHERE VECTOR_SIMILAR(embedding, ?, 0.8)")?;

        if let UQLStatement::Select(select) = result {
            let wc = select
                .where_clause
                .ok_or_else(|| anyhow!("Expected where clause"))?;
            assert!(!wc.conditions.is_empty());
            if let Condition::VectorSimilar { threshold, .. } = &wc.conditions[0] {
                assert_eq!(*threshold, 0.8);
            }
        } else {
            return Err(anyhow!("Expected SELECT statement"));
        }
        Ok(())
    }

    #[test]
    fn test_parse_join() -> Result<()> {
        let mut parser = UQLParser::new();
        let result = parser.parse(
            "SELECT v.*, d.title FROM vectors.items v \
             JOIN documents.metadata d ON v.id = d.item_id",
        )?;

        if let UQLStatement::Select(select) = result {
            assert_eq!(select.joins.len(), 1);
            assert_eq!(select.joins[0].source.collection, "metadata");
        } else {
            return Err(anyhow!("Expected SELECT statement"));
        }
        Ok(())
    }

    #[test]
    fn test_parse_fusion() -> Result<()> {
        let mut parser = UQLParser::new();
        let result = parser.parse("SELECT * FROM vectors.products FUSION RRF(60)")?;

        if let UQLStatement::Select(select) = result {
            if let Some(FusionStrategy::ReciprocalRankFusion { k }) = select.fusion {
                assert_eq!(k, 60);
            } else {
                return Err(anyhow!("Expected RRF fusion"));
            }
        } else {
            return Err(anyhow!("Expected SELECT statement"));
        }
        Ok(())
    }

    #[test]
    fn test_parse_explain() -> Result<()> {
        let mut parser = UQLParser::new();
        let result = parser.parse("EXPLAIN SELECT * FROM vectors.products")?;

        assert!(matches!(result, UQLStatement::Explain(_)));
        Ok(())
    }

    #[test]
    fn test_parse_order_by() -> Result<()> {
        let mut parser = UQLParser::new();
        let result =
            parser.parse("SELECT * FROM vectors.products ORDER BY score DESC, name ASC")?;

        if let UQLStatement::Select(select) = result {
            let order = select
                .order_by
                .ok_or_else(|| anyhow!("Expected order_by clause"))?;
            assert_eq!(order.columns.len(), 2);
            assert_eq!(order.columns[0].1, SortOrder::Desc);
            assert_eq!(order.columns[1].1, SortOrder::Asc);
        } else {
            return Err(anyhow!("Expected SELECT statement"));
        }
        Ok(())
    }

    #[test]
    fn test_convert_to_multi_model_query() -> Result<()> {
        let mut parser = UQLParser::new();
        let query = parser.parse_to_multi_model_query(
            "SELECT * FROM vectors.products WHERE VECTOR_SIMILAR(embedding, ?, 0.8) LIMIT 10",
        )?;

        assert_eq!(query.components.len(), 1);
        assert_eq!(query.limit, Some(10));
        Ok(())
    }

    #[test]
    fn test_parse_complex_query() -> Result<()> {
        let mut parser = UQLParser::new();
        let result = parser.parse(
            "SELECT v.id, v.score, d.title \
             FROM vectors.embeddings v \
             JOIN documents.metadata d ON v.id = d.embedding_id \
             WHERE VECTOR_SIMILAR(v.embedding, ?, 0.7) \
               AND $.status = 'active' \
             ORDER BY v.score DESC \
             LIMIT 50 \
             FUSION INTERSECTION",
        )?;

        if let UQLStatement::Select(select) = result {
            assert_eq!(select.joins.len(), 1);
            assert!(select.where_clause.is_some());
            assert_eq!(select.limit, Some(50));
            assert!(matches!(select.fusion, Some(FusionStrategy::Intersection)));
        } else {
            return Err(anyhow!("Expected SELECT statement"));
        }
        Ok(())
    }

    /// What the parser cannot read is an error; read as nothing, it changed the answer.
    #[test]
    fn nothing_of_a_condition_is_lost() -> Result<()> {
        let path = |condition: &str| -> Result<String> {
            let query = format!("SELECT * FROM document.n WHERE {condition}");
            let UQLStatement::Select(select) = UQLParser::new().parse(&query)? else {
                return Err(anyhow!("no SELECT"));
            };
            match select
                .where_clause
                .map(|clause| clause.conditions)
                .as_deref()
            {
                Some(
                    [
                        Condition::JsonPath { path, .. }
                        | Condition::Comparison { field: path, .. },
                    ],
                ) => Ok(path.clone()),
                other => Err(anyhow!("{other:?}")),
            }
        };
        for (condition, expected) in [
            ("$.path = 1", "$.path"),
            ("$.meta.order != 5", "$.meta.order"),
            ("$.price.limit < 5;", "$.price.limit"),
            ("$['kind'] != 'x'", "$['kind']"),
            ("$.a['b'][0] = 1", "$.a['b'][0]"),
            ("meta.path != 'x'", "meta.path"),
            ("n = 99999999999999999999", "n"),
        ] {
            assert_eq!(path(condition)?, expected, "{condition}");
        }
        for condition in [
            "$.5 = 1",
            "$[kind] = 1",
            "a.5 = 1",
            "n >= 1.2.3",
            "n = 1 LIMIT 4294967297",
            "n = 1 LIMIT -1",
            "n = 1; WHERE n = 5",
            "t = 'open",
            "n = 1 FUSION",
            "n = 1 FUSION 5",
            "n = 1 FUSION RRF(x)",
            "GRAPH_CONNECTED(n, 5, m)",
            "GRAPH_TRAVERSE(n, 'KNOWS', x)",
            "GRAPH_TRAVERSE(n, 99, 4)",
            "VECTOR_SIMILAR(e, x, 0.8)",
            "VECTOR_SIMILAR(e, ?, x)",
            "VECTOR_DISTANCE(e, ?)",
            "VECTOR_DISTANCE(e, ?) < x",
            "t != 'C:\\'",
        ] {
            assert!(path(condition).is_err(), "{condition}");
        }
        for query in [
            "SELECT * FROM document.n LIMIT 5; SELECT 1",
            "SELECT a AS 5 FROM document.n",
            "SELECT 5 FROM document.n",
            "SELECT a. FROM document.n",
            "SELECT * FROM document.n AS 5",
            "SELECT * FROM document.n JOIN graph.g ON GRAPH_CONNECTED(a, 'KNOWS', x)",
            "MULTIMODAL { DOCUMENT: SELECT } LIMIT x",
        ] {
            assert!(UQLParser::new().parse(query).is_err(), "{query}");
        }
        Ok(())
    }

    #[test]
    fn tokenize_covers_comments_literals_keywords_and_error_paths() -> Result<()> {
        let parser = UQLParser::new();
        let tokens = parser.tokenize(
            "-- comment\n\
             SELECT name != 'x', -3.5, 42 FROM docs.items \
             WHERE a <= 1 AND b >= 2 OR c <> 3 AND $.path[0] CONTAINS \"z\";",
        )?;

        assert!(tokens.iter().any(|token| matches!(token, Token::Ne)));
        assert!(tokens.iter().any(|token| matches!(token, Token::Lte)));
        assert!(tokens.iter().any(|token| matches!(token, Token::Gte)));
        assert!(
            tokens.iter().any(
                |token| matches!(token, Token::NumberLit(n) if (*n - -3.5).abs() < f64::EPSILON)
            )
        );
        assert!(
            tokens
                .iter()
                .any(|token| matches!(token, Token::IntegerLit(42)))
        );
        assert!(
            tokens
                .iter()
                .any(|token| matches!(token, Token::StringLit(s) if s == "z"))
        );
        assert!(tokens.iter().any(|token| matches!(token, Token::Dollar)));
        assert!(tokens.iter().any(|token| matches!(token, Token::Semicolon)));

        let keyword_tokens = parser.tokenize(
            "LEFT RIGHT FULL CROSS AS MULTIMODAL VECTOR DOCUMENT GRAPH LOGS METRICS \
             EXPLAIN SIMILAR DISTANCE CONNECTED TRAVERSE PATH JSON_PATH EXISTS \
             RRF INTERSECTION UNION RANKED LIKE IN BETWEEN IS NULL",
        )?;
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::Left))
        );
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::Right))
        );
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::Full))
        );
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::Cross))
        );
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::MultiModal))
        );
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::GraphPath))
        );
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::JsonPath))
        );
        assert!(
            keyword_tokens
                .iter()
                .any(|token| matches!(token, Token::Ranked))
        );

        let err = parser.tokenize("SELECT @ FROM vectors.items").unwrap_err();
        assert!(err.to_string().contains("Unexpected character"));
        Ok(())
    }

    #[test]
    fn parse_join_alias_offset_and_fusion_variants() -> Result<()> {
        for (join_sql, expected) in [
            (
                "INNER JOIN documents.meta d ON v.id = d.id",
                JoinType::Inner,
            ),
            ("LEFT JOIN documents.meta d ON v.id = d.id", JoinType::Left),
            (
                "RIGHT JOIN documents.meta d ON v.id = d.id",
                JoinType::Right,
            ),
            ("FULL JOIN documents.meta d ON v.id = d.id", JoinType::Full),
            (
                "CROSS JOIN documents.meta d ON v.id = d.id",
                JoinType::Cross,
            ),
            ("JOIN documents.meta d ON v.id = d.id", JoinType::Inner),
        ] {
            let mut parser = UQLParser::new();
            let parsed = parser.parse(&format!(
                "SELECT v.id AS id FROM vectors.items AS v {} OFFSET 7 FUSION UNION",
                join_sql
            ))?;
            let UQLStatement::Select(select) = parsed else {
                return Err(anyhow!("Expected SELECT statement"));
            };
            assert_eq!(select.columns, vec!["v.id AS id"]);
            assert_eq!(select.from.alias.as_deref(), Some("v"));
            assert_eq!(select.offset, Some(7));
            assert_eq!(select.joins[0].join_type, expected);
            assert!(matches!(select.fusion, Some(FusionStrategy::Union)));
            assert!(matches!(
                select.joins[0].condition,
                JoinCondition::On { .. }
            ));
        }

        for (fusion_sql, expected) in [
            ("FUSION RRF", FusionStrategy::ReciprocalRankFusion { k: 60 }),
            ("FUSION INTERSECTION", FusionStrategy::Intersection),
            ("FUSION UNION", FusionStrategy::Union),
            (
                "FUSION RANKED",
                FusionStrategy::RankedFusion {
                    weights: HashMap::new(),
                    normalize: true,
                },
            ),
            (
                "FUSION custom_blend",
                FusionStrategy::Custom("custom_blend".to_string()),
            ),
        ] {
            let mut parser = UQLParser::new();
            let parsed = parser.parse(&format!("SELECT * FROM vectors.items {}", fusion_sql))?;
            let UQLStatement::Select(select) = parsed else {
                return Err(anyhow!("Expected SELECT statement"));
            };
            assert_eq!(
                format!("{:?}", select.fusion.unwrap()),
                format!("{:?}", expected)
            );
        }
        Ok(())
    }

    #[test]
    fn parse_condition_variants_and_value_shapes() -> Result<()> {
        let condition_cases = [
            (
                "SELECT * FROM vectors.items WHERE VECTOR_DISTANCE(embedding, ?) <= 0.42",
                "vector_distance",
            ),
            (
                "SELECT * FROM graph.items WHERE GRAPH_CONNECTED(src, 'RELATED_TO', dst)",
                "graph_connected",
            ),
            (
                "SELECT * FROM graph.items WHERE GRAPH_TRAVERSE(src, 'KNOWS', 'LIKES', 4)",
                "graph_traverse",
            ),
            (
                "SELECT * FROM docs.items WHERE $.items[0] IN ('a', 1, true, null)",
                "json_path",
            ),
            (
                "SELECT * FROM docs.items WHERE NOT (status <> 'deleted' OR flag = false)",
                "nested_not",
            ),
            (
                "SELECT * FROM docs.items WHERE EXISTS (SELECT * FROM docs.child WHERE child_id = ?)",
                "exists",
            ),
        ];

        for (sql, expected) in condition_cases {
            let mut parser = UQLParser::new();
            let parsed = parser.parse(sql)?;
            let UQLStatement::Select(select) = parsed else {
                return Err(anyhow!("Expected SELECT statement"));
            };
            let condition = &select
                .where_clause
                .ok_or_else(|| anyhow!("Expected where clause"))?
                .conditions[0];
            match (expected, condition) {
                (
                    "vector_distance",
                    Condition::VectorDistance {
                        max_distance,
                        query_param,
                        ..
                    },
                ) => {
                    assert_eq!(*query_param, 0);
                    assert_eq!(*max_distance, 0.42);
                }
                ("graph_connected", Condition::GraphConnected { edge_type, .. }) => {
                    assert_eq!(edge_type, "RELATED_TO");
                }
                (
                    "graph_traverse",
                    Condition::GraphTraverse {
                        edge_types, depth, ..
                    },
                ) => {
                    assert_eq!(edge_types, &["KNOWS", "LIKES"]);
                    assert_eq!(*depth, 4);
                }
                ("json_path", Condition::JsonPath { path, value, .. }) => {
                    assert_eq!(path, "$.items[0]");
                    assert!(matches!(value, Value::Array(values) if values.len() == 4));
                }
                ("nested_not", Condition::Not(inner)) => {
                    assert!(matches!(inner.as_ref(), Condition::Nested { .. }));
                }
                ("exists", Condition::Exists(subquery)) => {
                    assert_eq!(subquery.from.collection, "child");
                }
                other => return Err(anyhow!("Unexpected condition shape: {:?}", other)),
            }
        }

        for (operator_sql, expected) in [
            ("field = 'x'", ComparisonOperator::Eq),
            ("field != 'x'", ComparisonOperator::Ne),
            ("field < 1", ComparisonOperator::Lt),
            ("field <= 1", ComparisonOperator::Lte),
            ("field > 1", ComparisonOperator::Gt),
            ("field >= 1", ComparisonOperator::Gte),
            ("field LIKE 'x%'", ComparisonOperator::Like),
            ("field IN ('x')", ComparisonOperator::In),
            ("field NOT IN ('x')", ComparisonOperator::NotIn),
            ("field BETWEEN 1", ComparisonOperator::Between),
            ("field CONTAINS 'x'", ComparisonOperator::Contains),
        ] {
            let mut parser = UQLParser::new();
            let parsed =
                parser.parse(&format!("SELECT * FROM docs.items WHERE {}", operator_sql))?;
            let UQLStatement::Select(select) = parsed else {
                return Err(anyhow!("Expected SELECT statement"));
            };
            let condition = &select.where_clause.unwrap().conditions[0];
            let Condition::Comparison { operator, .. } = condition else {
                return Err(anyhow!("Expected comparison"));
            };
            assert_eq!(*operator, expected);
        }
        Ok(())
    }

    #[test]
    fn parse_multimodal_and_lowering_cover_component_models() -> Result<()> {
        let mut parser = UQLParser::new();
        let parsed = parser.parse(
            "MULTIMODAL { \
             VECTOR: SELECT * FROM embeddings, \
             DOCUMENT: SELECT * FROM docs, \
             GRAPH: TRAVERSE FROM knowledge, \
             LOGS: SELECT * FROM app_logs \
             } FUSION UNION LIMIT 5",
        )?;

        let UQLStatement::MultiModal(statement) = parsed else {
            return Err(anyhow!("Expected MULTIMODAL statement"));
        };
        assert_eq!(statement.components.len(), 4);
        assert!(matches!(statement.fusion, FusionStrategy::Union));
        assert_eq!(statement.limit, Some(5));
        assert!(statement.post_filters.is_empty());

        let query = parser.parse_to_multi_model_query(
            "MULTIMODAL { VECTOR: SELECT * FROM embeddings, DOCUMENT: SELECT * FROM docs } LIMIT 2",
        )?;
        assert_eq!(query.components.len(), 2);
        assert_eq!(query.limit, Some(2));
        assert!(
            query
                .components
                .iter()
                .any(|component| component.model == DataModel::Vector)
        );
        assert!(
            query
                .components
                .iter()
                .any(|component| component.model == DataModel::Document)
        );
        Ok(())
    }

    #[test]
    fn lower_select_covers_document_graph_and_observability_components() -> Result<()> {
        for (sql, expected_model) in [
            (
                "SELECT * FROM docs.products WHERE $.active = true LIMIT 3",
                DataModel::Document,
            ),
            ("SELECT * FROM graph.knowledge LIMIT 3", DataModel::Graph),
            (
                "SELECT * FROM logs.events LIMIT 3",
                DataModel::Observability,
            ),
        ] {
            let mut parser = UQLParser::new();
            let query = parser.parse_to_multi_model_query(sql)?;
            assert_eq!(query.components.len(), 1);
            assert_eq!(query.components[0].model, expected_model);
            assert_eq!(query.limit, Some(3));
        }
        Ok(())
    }

    #[test]
    fn a_quote_inside_a_text_is_doubled_or_escaped() -> Result<()> {
        for (written, meant) in [
            ("'it''s'", "it's"),
            ("'it\\'s'", "it's"),
            ("'a \"b\"'", "a \"b\""),
            ("\"a \"\"b\"\"\"", "a \"b\""),
            ("'C:\\\\dir\\n'", "C:\\dir\\n"),
            ("''", ""),
        ] {
            let tokens = UQLParser::new().tokenize(written)?;
            let expected = [Token::StringLit(meant.to_string()), Token::Eof];
            assert_eq!(tokens, expected, "{written}");
        }
        for path in [r"$['a''][''b']", r"$['a\'][\'b']"] {
            let query = format!("SELECT * FROM document.a WHERE {path} = 1");
            let read = format!("{:?}", UQLParser::new().parse(&query)?);
            assert!(read.contains("$['a''][''b']"), "one name: {read}");
        }
        Ok(())
    }

    /// `AND` binds closer than `OR`, wherever each stands.
    #[test]
    fn or_keeps_the_ands_beside_it_together() {
        for (text, expected) in [
            ("a = 1 AND b = 2", "a & b"),
            ("a = 1 OR b = 2", "a | b"),
            ("a = 1 OR b = 2 AND c = 3", "a | (b & c)"),
            ("a = 1 AND b = 2 OR c = 3", "(a & b) | c"),
            ("(a = 1 OR b = 2) AND c = 3", "(a | b) & c"),
        ] {
            let query = format!("SELECT * FROM document.notes WHERE {text}");
            let Ok(UQLStatement::Select(select)) = UQLParser::new().parse(&query) else {
                panic!("{query}: not a SELECT");
            };
            let read = select.where_clause.expect("a WHERE clause");
            assert_eq!(shape(&read.conditions, &read.logic), expected, "{text}");
        }
    }

    fn shape(conditions: &[Condition], logic: &LogicOperator) -> String {
        let sign = if *logic == LogicOperator::And {
            " & "
        } else {
            " | "
        };
        let parts = conditions.iter().map(|condition| match condition {
            Condition::Comparison { field, .. } => field.clone(),
            Condition::Nested { conditions, logic } => {
                format!("({})", shape(conditions, logic))
            }
            other => panic!("{other:?}"),
        });
        parts.collect::<Vec<_>>().join(sign)
    }

    #[test]
    fn document_is_a_column_and_a_source() {
        let read = |text: &str| match UQLParser::new().parse(text) {
            Ok(UQLStatement::Select(select)) => select,
            other => panic!("{text}: {other:?}"),
        };
        for source in ["document.notes", "Documents . notes", "docs.notes"] {
            let select = read(&format!("SELECT id, document FROM {source}"));
            assert_eq!(select.columns, ["id", "document"]);
            assert_eq!(select.from.model, DataModel::Document, "{source}");
            assert_eq!(select.from.collection, "notes");
        }
    }

    #[test]
    fn parser_error_paths_are_explicit() {
        let mut parser = UQLParser::new();
        assert!(parser.parse("DELETE FROM vectors.items").is_err());
        assert!(parser.parse("SELECT * vectors.items").is_err());
        assert!(parser.parse("SELECT * FROM vectors.").is_err());
        assert!(parser.parse("SELECT * FROM unknown.items").is_err());
        assert!(
            parser
                .parse("SELECT * FROM vectors.items LIMIT nope")
                .is_err()
        );
        assert!(
            parser
                .parse("SELECT * FROM vectors.items OFFSET nope")
                .is_err()
        );
        assert!(
            parser
                .parse("SELECT * FROM vectors.items WHERE field")
                .is_err()
        );
        assert!(
            parser
                .parse("SELECT * FROM vectors.items WHERE field = 'x' trailing")
                .is_err()
        );
        assert!(
            parser
                .parse("SELECT * FROM docs.items WHERE field IS NULL")
                .is_err()
        );
        assert!(
            parser
                .parse("SELECT * FROM docs.items WHERE field IS NOT NULL")
                .is_err()
        );
    }
}
