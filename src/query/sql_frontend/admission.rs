//! Resource limits at the SQL text boundary, before building a recursive AST.

use sqlparser::ast::Statement;
use sqlparser::dialect::{Dialect, GenericDialect, PostgreSqlDialect};
use sqlparser::keywords::Keyword;
use sqlparser::parser::{Parser, ParserError};
use sqlparser::tokenizer::Token::Placeholder as ParameterToken;
use sqlparser::tokenizer::{Token, TokenWithSpan, Tokenizer, TokenizerError};

pub(crate) const MAX_SQL_BYTES: usize = 1024 * 1024;
const MAX_SQL_TOKENS: usize = 32 * 1024;
pub(crate) const MAX_SET_OPERANDS: usize = 256;
pub(crate) const MAX_OPERATORS: usize = 1024;
pub(crate) const MAX_PARENTHESIS_NESTING: usize = 256;
const MAX_RECURSIVE_CLAUSES: usize = 256;
pub(crate) const STATEMENT_TOO_COMPLEX: &str = "54001";

#[derive(Debug, thiserror::Error)]
pub(crate) enum SqlAdmissionError {
    #[error("SQL text exceeds the {MAX_SQL_BYTES}-byte limit")]
    Bytes,
    #[error(
        "SQL exceeds the resource budget ({MAX_SQL_TOKENS} tokens, {MAX_SET_OPERANDS} set operands, {MAX_OPERATORS} operators, {MAX_RECURSIVE_CLAUSES} recursive clause keywords, or {MAX_PARENTHESIS_NESTING} levels of grouping)"
    )]
    Shape,
    #[error("{0}")]
    ExecutionLimit(String),
    #[error("syntax error: invalid semicolon span")]
    InvalidSpan,
    #[error("syntax error: {0}")]
    Syntax(#[from] TokenizerError),
    #[error("SQL parsing failed: {0}")]
    Parse(#[from] ParserError),
}

impl SqlAdmissionError {
    pub(crate) fn sqlstate(&self) -> &'static str {
        match self {
            Self::Bytes
            | Self::Shape
            | Self::ExecutionLimit(_)
            | Self::Parse(ParserError::RecursionLimitExceeded) => STATEMENT_TOO_COMPLEX,
            Self::InvalidSpan | Self::Syntax(_) | Self::Parse(_) => "42601",
        }
    }
}

/// Use the same lexer as the SQL frontend. A byte check bounds tokenization
/// even for input composed entirely of comments, literals or whitespace.
/// The shape budget covers the entire submitted text, including compound
/// statements and simple-protocol batches, before any command can execute.
pub(crate) fn tokenize_admitted(sql: &str) -> Result<Vec<TokenWithSpan>, SqlAdmissionError> {
    // PgWire can route admitted text to a PostgreSQL-dialect planner. Check
    // its token costs too, without imposing its syntax on generic SQL.
    match tokenize_with_dialect(sql, &PostgreSqlDialect {}) {
        Ok(_) | Err(SqlAdmissionError::Syntax(_)) => {}
        Err(error) => return Err(error),
    }
    tokenize_with_dialect(sql, &GenericDialect)
}

fn tokenize_with_dialect(
    sql: &str,
    dialect: &dyn Dialect,
) -> Result<Vec<TokenWithSpan>, SqlAdmissionError> {
    check_sql_bytes(sql.len())?;
    let tokens = Tokenizer::new(dialect, sql).tokenize_with_location()?;
    let significant = tokens
        .iter()
        .filter(|t| !matches!(t.token, Token::Whitespace(_)));
    if significant.clone().take(MAX_SQL_TOKENS + 1).count() > MAX_SQL_TOKENS
        || ShapeSize::of(significant.map(|t| &t.token)).exceeds_bounds()
    {
        return Err(SqlAdmissionError::Shape);
    }
    Ok(tokens)
}

pub(crate) fn check_sql_bytes(len: usize) -> Result<(), SqlAdmissionError> {
    if len > MAX_SQL_BYTES {
        return Err(SqlAdmissionError::Bytes);
    }
    Ok(())
}

/// Apply admission using the parser's dialect and reuse the checked tokens.
pub(crate) fn parse_admitted(
    sql: &str,
    dialect: &dyn Dialect,
) -> Result<Vec<Statement>, SqlAdmissionError> {
    let tokens = tokenize_with_dialect(sql, dialect)?;
    Ok(Parser::new(dialect)
        .with_tokens_with_locations(tokens)
        .parse_statements()?)
}

/// Lexical costs for syntax that may grow the parser's tree spine or add
/// parse nesting. Count across the whole input so a large term cannot
/// disappear into an EXPLAIN, subquery, or SQL write.
pub(crate) struct ShapeSize {
    operands: usize,
    operators: usize,
    nesting: usize,
    clauses: usize,
}

impl ShapeSize {
    pub(crate) fn of<'a>(tokens: impl IntoIterator<Item = &'a Token>) -> Self {
        let mut size = ShapeSize {
            operands: 1,
            operators: 0,
            nesting: 0,
            clauses: 0,
        };
        let mut depth = 0usize;
        for token in tokens {
            match token {
                Token::LParen | Token::LBrace => {
                    depth += 1;
                    size.nesting = size.nesting.max(depth);
                }
                Token::LBracket => {
                    depth += 1;
                    size.nesting = size.nesting.max(depth);
                    size.operators += 1;
                }
                Token::RParen | Token::RBracket | Token::RBrace => depth = depth.saturating_sub(1),
                Token::Word(word) if word.quote_style.is_none() => match word.keyword {
                    Keyword::UNION | Keyword::INTERSECT | Keyword::EXCEPT | Keyword::MINUS => {
                        size.operands += 1;
                    }
                    Keyword::SELECT
                    | Keyword::CASE
                    | Keyword::JOIN
                    | Keyword::STRAIGHT_JOIN
                    | Keyword::EXPLAIN
                    | Keyword::PREPARE
                    | Keyword::BEGIN
                    | Keyword::IF
                    | Keyword::WHILE => size.clauses += 1,
                    Keyword::AND
                    | Keyword::OR
                    | Keyword::XOR
                    | Keyword::NOT
                    | Keyword::NOTNULL
                    | Keyword::IS
                    | Keyword::IN
                    | Keyword::BETWEEN
                    | Keyword::LIKE
                    | Keyword::ILIKE
                    | Keyword::SIMILAR
                    | Keyword::REGEXP
                    | Keyword::RLIKE
                    | Keyword::AT
                    | Keyword::COLLATE
                    | Keyword::OVERLAPS
                    | Keyword::DIV
                    | Keyword::MEMBER
                    | Keyword::OPERATOR => size.operators += 1,
                    _ => {}
                },
                Token::Word(_)
                | Token::Number(..)
                | ParameterToken(_)
                | Token::Comma
                | Token::SemiColon
                | Token::Whitespace(_)
                | Token::EOF => {}
                // A literal of any quoting is no operator; every other token is
                // a symbol, and an unknown one counts.
                other if is_literal_token(other) => {}
                _ => size.operators += 1,
            }
        }
        size
    }

    pub(crate) fn exceeds_bounds(&self) -> bool {
        self.operands > MAX_SET_OPERANDS
            || self.operators > MAX_OPERATORS
            || self.clauses > MAX_RECURSIVE_CLAUSES
            || self.nesting > MAX_PARENTHESIS_NESTING
    }
}

/// Whether `token` is a literal of any quoting (`'…'`, `E'…'`, `$$…$$`, …).
pub(crate) fn is_literal_token(token: &sqlparser::tokenizer::Token) -> bool {
    use sqlparser::tokenizer::Token;

    matches!(
        token,
        Token::SingleQuotedString(_)
            | Token::DoubleQuotedString(_)
            | Token::TripleSingleQuotedString(_)
            | Token::TripleDoubleQuotedString(_)
            | Token::DollarQuotedString(_)
            | Token::SingleQuotedByteStringLiteral(_)
            | Token::DoubleQuotedByteStringLiteral(_)
            | Token::TripleSingleQuotedByteStringLiteral(_)
            | Token::TripleDoubleQuotedByteStringLiteral(_)
            | Token::SingleQuotedRawStringLiteral(_)
            | Token::DoubleQuotedRawStringLiteral(_)
            | Token::TripleSingleQuotedRawStringLiteral(_)
            | Token::TripleDoubleQuotedRawStringLiteral(_)
            | Token::NationalStringLiteral(_)
            | Token::QuoteDelimitedStringLiteral(_)
            | Token::NationalQuoteDelimitedStringLiteral(_)
            | Token::EscapedStringLiteral(_)
            | Token::UnicodeStringLiteral(_)
            | Token::HexStringLiteral(_)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_counts_recursive_syntax_outside_literals_and_comments() {
        let sql = "SELECT $$ + UNION /* $$, E'JOIN (', ARRAY[1][2]                    FROM t WHERE a + 1 > 0 AND b IN (1, 2) /* JOIN UNION ((( */";
        let tokens = tokenize_admitted(sql).unwrap();
        let shape = ShapeSize::of(tokens.iter().map(|t| &t.token));
        assert_eq!(shape.operands, 1);
        assert_eq!(shape.operators, 6);
        assert_eq!(shape.clauses, 1);
        assert_eq!(shape.nesting, 1);
    }

    #[test]
    fn sql_byte_budget_counts_utf8_bytes() {
        let sql = format!("SELECT '{}'", "é".repeat((MAX_SQL_BYTES - 10) / 2));
        assert_eq!(sql.len(), MAX_SQL_BYTES - 1);
        assert!(tokenize_admitted(&sql).is_ok());
        assert!(matches!(
            tokenize_admitted(&format!("{sql}  ")),
            Err(SqlAdmissionError::Bytes)
        ));
    }
}
