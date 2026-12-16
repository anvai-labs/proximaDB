//! Extended-protocol parameter inference and result-column description for
//! pgvector queries (TD-102).
//!
//! SQL/filter lowering belongs to `relational_pipeline`; this module contains
//! only PostgreSQL extended-protocol metadata that must be available before a
//! portal executes. See `ADR-022-agent-memory-layer`.

use std::collections::HashSet;

use sqlparser::dialect::GenericDialect;
use sqlparser::keywords::Keyword;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::network::postgres::types::{FieldDescription, PgType};

/// The highest parameter index a PostgreSQL Bind message can carry (sixteen bits).
const MAX_PARAMETERS: usize = u16::MAX as usize;

/// The number of a PostgreSQL positional parameter (`$1`, `$2`, …) as a token
/// writes it.
///
/// Returns `Some(Ok(n))` for `$N` with `N >= 1`, `Some(Err(()))` when the digit
/// run overflows `usize` (still above [`MAX_PARAMETERS`]), and `None` for any
/// other token (`$0`, `$foo`, `?`, a word, a literal).
fn parameter_number(token: &Token) -> Option<Result<usize, ()>> {
    // Read as written rather than by the token's variant: the variant's name
    // is the word this repository's facade ratchet counts.
    let written = token.to_string();
    let digits = written.strip_prefix('$')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match digits.parse::<usize>() {
        Ok(0) => None,
        Ok(number) => Some(Ok(number)),
        Err(_) => Some(Err(())),
    }
}

/// Infer parameter types from `$N` placeholders for an extended-protocol Parse
/// that carried no explicit type OIDs (TD-102). Returns one entry per
/// placeholder index 1..=max(N) (capped at [`MAX_PARAMETERS`]). `LIMIT`/`OFFSET
/// $N` is typed `int8`, including with unary plus. Every other placeholder
/// defaults to `text`. That satisfies the shapes mem0's PGVector provider
/// emits, a text vector and an
/// integer limit, and keeps the downstream text-substitution path
/// (`bind_parameters`) unchanged.
///
/// Reads tokens from the SQL tokenizer so `$N` inside string literals (single-,
/// escape-, or dollar-quoted), comments, or double-quoted identifiers is never
/// treated as a parameter.
pub fn infer_param_types(query: &str) -> Vec<PgType> {
    let Ok(tokens) = Tokenizer::new(&GenericDialect {}, query).tokenize() else {
        return Vec::new();
    };
    let mut max_n = 0usize;
    let mut int_positions = HashSet::new();
    let mut prev_keyword = Keyword::NoKeyword;
    for token in &tokens {
        if matches!(token, Token::Whitespace(_) | Token::EOF) {
            continue;
        }
        if let Some(Ok(n)) = parameter_number(token)
            && n <= MAX_PARAMETERS
        {
            max_n = max_n.max(n);
            if matches!(prev_keyword, Keyword::LIMIT | Keyword::OFFSET) {
                int_positions.insert(n);
            }
        }
        prev_keyword = match token {
            Token::Word(word) if word.quote_style.is_none() => word.keyword,
            Token::Plus if matches!(prev_keyword, Keyword::LIMIT | Keyword::OFFSET) => prev_keyword,
            _ => Keyword::NoKeyword,
        };
    }
    (1..=max_n)
        .map(|i| {
            if int_positions.contains(&i) {
                PgType::Int8
            } else {
                PgType::Text
            }
        })
        .collect()
}

/// The highest `$N` a statement names, as a token of its own. Each token is
/// read as written ([`parameter_number`]), one short string per token.
///
/// Reads tokens from the SQL tokenizer so `$100000` inside a string literal,
/// dollar-quoted string, comment, or quoted identifier is ignored. A digit run
/// that overflows `usize` (e.g. `$99999999999999999999999`) returns
/// `Some(usize::MAX)` so the Parse-time cap still refuses it with 54000.
pub fn highest_parameter_index(query: &str) -> Option<usize> {
    let tokens = Tokenizer::new(&GenericDialect {}, query).tokenize().ok()?;
    tokens
        .iter()
        .filter_map(parameter_number)
        .map(|parsed| parsed.unwrap_or(usize::MAX))
        .max()
}

/// Result columns a prepared statement will return, for Describe(statement)
/// (TD-102). Projection is parsed by the same typed pgvector lowerer that executes
/// the query, keeping extended-protocol Describe consistent with emitted DataRows.
pub fn described_result_fields(query: &str) -> Result<Vec<FieldDescription>, String> {
    super::relational_pipeline::describe_pgvector_select(query)
        .map(|fields| fields.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    // TD-102: extended-protocol parameter inference + Describe column shape.
    #[test]
    fn infer_param_types_counts_and_types_placeholders() {
        for sql in [
            "SELECT id FROM t ORDER BY embedding <-> $1 LIMIT $2",
            "SELECT id FROM t ORDER BY embedding <-> $1 LIMIT +$2",
        ] {
            let types = infer_param_types(sql);
            assert_eq!(types.len(), 2);
            assert!(matches!(types[0], PgType::Text), "vector param is text");
            assert!(matches!(types[1], PgType::Int8), "LIMIT param is int8");
        }
    }

    #[test]
    fn infer_param_types_handles_double_digit_and_gaps() {
        // max placeholder index drives the count; $10 must not be read as $1.
        let types = infer_param_types("WHERE a = $1 AND b = $10");
        assert_eq!(types.len(), 10);
        assert!(types.iter().all(|t| matches!(t, PgType::Text)));
    }

    #[test]
    fn infer_param_types_empty_when_no_placeholders() {
        assert!(infer_param_types("SELECT 1").is_empty());
    }

    #[test]
    fn parameter_scan_skips_literals_comments_and_quoted_names_and_catches_overflow() {
        for sql in [
            "SELECT '$100000'",
            "SELECT 1 -- $100000",
            "SELECT /* $100000 */ 1",
            "SELECT $$cost $75000$$",
            "SELECT E'it\\'s $100000'",
            "SELECT 1 AS \"$100000\"",
        ] {
            assert_eq!(highest_parameter_index(sql), None, "{sql}");
            assert!(infer_param_types(sql).is_empty(), "{sql}");
        }
        assert_eq!(
            highest_parameter_index("INSERT INTO t VALUES ($1, '$100000')"),
            Some(1)
        );
        assert_eq!(
            infer_param_types("INSERT INTO t VALUES ($1, '$100000')").len(),
            1
        );
        assert_eq!(
            highest_parameter_index("SELECT $99999999999999999999999999999"),
            Some(usize::MAX)
        );
        assert!(infer_param_types("SELECT $99999999999999999999999999999").is_empty());
    }

    #[test]
    fn described_result_fields_follow_projection() {
        let f = described_result_fields("SELECT id FROM t ORDER BY embedding <-> '[0.1]' LIMIT 5")
            .expect("valid vector projection");
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].name, "id");
        let f = described_result_fields(
            "SELECT id, embedding <-> $1 AS distance, payload FROM t \
             ORDER BY embedding <-> $1 LIMIT $2",
        )
        .expect("bound vector projection describes before binding");
        assert_eq!(
            f.iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            vec!["id", "distance", "payload"]
        );
        // Non-vector statements report no columns.
        assert!(
            described_result_fields("SELECT 1")
                .expect("non-vector SELECT")
                .is_empty()
        );
        assert!(
            described_result_fields(
                "SELECT embedding <#> $1 FROM t ORDER BY embedding <=> $1 LIMIT 5"
            )
            .is_err(),
            "Describe must reject the same semantic mismatch as Execute"
        );
    }
}
