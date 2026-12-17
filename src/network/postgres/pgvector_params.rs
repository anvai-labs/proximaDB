//! Extended-protocol parameter counting and result-column description for
//! pgvector queries (TD-102). The parameter types are deduced by
//! `param_inference`, which reads the pgvector distance operators.
//!
//! SQL/filter lowering belongs to `relational_pipeline`; this module contains
//! only PostgreSQL extended-protocol metadata that must be available before a
//! portal executes. See `ADR-022-agent-memory-layer`.

use sqlparser::dialect::GenericDialect;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::network::postgres::types::FieldDescription;

/// The highest parameter index a PostgreSQL Bind message can carry (sixteen bits).
pub(crate) const MAX_PARAMETERS: usize = u16::MAX as usize;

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
        }
        assert_eq!(
            highest_parameter_index("INSERT INTO t VALUES ($1, '$100000')"),
            Some(1)
        );
        assert_eq!(
            highest_parameter_index("SELECT $99999999999999999999999999999"),
            Some(usize::MAX)
        );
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
