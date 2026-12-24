//! `LIKE` patterns, read once and matched against every row.

use proximadb_catalog::relational::{RelationalConstraintKind, RelationalConstraintViolation};

/// A `LIKE` pattern with its wildcards and escapes read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LikeMatcher(Shape);

/// What a pattern asks of a value. The first four need no walk over the
/// pattern for every row.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Shape {
    Exact(String),
    Prefix(String),
    Suffix(String),
    Contains(String),
    General(Vec<Token>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token {
    /// This character: written so, or escaped.
    Character(char),
    /// `_`
    AnyCharacter,
    /// `%`
    AnyText,
}

impl LikeMatcher {
    /// `pattern` with the escape character a `LIKE` without an `ESCAPE` has.
    pub fn new(pattern: &str) -> anyhow::Result<Self> {
        Self::with_escape(pattern, Some('\\'))
    }

    /// `pattern` with the character after an `escape` taken as itself; `None`
    /// (`ESCAPE ''`) reads every wildcard as one.
    pub fn with_escape(pattern: &str, escape: Option<char>) -> anyhow::Result<Self> {
        let mut tokens = Vec::with_capacity(pattern.len());
        let mut characters = pattern.chars();
        while let Some(character) = characters.next() {
            tokens.push(match character {
                _ if Some(character) == escape => {
                    Token::Character(characters.next().ok_or_else(|| {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::InvalidEscapeSequence,
                            "LIKE pattern must not end with escape character",
                        )
                    })?)
                }
                '%' => Token::AnyText,
                '_' => Token::AnyCharacter,
                _ => Token::Character(character),
            });
        }
        let literal = |tokens: &[Token]| -> Option<String> {
            tokens
                .iter()
                .map(|token| match token {
                    Token::Character(character) => Some(*character),
                    _ => None,
                })
                .collect()
        };
        let shape = match tokens.as_slice() {
            [Token::AnyText, middle @ .., Token::AnyText] => literal(middle).map(Shape::Contains),
            [Token::AnyText, rest @ ..] => literal(rest).map(Shape::Suffix),
            [rest @ .., Token::AnyText] => literal(rest).map(Shape::Prefix),
            all => literal(all).map(Shape::Exact),
        };
        Ok(Self(shape.unwrap_or(Shape::General(tokens))))
    }

    /// Whether `value` is `LIKE` the pattern.
    pub fn matches(&self, value: &str) -> bool {
        match &self.0 {
            Shape::Exact(text) => value == text,
            Shape::Prefix(text) => value.starts_with(text.as_str()),
            Shape::Suffix(text) => value.ends_with(text.as_str()),
            Shape::Contains(text) => value.contains(text.as_str()),
            Shape::General(tokens) => matches_tokens(value, tokens),
        }
    }
}

/// Every `%` first takes no text; on a mismatch the last one takes a character
/// more and the match goes on from there.
fn matches_tokens(value: &str, tokens: &[Token]) -> bool {
    let value: Vec<char> = value.chars().collect();
    let (mut at, mut token) = (0, 0);
    let mut last_any: Option<(usize, usize)> = None;
    while at < value.len() {
        match tokens.get(token) {
            Some(Token::AnyText) => {
                last_any = Some((token, at));
                token += 1;
            }
            Some(Token::AnyCharacter) => (at, token) = (at + 1, token + 1),
            Some(Token::Character(character)) if *character == value[at] => {
                (at, token) = (at + 1, token + 1);
            }
            _ => {
                let Some((any, taken)) = last_any else {
                    return false;
                };
                last_any = Some((any, taken + 1));
                (at, token) = (taken + 1, any + 1);
            }
        }
    }
    tokens[token..].iter().all(|token| *token == Token::AnyText)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every answer is PostgreSQL 19.0's.
    #[test]
    fn patterns_match_as_postgresql_matches_them() {
        for (value, pattern, expected) in [
            ("hello world", "hello world", true),
            ("hello world", "hello", false),
            ("hello world", "hello%", true),
            ("hello world", "%world", true),
            ("hello world", "%lo wo%", true),
            ("hello world", "%missing%", false),
            ("hello world", "he%ld", true),
            ("hello world", "ab%cd", false),
            ("abc", "a_c", true),
            ("abc", "a_d", false),
            ("abc", "a__", true),
            ("abc", "a___", false),
            ("hello world", "h_llo%world", true),
            ("abcabd", "%ab_", true),
            ("aab", "%a_b%", true),
            ("ab", "%a_b%", false),
            ("abc", "", false),
            ("", "", true),
            ("", "%", true),
            ("", "%%", true),
            ("", "_", false),
            ("abc", "%%", true),
            ("abc", "%%%", true),
            ("h\u{e9}llo", "h_llo", true),
            ("h\u{e9}llo", "h%o", true),
            ("100%", "100\\%", true),
            ("1000", "100\\%", false),
            ("a_b", "a\\_b", true),
            ("axb", "a\\_b", false),
            ("a\\b", "a\\\\b", true),
            ("abc", "a\\bc", true),
        ] {
            let matcher = LikeMatcher::new(pattern).expect(pattern);
            assert_eq!(
                matcher.matches(value),
                expected,
                "{value:?} LIKE {pattern:?}"
            );
        }
        for (value, pattern, escape, expected) in [
            ("a_b", "a!_b", Some('!'), true),
            ("axb", "a!_b", Some('!'), false),
            ("a\\xb", "a\\_b", Some('!'), true),
            ("a\\xb", "a\\_b", None, true),
            ("a_b", "a\\_b", None, false),
            ("%", "%%", Some('%'), true),
            ("x", "%%", Some('%'), false),
        ] {
            let matcher = LikeMatcher::with_escape(pattern, escape).expect(pattern);
            assert_eq!(
                matcher.matches(value),
                expected,
                "{value:?} LIKE {pattern:?} ESCAPE {escape:?}"
            );
        }
        assert!(LikeMatcher::new("a\\").is_err());
        assert!(LikeMatcher::with_escape("a\\", None).is_ok());
    }
}
