//! The filter text of `DOCUMENT_QUERY` and of the embedded library.
//!
//! The text is read from left to right, so an operator or a keyword inside a
//! quoted value is part of that value. What the reader does not know is an
//! error: a clause that is guessed at answers with the wrong rows.
//!
//! The SQL tokenizer does not fit: a JSON path is no SQL. It refuses
//! `$._id`, unwraps `/*! */` and rewrites what stands in brackets.

use anyhow::Result;
use proximadb_runtime::InvalidQueryInput;

use crate::proto::proximadb_v1::{
    DocFilterCondition, DocFilterOperator, DocumentFilter, SqlValue, sql_value,
};
use crate::storage::document::query::filter::readable_path;

const QUOTES: [char; 2] = ['\'', '"'];

/// Longer spellings first: `>=` is not `>`. Of two spellings, the last is written.
const OPERATORS: [(&str, DocFilterOperator); 8] = [
    (">=", DocFilterOperator::Gte),
    ("<=", DocFilterOperator::Lte),
    ("<>", DocFilterOperator::Ne),
    ("!=", DocFilterOperator::Ne),
    ("==", DocFilterOperator::Eq),
    (">", DocFilterOperator::Gt),
    ("<", DocFilterOperator::Lt),
    ("=", DocFilterOperator::Eq),
];

/// Read comparisons `path operator value` joined with `AND`; `None` when the
/// text sets no condition.
///
/// The operators are `=`, `==`, `!=`, `<>`, `<`, `<=`, `>`, `>=` and
/// `CONTAINS`; `<` to `>=` compare numbers, and `CONTAINS` looks for a member of
/// a list. A value is a number, `true`, `false`, a word, or text in single
/// or double quotes, where a doubled quote stands for the quote itself. The
/// whole text `1=1` sets no condition either. Anything else is an error that
/// names the text from the clause on.
pub fn parse_document_filter(filter: &str) -> Result<Option<DocumentFilter>> {
    let filter = filter.trim();
    if filter.is_empty() || filter == "1=1" {
        return Ok(None);
    }
    let mut reader = Reader { rest: filter };
    let mut conditions = Vec::new();
    loop {
        let clause = reader.rest;
        let named = if clause.is_empty() { filter } else { clause };
        let condition = reader.condition().ok_or_else(|| unsupported(named))?;
        conditions.push(condition);
        reader.skip_blanks();
        if reader.rest.is_empty() {
            break;
        }
        if reader.keyword("OR") {
            return Err(refused(format!(
                "Unsupported filter clause '{clause}'; OR filters are not yet supported"
            )));
        }
        if !reader.keyword("AND") {
            return Err(unsupported(clause));
        }
        reader.skip_blanks();
    }
    Ok(Some(DocumentFilter {
        conditions,
        or_filters: vec![],
        and_filters: vec![],
    }))
}

/// The text of one comparison, as [`parse_document_filter`] reads it. Every filter
/// text that this server writes comes from here. The text is read back, and what
/// does not come back as the same comparison is an error, not a guess.
pub fn write_document_condition(
    path: &str,
    operator: DocFilterOperator,
    value: sql_value::Value,
) -> Result<String> {
    let sign = match operator {
        DocFilterOperator::Contains => Some("CONTAINS"),
        _ => OPERATORS
            .into_iter()
            .rev()
            .find_map(|(text, known)| (known == operator).then_some(text)),
    };
    let literal = match &value {
        sql_value::Value::StringValue(text) => format!("'{}'", text.replace('\'', "''")),
        sql_value::Value::Int64Value(number) => number.to_string(),
        // `5.0`, not `5`, which is an integer.
        sql_value::Value::NumberValue(number) => format!("{number:?}"),
        sql_value::Value::BoolValue(truth) => truth.to_string(),
        sql_value::Value::NullValue(_) => "NULL".to_string(),
        other => return Err(unsupported(&format!("{path} with {other:?}"))),
    };
    let text = format!(
        "{path} {} {literal}",
        sign.unwrap_or(operator.as_str_name())
    );
    let read = parse_document_filter(&text)?.map_or_else(Vec::new, |filter| filter.conditions);
    if read != [stored_condition(path, operator, value)] {
        return Err(unsupported(&text));
    }
    Ok(text)
}

fn stored_condition(
    path: &str,
    operator: DocFilterOperator,
    value: sql_value::Value,
) -> DocFilterCondition {
    // `$.$ref` keeps its root: `$ref` alone would start at it.
    let path = match path.strip_prefix("$.") {
        Some(names) if !names.starts_with('$') => names,
        _ => path,
    };
    DocFilterCondition {
        path: path.to_string(),
        operator: operator as i32,
        value: Some(SqlValue { value: Some(value) }),
        values: vec![],
    }
}

/// The caller's mistake, not a failure of the server.
fn refused(reason: String) -> anyhow::Error {
    InvalidQueryInput(reason).into()
}

fn unsupported(clause: &str) -> anyhow::Error {
    let has = |word: &str| {
        clause
            .split(is_delimiter)
            .any(|part| part.eq_ignore_ascii_case(word))
    };
    let hint = if has("NULL") {
        "there is no form yet for a field that is absent or NULL"
    } else if has("NOT") {
        "instead of NOT, write the opposite comparison, such as != for ="
    } else if clause.contains('(') {
        "there are no parentheses and lists; text with a parenthesis needs quotes"
    } else if clause.contains(['<', '>']) {
        "<, <=, > and >= compare numbers; text with blanks or signs needs quotes"
    } else {
        "text with blanks or signs needs quotes, and a quote inside them is doubled"
    };
    refused(format!(
        "Unsupported filter clause '{clause}'; supported clauses are simple AND comparisons with \
         =, !=, <, <=, >, >=, or CONTAINS; {hint}"
    ))
}

/// A character that ends a path or a bare value.
fn is_delimiter(c: char) -> bool {
    c.is_whitespace() || QUOTES.contains(&c) || "`=!<>(),;&|".contains(c)
}

struct Reader<'a> {
    rest: &'a str,
}

impl<'a> Reader<'a> {
    fn skip_blanks(&mut self) {
        self.rest = self.rest.trim_start();
    }

    /// Take `length` bytes, which end on a character boundary.
    fn take(&mut self, length: usize) -> &'a str {
        let (taken, rest) = self.rest.split_at(length);
        self.rest = rest;
        taken
    }

    /// Take `word`, in any case, if it stands here as a whole word.
    fn keyword(&mut self, word: &str) -> bool {
        let end = self
            .rest
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(self.rest.len());
        let found = self.rest[..end].eq_ignore_ascii_case(word);
        if found {
            self.take(end);
        }
        found
    }

    fn condition(&mut self) -> Option<DocFilterCondition> {
        let path = self.path()?;
        self.skip_blanks();
        let operator = if self.keyword("CONTAINS") {
            DocFilterOperator::Contains
        } else {
            let (text, operator) = OPERATORS
                .into_iter()
                .find(|(text, _)| self.rest.starts_with(text))?;
            self.take(text.len());
            operator
        };
        self.skip_blanks();
        let value = if self.rest.starts_with(QUOTES) {
            sql_value::Value::StringValue(self.quoted()?)
        } else {
            self.bare()?
        };
        // A document filter orders numbers only, and an unreadable path finds nothing.
        let ordered = matches!(
            operator,
            DocFilterOperator::Gt
                | DocFilterOperator::Gte
                | DocFilterOperator::Lt
                | DocFilterOperator::Lte
        );
        let number = matches!(
            value,
            sql_value::Value::Int64Value(_) | sql_value::Value::NumberValue(_)
        );
        let condition = stored_condition(path, operator, value);
        if (ordered && !number) || path == "$" || readable_path(&condition.path).is_none() {
            return None;
        }
        Some(condition)
    }

    /// A path such as `size`, `$.a.b` or `$['two words'][0]`.
    fn path(&mut self) -> Option<&'a str> {
        let mut depth = 0usize;
        let mut quote = None;
        let mut end = self.rest.len();
        for (at, c) in self.rest.char_indices() {
            match (quote, c) {
                (Some(open), c) => {
                    if c == open {
                        quote = None;
                    }
                }
                (None, '[') => depth += 1,
                (None, ']') => depth = depth.checked_sub(1)?,
                (None, c) if depth > 0 => {
                    if QUOTES.contains(&c) {
                        quote = Some(c);
                    }
                }
                // `tags.length()` is the one function that a path has.
                (None, '(') if self.rest[..at].ends_with(".length") => {}
                (None, ')') if self.rest[..at].ends_with(".length(") => {}
                (None, c) => {
                    if is_delimiter(c) {
                        end = at;
                        break;
                    }
                }
            }
        }
        (depth == 0 && end > 0).then(|| self.take(end))
    }

    /// The text up to the closing quote, with doubled quotes decoded.
    fn quoted(&mut self) -> Option<String> {
        let quote = self.rest.chars().next()?;
        self.take(quote.len_utf8());
        let mut text = String::new();
        loop {
            text.push_str(self.take(self.rest.find(quote)?));
            self.take(quote.len_utf8());
            if !self.rest.starts_with(quote) {
                return Some(text);
            }
            text.push(quote);
            self.take(quote.len_utf8());
        }
    }

    fn bare(&mut self) -> Option<sql_value::Value> {
        let end = self
            .rest
            .find(char::is_whitespace)
            .unwrap_or(self.rest.len());
        let word = self.take(end);
        let is = |keyword: &str| word.eq_ignore_ascii_case(keyword);
        if word.is_empty()
            || word.contains(is_delimiter)
            || ["AND", "OR", "NOT", "NULL"].into_iter().any(is)
        {
            return None;
        }
        if is("true") || is("false") {
            return Some(sql_value::Value::BoolValue(is("true")));
        }
        // Rust also reads `nan` and `infinity` as numbers; here they are words.
        if word.contains(|c: char| c.is_ascii_digit()) {
            if let Ok(value) = word.parse::<i64>() {
                return Some(sql_value::Value::Int64Value(value));
            }
            if let Ok(value) = word.parse::<f64>() {
                return value
                    .is_finite()
                    .then_some(sql_value::Value::NumberValue(value));
            }
        }
        Some(sql_value::Value::StringValue(word.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sql_value::Value;

    fn text(value: &str) -> Value {
        Value::StringValue(value.to_string())
    }

    #[test]
    fn reads_each_clause_as_written() {
        use DocFilterOperator::{Contains, Eq, Gt, Gte, Lt, Lte, Ne};
        for (filter, path, operator, value) in [
            ("$.kind = 'note'", "kind", Eq, text("note")),
            ("kind == \"note\"", "kind", Eq, text("note")),
            ("kind=note", "kind", Eq, text("note")),
            ("a.b >= 5", "a.b", Gte, Value::Int64Value(5)),
            ("a < 5", "a", Lt, Value::Int64Value(5)),
            ("a<=-1.5", "a", Lte, Value::NumberValue(-1.5)),
            ("a > 1e3", "a", Gt, Value::NumberValue(1000.0)),
            ("a>=-5", "a", Gte, Value::Int64Value(-5)),
            ("my-field = v1.2", "my-field", Eq, text("v1.2")),
            ("a = http://x/y:z", "a", Eq, text("http://x/y:z")),
            ("a != 2026-12-27", "a", Ne, text("2026-12-27")),
            ("a <> TRUE", "a", Ne, Value::BoolValue(true)),
            ("a != nan", "a", Ne, text("nan")),
            ("a contains 'x y'", "a", Contains, text("x y")),
            ("contains = 1", "contains", Eq, Value::Int64Value(1)),
            ("a = ''", "a", Eq, text("")),
            ("a = 'it''s'", "a", Eq, text("it's")),
            ("a = \"it's\"", "a", Eq, text("it's")),
            ("a = \"say \"\"x\"\"\"", "a", Eq, text("say \"x\"")),
            // Operators and keywords inside a value belong to the value.
            ("a = 'x <> y'", "a", Eq, text("x <> y")),
            ("a = 'x >= y'", "a", Eq, text("x >= y")),
            ("a = '<p>'", "a", Eq, text("<p>")),
            ("a = 'it contains x'", "a", Eq, text("it contains x")),
            ("a = 'x AND b = 1'", "a", Eq, text("x AND b = 1")),
            ("a = 'x OR y'", "a", Eq, text("x OR y")),
            ("$._id = 'x'", "_id", Eq, text("x")),
            (
                "$.tags.length() > 2",
                "tags.length()",
                Gt,
                Value::Int64Value(2),
            ),
            ("$.$ref = 1", "$.$ref", Eq, Value::Int64Value(1)),
            ("items[0]._id = 1", "items[0]._id", Eq, Value::Int64Value(1)),
            ("a = 5--3", "a", Eq, text("5--3")),
            ("a = x/*y", "a", Eq, text("x/*y")),
            ("größe = 'süß'", "größe", Eq, text("süß")),
            (
                "$['a = b'][0] = 1",
                "$['a = b'][0]",
                Eq,
                Value::Int64Value(1),
            ),
        ] {
            let expected = DocFilterCondition {
                path: path.to_string(),
                operator: operator as i32,
                value: Some(SqlValue { value: Some(value) }),
                values: vec![],
            };
            let read = parse_document_filter(filter)
                .unwrap_or_else(|error| panic!("{filter}: {error}"))
                .unwrap_or_else(|| panic!("{filter}: no condition"));
            assert_eq!(read.conditions, [expected], "{filter}");
        }
    }

    #[test]
    fn reads_every_clause_between_ands() {
        for (filter, paths) in [
            ("a = 1 AND b = 'x and y' and c > 2", vec!["a", "b", "c"]),
            ("a = 'x'\nAND\tb = 2", vec!["a", "b"]),
            ("$.1 = 1", vec!["1"]),
            ("1 = 1", vec!["1"]),
            ("a = 1 AND a = 2", vec!["a", "a"]),
        ] {
            let read = parse_document_filter(filter)
                .unwrap_or_else(|error| panic!("{filter}: {error}"))
                .unwrap_or_else(|| panic!("{filter}: no condition"));
            let found: Vec<_> = read.conditions.iter().map(|c| c.path.as_str()).collect();
            assert_eq!(found, paths, "{filter}");
        }
        for filter in ["", "  ", "1=1", " 1=1 "] {
            assert!(
                matches!(parse_document_filter(filter), Ok(None)),
                "{filter}"
            );
        }
    }

    /// The writer and the reader are inverses: whatever the writer returns reads back as
    /// the same comparisons, alone and joined with `AND`.
    #[test]
    fn a_written_condition_reads_back_as_the_same_one() {
        use DocFilterOperator::{Contains, Eq, Gt, Gte, In, Lt, Lte, Ne};
        let pieces = [
            "", "'", "\"", " ", "AND", " OR ", "=", ">=", "<>", "x", "$.", "(", ")", "''", "\\",
            ";", "NULL", "true", "5", "1=1", "/*", "--", "ü", "\n", "%",
        ];
        let paths = [
            "kind",
            "$.kind",
            "a.b",
            "$.a.b",
            "$.$ref",
            "a[0]",
            "$['two words']",
            "größe",
            "AND",
            "my-field",
            "tags.length()",
            "$.a['it''s']",
            "contains",
        ];
        let operators = [Eq, Ne, Gt, Gte, Lt, Lte, Contains];
        let mut values = vec![Value::BoolValue(true), Value::BoolValue(false)];
        values.extend([0, 5, -5, i64::MAX, i64::MIN].map(Value::Int64Value));
        values.extend([5.0, -1.5, 1e300, 5e-324, 0.1].map(Value::NumberValue));
        for a in pieces {
            for b in pieces {
                values.extend(pieces.map(|c| text(&format!("{a}{b}{c}"))));
            }
        }
        let read = |filter: &str| parse_document_filter(filter).unwrap().unwrap().conditions;
        let (mut written, mut previous) = (0, None);
        for value in &values {
            for path in paths {
                for operator in operators {
                    let expected = stored_condition(path, operator, value.clone());
                    let ordered = matches!(operator, Gt | Gte | Lt | Lte);
                    let result = write_document_condition(path, operator, value.clone());
                    if ordered && !matches!(value, Value::Int64Value(_) | Value::NumberValue(_)) {
                        assert!(result.is_err(), "{path} {operator:?} {value:?}");
                        continue;
                    }
                    let Ok(text) = result else {
                        assert_eq!(path, "$.a['it''s']", "{operator:?} {value:?}");
                        continue;
                    };
                    assert_eq!(read(&text), [expected.clone()], "{text}");
                    if let Some((before, first)) =
                        previous.replace((text.clone(), expected.clone()))
                    {
                        assert_eq!(read(&format!("{before} AND {text}")), [first, expected]);
                    }
                    written += 1;
                }
            }
        }
        assert!(written > 100_000, "{written}");
        for (path, operator, value) in [
            ("kind", In, text("x")),
            ("kind", Eq, Value::NumberValue(f64::NAN)),
            ("kind", Eq, Value::NumberValue(f64::INFINITY)),
            ("kind = 1 AND b", Eq, text("x")),
            ("NOT kind", Eq, text("x")),
            ("(kind", Eq, text("x")),
            ("'kind'", Eq, text("x")),
            ("two words", Eq, text("x")),
            ("$", Ne, text("x")),
            ("", Eq, text("x")),
        ] {
            let result = write_document_condition(path, operator, value.clone());
            assert!(result.is_err(), "{path} {operator:?} {value:?}: {result:?}");
        }
    }

    #[test]
    fn refuses_what_it_does_not_know_and_names_it() {
        for (filter, named) in [
            (
                "a IS NULL",
                "no form yet for a field that is absent or NULL",
            ),
            ("a = 1e999", "a = 1e999"),
            ("a = 1 /*! AND b = 2 */", "a = 1 /*! AND b = 2 */"),
            ("a = 5 /* x */", "a = 5 /* x */"),
            ("a = E'x'", "a = E'x'"),
            ("`a` = 1", "`a` = 1"),
            ("a = NULL", "a = NULL"),
            ("a = 1 AND b LIKE 'x=1'", "clause 'b LIKE 'x=1''"),
            ("a = 1 OR b = 2", "OR filters are not yet supported"),
            ("a = 1 or b = 2", "OR filters are not yet supported"),
            ("NOT a = 1", "instead of NOT"),
            ("(a > 5)", "no parentheses"),
            ("a = (5)", "a = (5)"),
            ("a IN (1, 2)", "a IN (1, 2)"),
            ("a = 'note", "a = 'note"),
            ("a = 'it's'", "a = 'it's'"),
            ("a = 'it's' AND b = '5'", "a = 'it's'"),
            ("a = 1 && b = 2", "a = 1 && b = 2"),
            ("a = two words", "a = two words"),
            ("a = > 5", "a = > 5"),
            ("a < 2026-12-27", "compare numbers"),
            ("a >= 'm'", "compare numbers"),
            ("a[?] = 1", "a[?] = 1"),
            ("$..größe = 1", "$..größe = 1"),
            ("$ref = 1", "$ref = 1"),
            ("$ != 'x'", "$ != 'x'"),
            ("a.size() = 1", "a.size() = 1"),
            ("a.length(1) = 1", "a.length(1) = 1"),
            ("a = 1 AND", "'a = 1 AND'"),
            ("AND a = 1", "AND a = 1"),
            ("a = AND b = 1", "a = AND b = 1"),
            ("a", "'a'"),
            ("= 1", "= 1"),
            ("'a' = 1", "'a' = 1"),
            ("a[0 = 1", "a[0 = 1"),
            ("a] = 1", "a] = 1"),
        ] {
            match parse_document_filter(filter) {
                Ok(read) => panic!("{filter}: read as {read:?}"),
                Err(error) => assert!(error.to_string().contains(named), "{filter}: {error}"),
            }
        }
    }

    /// Any text, quoted, reads back as itself, with each operator that takes
    /// text and with the clause after it.
    #[test]
    fn a_quoted_value_reads_back_as_itself() {
        use DocFilterOperator::{Contains, Eq, Ne};
        let operators = [
            ("=", Eq),
            ("==", Eq),
            ("!=", Ne),
            ("<>", Ne),
            ("CONTAINS", Contains),
        ];
        let mut pieces = vec![
            "",
            " ",
            "'",
            "''",
            "\"",
            "\"\"",
            "\\",
            "$",
            "$$",
            "$x$",
            "--",
            "/*",
            "`",
            "(",
            ")",
            "\n",
            "a",
            "5",
            "ß",
            " AND ",
            " and b = 1",
            " OR ",
            " IS NULL",
            "NOT ",
            "%",
        ];
        pieces.extend(OPERATORS.map(|(spelling, _)| spelling));
        pieces.push("CONTAINS");
        let mut turn = 0;
        for first in &pieces {
            for second in &pieces {
                for third in &pieces {
                    let value = format!("{first}{second}{third}");
                    turn += 1;
                    for quote in ["'", "\""] {
                        let literal = value.replace(quote, &quote.repeat(2));
                        let (spelling, operator) = operators[turn % operators.len()];
                        let filter = format!("a {spelling} {quote}{literal}{quote} AND z = 1");
                        let read = parse_document_filter(&filter)
                            .unwrap_or_else(|error| panic!("{filter}: {error}"))
                            .unwrap_or_else(|| panic!("{filter}: no condition"));
                        let expected = SqlValue {
                            value: Some(text(&value)),
                        };
                        assert_eq!(read.conditions.len(), 2, "{filter}");
                        assert_eq!(read.conditions[0].operator, operator as i32, "{filter}");
                        assert_eq!(read.conditions[0].value, Some(expected), "{filter}");
                    }
                }
            }
        }
    }
}
