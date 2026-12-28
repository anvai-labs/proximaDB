// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The name of a table as SQL writes it, and the catalog key it stands for.
//!
//! One type and one rule, for every surface. `public`, `default` and no schema at all are
//! one schema; every other schema lies below the tenant, also one that has the tenant's
//! name. A quoted part is that name and no other, dots included. A part without quotes
//! keeps its case too, but may stand for the one name that differs from it only in case
//! (TD-OLAP-18): the catalog's lookup decides that, by [`Part::matches`].

use crate::TableIdentifier;
use std::collections::HashMap;

/// The schema of a name that has none, as the catalog stores it.
pub const DEFAULT_SCHEMA: &str = "default";
/// The same schema, as PostgreSQL's clients call it.
pub const PUBLIC_SCHEMA: &str = "public";

/// Set on a table's or a schema's properties when SQL wrote its name with quotes. Only
/// then does a statement's part without quotes fail to name it in the same spelling
/// ([`Part::names`]). An entry without the property (a name SQL wrote without quotes, a
/// collection's name, an older entry) is named by a part without quotes in any case.
pub const NAME_WITH_QUOTES_PROPERTY: &str = "sql.name.quoted";

/// Whether the entry with these properties had its name written without quotes, as
/// [`record_how_the_name_was_written`] records it. An entry that records nothing has.
pub fn written_without_quotes(properties: &HashMap<String, String>) -> bool {
    !properties
        .get(NAME_WITH_QUOTES_PROPERTY)
        .is_some_and(|value| value == "true")
}

/// Record on `properties` whether the name was written with quotes.
pub fn record_how_the_name_was_written(properties: &mut HashMap<String, String>, quoted: bool) {
    if quoted {
        properties.insert(NAME_WITH_QUOTES_PROPERTY.to_string(), "true".to_string());
    } else {
        properties.remove(NAME_WITH_QUOTES_PROPERTY);
    }
}

/// Why a text or a list of parts is no table name.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SqlNameError {
    /// PostgreSQL's 42601.
    #[error("improper qualified name (too many dotted names): {0}")]
    TooManyParts(String),
    /// PostgreSQL's 42601.
    #[error("improper name: {0}")]
    Malformed(String),
    /// PostgreSQL's 0A000.
    #[error("cross-database references are not implemented: {0}")]
    OtherDatabase(String),
}

/// One part of a name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Part {
    /// The part as written, without its quotes.
    pub text: String,
    /// Whether it had quotes: then no name in another case is meant.
    pub quoted: bool,
}

impl Part {
    /// Whether this part, as a statement writes it, names the stored `name`.
    ///
    /// A quoted part is its text and no other. A part without quotes names a name that
    /// was written without quotes in any case (TD-OLAP-18: `casetbl`, `CaseTbl` and
    /// `CASETBL` name the table `CREATE TABLE CaseTbl` made). A name that was written with
    /// quotes it names only when the part is that name's lower case, as in PostgreSQL:
    /// `MyDocs` names neither the table `CREATE TABLE "MyDocs"` made nor one called
    /// `mydocs`.
    pub fn names(&self, name: &str, written_without_quotes: bool) -> bool {
        if self.quoted {
            self.text == name
        } else if written_without_quotes {
            self.text.eq_ignore_ascii_case(name)
        } else {
            self.text.to_ascii_lowercase() == name
        }
    }

    /// [`Self::names`] for a name that no statement wrote without quotes: the system's
    /// (`public`, `default`).
    pub fn matches(&self, name: &str) -> bool {
        self.names(name, false)
    }

    fn is_default_schema(&self) -> bool {
        self.matches(PUBLIC_SCHEMA) || self.matches(DEFAULT_SCHEMA)
    }
}

/// A part that is exactly this name.
impl From<&str> for Part {
    fn from(name: &str) -> Self {
        Self {
            text: name.to_string(),
            quoted: true,
        }
    }
}

/// The text form: quoted where it had quotes, or where it could not be read without.
impl std::fmt::Display for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let plain = |c: char| c == '_' || c == '$' || c.is_ascii_alphanumeric();
        if !self.quoted && self.text.chars().all(plain) {
            f.write_str(&self.text)
        } else {
            write!(f, "\"{}\"", self.text.replace('"', "\"\""))
        }
    }
}

/// A table's name in parts: `[schema.]table`, or `catalog.schema.table`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SqlName(Vec<Part>);

impl SqlName {
    /// The name of these parts.
    pub fn new(parts: Vec<Part>) -> Result<Self, SqlNameError> {
        if parts.is_empty() || parts.iter().any(|part| part.text.is_empty()) {
            let texts: Vec<_> = parts.into_iter().map(|part| part.text).collect();
            return Err(SqlNameError::Malformed(texts.join(".")));
        }
        Ok(Self(parts))
    }

    /// The name of these parts, each exactly as the catalog stores it.
    pub fn exact<T: Into<String>>(
        parts: impl IntoIterator<Item = T>,
    ) -> Result<Self, SqlNameError> {
        let part = |text: T| Part {
            text: text.into(),
            quoted: true,
        };
        Self::new(parts.into_iter().map(part).collect())
    }

    /// This name with quotes: no other case is meant.
    pub fn into_exact(mut self) -> Self {
        self.0.iter_mut().for_each(|part| part.quoted = true);
        self
    }

    /// The parts, the table last.
    pub fn parts(&self) -> &[Part] {
        &self.0
    }

    /// The name that is `text`, whatever is in it.
    pub fn bare(text: &str) -> Self {
        Self(vec![Part {
            text: text.to_string(),
            quoted: true,
        }])
    }

    /// Read the text form: parts between dots, `"…"` for one that is taken as written,
    /// `""` for a quote in it. The inverse of [`Display`](std::fmt::Display).
    pub fn parse(text: &str) -> Result<Self, SqlNameError> {
        let malformed = || SqlNameError::Malformed(text.to_string());
        let mut parts = Vec::new();
        let mut rest = text.trim();
        loop {
            let part;
            let is_quoted = rest.starts_with('"');
            if let Some(quoted) = rest.strip_prefix('"') {
                let mut value = String::new();
                let mut tail = quoted;
                loop {
                    let end = tail.find('"').ok_or_else(malformed)?;
                    value.push_str(&tail[..end]);
                    tail = &tail[end + 1..];
                    match tail.strip_prefix('"') {
                        Some(more) => {
                            value.push('"');
                            tail = more;
                        }
                        None => break,
                    }
                }
                (part, rest) = (value, tail);
            } else {
                let end = rest.find('.').unwrap_or(rest.len());
                if rest[..end].contains('"') {
                    return Err(malformed());
                }
                (part, rest) = (rest[..end].to_string(), &rest[end..]);
            }
            parts.push(Part {
                text: part,
                quoted: is_quoted,
            });
            if rest.is_empty() {
                return Self::new(parts).map_err(|_| malformed());
            }
            rest = rest.strip_prefix('.').ok_or_else(malformed)?;
        }
    }

    /// The table itself.
    pub fn table(&self) -> &Part {
        &self.0[self.0.len() - 1]
    }

    /// The levels above the table, below the tenant, as the catalog stores them.
    pub fn namespace(&self) -> Vec<String> {
        stored_schema(&self.0[..self.0.len() - 1])
    }

    fn levels_as_written(&self) -> Vec<String> {
        let levels = &self.0[..self.0.len() - 1];
        levels.iter().map(|part| part.text.clone()).collect()
    }

    /// The schema's part, if one is written.
    pub fn schema_part(&self) -> Option<&Part> {
        (self.0.len() > 1).then(|| &self.0[self.0.len() - 2])
    }

    /// The first part of a name with three or more: a catalog, or another database.
    pub fn catalog(&self) -> Option<&str> {
        (self.0.len() > 2).then(|| self.0[0].text.as_str())
    }

    /// This name without the catalog that its first part names.
    pub fn without_catalog(&self) -> Self {
        Self(self.0[usize::from(self.0.len() > 2)..].to_vec())
    }

    /// This name without a written default schema: `public.t` and `t` name one table.
    pub fn without_default_schema(&self) -> Self {
        let written = self.0.len() == 2 && self.0[0].is_default_schema();
        Self(self.0[usize::from(written)..].to_vec())
    }

    /// What tells the tables of one statement apart: the text form of `name` without a
    /// written default schema. Two spellings of one table may be two keys; two tables
    /// never are one.
    pub fn statement_key(name: &str) -> String {
        let name = Self::parse(name).unwrap_or_else(|_| Self::bare(name));
        name.without_default_schema().to_string()
    }

    /// Why a name whose first part names no catalog stands for no table.
    pub fn no_such_catalog(&self) -> SqlNameError {
        if self.0.len() == 3 {
            SqlNameError::OtherDatabase(self.to_string())
        } else {
            SqlNameError::TooManyParts(self.to_string())
        }
    }

    /// The key of this name, as written. A schema is always below the tenant, so no name
    /// of one tenant is the key of another's table.
    pub fn key(&self, tenant: Option<&str>) -> TableIdentifier {
        self.below(tenant, self.namespace())
    }

    /// The key in a catalog that is not ProximaDB's own: `public` is not renamed there.
    pub fn foreign_key(&self, tenant: Option<&str>) -> TableIdentifier {
        self.below(tenant, self.levels_as_written())
    }

    fn below(&self, tenant: Option<&str>, levels: Vec<String>) -> TableIdentifier {
        let tenant = tenant.filter(|tenant| !tenant.is_empty());
        let namespace = tenant.map(str::to_string).into_iter().chain(levels);
        TableIdentifier::new(namespace.collect(), self.table().text.clone())
    }
}

/// The levels, below the tenant, at which the catalog stores the schema that SQL calls
/// `schema`: none and `public` are [`DEFAULT_SCHEMA`].
pub fn stored_schema(schema: &[Part]) -> Vec<String> {
    match schema {
        [] => vec![DEFAULT_SCHEMA.to_string()],
        [one] if one.is_default_schema() => vec![DEFAULT_SCHEMA.to_string()],
        levels => levels.iter().map(|part| part.text.clone()).collect(),
    }
}

/// How SQL calls the schema that the catalog stores as `schema`.
pub fn shown_schema(schema: &str) -> &str {
    if schema == DEFAULT_SCHEMA {
        PUBLIC_SCHEMA
    } else {
        schema
    }
}

/// The text form: [`SqlName::parse`] reads the same name from it.
impl std::fmt::Display for SqlName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (at, part) in self.0.iter().enumerate() {
            if at > 0 {
                f.write_str(".")?;
            }
            write!(f, "{part}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(text: &str) -> String {
        match SqlName::parse(text) {
            Ok(name) => {
                let key = name.key(Some("acme"));
                format!("{:?} {}", key.namespace, key.name)
            }
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn a_name_has_one_key() {
        for (text, expected) in [
            ("t", r#"["acme", "default"] t"#),
            ("public.t", r#"["acme", "default"] t"#),
            ("PUBLIC.T", r#"["acme", "default"] T"#),
            ("default.t", r#"["acme", "default"] t"#),
            ("shop.t", r#"["acme", "shop"] t"#),
            ("Shop.T", r#"["acme", "Shop"] T"#),
            (r#""Shop"."T""#, r#"["acme", "Shop"] T"#),
            (r#""Public".t"#, r#"["acme", "Public"] t"#),
            (r#""a.b""#, r#"["acme", "default"] a.b"#),
            (r#""a.b".c"#, r#"["acme", "a.b"] c"#),
            (r#""say ""hi""""#, r#"["acme", "default"] say "hi""#),
            // A schema with the tenant's name is a schema like any other.
            ("acme.t", r#"["acme", "acme"] t"#),
        ] {
            assert_eq!(key(text), expected, "{text}");
        }
        for text in ["", "a..b", "a.", r#""open"#, r#"a"b"#, r#""a"b"#] {
            assert_eq!(key(text), format!("improper name: {text}"));
        }
        let name = SqlName::parse("shop.t").expect("a name");
        assert_eq!(name.key(None).namespace, ["shop"]);
    }

    #[test]
    fn the_text_form_reads_back_as_the_same_name() {
        for text in [
            "t",
            "Shop.T_1$",
            r#""Shop"."T""#,
            r#""a.b""#,
            r#"a."b.c""#,
            r#""say ""hi""""#,
            r#""größe""#,
            r#""with space""#,
            "db.s.t",
        ] {
            let name = SqlName::parse(text).expect("a name");
            assert_eq!(name.to_string(), text);
        }
    }

    #[test]
    fn only_a_name_without_quotes_matches_in_another_case() {
        // (the part, the stored name, whether that was written without quotes, whether the part names it)
        for (text, stored, unquoted, names) in [
            ("solo", "Solo", true, true),
            ("SOLO", "Solo", true, true),
            ("solo", "Solo", false, false),
            ("SOLO", "solo", false, true),
            ("MyDocs", "MyDocs", false, false),
            ("MyDocs", "MyDocs", true, true),
            ("mydocs", "MyDocs", false, false),
            ("mydocs", "mydocs", false, true),
            (r#""solo""#, "Solo", true, false),
            (r#""Solo""#, "Solo", false, true),
            (r#""Solo""#, "Solo", true, true),
            ("solo", "solos", true, false),
        ] {
            let name = SqlName::parse(text).expect("a name");
            assert_eq!(
                name.table().names(stored, unquoted),
                names,
                "{text} {stored}"
            );
        }
        assert!(SqlName::exact(["Solo"]).expect("a name").table().quoted);
    }

    #[test]
    fn a_name_is_reached_as_postgresql_reaches_it() {
        // A part without quotes reaches a name written without quotes in any case,
        // a name written with quotes only when it is the part's lower case, and a
        // quoted part never reaches a name in another case.
        let quoted = SqlName::parse(r#""MyDocs""#).expect("a name");
        let unquoted = SqlName::parse("CaseTbl").expect("a name");
        assert!(!quoted.table().names("mydocs", true));
        assert!(quoted.table().names("MyDocs", true));
        assert!(unquoted.table().names("casetbl", true));
        assert!(!unquoted.table().names("casetbl", false));
        // An entry that records nothing was written without quotes; a rename records anew.
        let mut properties = HashMap::new();
        assert!(written_without_quotes(&properties));
        record_how_the_name_was_written(&mut properties, true);
        assert!(!written_without_quotes(&properties));
        record_how_the_name_was_written(&mut properties, false);
        assert!(written_without_quotes(&properties));
    }

    #[test]
    fn two_tables_of_a_statement_have_two_keys() {
        for (name, key) in [
            ("orders", "orders"),
            ("public.orders", "orders"),
            ("PUBLIC.Orders", "Orders"),
            (r#""public"."Orders""#, r#""Orders""#),
            ("default.orders", "orders"),
            ("shop.orders", "shop.orders"),
            (r#""Shop".orders"#, r#""Shop".orders"#),
            // `solo` may stand for "Solo"; `"solo"` may not.
            ("solo", "solo"),
            (r#""solo""#, r#""solo""#),
            (r#""shop.orders""#, r#""shop.orders""#),
            ("a.public.orders", "a.public.orders"),
        ] {
            assert_eq!(SqlName::statement_key(name), key, "{name}");
        }
    }

    #[test]
    fn the_first_of_three_parts_is_a_catalog() {
        let name = SqlName::parse("lake.public.orders").expect("a name");
        assert_eq!(name.catalog(), Some("lake"));
        assert_eq!(name.without_catalog().to_string(), "public.orders");
        let foreign = name.without_catalog().foreign_key(Some("acme"));
        assert_eq!(foreign.namespace, ["acme", "public"]);
        let error = name.no_such_catalog();
        assert!(matches!(error, SqlNameError::OtherDatabase(_)));
        let name = SqlName::parse("a.b.c.d").expect("a name");
        let error = name.no_such_catalog();
        assert!(matches!(error, SqlNameError::TooManyParts(_)));
        let name = SqlName::parse("shop.t").expect("a name");
        assert_eq!(
            (name.catalog(), name.without_catalog()),
            (None, name.clone())
        );
    }
}
