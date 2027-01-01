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

/// The schema of a name that has none, as the catalog stores it.
pub const DEFAULT_SCHEMA: &str = "default";
/// The same schema, as PostgreSQL's clients call it.
pub const PUBLIC_SCHEMA: &str = "public";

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
    /// Whether this part may stand for the stored `name`.
    pub fn matches(&self, name: &str) -> bool {
        self.text == name || (!self.quoted && self.text.eq_ignore_ascii_case(name))
    }

    /// Whether this part, as a schema, is the one a name without a schema is in.
    pub fn is_default_schema(&self) -> bool {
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
        // What an unquoted part may hold and still be read back as itself.
        let plain = |c: char| matches!(c, '_' | '$' | '-') || c.is_alphanumeric();
        if !self.quoted && self.text.chars().all(plain) {
            f.write_str(&self.text)
        } else {
            write!(f, "\"{}\"", self.text.replace('"', "\"\""))
        }
    }
}

/// What a write lease and a pod assignment are looked up by: the name of a table's
/// collection. A statement's spelling is none: SQL gets one from the catalog
/// ([`CatalogManager::collection_name_of`](crate::manager::CatalogManager::collection_name_of)).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CollectionName(String);

impl CollectionName {
    /// The collection a request names itself (REST, gRPC, Flight): no SQL rule about
    /// case or schemas lies between the request and the collection it writes.
    pub fn of_request(name: &str) -> Self {
        Self(SqlName::canonical(name))
    }

    /// The collection of the table that `tenant` has at `key`.
    pub fn of_table(key: &crate::TableIdentifier, tenant: &str) -> Result<Self, SqlNameError> {
        Ok(Self(SqlName::of_collection(key, tenant)?.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for CollectionName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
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

    /// The name of the collection behind the table that `tenant` has at `key`: the
    /// table as SQL calls it, its schema left out when it is the default one, and a
    /// part quoted only if unquoted it would read as another name.
    pub fn of_collection(key: &crate::TableIdentifier, tenant: &str) -> Result<Self, SqlNameError> {
        let below_tenant = usize::from(!tenant.is_empty());
        let mut schema = key.namespace.get(below_tenant..).unwrap_or_default();
        if schema.len() == 1 && schema[0] == DEFAULT_SCHEMA {
            schema = &[];
        }
        Self::new(
            schema
                .iter()
                .chain([&key.name])
                .map(|text| canonical_part(text))
                .collect(),
        )
    }

    /// The one form of a name, however a statement wrote it: without a written default
    /// schema, and a part quoted only if it must be. For a key that is looked up by name.
    pub fn canonical(name: &str) -> String {
        let name = Self::parse(name).unwrap_or_else(|_| Self::bare(name));
        let parts = name.without_default_schema().0;
        let texts = parts.iter().map(|part| canonical_part(&part.text));
        Self(texts.collect()).to_string()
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

    /// [`Self::statement_key`] as a planner that reads a part without quotes in lower
    /// case would name it. The quotes stay: a dot inside them is part of a name.
    pub fn folded_statement_key(name: &str) -> String {
        let mut name = Self::parse(name).unwrap_or_else(|_| Self::bare(name));
        for part in name.0.iter_mut().filter(|part| !part.quoted) {
            part.text = part.text.to_lowercase();
        }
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

/// `text` as a part of a canonical name. Quotes are asked for where the case is meant;
/// [`Display`](std::fmt::Display) adds them where the text cannot stand without.
fn canonical_part(text: &str) -> Part {
    Part {
        text: text.to_string(),
        quoted: text.chars().any(char::is_uppercase),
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

    /// The stored name of a collection, read back, is the same table; and the name an
    /// earlier build stored (the text as it is) still is.
    #[test]
    fn a_collection_name_reads_back_as_the_same_table() {
        for text in ["a-b", "a.b", "a\"b", "a b", "Ab", "1ab", "select", "été"] {
            let below = vec!["acme".to_string(), DEFAULT_SCHEMA.to_string()];
            let key = crate::TableIdentifier::new(below, text);
            let stored = SqlName::of_collection(&key, "acme").expect(text);
            let read = SqlName::parse(&stored.to_string()).expect(text);
            assert_eq!(read.key(Some("acme")), key, "{text} stored as {stored}");
            if !text.contains(['.', '"', ' ']) {
                let raw = SqlName::parse(text).expect(text);
                assert_eq!(raw.key(Some("acme")), key, "{text}");
            }
        }
    }

    #[test]
    fn a_name_has_one_canonical_form() {
        for (written, canonical) in [
            ("orders", "orders"),
            (r#""orders""#, "orders"),
            ("public.orders", "orders"),
            (r#"public."coll-1""#, "coll-1"),
            (r#""Orders""#, r#""Orders""#),
            (r#"shop."a.b""#, r#"shop."a.b""#),
        ] {
            assert_eq!(SqlName::canonical(written), canonical, "{written}");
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
        for (text, stored, matches) in [
            ("solo", "Solo", true),
            ("SOLO", "Solo", true),
            (r#""solo""#, "Solo", false),
            (r#""Solo""#, "Solo", true),
            ("solo", "solos", false),
        ] {
            let name = SqlName::parse(text).expect("a name");
            assert_eq!(name.table().matches(stored), matches, "{text} {stored}");
        }
        assert!(SqlName::exact(["Solo"]).expect("a name").table().quoted);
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
