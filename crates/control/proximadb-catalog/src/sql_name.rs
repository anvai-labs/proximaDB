// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The name of a table as SQL writes it, and the catalog key it stands for.
//!
//! One type and one rule, for every surface. `public`, `default` and no schema at all are
//! one schema; every other schema lies below the tenant, also one that has the tenant's
//! name. A quoted part is taken as written, dots included; any other part is folded to
//! lower case, as PostgreSQL does.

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

/// A table's name in parts: `[schema.]table`, or `catalog.schema.table`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SqlName {
    parts: Vec<String>,
    /// Whether the table's part was in quotes: such a name is never looked up in
    /// another case (TD-OLAP-18).
    exact: bool,
}

impl SqlName {
    /// The name of these parts, each already as the catalog stores it.
    pub fn from_parts(parts: Vec<String>) -> Result<Self, SqlNameError> {
        Self::new(parts, true)
    }

    fn new(parts: Vec<String>, exact: bool) -> Result<Self, SqlNameError> {
        if parts.is_empty() || parts.iter().any(String::is_empty) {
            return Err(SqlNameError::Malformed(parts.join(".")));
        }
        Ok(Self { parts, exact })
    }

    /// Whether only a table of exactly this name is meant.
    pub fn is_exact(&self) -> bool {
        self.exact
    }

    /// Read the text form: parts between dots, `"…"` for one that is taken as written,
    /// `""` for a quote in it. The inverse of [`Display`](std::fmt::Display).
    pub fn parse(text: &str) -> Result<Self, SqlNameError> {
        let malformed = || SqlNameError::Malformed(text.to_string());
        let mut parts = Vec::new();
        let mut rest = text.trim();
        loop {
            let part;
            let exact = rest.starts_with('"');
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
                (part, rest) = (rest[..end].to_lowercase(), &rest[end..]);
            }
            parts.push(part);
            if rest.is_empty() {
                return Self::new(parts, exact).map_err(|_| malformed());
            }
            rest = rest.strip_prefix('.').ok_or_else(malformed)?;
        }
    }

    /// The table itself.
    pub fn table(&self) -> &str {
        &self.parts[self.parts.len() - 1]
    }

    /// The schema as the catalog stores it: `public` and none are [`DEFAULT_SCHEMA`].
    pub fn schema(&self) -> &str {
        match self.parts.len() {
            1 => DEFAULT_SCHEMA,
            parts => stored_schema(&self.parts[parts - 2]),
        }
    }

    /// The first part of a name with three or more: a catalog, or another database.
    pub fn catalog(&self) -> Option<&str> {
        (self.parts.len() > 2).then(|| self.parts[0].as_str())
    }

    /// The key of this name in the default catalog. A schema is always below the tenant,
    /// so no name of one tenant is the key of another's table.
    pub fn key(&self, tenant: &str) -> Result<TableIdentifier, SqlNameError> {
        match self.parts.len() {
            1 | 2 => Ok(TableIdentifier::new(
                vec![tenant.to_string(), self.schema().to_string()],
                self.table().to_string(),
            )),
            3 => Err(SqlNameError::OtherDatabase(self.to_string())),
            _ => Err(SqlNameError::TooManyParts(self.to_string())),
        }
    }

    /// The key of this name in the catalog that its first part names. That catalog has
    /// its own namespaces: nothing is renamed or put below a tenant.
    pub fn key_in_named_catalog(&self) -> Option<TableIdentifier> {
        self.catalog()?;
        let table = self.parts.len() - 1;
        Some(TableIdentifier::new(
            self.parts[1..table].to_vec(),
            self.parts[table].clone(),
        ))
    }
}

/// How the catalog stores the schema that SQL calls `schema`.
pub fn stored_schema(schema: &str) -> &str {
    if schema == PUBLIC_SCHEMA {
        DEFAULT_SCHEMA
    } else {
        schema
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

/// The text form, quoted where [`SqlName::parse`] would read another name without quotes.
impl std::fmt::Display for SqlName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (at, part) in self.parts.iter().enumerate() {
            if at > 0 {
                f.write_str(".")?;
            }
            // The table's quotes are kept: they say that no other case is meant.
            let quoted = self.exact && at + 1 == self.parts.len();
            let plain = !quoted
                && part
                    .chars()
                    .all(|c| c == '_' || c == '$' || c.is_ascii_lowercase() || c.is_ascii_digit())
                && !part.starts_with(|c: char| c == '$' || c.is_ascii_digit());
            if plain {
                f.write_str(part)?;
            } else {
                write!(f, "\"{}\"", part.replace('"', "\"\""))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(text: &str) -> String {
        match SqlName::parse(text).and_then(|name| name.key("acme")) {
            Ok(key) => format!("{:?} {}", key.namespace, key.name),
            Err(error) => error
                .to_string()
                .split(':')
                .next()
                .unwrap_or("")
                .to_string(),
        }
    }

    #[test]
    fn a_name_has_one_key() {
        for (text, expected) in [
            ("t", r#"["acme", "default"] t"#),
            ("public.t", r#"["acme", "default"] t"#),
            ("PUBLIC.T", r#"["acme", "default"] t"#),
            ("default.t", r#"["acme", "default"] t"#),
            ("shop.t", r#"["acme", "shop"] t"#),
            ("Shop.T", r#"["acme", "shop"] t"#),
            (r#""Shop"."T""#, r#"["acme", "Shop"] T"#),
            (r#""Public".t"#, r#"["acme", "Public"] t"#),
            (r#""a.b""#, r#"["acme", "default"] a.b"#),
            (r#""a.b".c"#, r#"["acme", "a.b"] c"#),
            (r#""say ""hi""""#, r#"["acme", "default"] say "hi""#),
            // A schema with the tenant's name is a schema like any other.
            ("acme.t", r#"["acme", "acme"] t"#),
            (
                "db.public.t",
                "cross-database references are not implemented",
            ),
            ("a.b.c.d", "improper qualified name (too many dotted names)"),
            ("", "improper name"),
            ("a..b", "improper name"),
            ("a.", "improper name"),
            (r#""open"#, "improper name"),
            (r#"a"b"#, "improper name"),
            (r#""a"b"#, "improper name"),
        ] {
            assert_eq!(key(text), expected, "{text}");
        }
    }

    #[test]
    fn the_text_form_reads_back_as_the_same_name() {
        for parts in [
            vec!["t"],
            vec!["shop", "t_1$"],
            vec!["Shop", "T"],
            vec!["a.b"],
            vec!["a", "b.c"],
            vec!["1st"],
            vec!["say \"hi\""],
            vec!["größe"],
            vec!["with space"],
            vec!["db", "s", "t"],
        ] {
            let name = SqlName::from_parts(parts.iter().map(ToString::to_string).collect())
                .expect("a name");
            assert_eq!(
                SqlName::parse(&name.to_string()),
                Ok(name.clone()),
                "{name}"
            );
        }
    }

    #[test]
    fn a_named_catalog_keeps_its_own_namespaces() {
        let name = SqlName::parse("lake.public.sales.orders").expect("a name");
        assert_eq!(name.catalog(), Some("lake"));
        assert_eq!(
            name.key_in_named_catalog(),
            Some(TableIdentifier::new(
                vec!["public".to_string(), "sales".to_string()],
                "orders".to_string()
            ))
        );
        assert_eq!(
            SqlName::parse("shop.t")
                .expect("a name")
                .key_in_named_catalog(),
            None
        );
    }
}
