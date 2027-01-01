// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The `search_path` of a connection.
//!
//! An unqualified name stands for a table of `public` and of no other schema, so a path
//! may name `public`, `pg_catalog` (which PostgreSQL reads first in any case) and
//! `"$user"`, which has no schema here. A path without `public` hides the unqualified
//! names of tables: pg_dump and careful clients set the empty path and qualify each name.

use std::collections::HashSet;
use std::ops::ControlFlow;

use proximadb_catalog::sql_name::PUBLIC_SCHEMA;
use sqlparser::ast::{
    CopySource, Ident, ObjectName, ObjectNamePart, ObjectType, Query, Statement, TableFactor,
    Visit, Visitor,
};
use sqlparser::dialect::{GenericDialect, PostgreSqlDialect};
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::services::catalog_introspection::system_relation;

const PG_CATALOG: &str = "pg_catalog";

/// The path of a session that set none, as PostgreSQL writes it.
pub(super) const DEFAULT_SEARCH_PATH: &str = "\"$user\", public";

/// A path that this server can follow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SearchPath {
    /// As `SHOW search_path` answers it.
    text: String,
    schemas: Vec<String>,
}

/// What a statement gets that the path does not let run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Refusal {
    /// `<SQLSTATE>: <message>`
    Error(String),
    /// `IF EXISTS` of tables that the path does not show: done, with this command tag.
    NothingToDo(&'static str),
}

impl SearchPath {
    /// The path of `set_config`, the startup packet and the session's own record: a list of
    /// names in one text, kept as it is written. The error is `<SQLSTATE>: <message>`.
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        let malformed =
            || format!("22023: invalid value for parameter \"search_path\": \"{text}\"");
        let mut schemas = Vec::new();
        let mut rest = text.trim_start();
        while !rest.is_empty() || !schemas.is_empty() {
            let after = if let Some(quoted) = rest.strip_prefix('"') {
                let mut name = String::new();
                let mut chars = quoted.char_indices().peekable();
                let end = loop {
                    match chars.next() {
                        Some((_, '"')) if chars.next_if(|(_, next)| *next == '"').is_some() => {
                            name.push('"');
                        }
                        Some((at, '"')) => break at + 1,
                        Some((_, other)) => name.push(other),
                        None => return Err(malformed()),
                    }
                };
                schemas.push(name);
                &quoted[end..]
            } else {
                let end = rest
                    .find(|c: char| c == ',' || c.is_whitespace())
                    .unwrap_or(rest.len());
                if end == 0 {
                    return Err(malformed());
                }
                schemas.push(rest[..end].to_ascii_lowercase());
                &rest[end..]
            };
            let after = after.trim_start();
            if after.is_empty() {
                break;
            }
            rest = after.strip_prefix(',').ok_or_else(malformed)?.trim_start();
        }
        Self {
            text: text.to_string(),
            schemas,
        }
        .supported()
    }

    /// The path of `SET search_path TO <value>`: names and literals between commas, each
    /// literal one name whatever it holds.
    pub(super) fn of_set(value: &str) -> Result<Self, String> {
        let malformed = || format!("42601: syntax error in the value of search_path: {value}");
        let tokens = Tokenizer::new(&GenericDialect {}, value)
            .tokenize()
            .map_err(|_| malformed())?;
        let mut schemas = Vec::new();
        let mut name_is_next = true;
        for token in tokens {
            let name = match token {
                Token::Whitespace(_) | Token::EOF => continue,
                Token::Comma if !name_is_next => {
                    name_is_next = true;
                    continue;
                }
                Token::Word(word) if word.quote_style.is_some() => word.value,
                Token::Word(word) => word.value.to_ascii_lowercase(),
                Token::SingleQuotedString(text)
                | Token::EscapedStringLiteral(text)
                | Token::UnicodeStringLiteral(text) => text,
                Token::DollarQuotedString(text) => text.value,
                _ => return Err(malformed()),
            };
            if !name_is_next {
                return Err(malformed());
            }
            schemas.push(name);
            name_is_next = false;
        }
        if name_is_next {
            return Err(malformed());
        }
        let shown: Vec<String> = schemas.iter().map(|name| quoted_if_needed(name)).collect();
        Self {
            text: shown.join(", "),
            schemas,
        }
        .supported()
    }

    fn supported(self) -> Result<Self, String> {
        // PostgreSQL skips a schema that does not exist, and the empty name stands for none.
        let other = self
            .schemas
            .iter()
            .find(|name| !matches!(name.as_str(), "" | "$user" | PUBLIC_SCHEMA | PG_CATALOG));
        match other {
            None => Ok(self),
            Some(other) => Err(format!(
                "0A000: search_path cannot name schema \"{other}\": an unqualified name is \
                 looked up in public only; write the schema with the name of the table"
            )),
        }
    }

    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// `current_schemas(implicit)`: the schemas of the path, each once, and with `implicit`
    /// the catalog before them when the path does not place it.
    pub(super) fn schemas(&self, implicit: bool) -> Vec<&str> {
        let mut schemas = Vec::new();
        if implicit && !self.schemas.iter().any(|name| name == PG_CATALOG) {
            schemas.push(PG_CATALOG);
        }
        for name in &self.schemas {
            if matches!(name.as_str(), PUBLIC_SCHEMA | PG_CATALOG)
                && !schemas.contains(&name.as_str())
            {
                schemas.push(name);
            }
        }
        schemas
    }

    /// `current_schema()`: where an unqualified new table is made.
    pub(super) fn current_schema(&self) -> Option<&str> {
        self.schemas(false).first().copied()
    }

    /// What `sql` gets instead of running, because of the names it leaves unqualified.
    pub(super) fn refusal(&self, sql: &str) -> Option<Refusal> {
        let current = self.current_schema();
        if current == Some(PUBLIC_SCHEMA) {
            return None;
        }
        let shows_tables = self.schemas(false).contains(&PUBLIC_SCHEMA);
        let error =
            |code: &str, message: String| Some(Refusal::Error(format!("{code}: {message}")));
        let Some(statement) = parse_statement(sql) else {
            return if shows_tables || super::protocol::is_session_statement(sql) {
                None
            } else {
                error(
                    "0A000",
                    "the names in this statement cannot be read, and search_path does not name \
                     public; run it with public in search_path"
                        .to_string(),
                )
            };
        };
        let created = match &statement {
            Statement::CreateTable(create) => Some(&create.name),
            Statement::CreateView(create) => Some(&create.name),
            _ => None,
        };
        if let Some(name) = created.and_then(unqualified) {
            return match current {
                Some(schema) => error(
                    "42501",
                    format!("permission denied to create \"{schema}.{name}\""),
                ),
                None => error(
                    "3F000",
                    "no schema has been selected to create in".to_string(),
                ),
            };
        }
        if shows_tables {
            return None;
        }

        let (hidden, if_exists) = match &statement {
            Statement::Drop {
                object_type,
                if_exists,
                names,
                ..
            } => {
                let (tag, code, kind) = match object_type {
                    ObjectType::Table => ("DROP TABLE", "42P01", "table"),
                    ObjectType::View => ("DROP VIEW", "42P01", "view"),
                    ObjectType::Index => ("DROP INDEX", "42704", "index"),
                    _ => return None,
                };
                let hidden: Vec<String> = names.iter().filter_map(unqualified).collect();
                if *if_exists && !hidden.is_empty() && hidden.len() < names.len() {
                    return error(
                        "0A000",
                        "DROP … IF EXISTS of qualified and unqualified names needs public in \
                         search_path"
                            .to_string(),
                    );
                }
                let hidden = hidden.into_iter().next();
                if let (Some(name), false) = (&hidden, *if_exists) {
                    return error(code, format!("{kind} \"{name}\" does not exist"));
                }
                (hidden, if_exists.then_some(tag))
            }
            Statement::AlterTable(alter) => (
                unqualified(&alter.name),
                alter.if_exists.then_some("ALTER TABLE"),
            ),
            Statement::Copy {
                source: CopySource::Table { table_name, .. },
                ..
            } => (unqualified(table_name), None),
            _ => (None, None),
        };
        let hidden = hidden.or_else(|| {
            let relations = Relations::of(&statement);
            relations.iter().find_map(unqualified)
        })?;
        match if_exists {
            Some(tag) => Some(Refusal::NothingToDo(tag)),
            None => error("42P01", format!("relation \"{hidden}\" does not exist")),
        }
    }
}

impl Default for SearchPath {
    fn default() -> Self {
        Self {
            text: DEFAULT_SEARCH_PATH.to_string(),
            schemas: vec!["$user".to_string(), PUBLIC_SCHEMA.to_string()],
        }
    }
}

/// The path that the `options` of a startup packet set: `-c name=value` or `--name=value`,
/// between spaces that a backslash escapes. The last one counts.
pub(super) fn of_startup_options(options: &str) -> Option<String> {
    let mut words = vec![String::new()];
    let mut chars = options.chars();
    while let Some(next) = chars.next() {
        match next {
            '\\' => words.last_mut()?.extend(chars.next()),
            next if next.is_whitespace() => words.push(String::new()),
            next => words.last_mut()?.push(next),
        }
    }
    let mut path = None;
    let mut words = words.into_iter().filter(|word| !word.is_empty());
    while let Some(word) = words.next() {
        let setting = if word == "-c" {
            words.next()
        } else {
            word.strip_prefix("--")
                .or_else(|| word.strip_prefix("-c"))
                .map(str::to_string)
        };
        if let Some(setting) = setting
            && let Some((name, value)) = setting.split_once('=')
            && name.replace('-', "_").eq_ignore_ascii_case("search_path")
        {
            path = Some(value.to_string());
        }
    }
    path
}

/// A name of the path as PostgreSQL shows it after a `SET`. Of the names that a path can
/// hold here, only `$user` and the empty one need quotes.
fn quoted_if_needed(name: &str) -> String {
    let plain = !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    if plain {
        name.to_string()
    } else {
        format!("\"{}\"", name.replace('"', "\"\""))
    }
}

fn folded(ident: &Ident) -> String {
    match ident.quote_style {
        Some(_) => ident.value.clone(),
        None => ident.value.to_ascii_lowercase(),
    }
}

/// The name of a user's relation that is written without its schema.
fn unqualified(name: &ObjectName) -> Option<String> {
    match name.0.as_slice() {
        [ObjectNamePart::Identifier(table)] if system_relation(name).is_none() => {
            Some(folded(table))
        }
        _ => None,
    }
}

/// The one statement in `sql`, by either dialect: only PostgreSQL's reads a distance
/// operator, and only the generic one some of this server's own syntax.
fn parse_statement(sql: &str) -> Option<Statement> {
    // The parser takes `COPY … FROM STDIN` only with its semicolon.
    let sql = format!("{sql}\n;");
    let mut statements = Parser::parse_sql(&PostgreSqlDialect {}, &sql)
        .or_else(|_| Parser::parse_sql(&GenericDialect {}, &sql))
        .ok()?;
    let statement = statements.pop()?;
    statements.is_empty().then_some(statement)
}

/// The tables and collections that `sql` names. `None`: it is not one SQL statement.
pub(super) fn user_relations(sql: &str) -> Option<Vec<ObjectName>> {
    parse_statement(sql).map(|statement| Relations::of(&statement))
}

/// The names of a statement that stand where a relation does.
#[derive(Default)]
struct Relations {
    named: Vec<ObjectName>,
    /// The names of `WITH` queries, which no schema holds.
    with_queries: HashSet<String>,
    functions: HashSet<ObjectName>,
}

impl Relations {
    /// The relations of users: no `WITH` query, table function or system relation.
    fn of(statement: &Statement) -> Vec<ObjectName> {
        let mut found = Self::default();
        let _ = statement.visit(&mut found);
        let Self {
            mut named,
            with_queries,
            functions,
        } = found;
        named.retain(|name| {
            system_relation(name).is_none()
                && !functions.contains(name)
                && !unqualified(name).is_some_and(|name| with_queries.contains(&name))
        });
        named
    }
}

impl Visitor for Relations {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
        if let Some(with) = &query.with {
            let names = with.cte_tables.iter().map(|cte| folded(&cte.alias.name));
            self.with_queries.extend(names);
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, table: &TableFactor) -> ControlFlow<()> {
        if let TableFactor::Table {
            name,
            args: Some(_),
            ..
        } = table
        {
            self.functions.insert(name.clone());
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_relation(&mut self, name: &ObjectName) -> ControlFlow<()> {
        self.named.push(name.clone());
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The path as `SHOW` answers it and its schemas, or the SQLSTATE of the refusal.
    fn answer(path: Result<SearchPath, String>) -> String {
        match path {
            Ok(path) => format!("{} = {}", path.text(), path.schemas(true).join(",")),
            Err(refusal) => refusal[..5].to_string(),
        }
    }

    /// Recorded from PostgreSQL 19, but for the paths that name another schema.
    #[test]
    fn a_path_is_a_list_of_names() {
        for (text, expected) in [
            ("", " = pg_catalog"),
            ("public", "public = pg_catalog,public"),
            (
                "\"$user\",  public",
                "\"$user\",  public = pg_catalog,public",
            ),
            ("PUBLIC", "PUBLIC = pg_catalog,public"),
            (
                "public, pg_catalog",
                "public, pg_catalog = public,pg_catalog",
            ),
            ("public, public", "public, public = pg_catalog,public"),
            ("\"public\"", "\"public\" = pg_catalog,public"),
            ("\"\"", "\"\" = pg_catalog"),
            ("\"PUBLIC\"", "0A000"),
            ("sales, public", "0A000"),
            ("\"public, x\"", "0A000"),
            ("public,,x", "22023"),
            ("public,", "22023"),
            (",", "22023"),
            ("\"public", "22023"),
            ("public x", "22023"),
        ] {
            assert_eq!(answer(SearchPath::parse(text)), expected, "{text:?}");
        }
        for (value, expected) in [
            ("\"$user\", public", "\"$user\", public = pg_catalog,public"),
            (
                "Public, PG_CATALOG",
                "public, pg_catalog = public,pg_catalog",
            ),
            ("'public'", "public = pg_catalog,public"),
            ("$$public$$", "public = pg_catalog,public"),
            ("''", "\"\" = pg_catalog"),
            ("'public, x'", "0A000"),
            ("'PUBLIC'", "0A000"),
            ("sales", "0A000"),
            ("public,", "42601"),
            ("public pg_catalog", "42601"),
            ("", "42601"),
        ] {
            assert_eq!(answer(SearchPath::of_set(value)), expected, "{value:?}");
        }
        let default = SearchPath::default();
        assert_eq!(SearchPath::parse(default.text()), Ok(default));
    }

    #[test]
    fn a_path_in_the_startup_options_is_found() {
        for (options, expected) in [
            ("-c search_path=public", Some("public")),
            ("-csearch_path=a --search-path=b", Some("b")),
            (
                "-c geqo=off -c search_path=\"$user\",\\ public",
                Some("\"$user\", public"),
            ),
            ("-c statement_timeout=5", None),
            ("", None),
        ] {
            assert_eq!(
                of_startup_options(options).as_deref(),
                expected,
                "{options}"
            );
        }
    }

    #[test]
    fn a_path_without_public_hides_unqualified_names() {
        let empty = SearchPath::parse("").expect("the empty path");
        for (sql, expected) in [
            ("SELECT * FROM t", "42P01"),
            ("SELECT * FROM public.t", "runs"),
            (
                "SELECT id FROM public.t ORDER BY v <-> '[1]' LIMIT 1",
                "runs",
            ),
            ("SELECT id FROM t ORDER BY v <=> '[1]' LIMIT 1", "42P01"),
            (
                "SELECT * FROM public.t WHERE a IN (SELECT a FROM u)",
                "42P01",
            ),
            ("SELECT 1", "runs"),
            ("SELECT * FROM pg_type", "runs"),
            ("SELECT * FROM vector_search('public.t', '[1]', 5)", "runs"),
            ("WITH c AS (SELECT 1 AS a) SELECT * FROM c", "runs"),
            ("INSERT INTO t VALUES (1)", "42P01"),
            ("UPDATE t SET a = 1", "42P01"),
            ("DELETE FROM t", "42P01"),
            ("TRUNCATE t", "42P01"),
            ("COPY t FROM STDIN", "42P01"),
            ("COPY public.t (id) TO STDOUT", "runs"),
            ("CREATE TABLE t (id INT)", "3F000"),
            ("CREATE TABLE IF NOT EXISTS t (id INT)", "3F000"),
            ("CREATE TABLE public.t (id INT)", "runs"),
            ("CREATE SCHEMA shop", "runs"),
            ("DROP SCHEMA shop CASCADE", "runs"),
            ("CREATE INDEX i ON t (id)", "42P01"),
            ("DROP TABLE t", "42P01"),
            ("DROP TABLE IF EXISTS t", "DROP TABLE"),
            ("DROP TABLE IF EXISTS public.t", "runs"),
            ("DROP TABLE IF EXISTS t, public.u", "0A000"),
            ("DROP INDEX i", "42704"),
            ("ALTER TABLE t ADD COLUMN x INT", "42P01"),
            ("ALTER TABLE IF EXISTS t ADD COLUMN x INT", "ALTER TABLE"),
            ("ALTER TABLE t MATERIALIZE", "0A000"),
            ("RESET ALL", "runs"),
            ("CLOSE ALL", "runs"),
            ("UNLISTEN *", "runs"),
            ("DISCARD ALL", "runs"),
        ] {
            let got = match empty.refusal(sql) {
                None => "runs".to_string(),
                Some(Refusal::NothingToDo(tag)) => tag.to_string(),
                Some(Refusal::Error(error)) => error[..5].to_string(),
            };
            assert_eq!(got, expected, "{sql}");
        }

        let catalog_first = SearchPath::parse("pg_catalog, public").expect("a path");
        assert_eq!(catalog_first.current_schema(), Some("pg_catalog"));
        assert_eq!(catalog_first.refusal("SELECT * FROM t"), None);
        assert_eq!(
            catalog_first.refusal("CREATE TABLE t (id INT)"),
            Some(Refusal::Error(
                "42501: permission denied to create \"pg_catalog.t\"".to_string()
            ))
        );
        let default = SearchPath::default();
        assert_eq!(default.refusal("CREATE TABLE t (id INT)"), None);
    }

    #[test]
    fn the_relations_of_a_statement_are_the_users() {
        for (sql, expected) in [
            ("SELECT count(*) FROM t", Some("t")),
            (
                "SELECT * FROM a JOIN shop.\"B\" ON true WHERE x IN (SELECT y FROM c)",
                Some("a shop.\"B\" c"),
            ),
            ("WITH w AS (SELECT * FROM t) SELECT * FROM W", Some("t")),
            ("SELECT * FROM pg_catalog.generate_series(1, 2)", Some("")),
            ("SELECT * FROM pg_type, information_schema.tables", Some("")),
            ("SELECT 1", Some("")),
            ("SELECT * FROM t WHERE", None),
        ] {
            let names = user_relations(sql).map(|names| {
                let names: Vec<_> = names.iter().map(ToString::to_string).collect();
                names.join(" ")
            });
            assert_eq!(names.as_deref(), expected, "{sql}");
        }
    }
}
