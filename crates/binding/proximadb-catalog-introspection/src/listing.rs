//! One `SELECT` over one listing: its condition, columns, order and limit.
//!
//! A listing is text in every cell, so a comparison is one of texts. What a query asks
//! beyond this is refused: a condition that is left out would answer rows it excludes.

use std::cmp::Ordering;
use std::fmt::Display;
use std::ops::ControlFlow;

use sqlparser::ast::{
    BinaryOperator, DataType, Distinct, Expr, Function, FunctionArg, FunctionArgExpr,
    FunctionArguments, GroupByExpr, Ident, LimitClause, ObjectName, ObjectNamePart, OrderByExpr,
    OrderByKind, OrderBySort, Select, SelectItem, SetExpr, Statement, TableFactor, UnaryOperator,
    Value, visit_relations_mut,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;

use crate::CatalogIntrospectionResult;

/// The tables and views of PostgreSQL 19's `pg_catalog`, sorted. An unqualified name in
/// this list is the catalog's, whatever tables the user has.
const SYSTEM_RELATIONS: &[&str] = &[
    "pg_aggregate",
    "pg_aios",
    "pg_am",
    "pg_amop",
    "pg_amproc",
    "pg_attrdef",
    "pg_attribute",
    "pg_auth_members",
    "pg_authid",
    "pg_available_extension_versions",
    "pg_available_extensions",
    "pg_backend_memory_contexts",
    "pg_cast",
    "pg_class",
    "pg_collation",
    "pg_config",
    "pg_constraint",
    "pg_conversion",
    "pg_cursors",
    "pg_database",
    "pg_db_role_setting",
    "pg_default_acl",
    "pg_depend",
    "pg_description",
    "pg_dsm_registry_allocations",
    "pg_enum",
    "pg_event_trigger",
    "pg_extension",
    "pg_file_settings",
    "pg_foreign_data_wrapper",
    "pg_foreign_server",
    "pg_foreign_table",
    "pg_group",
    "pg_hba_file_rules",
    "pg_ident_file_mappings",
    "pg_index",
    "pg_indexes",
    "pg_inherits",
    "pg_init_privs",
    "pg_language",
    "pg_largeobject",
    "pg_largeobject_metadata",
    "pg_locks",
    "pg_matviews",
    "pg_namespace",
    "pg_opclass",
    "pg_operator",
    "pg_opfamily",
    "pg_parameter_acl",
    "pg_partitioned_table",
    "pg_policies",
    "pg_policy",
    "pg_prepared_statements",
    "pg_prepared_xacts",
    "pg_proc",
    "pg_publication",
    "pg_publication_namespace",
    "pg_publication_rel",
    "pg_publication_sequences",
    "pg_publication_tables",
    "pg_range",
    "pg_replication_origin",
    "pg_replication_origin_status",
    "pg_replication_slots",
    "pg_rewrite",
    "pg_roles",
    "pg_rules",
    "pg_seclabel",
    "pg_seclabels",
    "pg_sequence",
    "pg_sequences",
    "pg_settings",
    "pg_shadow",
    "pg_shdepend",
    "pg_shdescription",
    "pg_shmem_allocations",
    "pg_shmem_allocations_numa",
    "pg_shseclabel",
    "pg_stat_activity",
    "pg_stat_all_indexes",
    "pg_stat_all_tables",
    "pg_stat_archiver",
    "pg_stat_autovacuum_scores",
    "pg_stat_bgwriter",
    "pg_stat_checkpointer",
    "pg_stat_database",
    "pg_stat_database_conflicts",
    "pg_stat_gssapi",
    "pg_stat_io",
    "pg_stat_lock",
    "pg_stat_progress_analyze",
    "pg_stat_progress_basebackup",
    "pg_stat_progress_cluster",
    "pg_stat_progress_copy",
    "pg_stat_progress_create_index",
    "pg_stat_progress_repack",
    "pg_stat_progress_vacuum",
    "pg_stat_recovery",
    "pg_stat_recovery_prefetch",
    "pg_stat_replication",
    "pg_stat_replication_slots",
    "pg_stat_slru",
    "pg_stat_ssl",
    "pg_stat_subscription",
    "pg_stat_subscription_stats",
    "pg_stat_sys_indexes",
    "pg_stat_sys_tables",
    "pg_stat_user_functions",
    "pg_stat_user_indexes",
    "pg_stat_user_tables",
    "pg_stat_wal",
    "pg_stat_wal_receiver",
    "pg_stat_xact_all_tables",
    "pg_stat_xact_sys_tables",
    "pg_stat_xact_user_functions",
    "pg_stat_xact_user_tables",
    "pg_statio_all_indexes",
    "pg_statio_all_sequences",
    "pg_statio_all_tables",
    "pg_statio_sys_indexes",
    "pg_statio_sys_sequences",
    "pg_statio_sys_tables",
    "pg_statio_user_indexes",
    "pg_statio_user_sequences",
    "pg_statio_user_tables",
    "pg_statistic",
    "pg_statistic_ext",
    "pg_statistic_ext_data",
    "pg_stats",
    "pg_stats_ext",
    "pg_stats_ext_exprs",
    "pg_subscription",
    "pg_subscription_rel",
    "pg_tables",
    "pg_tablespace",
    "pg_timezone_abbrevs",
    "pg_timezone_names",
    "pg_transform",
    "pg_trigger",
    "pg_ts_config",
    "pg_ts_config_map",
    "pg_ts_dict",
    "pg_ts_parser",
    "pg_ts_template",
    "pg_type",
    "pg_user",
    "pg_user_mapping",
    "pg_user_mappings",
    "pg_views",
    "pg_wait_events",
];

/// Whether an unqualified relation name is one of `pg_catalog`.
pub fn is_system_relation(name: &str) -> bool {
    SYSTEM_RELATIONS.binary_search(&name).is_ok()
}

/// `name` as `schema.relation` when it names a relation of the system catalogs.
pub fn system_relation(name: &ObjectName) -> Option<(String, String)> {
    let mut parts = Vec::with_capacity(name.0.len());
    for part in &name.0 {
        let ObjectNamePart::Identifier(ident) = part else {
            return None;
        };
        parts.push(folded(ident));
    }
    match parts.as_slice() {
        [relation] if is_system_relation(relation) => {
            Some(("pg_catalog".to_string(), relation.clone()))
        }
        [schema, relation]
            if matches!(
                schema.as_str(),
                "pg_catalog" | "information_schema" | "xcatalog" | "proximadb_catalog"
            ) =>
        {
            Some((schema.clone(), relation.clone()))
        }
        _ => None,
    }
}

/// `sql` with every system relation written `schema.relation`, so that one spelling of
/// each is enough to know it by; `None` when it is not SQL.
pub fn qualify_system_relations(sql: &str) -> Option<String> {
    let mut statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
    let _ = visit_relations_mut(&mut statements, |name| {
        if let Some((schema, relation)) = system_relation(name) {
            *name = ObjectName::from(vec![Ident::new(schema), Ident::new(relation)]);
        }
        ControlFlow::<()>::Continue(())
    });
    let texts: Vec<String> = statements.iter().map(ToString::to_string).collect();
    Some(texts.join("; "))
}

/// The name an identifier stands for: a quoted one is exact.
fn folded(ident: &Ident) -> String {
    match ident.quote_style {
        Some(_) => ident.value.clone(),
        None => ident.value.to_ascii_lowercase(),
    }
}

fn unsupported(part: impl Display) -> String {
    format!("0A000: a query of a catalog view cannot use {part}")
}

/// A `SELECT` that reads one system relation and nothing else.
pub(crate) struct ListingQuery {
    /// `schema.relation`
    pub(crate) relation: String,
    /// The names a column may be qualified with.
    qualifiers: Vec<String>,
    select: Select,
    order_by: Vec<OrderByExpr>,
    limit: Option<LimitClause>,
}

/// One column of the answer.
struct Output {
    label: String,
    data_type: String,
    expr: Expr,
}

/// The rows of a listing, and what a name in a query stands for.
struct Listing<'a> {
    query: &'a ListingQuery,
    columns: &'a [String],
    types: &'a [String],
    current_schema: Option<&'a str>,
}

impl ListingQuery {
    pub(crate) fn parse(sql: &str) -> Option<Self> {
        let mut statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
        let (Some(Statement::Query(query)), true) = (statements.pop(), statements.is_empty())
        else {
            return None;
        };
        let query = *query;
        if query.with.is_some()
            || query.fetch.is_some()
            || !query.locks.is_empty()
            || !query.pipe_operators.is_empty()
        {
            return None;
        }
        let order_by = match query.order_by.map(|order| order.kind) {
            None => Vec::new(),
            Some(OrderByKind::Expressions(exprs)) => exprs,
            Some(OrderByKind::All(_)) => return None,
        };
        let SetExpr::Select(select) = *query.body else {
            return None;
        };
        let [from] = select.from.as_slice() else {
            return None;
        };
        let TableFactor::Table {
            name,
            alias,
            args: None,
            ..
        } = &from.relation
        else {
            return None;
        };
        if !from.joins.is_empty() {
            return None;
        }
        let (schema, relation) = system_relation(name)?;
        let qualifiers = match alias {
            Some(alias) => vec![folded(&alias.name)],
            None => vec![relation.clone(), format!("{schema}.{relation}")],
        };
        Some(Self {
            relation: format!("{schema}.{relation}"),
            qualifiers,
            select: *select,
            order_by,
            limit: query.limit_clause,
        })
    }

    /// The answer over the rows of the relation, or a refusal, `<SQLSTATE>: <message>`.
    pub(crate) fn over(
        &self,
        listing: CatalogIntrospectionResult,
        current_schema: Option<&str>,
    ) -> Result<CatalogIntrospectionResult, String> {
        let names = Listing {
            query: self,
            columns: &listing.columns,
            types: &listing.column_types,
            current_schema,
        };
        let select = &self.select;
        let grouped = match &select.group_by {
            GroupByExpr::Expressions(exprs, modifiers) => {
                !exprs.is_empty() || !modifiers.is_empty()
            }
            GroupByExpr::All(_) => true,
        };
        if grouped || select.having.is_some() || select.qualify.is_some() {
            return Err(unsupported("GROUP BY, HAVING or QUALIFY"));
        }
        if select.into.is_some() || select.top.is_some() || select.prewhere.is_some() {
            return Err(unsupported("this form of SELECT"));
        }

        // The condition is read once without a row: a name that does not exist is an error
        // also where there is nothing to list.
        let mut kept = Vec::new();
        if let Some(condition) = &select.selection {
            names.holds(condition, &vec![String::new(); listing.columns.len()])?;
        }
        for row in &listing.rows {
            let holds = match &select.selection {
                Some(condition) => names.holds(condition, row)? == Some(true),
                None => true,
            };
            if holds {
                kept.push(row);
            }
        }

        if let [SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. }] =
            select.projection.as_slice()
            && let Expr::Function(function) = expr
            && function_name(function).as_deref() == Some("count")
        {
            let counted = names.count(function, &kept)?;
            if !self.order_by.is_empty() {
                return Err(unsupported("ORDER BY with count"));
            }
            return self.limited(CatalogIntrospectionResult {
                columns: vec![label(&select.projection[0], "count")],
                column_types: vec!["int8".to_string()],
                rows: vec![vec![counted.to_string()]],
            });
        }

        let outputs = names.outputs()?;
        let mut keyed = Vec::with_capacity(kept.len());
        let order = self
            .order_by
            .iter()
            .map(|order| names.order_key(order, &outputs))
            .collect::<Result<Vec<_>, _>>()?;
        for row in kept {
            let mut keys = Vec::with_capacity(order.len());
            for (expr, _) in &order {
                keys.push(names.text(expr, row)?);
            }
            keyed.push((keys, row));
        }
        keyed.sort_by(|(a, _), (b, _)| {
            a.iter()
                .zip(b)
                .zip(&order)
                .map(|((a, b), (_, descending))| {
                    let ordering = compare(a.as_deref(), b.as_deref());
                    if *descending {
                        ordering.reverse()
                    } else {
                        ordering
                    }
                })
                .find(|ordering| ordering.is_ne())
                .unwrap_or(Ordering::Equal)
        });

        let mut rows = Vec::with_capacity(keyed.len());
        for (_, row) in keyed {
            let mut cells = Vec::with_capacity(outputs.len());
            for output in &outputs {
                cells.push(names.text(&output.expr, row)?.unwrap_or_default());
            }
            rows.push(cells);
        }
        match &select.distinct {
            None | Some(Distinct::All) => {}
            Some(Distinct::Distinct) => {
                let mut seen = std::collections::BTreeSet::new();
                rows.retain(|row| seen.insert(row.clone()));
            }
            Some(_) => return Err(unsupported("DISTINCT ON")),
        }
        let (columns, column_types) = outputs
            .into_iter()
            .map(|output| (output.label, output.data_type))
            .unzip();
        self.limited(CatalogIntrospectionResult {
            columns,
            column_types,
            rows,
        })
    }

    fn limited(
        &self,
        mut result: CatalogIntrospectionResult,
    ) -> Result<CatalogIntrospectionResult, String> {
        let number = |expr: &Expr| match literal(expr) {
            Some(Some(text)) => text
                .parse::<usize>()
                .map_err(|_| unsupported(format!("LIMIT or OFFSET {expr}"))),
            _ => Err(unsupported(format!("LIMIT or OFFSET {expr}"))),
        };
        let (limit, offset) = match &self.limit {
            None => return Ok(result),
            Some(LimitClause::LimitOffset {
                limit,
                offset,
                limit_by,
            }) if limit_by.is_empty() => (
                limit.as_ref().map(number).transpose()?,
                offset.as_ref().map(|o| number(&o.value)).transpose()?,
            ),
            Some(_) => return Err(unsupported("this form of LIMIT")),
        };
        result.rows = result
            .rows
            .into_iter()
            .skip(offset.unwrap_or(0))
            .take(limit.unwrap_or(usize::MAX))
            .collect();
        Ok(result)
    }
}

impl Listing<'_> {
    fn outputs(&self) -> Result<Vec<Output>, String> {
        let mut outputs = Vec::new();
        for item in &self.query.select.projection {
            let expr = match item {
                SelectItem::Wildcard(_) => {
                    for (column, data_type) in self.columns.iter().zip(self.types) {
                        outputs.push(Output {
                            label: column.clone(),
                            data_type: data_type.clone(),
                            expr: Expr::Identifier(Ident::with_quote('"', column)),
                        });
                    }
                    continue;
                }
                SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => expr,
                other => return Err(unsupported(other)),
            };
            let (name, data_type) = match expr {
                Expr::Identifier(_) | Expr::CompoundIdentifier(_) => {
                    let index = self.column(expr)?;
                    (self.columns[index].clone(), self.types[index].clone())
                }
                Expr::Value(value) if matches!(value.value, Value::Number(..)) => {
                    ("?column?".to_string(), "int4".to_string())
                }
                Expr::Function(function) => (
                    function_name(function).unwrap_or_default(),
                    "text".to_string(),
                ),
                Expr::Cast { expr, .. } => match self.column(expr) {
                    Ok(index) => (self.columns[index].clone(), "text".to_string()),
                    Err(_) => ("?column?".to_string(), "text".to_string()),
                },
                _ => ("?column?".to_string(), "text".to_string()),
            };
            // An expression that cannot be answered is an error also without rows.
            self.text(expr, &vec![String::new(); self.columns.len()])?;
            outputs.push(Output {
                label: label(item, &name),
                data_type,
                expr: expr.clone(),
            });
        }
        Ok(outputs)
    }

    /// The expression to sort by, and whether the order is descending. As in PostgreSQL a
    /// number is a position, and a name is a column of the answer before one of the view.
    fn order_key(&self, order: &OrderByExpr, outputs: &[Output]) -> Result<(Expr, bool), String> {
        let descending = match &order.options.sort {
            None | Some(OrderBySort::Asc) => false,
            Some(OrderBySort::Desc) => true,
            Some(_) => return Err(unsupported(order)),
        };
        if order.options.nulls_first.is_some() || order.with_fill.is_some() {
            return Err(unsupported(order));
        }
        let expr = match &order.expr {
            Expr::Value(_) => literal(&order.expr)
                .flatten()
                .and_then(|text| text.parse::<usize>().ok())
                .and_then(|position| outputs.get(position.checked_sub(1)?))
                .map(|output| output.expr.clone())
                .ok_or_else(|| {
                    format!("42P10: ORDER BY {} is not in the select list", order.expr)
                })?,
            Expr::Identifier(name) => outputs
                .iter()
                .find(|output| output.label == folded(name))
                .map_or_else(|| order.expr.clone(), |output| output.expr.clone()),
            expr => expr.clone(),
        };
        self.text(&expr, &vec![String::new(); self.columns.len()])?;
        Ok((expr, descending))
    }

    fn count(&self, function: &Function, rows: &[&Vec<String>]) -> Result<usize, String> {
        match argument(function) {
            Some(FunctionArgExpr::Wildcard) => Ok(rows.len()),
            Some(FunctionArgExpr::Expr(expr)) => {
                let mut counted = 0;
                for row in rows {
                    counted += usize::from(self.text(expr, row)?.is_some());
                }
                Ok(counted)
            }
            _ => Err(unsupported(function)),
        }
    }

    fn column(&self, expr: &Expr) -> Result<usize, String> {
        let (qualifier, name) = match expr {
            Expr::Identifier(name) => (None, folded(name)),
            Expr::CompoundIdentifier(parts) => match parts.split_last() {
                Some((name, qualifier)) => (
                    Some(qualifier.iter().map(folded).collect::<Vec<_>>().join(".")),
                    folded(name),
                ),
                None => return Err(unsupported(expr)),
            },
            _ => return Err(unsupported(expr)),
        };
        if let Some(qualifier) = qualifier
            && !self.query.qualifiers.contains(&qualifier)
        {
            return Err(format!(
                "42P01: missing FROM-clause entry for table \"{qualifier}\""
            ));
        }
        self.columns
            .iter()
            .position(|column| *column == name)
            .ok_or_else(|| format!("42703: column \"{name}\" does not exist"))
    }

    /// The text of an expression in a row; `None` is NULL.
    fn text(&self, expr: &Expr, row: &[String]) -> Result<Option<String>, String> {
        if let Some(text) = literal(expr) {
            return Ok(text);
        }
        match expr {
            Expr::Nested(inner) => self.text(inner, row),
            Expr::Identifier(_) | Expr::CompoundIdentifier(_) => {
                let index = self.column(expr)?;
                Ok(row.get(index).cloned())
            }
            Expr::Cast {
                expr, data_type, ..
            } if is_text(data_type) => self.text(expr, row),
            Expr::Function(function) => {
                let argument = match argument(function) {
                    Some(FunctionArgExpr::Expr(argument)) => Some(argument),
                    _ => None,
                };
                match (function_name(function).as_deref(), argument) {
                    (Some("lower"), Some(argument)) => {
                        Ok(self.text(argument, row)?.map(|text| text.to_lowercase()))
                    }
                    (Some("upper"), Some(argument)) => {
                        Ok(self.text(argument, row)?.map(|text| text.to_uppercase()))
                    }
                    (Some("current_schema"), None) => Ok(self.current_schema.map(str::to_string)),
                    _ => Err(unsupported(function)),
                }
            }
            _ => Err(unsupported(expr)),
        }
    }

    /// Whether a condition holds in a row; `None` is NULL. Both sides of an AND or OR are
    /// read, so that a part that cannot be answered is an error in every row.
    fn holds(&self, condition: &Expr, row: &[String]) -> Result<Option<bool>, String> {
        let equal = |a: &Expr, b: &Expr| -> Result<Option<bool>, String> {
            let (a, b) = (self.text(a, row)?, self.text(b, row)?);
            Ok(a.zip(b).map(|(a, b)| a == b))
        };
        let negate = |holds: Option<bool>, negated: bool| holds.map(|holds| holds != negated);
        match condition {
            Expr::Nested(inner) => self.holds(inner, row),
            Expr::Value(value) => match value.value {
                Value::Boolean(value) => Ok(Some(value)),
                Value::Null => Ok(None),
                _ => Err(unsupported(condition)),
            },
            Expr::UnaryOp {
                op: UnaryOperator::Not,
                expr,
            } => Ok(negate(self.holds(expr, row)?, true)),
            Expr::BinaryOp { left, op, right } => match op {
                BinaryOperator::And => {
                    let (a, b) = (self.holds(left, row)?, self.holds(right, row)?);
                    Ok(match (a, b) {
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        (Some(true), Some(true)) => Some(true),
                        _ => None,
                    })
                }
                BinaryOperator::Or => {
                    let (a, b) = (self.holds(left, row)?, self.holds(right, row)?);
                    Ok(match (a, b) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    })
                }
                BinaryOperator::Eq => equal(left, right),
                BinaryOperator::NotEq => Ok(negate(equal(left, right)?, true)),
                _ => Err(unsupported(condition)),
            },
            Expr::InList {
                expr,
                list,
                negated,
            } => {
                let mut found = Some(false);
                for item in list {
                    match equal(expr, item)? {
                        Some(true) => found = Some(true),
                        None if found == Some(false) => found = None,
                        _ => {}
                    }
                }
                Ok(negate(found, *negated))
            }
            Expr::IsNull(expr) => Ok(Some(self.text(expr, row)?.is_none())),
            Expr::IsNotNull(expr) => Ok(Some(self.text(expr, row)?.is_some())),
            // `ILIKE` is `LIKE` on texts in one case.
            Expr::Like {
                negated,
                any: false,
                expr,
                pattern,
                escape_char: None,
            }
            | Expr::ILike {
                negated,
                any: false,
                expr,
                pattern,
                escape_char: None,
            } => {
                let one_case = matches!(condition, Expr::ILike { .. });
                let (text, pattern) = (self.text(expr, row)?, self.text(pattern, row)?);
                let holds = text.zip(pattern).map(|(text, pattern)| {
                    let (text, pattern) = if one_case {
                        (text.to_lowercase(), pattern.to_lowercase())
                    } else {
                        (text, pattern)
                    };
                    like(&text, &pattern)
                });
                Ok(negate(holds, *negated))
            }
            Expr::Identifier(_) | Expr::CompoundIdentifier(_) => {
                let index = self.column(condition)?;
                match self.types[index].as_str() {
                    "bool" => Ok(row.get(index).map(|text| text == "t")),
                    _ => Err(format!(
                        "42804: argument of WHERE must be type boolean, not type {}",
                        self.types[index]
                    )),
                }
            }
            _ => Err(unsupported(condition)),
        }
    }
}

/// The text of a constant; `Some(None)` is NULL.
fn literal(expr: &Expr) -> Option<Option<String>> {
    let Expr::Value(value) = expr else {
        return None;
    };
    match &value.value {
        Value::SingleQuotedString(text)
        | Value::EscapedStringLiteral(text)
        | Value::UnicodeStringLiteral(text)
        | Value::NationalStringLiteral(text) => Some(Some(text.clone())),
        Value::DollarQuotedString(text) => Some(Some(text.value.clone())),
        Value::Number(number, _) => Some(Some(number.to_string())),
        Value::Boolean(value) => Some(Some(crate::bool_str(*value).to_string())),
        Value::Null => Some(None),
        _ => None,
    }
}

/// The types whose cast leaves a text as it is.
fn is_text(data_type: &DataType) -> bool {
    match data_type {
        DataType::Text | DataType::Varchar(None) | DataType::CharacterVarying(None) => true,
        DataType::Custom(name, modifiers) => {
            modifiers.is_empty()
                && matches!(
                    name.to_string().to_ascii_lowercase().as_str(),
                    "name" | "pg_catalog.name" | "pg_catalog.text"
                )
        }
        _ => false,
    }
}

/// The name of a plain function call, without `pg_catalog`.
fn function_name(function: &Function) -> Option<String> {
    if function.over.is_some()
        || function.filter.is_some()
        || !function.within_group.is_empty()
        || !matches!(function.parameters, FunctionArguments::None)
    {
        return None;
    }
    match function.name.0.as_slice() {
        [ObjectNamePart::Identifier(name)] => Some(folded(name)),
        [
            ObjectNamePart::Identifier(schema),
            ObjectNamePart::Identifier(name),
        ] if folded(schema) == "pg_catalog" => Some(folded(name)),
        _ => None,
    }
}

/// The one argument of a function call.
fn argument(function: &Function) -> Option<&FunctionArgExpr> {
    match &function.args {
        FunctionArguments::List(list)
            if list.clauses.is_empty() && list.duplicate_treatment.is_none() =>
        {
            match list.args.as_slice() {
                [FunctionArg::Unnamed(argument)] => Some(argument),
                _ => None,
            }
        }
        _ => None,
    }
}

fn label(item: &SelectItem, name: &str) -> String {
    match item {
        SelectItem::ExprWithAlias { alias, .. } => folded(alias),
        _ => name.to_string(),
    }
}

/// Two numbers by their value, all else by the text; NULL comes last.
fn compare(a: Option<&str>, b: Option<&str>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => match (a.parse::<i64>(), b.parse::<i64>()) {
            (Ok(a), Ok(b)) => a.cmp(&b),
            _ => a.cmp(b),
        },
        (a, b) => a.is_none().cmp(&b.is_none()),
    }
}

/// `text LIKE pattern`, with the backslash as the escape character.
fn like(text: &str, pattern: &str) -> bool {
    let text: Vec<char> = text.chars().collect();
    // Which prefixes of the text the pattern read so far matches.
    let mut matched = vec![false; text.len() + 1];
    matched[0] = true;
    let mut pattern = pattern.chars();
    while let Some(next) = pattern.next() {
        if next == '%' {
            let mut any = false;
            for prefix in &mut matched {
                any |= *prefix;
                *prefix = any;
            }
            continue;
        }
        let exact = match next {
            '_' => None,
            '\\' => Some(pattern.next().unwrap_or('\\')),
            next => Some(next),
        };
        for end in (1..=text.len()).rev() {
            matched[end] = matched[end - 1] && exact.is_none_or(|exact| exact == text[end - 1]);
        }
        matched[0] = false;
    }
    matched[text.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tables() -> CatalogIntrospectionResult {
        let row = |cells: [&str; 3]| cells.map(str::to_string).to_vec();
        CatalogIntrospectionResult {
            columns: crate::str_cols(&["schemaname", "tablename", "hasindexes"]),
            column_types: crate::str_cols(&["text", "text", "bool"]),
            rows: vec![
                row(["public", "t", "t"]),
                row(["shop", "t", "f"]),
                row(["shop", "Big_t", "t"]),
            ],
        }
    }

    /// The rows, `a,b c,d`, or the SQLSTATE of the refusal.
    fn ask(sql: &str) -> String {
        let query = ListingQuery::parse(sql).unwrap_or_else(|| panic!("one relation: {sql}"));
        match query.over(tables(), Some("public")) {
            Ok(answer) => {
                assert!(answer.rows.iter().all(|r| r.len() == answer.columns.len()));
                let rows: Vec<String> = answer.rows.iter().map(|row| row.join(",")).collect();
                rows.join(" ")
            }
            Err(refusal) => refusal[..5].to_string(),
        }
    }

    #[test]
    fn a_listing_answers_the_query_and_not_more() {
        for (rest, expected) in [
            ("tablename = 't'", "public,t shop,t"),
            (
                "tablename IN ('t','p') AND schemaname <> 'public'",
                "shop,t",
            ),
            ("lower(tablename) = 'big_t'", "shop,Big_t"),
            ("tablename LIKE 'Big\\_%'", "shop,Big_t"),
            ("tablename NOT LIKE '%t'", ""),
            ("tablename ILIKE 'big%'", "shop,Big_t"),
            ("NOT (schemaname = 'shop' OR hasindexes)", ""),
            ("hasindexes AND schemaname = current_schema()", "public,t"),
            (
                "pg_tables.tablename = 't'::name AND 1 = 1",
                "public,t shop,t",
            ),
            ("tablename = NULL", ""),
            ("tablename IS NULL", ""),
            ("nosuch = 't'", "42703"),
            ("other.tablename = 't'", "42P01"),
            ("tablename", "42804"),
            ("tablename ~ '^t'", "0A000"),
            ("schemaname = 'none' AND tablename > 'a'", "0A000"),
        ] {
            let sql = format!("SELECT schemaname, tablename FROM pg_tables WHERE {rest}");
            assert_eq!(ask(&sql), expected, "{sql}");
        }
        for (sql, expected) in [
            ("SELECT count(*) FROM pg_tables", "3"),
            (
                "SELECT DISTINCT tablename FROM pg_tables ORDER BY 1",
                "Big_t t",
            ),
            (
                "SELECT tablename AS x FROM pg_catalog.pg_tables p ORDER BY p.schemaname DESC, x LIMIT 2",
                "Big_t t",
            ),
            ("SELECT * FROM \"pg_tables\" OFFSET 2", "shop,Big_t,t"),
            ("SELECT 1 FROM pg_tables WHERE hasindexes LIMIT 1", "1"),
            ("SELECT nosuch FROM pg_tables WHERE false", "42703"),
            (
                "SELECT tablename FROM pg_tables GROUP BY tablename",
                "0A000",
            ),
        ] {
            assert_eq!(ask(sql), expected, "{sql}");
        }
        assert_eq!(
            qualify_system_relations("SELECT * FROM PG_Class c, \"pg_type\", public.pg_type, t")
                .as_deref(),
            Some("SELECT * FROM pg_catalog.pg_class c, pg_catalog.pg_type, public.pg_type, t")
        );
        for sql in [
            "SELECT * FROM public.pg_tables",
            "SELECT * FROM pg_values",
            "SELECT * FROM \"PG_TABLES\"",
            "SELECT * FROM pg_tables, pg_class",
            "SELECT 1",
        ] {
            assert!(ListingQuery::parse(sql).is_none(), "{sql}");
        }
    }

    #[test]
    fn the_names_of_the_catalog_are_sorted() {
        assert!(SYSTEM_RELATIONS.is_sorted());
    }
}
