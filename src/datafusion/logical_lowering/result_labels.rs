//! Public PostgreSQL result column names are separate from internal
//! expression identifiers. Reuse the parsed top-level projection.
use datafusion::sql::sqlparser::ast::{self, DataType};

/// The first `SELECT` of a set operation: its leftmost operand, past
/// parenthesised wrappers. A loop, not a recursion: the spine of a set
/// operation is as long as the statement has operands.
pub(crate) fn leftmost_select(mut body: &ast::SetExpr) -> Option<&ast::Select> {
    use ast::SetExpr;

    loop {
        match body {
            SetExpr::Select(select) => return Some(select),
            SetExpr::SetOperation { left, .. } => body = left,
            SetExpr::Query(query) => body = query.body.as_ref(),
            _ => return None,
        }
    }
}

pub(crate) fn result_identifier(ident: &ast::Ident) -> String {
    if ident.quote_style.is_some() {
        ident.value.clone()
    } else {
        ident.value.to_ascii_lowercase()
    }
}

/// The name PostgreSQL gives the type a column is cast to.
fn type_name(data_type: &DataType) -> String {
    match data_type
        .to_string()
        .split('(')
        .next()
        .unwrap_or_default()
        .trim()
    {
        "INT" | "INTEGER" | "INT4" => "int4",
        "SMALLINT" | "INT2" => "int2",
        "BIGINT" | "INT8" => "int8",
        "REAL" | "FLOAT4" => "float4",
        "DOUBLE PRECISION" | "FLOAT8" | "FLOAT" => "float8",
        "BOOLEAN" => "bool",
        "CHARACTER VARYING" | "VARCHAR" => "varchar",
        "CHARACTER" | "CHAR" => "bpchar",
        "TIMESTAMP WITH TIME ZONE" => "timestamptz",
        "TIMESTAMP" | "TIMESTAMP WITHOUT TIME ZONE" => "timestamp",
        "TIME WITH TIME ZONE" => "timetz",
        "TIME" | "TIME WITHOUT TIME ZONE" => "time",
        "DECIMAL" | "DEC" | "NUMERIC" => "numeric",
        other => return other.to_lowercase(),
    }
    .to_string()
}

// Source column and function names survive parentheses and casts. A
// literal or arithmetic expression has no name unless an explicit cast
// supplies one. Keep duplicate public labels out of internal field lookup.
fn expression_name(mut expr: &ast::Expr) -> String {
    use ast::{Expr as E, ObjectNamePart};
    let mut cast = None;
    loop {
        match expr {
            E::Identifier(id) => return result_identifier(id),
            E::CompoundIdentifier(names) => {
                if let Some(id) = names.last() {
                    return result_identifier(id);
                } else {
                    break;
                }
            }
            E::Function(f) => {
                if let Some(ObjectNamePart::Identifier(id)) = f.name.0.last() {
                    return result_identifier(id);
                } else {
                    break;
                }
            }
            E::Cast {
                expr: inner,
                data_type,
                ..
            } => {
                cast.get_or_insert(data_type);
                expr = inner;
            }
            E::Nested(inner) => expr = inner,
            E::Substring { shorthand, .. } => {
                return if *shorthand { "substr" } else { "substring" }.into();
            }
            E::Extract { .. } => return "extract".into(),
            E::Case { .. } => return "case".into(),
            _ => break,
        }
    }
    cast.map(type_name).unwrap_or_else(|| "?column?".to_owned())
}

pub(crate) fn select_name(item: &ast::SelectItem) -> Option<String> {
    match item {
        ast::SelectItem::ExprWithAlias { alias, .. } => Some(result_identifier(alias)),
        ast::SelectItem::UnnamedExpr(expr) => Some(expression_name(expr)),
        _ => None,
    }
}

#[cfg(feature = "native-sql-tiles")]
#[derive(Debug, Default)]
pub(crate) struct Labels {
    names: Vec<Option<String>>,
    varchar: Vec<Option<bool>>,
}

#[cfg(feature = "native-sql-tiles")]
impl Labels {
    pub(crate) fn capture(&mut self, statement: &mut ast::Statement, sql: &str) {
        if let ast::Statement::Query(query) = statement
            && let Some(select) = leftmost_select(&query.body)
        {
            self.names = select.projection.iter().map(select_name).collect();
            if matches!(query.body.as_ref(), ast::SetExpr::Select(_)) {
                self.varchar = Self::varchar_slots(select);
            }
            // Prepare renders same-type parameters as identical typed
            // NULLs. Bind may render identical values. The planner requires
            // distinct names even though PostgreSQL allows duplicate labels.
            // Only the outer expression list can receive private names.
            // A derived table may be referenced by its own output names.
            if let ast::SetExpr::Select(outer) = query.body.as_mut()
                && self.names.iter().filter(|name| name.is_none()).count() <= 1
            {
                name_literal_slots(&mut outer.projection, sql);
            }
        }
    }

    // Preserve the names the client wrote before Bind substitutes values.
    // Use the same slot expansion as the native Arrow result.
    pub(crate) fn from_prepared(sql: &str) -> Option<Self> {
        use datafusion::sql::sqlparser::{dialect::GenericDialect, parser::Parser};
        let statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
        let [ast::Statement::Query(query)] = statements.as_slice() else {
            return None;
        };
        let select = leftmost_select(&query.body)?;
        Some(Self {
            names: select.projection.iter().map(select_name).collect(),
            ..Self::default()
        })
    }

    // Arrow string fields alone cannot distinguish VARCHAR from TEXT.
    // Typed Bind rendering has already substituted CASTs into the SQL.
    // Keep only an explicit outer cast. A cast inside an expression
    // (or in a different arm of a set operation) cannot type its result.
    fn varchar_slots(s: &ast::Select) -> Vec<Option<bool>> {
        use ast::DataType as T;
        let slots = s
            .projection
            .iter()
            .map(|item| {
                let (ast::SelectItem::UnnamedExpr(mut_expr)
                | ast::SelectItem::ExprWithAlias { expr: mut_expr, .. }) = item
                else {
                    return None;
                };
                let mut e = mut_expr;
                while let ast::Expr::Nested(inner) = e {
                    e = inner;
                }
                Some(matches!(
                    e,
                    ast::Expr::Cast {
                        data_type: T::Varchar(None)
                            | T::CharacterVarying(None)
                            | T::CharVarying(None),
                        ..
                    }
                ))
            })
            .collect::<Vec<_>>();
        if slots.contains(&Some(true)) {
            slots
        } else {
            Vec::new()
        }
    }

    // Preserve the distinction on the bound plan. Neither a column name nor
    // an untrusted Arrow metadata key supplies a wire type. Empty means
    // the whole projection uses the ordinary Arrow-to-PostgreSQL mapping.
    pub(crate) fn varchar_columns(&self, size: usize) -> datafusion::error::Result<Vec<bool>> {
        if self.varchar.is_empty() {
            return Ok(Vec::new());
        }
        let mut columns = vec![false; size];
        if !Self::expand(&self.varchar, size, |i, &v| columns[i] = v) {
            return datafusion::common::not_impl_err!("ambiguous VARCHAR projection");
        }
        Ok(columns)
    }

    pub(crate) fn assign(&self, size: usize, mut apply: impl FnMut(usize, &str)) -> bool {
        Self::expand(&self.names, size, |i, name| apply(i, name))
    }

    fn expand<T>(slots: &[Option<T>], size: usize, mut apply: impl FnMut(usize, &T)) -> bool {
        let gaps = slots.iter().filter(|x| x.is_none()).count();
        if slots.is_empty() || gaps > 1 || size < slots.len() || (gaps == 0 && slots.len() != size)
        {
            return false;
        }
        let mut at = 0;
        for label in slots {
            if let Some(name) = label {
                apply(at, name);
                at += 1;
            } else {
                at += size + 1 - slots.len();
            }
        }
        true
    }

    pub(crate) fn apply(&self, schema: arrow_schema::SchemaRef) -> arrow_schema::SchemaRef {
        use std::sync::Arc;
        let mut fields = schema.fields().iter().cloned().collect::<Vec<_>>();
        if !self.assign(fields.len(), |at, name| {
            let column = &mut fields[at];
            if column.name() != name {
                *column = Arc::new(column.as_ref().clone().with_name(name));
            }
        }) {
            return schema;
        }
        Arc::new(arrow_schema::Schema::new_with_metadata(
            fields,
            schema.metadata().clone(),
        ))
    }
}

#[cfg(feature = "native-sql-tiles")]
fn name_literal_slots(projection: &mut [ast::SelectItem], sql: &str) {
    fn literal(item: &ast::SelectItem) -> bool {
        let ast::SelectItem::UnnamedExpr(mut_expr) = item else {
            return false;
        };
        let mut e = mut_expr;
        while let ast::Expr::Cast { expr, .. }
        | ast::Expr::Nested(expr)
        | ast::Expr::UnaryOp { expr, .. } = e
        {
            e = expr;
        }
        matches!(e, ast::Expr::Value(_))
    }
    if projection
        .iter()
        .filter(|item| literal(item))
        .take(2)
        .count()
        < 2
    {
        return;
    }
    let written = sql.to_ascii_lowercase();
    let mut prefix = String::from("__px_literal_");
    while written.contains(&prefix) {
        prefix.extend_from_within(..);
    }
    for (i, item) in projection.iter_mut().enumerate() {
        if literal(item)
            && let ast::SelectItem::UnnamedExpr(expr) = item
        {
            *item = ast::SelectItem::ExprWithAlias {
                expr: expr.clone(),
                alias: ast::Ident::with_quote('"', format!("{prefix}{i}")),
            };
        }
    }
}
