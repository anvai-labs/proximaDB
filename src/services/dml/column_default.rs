//! A column's DEFAULT: SQL text in the catalog, read as the same text is read
//! in `VALUES`.

use std::collections::HashMap;

use anyhow::{Result, anyhow};
use proximadb_catalog::relational::{RelationalConstraintKind, RelationalConstraintViolation};
use proximadb_catalog::{CatalogColumn, CatalogTableSchema};
use proximadb_data_model::{ProximaType, ProximaValue};
use proximadb_records::{ProximaRecord, ProximaTreeNode};

use super::{DmlService, SqlValueLiteral};

/// The DEFAULTs of a table, read once for a statement.
pub(crate) struct ColumnDefaults {
    /// By column; for a text that gives the column no value, the reason. Only a
    /// table created before its DDL checked them has one.
    literals: HashMap<String, Result<SqlValueLiteral, String>>,
    /// What `now()` is in every row of the statement.
    now: chrono::DateTime<chrono::Utc>,
}

impl ColumnDefaults {
    pub(crate) fn of(table_schema: &CatalogTableSchema) -> Self {
        let literals = table_schema
            .columns
            .iter()
            .filter_map(|column| {
                let text = column.default_value.as_deref()?;
                let literal = value_of(column, text).map_err(|error| error.to_string());
                Some((column.name.clone(), literal))
            })
            .collect();
        Self {
            literals,
            now: chrono::Utc::now(),
        }
    }

    /// The value of a column that the statement leaves out, if it has a DEFAULT.
    pub(super) fn for_left_out(&self, column: &CatalogColumn) -> Result<Option<SqlValueLiteral>> {
        match self.literals.get(&column.name) {
            None => Ok(None),
            Some(Ok(literal)) => evaluated(literal, &column.data_type, self.now).map(Some),
            Some(Err(reason)) => Err(not_supported(
                column.default_value.as_deref().unwrap_or_default(),
                &format!(
                    "column \"{}\" has it from an earlier version, SET or DROP it ({reason})",
                    column.name
                ),
            )),
        }
    }

    /// The value written for a column: the keyword DEFAULT is the column's
    /// default, and a function is what it answers for this row.
    pub(super) fn for_written(
        &self,
        column_name: &str,
        value: &SqlValueLiteral,
        table_schema: &CatalogTableSchema,
    ) -> Result<SqlValueLiteral> {
        let column = table_schema
            .columns
            .iter()
            .find(|column| column.name == column_name);
        match (value, column) {
            (SqlValueLiteral::Default, None) => {
                Err(anyhow!("Column '{column_name}' does not exist"))
            }
            (SqlValueLiteral::Default, Some(column)) => self
                .for_left_out(column)?
                .ok_or_else(|| anyhow!("Column '{column_name}' has no DEFAULT value")),
            (SqlValueLiteral::Function { .. }, Some(column)) => {
                evaluated(value, &column.data_type, self.now)
            }
            (SqlValueLiteral::Function { .. }, None) => {
                evaluated(value, &ProximaType::String, self.now)
            }
            _ => Ok(value.clone()),
        }
    }
}

/// Columns whose values the rows of a table lose or, with a DEFAULT, get anew.
pub(crate) struct ColumnReset {
    columns: CatalogTableSchema,
    defaults: ColumnDefaults,
}

impl ColumnReset {
    pub(crate) fn of(columns: impl IntoIterator<Item = CatalogColumn>) -> Self {
        let columns = columns
            .into_iter()
            .fold(CatalogTableSchema::new(""), CatalogTableSchema::with_column);
        let defaults = ColumnDefaults::of(&columns);
        Self { columns, defaults }
    }

    pub(crate) fn columns(&self) -> &[CatalogColumn] {
        &self.columns.columns
    }

    /// Whether it changed `record`. A function without arguments is evaluated for
    /// each record.
    pub(crate) fn apply(&self, record: &mut ProximaRecord) -> Result<bool> {
        let mut changed = false;
        for column in &self.columns.columns {
            changed |= record.props.remove(&column.name).is_some();
            let Some(literal) = self.defaults.for_left_out(column)? else {
                continue;
            };
            let value = DmlService::literal_to_proxima_value_for_column(
                &column.name,
                &literal,
                &self.columns,
            )?;
            if !matches!(value, ProximaValue::Null) {
                let value = ProximaTreeNode::Value(value);
                record.props.insert(column.name.clone(), value);
                changed = true;
            }
        }
        Ok(changed)
    }
}

/// The literal of a function without arguments in a column of `data_type`: the text of
/// its value, cast where a cast waits with it. A function that is not known here stays,
/// and is refused where it is stored.
fn evaluated(
    value: &SqlValueLiteral,
    data_type: &ProximaType,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<SqlValueLiteral> {
    let SqlValueLiteral::Function { name, args, cast } = value else {
        return Ok(value.clone());
    };
    if !args.is_empty() {
        return Ok(value.clone());
    }
    let cast = cast.as_ref();
    let date = || now.format("%Y-%m-%d").to_string();
    let text = match name.to_ascii_lowercase().as_str() {
        "current_date" => date(),
        "now" | "current_timestamp" => {
            if matches!(cast, Some(sqlparser::ast::DataType::Date))
                || (cast.is_none() && matches!(data_type, ProximaType::Date))
            {
                date()
            } else if cast.is_none() && matches!(data_type, ProximaType::Time(_)) {
                now.format("%H:%M:%S%.6f").to_string()
            } else {
                now.format("%Y-%m-%d %H:%M:%S%.6f+00").to_string()
            }
        }
        "gen_random_uuid" => uuid::Uuid::new_v4().to_string(),
        _ => return Ok(value.clone()),
    };
    if let Some(cast) = cast {
        // The type of the value a cast waits for: PostgreSQL's, for its answer to the cast.
        let from = match name.to_ascii_lowercase().as_str() {
            "current_date" => "date",
            "gen_random_uuid" => "uuid",
            _ => "timestamp with time zone",
        };
        return crate::query::sql_frontend::SqlFrontendParser::new()
            .cast_of_function(from, cast, text);
    }
    // A value of a type of its own is no number and no boolean.
    Ok(
        if matches!(
            data_type,
            ProximaType::String
                | ProximaType::Uuid
                | ProximaType::Date
                | ProximaType::Time(_)
                | ProximaType::Timestamp(_)
                | ProximaType::TimestampTz(_)
        ) {
            SqlValueLiteral::String(text)
        } else {
            SqlValueLiteral::Text(text)
        },
    )
}

/// Refuse a DEFAULT that no row could take, when it is declared.
pub(crate) fn check(column: &CatalogColumn, text: &str) -> Result<()> {
    value_of(column, text).map(drop)
}

/// The literal of a DEFAULT, once its value is one that `column` takes.
fn value_of(column: &CatalogColumn, text: &str) -> Result<SqlValueLiteral> {
    let literal = read(text)?;
    let value = evaluated(&literal, &column.data_type, chrono::Utc::now())?;
    let table = CatalogTableSchema::new("").with_column(column.clone());
    match DmlService::literal_to_proxima_value_for_column(&column.name, &value, &table) {
        Ok(_) => Ok(literal),
        Err(error) if error.is::<RelationalConstraintViolation>() => Err(error),
        Err(error) => Err(not_supported(text, &error.to_string())),
    }
}

/// The literal of a DEFAULT's text. What `VALUES` refuses with a code of its own
/// keeps it; anything else that is no constant is not supported.
fn read(text: &str) -> Result<SqlValueLiteral> {
    crate::query::sql_frontend::SqlFrontendParser::new()
        .parse_constant(text)
        .and_then(|literal| match literal {
            SqlValueLiteral::Column(_)
            | SqlValueLiteral::Parameter(_)
            | SqlValueLiteral::Default => Err(anyhow!("not a constant")),
            literal => Ok(literal),
        })
        .map_err(|error| {
            if error.is::<RelationalConstraintViolation>() {
                error
            } else {
                not_supported(text, &error.to_string())
            }
        })
}

fn not_supported(text: &str, why: &str) -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::FeatureNotSupported,
        format!("DEFAULT {text} is not supported: {why}"),
    )
    .into()
}
