//! `INSERT INTO target SELECT * FROM source`: one source row becomes one row of
//! the target.
//!
//! A stored record belongs to its table: its identity, its declared types and
//! its defaults are that table's. So a source record is never passed on. Its
//! columns are read as `SELECT *` reads them, assigned to the target's columns
//! BY POSITION, and built into a new record by the function `INSERT … VALUES`
//! uses ([`DmlService::build_mutation_record`]).

use anyhow::Result;
use proximadb_catalog::relational::{
    RelationalConstraintKind, RelationalConstraintViolation, RelationalMutationKind,
};
use proximadb_catalog::{CatalogColumn, CatalogTableSchema};
use proximadb_data_model::{ProximaType, ProximaValue, TimeUnit};
use proximadb_records::ProximaRecord;

use super::column_default::ColumnDefaults;
use super::{DmlService, SqlValueLiteral, datatype_mismatch, input_text, pg_type_name};

/// How the rows of one table are assigned to the columns of another.
pub(crate) struct RowAssignment<'a> {
    defaults: ColumnDefaults,
    source: &'a CatalogTableSchema,
    target: &'a CatalogTableSchema,
    /// The target column of each source column, in the source's order.
    columns: Vec<&'a CatalogColumn>,
    names: Vec<String>,
}

impl<'a> RowAssignment<'a> {
    /// Assign the source's columns to `target_columns`, or to the target's
    /// first columns when the statement names none. Refused before a row is
    /// read, as PostgreSQL does: a count that does not fit (42601), a column
    /// the target does not have (42703) and a type no assignment converts
    /// (42804).
    pub(crate) fn new(
        source: &'a CatalogTableSchema,
        target: &'a CatalogTableSchema,
        target_columns: &[String],
    ) -> Result<Self> {
        let mut columns = if target_columns.is_empty() {
            target.columns.iter().collect()
        } else {
            target_columns
                .iter()
                .map(|name| {
                    target
                        .columns
                        .iter()
                        .find(|column| column.name == *name)
                        .ok_or_else(|| {
                            refused(
                                RelationalConstraintKind::UndefinedColumn,
                                format!(
                                    "column \"{name}\" of relation \"{}\" does not exist",
                                    target.name
                                ),
                            )
                        })
                })
                .collect::<Result<Vec<_>>>()?
        };
        let given = source.columns.len();
        if given > columns.len() {
            return Err(refused(
                RelationalConstraintKind::SyntaxError,
                "INSERT has more expressions than target columns",
            ));
        }
        if !target_columns.is_empty() && given < columns.len() {
            return Err(refused(
                RelationalConstraintKind::SyntaxError,
                "INSERT has more target columns than expressions",
            ));
        }
        columns.truncate(given);
        for (from, to) in source.columns.iter().zip(&columns) {
            ensure_assignable(from, to)?;
        }
        Ok(Self {
            source,
            target,
            defaults: ColumnDefaults::of(target),
            names: columns.iter().map(|column| column.name.clone()).collect(),
            columns,
        })
    }

    /// The target's record for one source record.
    pub(crate) fn assign(&self, row: &ProximaRecord) -> Result<ProximaRecord> {
        let values = DmlService::project_one_record(row, self.source, &self.source.columns)?
            .into_iter()
            .zip(&self.columns)
            .map(|(value, column)| assigned_literal(value, &column.data_type))
            .collect::<Result<Vec<_>>>()?;
        DmlService::build_mutation_record(
            &self.names,
            &values,
            self.target,
            &self.defaults,
            RelationalMutationKind::Insert,
        )
    }
}

fn refused(kind: RelationalConstraintKind, message: impl Into<String>) -> anyhow::Error {
    RelationalConstraintViolation::new(kind, message).into()
}

/// Whether PostgreSQL has an assignment cast from one column's type to the
/// other's: between numbers, between dates and timestamps, from a timestamp to
/// a time, from anything to text, and from a type to itself. Text is not read
/// as another type here; only a literal is.
fn ensure_assignable(from: &CatalogColumn, to: &CatalogColumn) -> Result<()> {
    use ProximaType::{
        Boolean, Date, Decimal, Float32, Float64, Int8, Int16, Int32, Int64, Json, String, Time,
        Timestamp, TimestampTz, Uuid,
    };
    let (source, target) = (&from.data_type, &to.data_type);
    let assignable = match (source, target) {
        (
            Boolean
            | Int8
            | Int16
            | Int32
            | Int64
            | Float32
            | Float64
            | Decimal { .. }
            | String
            | Uuid
            | Date
            | Time(_)
            | Timestamp(_)
            | TimestampTz(_)
            | Json,
            String,
        ) => true,
        (_, String) => {
            return Err(refused(
                RelationalConstraintKind::FeatureNotSupported,
                format!(
                    "copying column \"{}\" of type {} into the text column \"{}\" is not supported",
                    from.name,
                    pg_type_name(source),
                    to.name
                ),
            ));
        }
        (Timestamp(_) | TimestampTz(_), Time(_)) => true,
        _ => {
            super::types_compare(source, target)
                || std::mem::discriminant(source) == std::mem::discriminant(target)
        }
    };
    if assignable {
        Ok(())
    } else {
        Err(datatype_mismatch(
            &to.name,
            &pg_type_name(target),
            &pg_type_name(source),
        ))
    }
}

/// A stored value as the literal whose assignment to a `target` column stores
/// the value PostgreSQL's assignment cast gives.
fn assigned_literal(value: ProximaValue, target: &ProximaType) -> Result<SqlValueLiteral> {
    let micros = |value: i64, unit: TimeUnit| -> Result<i64> {
        let nanoseconds = i128::from(value) * i128::from(unit.nanoseconds());
        Ok(i64::try_from(nanoseconds.div_euclid(1_000))?)
    };
    Ok(match value {
        ProximaValue::Null => SqlValueLiteral::Null,
        ProximaValue::Boolean(value) => SqlValueLiteral::Boolean(value),
        ProximaValue::Int8(value) => SqlValueLiteral::Integer(value.into()),
        ProximaValue::Int16(value) => SqlValueLiteral::Integer(value.into()),
        ProximaValue::Int32(value) => SqlValueLiteral::Integer(value.into()),
        ProximaValue::Int64(value) => SqlValueLiteral::Integer(value),
        ProximaValue::Float32(value) => SqlValueLiteral::Float32(value),
        ProximaValue::Float64(value) => SqlValueLiteral::Float(value),
        ProximaValue::Decimal(value) => SqlValueLiteral::NumericText(value),
        ProximaValue::String(value) | ProximaValue::Symbol(value) => SqlValueLiteral::String(value),
        ProximaValue::Uuid(value) => {
            SqlValueLiteral::String(proximadb_data_model::uuid_text(&value))
        }
        ProximaValue::Date(days) => temporal_literal(
            &ProximaType::Date,
            i64::from(days) * input_text::DAY_MICROSECONDS,
            target,
        )?,
        ProximaValue::Time(value, unit) => {
            temporal_literal(&ProximaType::Time(unit), micros(value, unit)?, target)?
        }
        ProximaValue::Timestamp(value, unit) => {
            temporal_literal(&ProximaType::Timestamp(unit), micros(value, unit)?, target)?
        }
        ProximaValue::TimestampTz(value, unit) => {
            let micros = micros(value, unit)?;
            temporal_literal(&ProximaType::TimestampTz(unit), micros, target)?
        }
        ProximaValue::Json(value) | ProximaValue::Jsonb(value) => match target {
            ProximaType::String => SqlValueLiteral::String(value.to_string()),
            _ => SqlValueLiteral::Json(value),
        },
        ProximaValue::DenseVector(values) => {
            SqlValueLiteral::Array(values.into_iter().map(SqlValueLiteral::Float32).collect())
        }
        ProximaValue::Binary(value) | ProximaValue::BinaryVector(value) => {
            SqlValueLiteral::Binary(value)
        }
        _ => {
            return Err(refused(
                RelationalConstraintKind::FeatureNotSupported,
                format!(
                    "INSERT ... SELECT cannot copy this value into a column of type {}",
                    pg_type_name(target)
                ),
            ));
        }
    })
}

/// A date or time, `micros` since the epoch (or midnight), as `target` keeps it:
/// a DATE in days, the other types in milliseconds, text as `source` prints it.
fn temporal_literal(
    source: &ProximaType,
    micros: i64,
    target: &ProximaType,
) -> Result<SqlValueLiteral> {
    Ok(match target {
        ProximaType::String => {
            SqlValueLiteral::String(input_text::temporal_output(source, micros)?)
        }
        ProximaType::Date => {
            SqlValueLiteral::Integer(micros.div_euclid(input_text::DAY_MICROSECONDS))
        }
        ProximaType::Time(_) => SqlValueLiteral::Integer(
            micros
                .rem_euclid(input_text::DAY_MICROSECONDS)
                .div_euclid(1_000),
        ),
        _ => SqlValueLiteral::Integer(micros.div_euclid(1_000)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_catalog::relational::find_relational_constraint_violation;
    use proximadb_records::ProximaTreeNode;

    const MS: TimeUnit = TimeUnit::Millisecond;

    fn table(name: &str, column: ProximaType) -> CatalogTableSchema {
        CatalogTableSchema::new(name)
            .with_object_id(if name == "s" { 1 } else { 2 })
            .with_column(CatalogColumn::new(1, "c", column))
    }

    /// `value`, stored in a column of type `from`, copied into one of type `to`:
    /// the stored value, or the SQLSTATE of the refusal.
    fn copied(
        from: ProximaType,
        value: ProximaValue,
        to: ProximaType,
    ) -> Result<ProximaValue, String> {
        let (source, target) = (table("s", from), table("t", to));
        let mut row = ProximaRecord {
            oid: "s:row:1".to_string(),
            variation_id: Some("1".to_string()),
            ..Default::default()
        };
        row.props
            .insert("c".to_string(), ProximaTreeNode::Value(value));
        let state = |error: anyhow::Error| {
            find_relational_constraint_violation(&error)
                .map_or_else(|| format!("{error:#}"), |v| v.sqlstate().to_string())
        };
        let record = RowAssignment::new(&source, &target, &[])
            .and_then(|assignment| assignment.assign(&row))
            .map_err(state)?;
        assert_eq!(record.variation_id.as_deref(), Some("2"));
        assert_ne!(record.oid, row.oid, "a keyless copy is a row of its own");
        match record.props.get("c") {
            Some(ProximaTreeNode::Value(value)) => Ok(value.clone()),
            other => Err(format!("no value: {other:?}")),
        }
    }

    /// Every column type copies into its own type unchanged.
    #[test]
    fn a_value_keeps_itself_in_its_own_type() {
        for (ty, value) in [
            (ProximaType::Boolean, ProximaValue::Boolean(false)),
            (ProximaType::Int16, ProximaValue::Int16(-7)),
            (ProximaType::Int64, ProximaValue::Int64(i64::MIN)),
            (ProximaType::Float32, ProximaValue::Float32(0.1)),
            (ProximaType::Float64, ProximaValue::Float64(1e300)),
            (ProximaType::String, ProximaValue::String(" a'b ".into())),
            (ProximaType::Date, ProximaValue::Date(-1)),
            (ProximaType::Time(MS), ProximaValue::Time(86_399_999, MS)),
            (ProximaType::Timestamp(MS), ProximaValue::Timestamp(-1, MS)),
            (
                ProximaType::TimestampTz(MS),
                ProximaValue::TimestampTz(253_402_300_800_000, MS),
            ),
            (
                ProximaType::Json,
                ProximaValue::Json(serde_json::json!({"a": [1, null]})),
            ),
            (ProximaType::Binary, ProximaValue::Binary(vec![0, 255])),
            (
                ProximaType::Decimal {
                    precision: 20,
                    scale: 2,
                },
                ProximaValue::Decimal("123456789012345678.90".into()),
            ),
            (
                ProximaType::Uuid,
                ProximaValue::String("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11".into()),
            ),
        ] {
            assert_eq!(copied(ty.clone(), value.clone(), ty), Ok(value));
        }
    }

    /// What PostgreSQL's assignment casts store, and what has none.
    #[test]
    fn a_value_is_converted_as_an_assignment_converts_it() {
        let ts = ProximaValue::Timestamp(1_768_472_430_500, MS); // 2026-01-15 10:20:30.5
        let text = |text: &str| Ok(ProximaValue::String(text.to_string()));
        for (from, value, to, expected) in [
            (
                ProximaType::Timestamp(MS),
                ts.clone(),
                ProximaType::Date,
                Ok(ProximaValue::Date(20_468)),
            ),
            (
                ProximaType::Timestamp(MS),
                ts.clone(),
                ProximaType::Time(MS),
                Ok(ProximaValue::Time(37_230_500, MS)),
            ),
            (
                ProximaType::Timestamp(MS),
                ts,
                ProximaType::String,
                text("2026-01-15 10:20:30.5"),
            ),
            (
                ProximaType::Date,
                ProximaValue::Date(20_468),
                ProximaType::String,
                text("2026-01-15"),
            ),
            (
                ProximaType::Time(MS),
                ProximaValue::Time(37_230_500, MS),
                ProximaType::String,
                text("10:20:30.5"),
            ),
            (
                ProximaType::Float64,
                ProximaValue::Float64(3.5),
                ProximaType::Int32,
                Ok(ProximaValue::Int32(4)),
            ),
            (
                ProximaType::Float64,
                ProximaValue::Float64(2.5),
                ProximaType::Int32,
                Ok(ProximaValue::Int32(2)),
            ),
            (
                super::super::NUMERIC,
                ProximaValue::Decimal("2.5".into()),
                ProximaType::Int32,
                Ok(ProximaValue::Int32(3)),
            ),
            (
                ProximaType::Int64,
                ProximaValue::Int64(40_000),
                ProximaType::Int16,
                Err("22003".to_string()),
            ),
            (
                ProximaType::String,
                ProximaValue::String("1".into()),
                ProximaType::Int32,
                Err("42804".to_string()),
            ),
            (
                ProximaType::Int32,
                ProximaValue::Int32(1),
                ProximaType::Boolean,
                Err("42804".to_string()),
            ),
            (
                ProximaType::Time(MS),
                ProximaValue::Time(1, MS),
                ProximaType::Date,
                Err("42804".to_string()),
            ),
            // The JSON value `null` is a value; SQL NULL is none.
            (
                ProximaType::Json,
                ProximaValue::Json(serde_json::Value::Null),
                ProximaType::String,
                Ok(ProximaValue::String("null".into())),
            ),
            (
                ProximaType::Json,
                ProximaValue::Null,
                ProximaType::String,
                Ok(ProximaValue::Null),
            ),
            (
                ProximaType::Binary,
                ProximaValue::Binary(vec![1]),
                ProximaType::String,
                Err("0A000".to_string()),
            ),
        ] {
            assert_eq!(
                copied(from.clone(), value, to.clone()),
                expected,
                "{from:?} into {to:?}"
            );
        }
    }
}
